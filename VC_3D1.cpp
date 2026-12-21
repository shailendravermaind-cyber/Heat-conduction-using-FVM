#include <petscsnes.h>
#include <petscdm.h>
#include <petscdmda.h>
#include <cmath>
#include <cstdio>
#include <vector>
#include <fstream>
#include <iomanip>
#include <algorithm>
#include <string>

// Quarter-symmetry geometry: the laser is centred on the corner (x=0, y=0) of the
// z=0 face. The planes x=0 and y=0 are symmetry planes (adiabatic, no boundary term).
// Convective loss acts on x=Lx, y=Ly, z=0 and z=Lz. 
// Checkpoint/restart:
//   -ckpt_interval <s>   simulated seconds between checkpoints (default 1.0)
//   -restart             resume from the latest checkpoint (ckpt_q_meta.txt)
// Checkpoints are PETSc binary files in natural ordering, so a restart may use a
// different number of MPI ranks, but the grid (Nx,Ny,Nz) and dt must be unchanged.
// File names use the prefix ckpt_q_ so they cannot be confused with a full-geometry run.

struct Ctx {
  DM dm; Vec ToldLocal; PetscReal time;
  PetscInt Nx=200, Ny=200, Nz=30;
  PetscReal rho=5988.0, MV=0.062953, Troom=300.0;
  PetscReal Lx=0.002, Ly=0.002, Lz=0.0003;
  PetscReal dt=0.001, h=40.0, Tinf=300.0;
  PetscReal intensity=2.0e7, reflectivity=0.55, rbeam=0.0008, velocity=0.0;
  PetscReal dx,dy,dz,V,Ax,Ay,Az;
  PetscReal Hroom;
};

/*static inline PetscReal kfun(PetscReal T) { (void)T; return 26.0; }
static inline PetscReal dkfun(PetscReal T) { (void)T; return 0.0; }
static inline PetscReal cp(PetscReal T, const Ctx *c) { (void)T; (void)c; return 1092.0; }
static inline PetscReal primitive(PetscReal T) { return 1092.0*T; }
static inline PetscReal enth(PetscReal T, const Ctx *c) { return (primitive(T)-c->Hroom); }
static inline PetscReal harmonic(PetscReal a,PetscReal b) { return 2.0*a*b/(a+b); }
*/
static inline PetscReal kfun(PetscReal T) { return 32.4633/std::pow(T,0.128424) + 22.2123 + 0.000959012*T - 670.376/T; }
static inline PetscReal dkfun(PetscReal T) { return -0.128424*32.4633/std::pow(T,1.128424) + 0.000959012 + 670.376/(T*T); }
static inline PetscReal cpmolar(PetscReal T) { PetscReal tr=T/1000.0; return 34.68+36.44*tr-28.07*tr*tr+9.89*tr*tr*tr-1.0/(tr*tr); }
static inline PetscReal cp(PetscReal T, const Ctx *c) { return cpmolar(T)/c->MV; }
static inline PetscReal primitive(PetscReal T) { return 34.68*T + 36.44*T*T/2000.0 - 28.07*T*T*T/3.0e6 + 9.89*T*T*T*T/4.0e9 + 1.0e6/T; }
static inline PetscReal enth(PetscReal T, const Ctx *c) { return (primitive(T)-c->Hroom)/c->MV; }
static inline PetscReal harmonic(PetscReal a,PetscReal b) { return 2.0*a*b/(a+b); }


static PetscErrorCode FormFunction(SNES snes, Vec X, Vec F, void *vctx) {
  PetscFunctionBeginUser;
  (void)snes; Ctx *c=(Ctx*)vctx; DM dm=c->dm;
  Vec Xloc;
  PetscCall(DMGetLocalVector(dm,&Xloc));
  PetscCall(DMGlobalToLocalBegin(dm,X,INSERT_VALUES,Xloc));
  PetscCall(DMGlobalToLocalEnd(dm,X,INSERT_VALUES,Xloc));
  PetscScalar ***x,***old,***f;
  PetscCall(DMDAVecGetArrayRead(dm,Xloc,&x));
  PetscCall(DMDAVecGetArrayRead(dm,c->ToldLocal,&old));
  PetscCall(DMDAVecGetArray(dm,F,&f));
  PetscInt xs,ys,zs,xm,ym,zm;
  PetscCall(DMDAGetCorners(dm,&xs,&ys,&zs,&xm,&ym,&zm));
  const PetscReal Gx=c->Ax/c->dx, Gy=c->Ay/c->dy, Gz=c->Az/c->dz;
  for(PetscInt k=zs;k<zs+zm;k++)
    for(PetscInt j=ys;j<ys+ym;j++)
     for(PetscInt i=xs;i<xs+xm;i++) {
       PetscReal T=x[k][j][i], To=old[k][j][i], kval=kfun(T);
       if(!(T>0 && kval>0 && cp(T,c)>0 && std::isfinite(kval)))
          { f[k][j][i]=1.0e30; continue; }
       PetscReal R=c->rho*c->V/c->dt*(enth(T,c)-enth(To,c));
       auto face=[&](PetscReal Tb,PetscReal areaOverDist) { PetscReal kb=kfun(Tb); R += areaOverDist*harmonic(kval,kb)*(T-Tb); };
       if(i>0) face(x[k][j][i-1],Gx);
       if(i<c->Nx-1) face(x[k][j][i+1],Gx);
       if(j>0) face(x[k][j-1][i],Gy);
       if(j<c->Ny-1) face(x[k][j+1][i],Gy);
       if(k>0) face(x[k-1][j][i],Gz);
       if(k<c->Nz-1) face(x[k+1][j][i],Gz);
       auto conv=[&](PetscReal area,PetscReal half) { PetscReal resistance=half/kval+1.0/c->h; R += area/resistance*(T-c->Tinf); };
       if(k==0) {
         conv(c->Az,c->dz/2.0);
         PetscReal xx=(i+0.5)*c->dx-c->velocity*c->time, yy=(j+0.5)*c->dy;   // laser at the corner (0,0)
         PetscReal q=c->intensity*(1.0-c->reflectivity)*std::exp(-2.0*(xx*xx+yy*yy)/(c->rbeam*c->rbeam));
         R -= q*c->Az;
       }
       if(k==c->Nz-1) conv(c->Az,c->dz/2.0);
       if(i==c->Nx-1) conv(c->Ax,c->dx/2.0);   // x=0 is a symmetry plane: no term
       if(j==c->Ny-1) conv(c->Ay,c->dy/2.0);   // y=0 is a symmetry plane: no term
       f[k][j][i]=R;
  }
  PetscCall(DMDAVecRestoreArray(dm,F,&f));
  PetscCall(DMDAVecRestoreArrayRead(dm,c->ToldLocal,&old));
  PetscCall(DMDAVecRestoreArrayRead(dm,Xloc,&x));
  PetscCall(DMRestoreLocalVector(dm,&Xloc));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode FormJacobian(SNES snes, Vec X, Mat J, Mat P, void *vctx) {
  PetscFunctionBeginUser;
  (void)snes;
  Ctx *c=(Ctx*)vctx;
  DM dm=c->dm;
  Vec Xloc;
  PetscCall(DMGetLocalVector(dm,&Xloc));
  PetscCall(DMGlobalToLocalBegin(dm,X,INSERT_VALUES,Xloc));
  PetscCall(DMGlobalToLocalEnd(dm,X,INSERT_VALUES,Xloc));
  PetscScalar ***x;
  PetscCall(DMDAVecGetArrayRead(dm,Xloc,&x));
  PetscInt xs,ys,zs,xm,ym,zm;
  PetscCall(DMDAGetCorners(dm,&xs,&ys,&zs,&xm,&ym,&zm));
  PetscCall(MatZeroEntries(P));
  const PetscReal G[3]={c->Ax/c->dx,c->Ay/c->dy,c->Az/c->dz};
  const PetscInt di[6]={-1,1,0,0,0,0}, dj[6]={0,0,-1,1,0,0}, dk[6]={0,0,0,0,-1,1};
  const PetscReal gg[6]={G[0],G[0],G[1],G[1],G[2],G[2]};
  for(PetscInt k=zs;k<zs+zm;k++)
   for(PetscInt j=ys;j<ys+ym;j++)
   for(PetscInt i=xs;i<xs+xm;i++) {
    PetscReal T=x[k][j][i], kval=kfun(T), kp=dkfun(T);
    MatStencil row; row.i=i; row.j=j; row.k=k; row.c=0;
    MatStencil cols[7];
    PetscScalar vals[7];
    PetscInt n=1;
    cols[0]=row;
    vals[0]=c->rho*c->V/c->dt*cp(T,c);
    auto add=[&](MatStencil col,PetscScalar v) { for(PetscInt a=0;a<n;a++) if(cols[a].i==col.i && cols[a].j==col.j && cols[a].k==col.k) { vals[a]+=v; return; } cols[n]=col; vals[n]=v; n++; };
    for(int d=0;d<6;d++) {
      PetscInt ni=i+di[d], nj=j+dj[d], nk=k+dk[d];
      if(ni<0||ni>=c->Nx||nj<0||nj>=c->Ny||nk<0||nk>=c->Nz) continue;
      PetscReal Tb=x[nk][nj][ni], kb=kfun(Tb), kpb=dkfun(Tb), diff=T-Tb, kh=harmonic(kval,kb), den=kval+kb;
      PetscReal dkh_a=2.0*kb*kb/(den*den)*kp, dkh_b=2.0*kval*kval/(den*den)*kpb;
      PetscReal dFa=gg[d]*(kh+dkh_a*diff), dFb=gg[d]*(-kh+dkh_b*diff);
      MatStencil col;
      col.i=ni; col.j=nj; col.k=nk; col.c=0;
      add(row,dFa);
      add(col,dFb);
    }
    auto addConv=[&](PetscReal area,PetscReal half) { PetscReal resistance=half/kval+1.0/c->h, conduct=area/resistance; PetscReal dconduct=area*half*kp/(kval*kval*resistance*resistance); vals[0]+=conduct+dconduct*(T-c->Tinf); };
    if(k==0)       addConv(c->Az,c->dz/2.0);
    if(k==c->Nz-1) addConv(c->Az,c->dz/2.0);
    if(i==c->Nx-1) addConv(c->Ax,c->dx/2.0);
    if(j==c->Ny-1) addConv(c->Ay,c->dy/2.0);
    PetscCall(MatSetValuesStencil(P,1,&row,n,cols,vals,INSERT_VALUES));
  }
  PetscCall(MatAssemblyBegin(P,MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(P,MAT_FINAL_ASSEMBLY));
  if(J!=P) { PetscCall(MatCopy(P,J,SAME_NONZERO_PATTERN)); }
  PetscCall(DMDAVecRestoreArrayRead(dm,Xloc,&x));
  PetscCall(DMRestoreLocalVector(dm,&Xloc));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// ---------------------------------------------------------------------------
// Checkpoint: temperature vector in a uniquely named binary file, then a small
// metadata file that is renamed into place last. The metadata file is the commit
// point, so a crash during writing never leaves an inconsistent checkpoint.
// meta format (one line): step time dt Nx Ny Nz binfile
// ---------------------------------------------------------------------------
static PetscErrorCode writeCheckpoint(Ctx *c, Vec T, PetscInt step, PetscReal t) {
  PetscFunctionBeginUser;
  PetscMPIInt rank;
  PetscCallMPI(MPI_Comm_rank(PETSC_COMM_WORLD,&rank));
  char binname[PETSC_MAX_PATH_LEN];
  PetscCall(PetscSNPrintf(binname,sizeof(binname),"ckpt_q_T_%09d.bin",(int)step));
  PetscViewer v;
  PetscCall(PetscViewerBinaryOpen(PETSC_COMM_WORLD,binname,FILE_MODE_WRITE,&v));
  PetscCall(VecView(T,v));            // DMDA vectors are written in natural ordering
  PetscCall(PetscViewerDestroy(&v));  // closes and flushes the file
  if(rank==0) {
    std::string oldbin;
    {
      std::ifstream in("ckpt_q_meta.txt");
      long long s; double tt, dtt; long nx,ny,nz; std::string f;
      if(in >> s >> tt >> dtt >> nx >> ny >> nz >> f) oldbin=f;
    }
    {
      std::ofstream out("ckpt_q_meta.tmp");
      out<<std::setprecision(17)<<(long long)step<<' '<<(double)t<<' '<<(double)c->dt<<' '
         <<(long)c->Nx<<' '<<(long)c->Ny<<' '<<(long)c->Nz<<' '<<binname<<'\n';
      out.flush();
      if(!out) SETERRQ(PETSC_COMM_SELF,PETSC_ERR_FILE_WRITE,"Could not write ckpt_q_meta.tmp");
    }
    if(std::rename("ckpt_q_meta.tmp","ckpt_q_meta.txt")!=0)
      SETERRQ(PETSC_COMM_SELF,PETSC_ERR_FILE_WRITE,"Could not rename ckpt_q_meta.tmp to ckpt_q_meta.txt");
    if(!oldbin.empty() && oldbin!=binname) {   // remove the previous checkpoint
      std::remove(oldbin.c_str());
      std::remove((oldbin+".info").c_str());
    }
    PetscCall(PetscPrintf(PETSC_COMM_SELF,"Checkpoint written: step %d, t = %.6f s (%s)\n",(int)step,(double)t,binname));
  }
  PetscCallMPI(MPI_Barrier(PETSC_COMM_WORLD));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode readCheckpoint(Ctx *c, Vec T, PetscInt *step, PetscReal *t) {
  PetscFunctionBeginUser;
  PetscMPIInt rank;
  PetscCallMPI(MPI_Comm_rank(PETSC_COMM_WORLD,&rank));
  int status=0;                // 0 = missing/unreadable, 1 = ok, 2 = grid or dt mismatch
  long long stepv=0; double tv=0.0;
  char fname[PETSC_MAX_PATH_LEN]; fname[0]=0;
  if(rank==0) {
    std::ifstream in("ckpt_q_meta.txt");
    long long s; double tt, dtt; long nx,ny,nz; std::string f;
    if(in >> s >> tt >> dtt >> nx >> ny >> nz >> f) {
      if(nx==(long)c->Nx && ny==(long)c->Ny && nz==(long)c->Nz && std::fabs(dtt-(double)c->dt)<=1.0e-12*std::fabs((double)c->dt)) {
        status=1; stepv=s; tv=tt;
        std::snprintf(fname,sizeof(fname),"%s",f.c_str());
      } else status=2;
    }
  }
  PetscCallMPI(MPI_Bcast(&status,1,MPI_INT,0,PETSC_COMM_WORLD));
  PetscCallMPI(MPI_Bcast(&stepv,1,MPI_LONG_LONG,0,PETSC_COMM_WORLD));
  PetscCallMPI(MPI_Bcast(&tv,1,MPI_DOUBLE,0,PETSC_COMM_WORLD));
  PetscCallMPI(MPI_Bcast(fname,PETSC_MAX_PATH_LEN,MPI_CHAR,0,PETSC_COMM_WORLD));
  if(status==0) SETERRQ(PETSC_COMM_WORLD,PETSC_ERR_FILE_OPEN,"-restart given but ckpt_q_meta.txt is missing or unreadable");
  if(status==2) SETERRQ(PETSC_COMM_WORLD,PETSC_ERR_ARG_INCOMP,"Checkpoint grid size or dt does not match this run");
  PetscViewer v;
  PetscCall(PetscViewerBinaryOpen(PETSC_COMM_WORLD,fname,FILE_MODE_READ,&v));
  PetscCall(VecLoad(T,v));
  PetscCall(PetscViewerDestroy(&v));
  *step=(PetscInt)stepv; *t=(PetscReal)tv;
  PetscCall(PetscPrintf(PETSC_COMM_WORLD,"Restarted from %s: step %d, t = %.6f s\n",fname,(int)*step,(double)*t));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode writeOutputs(Ctx *c, Vec T, PetscReal finalMax) {
  PetscFunctionBeginUser;
  Vec nat, seq; VecScatter scatter;
  PetscCall(DMDACreateNaturalVector(c->dm,&nat));
  PetscCall(DMDAGlobalToNaturalBegin(c->dm,T,INSERT_VALUES,nat));
  PetscCall(DMDAGlobalToNaturalEnd(c->dm,T,INSERT_VALUES,nat));
  PetscCall(VecScatterCreateToZero(nat,&scatter,&seq));
  PetscCall(VecScatterBegin(scatter,nat,seq,INSERT_VALUES,SCATTER_FORWARD));
  PetscCall(VecScatterEnd(scatter,nat,seq,INSERT_VALUES,SCATTER_FORWARD));

  PetscMPIInt rank;
  PetscCallMPI(MPI_Comm_rank(PETSC_COMM_WORLD,&rank));
  if(rank==0) {
    const PetscScalar *a;
    PetscCall(VecGetArrayRead(seq,&a));
    auto id=[&](int i,int j,int k)->PetscInt64{ return ((PetscInt64)k*c->Ny+j)*c->Nx+i; };
    // Symmetry plane y=0 (first cell row, j=0) and beam axis (first cell column, i=0, j=0).
    // Cell centres are dx/2, dy/2 away from the symmetry planes.
    const int jm=0, im=0;

    // x-z plane next to the symmetry plane y=0: rows = k, columns = i
    std::ofstream mid("Txz_VC_5s_quarter.txt"); mid<<std::setprecision(10);
    for(int k=0;k<c->Nz;k++){
      for(int i=0;i<c->Nx;i++){
        if(i) mid<<'\t';
        mid<<PetscRealPart(a[id(i,jm,k)]);
      }
      mid<<'\n';
    }
    // top surface (z cell 0): rows = j, columns = i
    std::ofstream top("Ttop_VC_5s_quarter.txt"); top<<std::setprecision(10);
    for(int j=0;j<c->Ny;j++){
      for(int i=0;i<c->Nx;i++){
        if(i) top<<'\t';
        top<<PetscRealPart(a[id(i,j,0)]);
      }
      top<<'\n';
    }
    // through-thickness profile on the beam axis
    std::ofstream prof("Tthrough_thickness_VC_5s_quarter.txt"); prof<<std::setprecision(10);
    for(int k=0;k<c->Nz;k++)
      prof<<(k+0.5)*c->dz<<'\t'<<PetscRealPart(a[id(im,jm,k)])<<'\n';
    PetscCall(VecRestoreArrayRead(seq,&a));
    std::ofstream mx("maximum_temperature_VC_5s_quarter.txt");
    mx<<5.0<<'\t'<<finalMax<<'\n';
    PetscCall(PetscPrintf(PETSC_COMM_SELF,"Wrote Txz_VC_5s_quarter.txt, Ttop_VC_5s_quarter.txt, Tthrough_thickness_VC_5s_quarter.txt and maximum_temperature_VC_5s_quarter.txt\n"));
  }
  PetscCall(VecScatterDestroy(&scatter));
  PetscCall(VecDestroy(&seq));
  PetscCall(VecDestroy(&nat));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc,char **argv) {
  PetscCall(PetscInitialize(&argc,&argv,nullptr,"3D heat conduction, quarter geometry, with restart: MPI + PETSc\n"));
  Ctx c; c.dx=c.Lx/c.Nx; c.dy=c.Ly/c.Ny; c.dz=c.Lz/c.Nz; c.V=c.dx*c.dy*c.dz; c.Ax=c.dy*c.dz; c.Ay=c.dx*c.dz; c.Az=c.dx*c.dy; c.Hroom=primitive(c.Troom);
  c.time=0.0;
  PetscInt Nx=c.Nx,Ny=c.Ny,Nz=c.Nz;
  PetscCall(DMDACreate3d(PETSC_COMM_WORLD,DM_BOUNDARY_NONE,DM_BOUNDARY_NONE,DM_BOUNDARY_NONE,DMDA_STENCIL_STAR,Nx,Ny,Nz,PETSC_DECIDE,PETSC_DECIDE,PETSC_DECIDE,1,1,nullptr,nullptr,nullptr,&c.dm));
  PetscCall(DMSetFromOptions(c.dm)); PetscCall(DMSetUp(c.dm));
  Vec T,Told,F;
  PetscCall(DMCreateGlobalVector(c.dm,&T));
  PetscCall(VecDuplicate(T,&Told));
  PetscCall(VecDuplicate(T,&F));
  PetscCall(VecSet(T,c.Troom));
  PetscCall(DMCreateLocalVector(c.dm,&c.ToldLocal));
  SNES snes;
  Mat J;
  PetscCall(SNESCreate(PETSC_COMM_WORLD,&snes));
  PetscCall(SNESSetDM(snes,c.dm));
  PetscCall(DMCreateMatrix(c.dm,&J));
  PetscCall(SNESSetFunction(snes,F,FormFunction,&c));
  PetscCall(SNESSetJacobian(snes,J,J,FormJacobian,&c));
  PetscCall(SNESSetType(snes,SNESNEWTONLS));
  PetscCall(SNESSetTolerances(snes,1e-8,1e-7,1e-8,30,1000));
  PetscCall(SNESSetFromOptions(snes));

  PetscReal tend=5.0;
  PetscInt nsteps=(PetscInt)std::llround(tend/c.dt);
  PetscInt step=0, saveEvery=500;
  PetscReal t=0.0;

  PetscBool restart=PETSC_FALSE;
  PetscReal ckptInterval=1.0;
  PetscCall(PetscOptionsGetBool(nullptr,nullptr,"-restart",&restart,nullptr));
  PetscCall(PetscOptionsGetReal(nullptr,nullptr,"-ckpt_interval",&ckptInterval,nullptr));
  PetscInt ckptEvery=std::max<PetscInt>(1,(PetscInt)std::llround(ckptInterval/c.dt));

  if(restart) PetscCall(readCheckpoint(&c,T,&step,&t));

  while(step<nsteps) {
    PetscCall(VecCopy(T,Told));
    PetscCall(DMGlobalToLocalBegin(c.dm,Told,INSERT_VALUES,c.ToldLocal));
    PetscCall(DMGlobalToLocalEnd(c.dm,Told,INSERT_VALUES,c.ToldLocal));
    c.time=(step+1)*c.dt;
    PetscCall(SNESSolve(snes,nullptr,T));
    SNESConvergedReason reason;
    PetscCall(SNESGetConvergedReason(snes,&reason));
    if(reason<0) SETERRQ(PETSC_COMM_WORLD,PETSC_ERR_NOT_CONVERGED,"SNES failed to converge; inspect -snes_monitor and solver options");
    step++;
    t=step*c.dt;
    if(step%saveEvery==0 || step==nsteps) {
      PetscReal globalMax;
      PetscCall(VecMax(T,nullptr,&globalMax));   // already global over the communicator
      PetscCall(PetscPrintf(PETSC_COMM_WORLD,"time = %.3f s, maximum T = %.4f K\n",(double)t,(double)globalMax));
    }
    if(step%ckptEvery==0) PetscCall(writeCheckpoint(&c,T,step,t));
  }
  if(step%ckptEvery!=0) PetscCall(writeCheckpoint(&c,T,step,t));   // final state, so the run can be extended

  PetscReal globalMax;
  PetscCall(VecMax(T,nullptr,&globalMax));
  PetscCall(writeOutputs(&c,T,globalMax));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD,"Maximum final temperature = %.8f K\n",(double)globalMax));
  PetscCall(MatDestroy(&J));
  PetscCall(SNESDestroy(&snes));
  PetscCall(VecDestroy(&c.ToldLocal));
  PetscCall(VecDestroy(&F));
  PetscCall(VecDestroy(&Told));
  PetscCall(VecDestroy(&T));
  PetscCall(DMDestroy(&c.dm));
  PetscCall(PetscFinalize());
  return 0;
}

