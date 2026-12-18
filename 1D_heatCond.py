# 1 dimensional heat conduction that use temperature dependent thermal conductivity and heat capacity. No phase transformation is considered.
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve_banded
import pandas as pd
# ==========================================================
# 1. Physical and numerical parameters
# ==========================================================
rho = 5988.0                 # VC density, kg/m3
M_VC = 0.062953             # VC molar mass, kg/mol

T_room = 300.0               # K
intensity = 1.0e7            # W/m2
reflectivity = 0.55
q_in = intensity * (1.0 - reflectivity)  # absorbed heat flux, W/m2

L = 0.04                     # Truncated semi-infinite domain, m
Nx = 400                     # Number of finite volumes
dx = L / Nx
x = (np.arange(Nx) + 0.5) * dx

dt = 0.001                    # s
t_end = 5.0                  # s
Nt = int(round(t_end / dt))

max_iter = 60
tol_T = 1.0e-8               # K
tol_R_rel = 1.0e-10          # Relative residual tolerance

def thermal_conductivity(T):
    T = np.asarray(T, dtype=float)
    return ( 32.4633 / T**0.128424  + 22.2123  +0.000959012*T-670.376/T)

def dk_dT(T):
    T = np.asarray(T, dtype=float)
    return (-0.128424*32.4633/T**1.128424  + 0.000959012 + 670.376/T**2)

def cp_molar(T):
    """Molar heat capacity, J/mol/K."""
    T = np.asarray(T, dtype=float)
    Tr = T / 1000.0
    cp = np.empty_like(T)

    cp = ( 34.68 + 36.44*Tr - 28.07*Tr**2 + 9.89*Tr**3 - 1/Tr**2 )
    return cp

def cp_mass(T):
    """Mass-specific heat capacity, J/kg/K."""
    return cp_molar(np.asarray(T, dtype=float)) / M_VC

def primitive(T):
    """Enthalpy in J/mol."""
    return (34.68*T + 36.44*T**2/2000.0 - 28.07*T**3/3.0e6  + 9.89*T**4/4.0e9  + 1e6/T  )


H_room_molar = primitive(T_room)

def enthalpy(T):
    """Specific enthalpy relative to T_room, J/kg."""
    T = np.asarray(T, dtype=float)
    hm = np.empty_like(T)
    hm = primitive(T) - H_room_molar
    return hm / M_VC

# ==========================================================
# 3. Heat-flux history
# ==========================================================
def heat_flux(t):
    return q_in                 # Constant absorbed heat flux, W/m2

# ==========================================================
# 4. Initial condition and storage
# ==========================================================
T = np.full(Nx, T_room, dtype=float)
temperature_history = [T.copy()]
time_history = [0.0]
save_interval = max(1, Nt // 10)

# ==========================================================
# 5. Residual and tridiagonal Jacobian
# ==========================================================
def residual_jacobian(Tg, T_old, q_surface):
    kval = thermal_conductivity(Tg)
    kp = dk_dT(Tg)
    cpv = cp_mass(Tg)

    if (np.any(~np.isfinite(kval)) or np.any(kval <= 0.0)
            or np.any(~np.isfinite(cpv)) or np.any(cpv <= 0.0)):
        raise ValueError("Non-positive or non-finite thermal property.")

    # Cell storage: W/m2
    R = rho * dx / dt * (enthalpy(Tg) - enthalpy(T_old))

    # scipy.linalg.solve_banded((1,1), ab, rhs) storage:
    # ab[0,:] upper, ab[1,:] main, ab[2,:] lower
    J = np.zeros((3, Nx))
    J[1, :] = rho * dx / dt * cpv

    # Heat entering the first control volume
    R[0] -= q_surface

    # Internal faces
    for j in range(Nx - 1):
        Ta, Tb = Tg[j], Tg[j+1]
        ka, kb = kval[j], kval[j+1]
        kpa, kpb = kp[j], kp[j+1]

        kf = 2.0*ka*kb/(ka+kb)
        dkf_a = 2.0*kb**2/(ka+kb)**2 * kpa
        dkf_b = 2.0*ka**2/(ka+kb)**2 * kpb

        q = kf*(Ta-Tb)/dx
        dq_a = (kf + dkf_a*(Ta-Tb))/dx
        dq_b = (-kf + dkf_b*(Ta-Tb))/dx

        R[j] += q
        R[j+1] -= q

        J[1, j] += dq_a
        J[0, j+1] += dq_b
        J[2, j] -= dq_a
        J[1, j+1] -= dq_b

    # Far-field boundary at x=L: T = T_room.
    kb = thermal_conductivity(np.array([T_room]))[0]
    ka = kval[-1]
    kpa = kp[-1]
    kf = 2.0*ka*kb/(ka+kb)
    dkf_a = 2.0*kb**2/(ka+kb)**2 * kpa

    d_boundary = dx/2.0
    q_out = kf*(Tg[-1]-T_room)/d_boundary
    dq_out = (kf + dkf_a*(Tg[-1]-T_room))/d_boundary

    R[-1] += q_out
    J[1, -1] += dq_out

    return R, J

# ==========================================================
# 6. Implicit Newton time integration with damping
# ==========================================================
for n in range(Nt):
    T_old = T.copy()
    Tg = T_old.copy()
    q_surface = heat_flux((n+1)*dt)
    converged = False

    for iteration in range(max_iter):
        R, J = residual_jacobian(Tg, T_old, q_surface)
        rnorm = np.max(np.abs(R))
        rtol = rnorm / max(abs(q_surface), 1.0)

        if rtol < tol_R_rel:
            converged = True
            break

        delta_T = solve_banded((1, 1), J, -R)

        damping = 1.0
        accepted = False
        while damping >= 1.0/1024.0:
            T_trial = Tg + damping*delta_T

            if np.all(T_trial > 0.0):
                try:
                    R_trial, _ = residual_jacobian(
                        T_trial, T_old, q_surface
                    )
                    trial_norm = np.max(np.abs(R_trial))
                    if trial_norm < rnorm:
                        accepted = True
                        break
                except (ValueError, FloatingPointError):
                    pass

            damping *= 0.5

        if not accepted:
            raise RuntimeError(
                f"Newton line search failed at t={(n+1)*dt:.6f} s; "
                f"relative residual={rtol:.3e}, "
                f"max(T)={np.max(Tg):.3f} K"
            )

        Tg = T_trial

        if np.max(np.abs(damping*delta_T)) < tol_T:
            R, _ = residual_jacobian(Tg, T_old, q_surface)
            if np.max(np.abs(R))/max(abs(q_surface), 1.0) < tol_R_rel:
                converged = True
                break

    if not converged:
        R, _ = residual_jacobian(Tg, T_old, q_surface)
        raise RuntimeError(
            f"Newton iteration did not converge at t={(n+1)*dt:.6f} s; "
            f"relative residual={np.max(np.abs(R))/max(abs(q_surface),1.0):.3e}"
        )

    T = Tg.copy()

    if (n+1) % save_interval == 0 or n == Nt-1:
        temperature_history.append(T.copy())
        time_history.append((n+1)*dt)

# ==========================================================
# 7. Plot temperature profiles
# ==========================================================
#plt.figure(figsize=(8, 5))
#for ti, temp in zip(time_history, temperature_history):
#    plt.plot(x*1000.0, temp, label=f"{ti:.2f} s")
#plt.xlabel("Distance from heated surface (mm)")
#plt.ylabel("Temperature (K)")
#plt.title("1D transient heat conduction in a semi-infinite solid")
#plt.grid(True)
#plt.legend()
#plt.tight_layout()
#plt.show()

# Surface temperature reconstructed from the first cell-centre value
T_surface = np.array([
    temp[0] + heat_flux(ti)*dx /
    (2.0*thermal_conductivity(np.array([temp[0]]))[0])
    for ti, temp in zip(time_history, temperature_history)
])

#plt.figure(figsize=(8, 5))
#plt.plot(time_history, T_surface, linewidth=2)
#plt.xlabel("Time (s)")
#plt.ylabel("Surface temperature (K)")
#plt.title("Surface temperature evolution")
#plt.grid(True)
#plt.tight_layout()
#plt.show()

plt.figure(figsize=(8, 5))
plt.plot(x*1000.0, T, linewidth=2)
plt.xlabel("Distance from heated surface (mm)")
plt.ylabel("Temperature (K)")
plt.title("Final temperature distribution")
plt.grid(True)
plt.tight_layout()
plt.show()
# Saving the result in a file
x_l = x.tolist()
T_l = T.tolist()
trans_x = [[x1] for x1 in x_l]
trans_T = [[T1] for T1 in T_l]

np.savetxt('VC_5s_1D.txt', np.column_stack((trans_x, trans_T)), fmt='%s', delimiter=' ')
print("Final surface temperature =", T_surface[-1], "K")
print("Final maximum cell temperature =", np.max(T), "K")
