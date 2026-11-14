import numpy as np
import matplotlib.pyplot as plt
import integrator
import ShockTube

gamma = 1.4
courant = 0.4
n = 1000
x = (np.arange(n) + 0.5) / n

shock = integrator.Integrator(x, gamma=gamma, courant=courant, slope_limiter="mc")
shock.initialize_step(rho_left=1.0, rho_right=0.125,
                      p_left=1.0, p_right=0.1, x_center=0.5)
time = shock.integrate(0.2000, output=False)
shock.write_output(shock.old, shock.n_step, time)

rho, e, v = shock.recovery(shock.old)
x_ana, p_ana, rho_ana, v_ana = ShockTube.calculate_analytical_solution()
fig, (ax_rho, ax_e, ax_v) = plt.subplots(3, 1, figsize=(8, 9), sharex=True)

ax_rho.plot(x, rho)
ax_rho.plot(x_ana, rho_ana, 'r--', label='Analytical')
ax_rho.set_ylabel("Density rho")
ax_rho.grid(True)
ax_rho.legend()

ax_e.plot(x, e)
ax_e.plot(x_ana, p_ana / ((gamma - 1.0) * rho_ana), 'r--', label='Analytical')
ax_e.set_ylabel("Specific internal energy e")
ax_e.grid(True)
ax_e.legend()

ax_v.plot(x, v)
ax_v.plot(x_ana, v_ana, 'r--', label='Analytical')
ax_v.set_xlabel("x")
ax_v.set_ylabel("Velocity v")
ax_v.grid(True)

fig.suptitle(f"Shock tube at t = {time:.3f}")
fig.tight_layout()
plt.show()
