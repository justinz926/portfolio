import wave

import numpy as np
import matplotlib.pyplot as plt
import integrator


def main():
    x_max = 2.0
    speed = 1.0
    courant = 0.5
    amp = 1.0
    width = x_max / 4.0  # lambda from Homework 7.2(b)
    final_time = 2.0
    N_values = [32, 64, 128, 256]

    results = []

    for N in N_values:
        # Keep the domain fixed; increase N to make the grid finer.
        delta_x = 2.0 * x_max / N
        x = -x_max + (np.arange(N) + 0.5) * delta_x
        wave = integrator.Integrator(x, speed, courant)
        wave.initialize(amp, width, plot_initial=False)

        n_steps = round(final_time / wave.delta_t)
        times = np.arange(n_steps + 1) * wave.delta_t
        errors = np.zeros(n_steps + 1)

        for n in range(n_steps + 1):
            t = times[n]
            # Exact solution: two half-amplitude Gaussians moving at +/- speed.
            phi_exact = 0.5 * amp * np.exp(-((x - speed*t) / width)**2)
            phi_exact += 0.5 * amp * np.exp(-((x + speed*t) / width)**2)

            difference = wave.old.phi.data - phi_exact
            errors[n] = np.sqrt(np.sum(difference**2) * delta_x)

            if n < n_steps:
                wave.RK4()

        results.append((N, times, errors))

    # Plot the error norm for every grid size.
    plt.figure()
    for N, times, errors in results:
        plt.plot(times, errors, label=f"N = {N}")
    plt.xlabel("Time t")
    plt.ylabel("Error norm E(t)")
    plt.title("Wave-equation error at different resolutions")
    plt.legend()
    plt.grid(True)

    # If E scales like (delta_x)^2, these scaled curves should overlap.
    plt.figure()
    for N, times, errors in results:
        plt.semilogy(times, N**2 * errors, label=f"N = {N}")
    plt.xlabel("Time t")
    plt.ylabel(r"$N^2 E(t)$")
    plt.title("Check for second-order convergence")
    plt.legend()
    plt.grid(True)
    plt.show()

    #Plot the wave
    wave = integrator.Integrator(x, speed, courant)
    wave.initialize(amp, width, plot_initial=False)
    wave.integrate(t_max=2.0, n_plot=20)

if __name__ == '__main__':
    main()
