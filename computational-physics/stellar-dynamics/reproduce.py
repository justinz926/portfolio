"""Plot saved stellar histories. Run from any directory with NumPy and Matplotlib."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent


def history(name):
    data = np.loadtxt(ROOT / name).T
    if not (np.isfinite(data).all() and (np.diff(data[0]) > 0).all()
            and (data[1:3] > 0).all()):
        raise ValueError(f"Invalid history: {name}")
    return data


def main():
    t, density, mass = history("equilibrium.txt")
    # The solver takes variable time steps. Use equally spaced samples for the DFT.
    grid, dt = np.linspace(t[0], t[-1], len(t), endpoint=False, retstep=True)
    y = np.interp(grid, t, density)
    f = np.fft.rfftfreq(len(grid), dt)
    amplitude = abs(np.fft.rfft(y - y.mean())) * dt
    peak = 1 + amplitude[1:].argmax()
    tc, dc, mc, _ = history("collapse.txt")
    print(f"Peak: {f[peak]:.4f}, bin width: {f[1]:.4f}")
    print(f"Peak density ratio: {dc.max()/dc[0]:.2f} at t={tc[dc.argmax()]:g}")
    for label, series in [("Equilibrium", mass), ("Collapse", mc)]:
        print(f"{label} final mass change: {100*(series[-1]/series[0]-1):.3f}%")

    navy, red = "#135A79", "#AD4524"
    fig, (a,b) = plt.subplots(1, 2, figsize=(10,3.7), layout="constrained")
    for ax in (a,b):
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
    a.semilogy(f[1:], amplitude[1:]/amplitude[peak], color=navy)
    a.set(xlim=(0,.7), ylim=(1e-4,10), xlabel="Frequency (cycles per time unit)",
          ylabel="Relative amplitude", title="Equilibrium star • density spectrum")
    a.annotate(f"Peak at {f[peak]:.3f}", (f[peak],1), xytext=(.20,2.45),
               arrowprops=dict(arrowstyle="->",color=navy))
    b.plot(tc,dc/dc[0],color=red)
    b.set(xlabel="Time (simulation units)", ylabel="Central density / initial density",
          title="Reduced internal energy • collapse",xlim=(0,tc[-1]))
    fig.savefig(ROOT / "stellar-dynamics.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
