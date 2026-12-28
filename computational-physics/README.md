# Computational Physics

I use Python to study how waves move, how shocks form, and how a model star responds when it loses pressure support. These examples come from my Fall 2026 computational physics coursework at Bowdoin College.

## Stellar oscillations and collapse

![Stellar density spectrum and central density during collapse](stellar-dynamics/stellar-dynamics.png)

**Oscillations.** In a 200-cell equilibrium model with a gamma-law index of 2, I tracked small changes in central density. The solver used a variable time step, so I interpolated the output onto a uniform grid before taking a real FFT. The strongest nonzero peak was at 0.110 cycles per simulation time unit. The reference fundamental was 0.110045. The 200-unit observation window resolves frequencies in steps of 0.005, so both values fall in the same bin.

**Collapse.** In a separate 500-cell model with an index of 1.5, I halved the initial internal energy. Central density peaked near 102 times its initial value at time 400. The recorded mass also rose by 25.4% over the run. That drift limits how much I can infer from the peak height. I would check mass flux at the boundary and the numerical density floor before interpreting it quantitatively.

[Analysis script](stellar-dynamics/reproduce.py) · [Equilibrium history](stellar-dynamics/equilibrium.txt) · [Collapse history](stellar-dynamics/collapse.txt). The script reproduces the analysis from saved outputs without rerunning the stellar evolution code.

## Wave propagation and convergence

The one-dimensional wave equation is evolved using centered spatial differences and fourth-order Runge-Kutta time integration. A Gaussian initial displacement splits into left- and right-moving pulses. The experiment compares numerical and analytic solutions on 32, 64, 128, and 256 grid cells.

The outgoing boundary stencil is first order. Interior spatial differences are second order; the convergence behavior of the full domain should be measured rather than assumed from the interior stencil.

Across the [four runs](wave-equation/results/metrics.csv), increasing the grid from 32 to 256 cells reduced the L2 error by about 53× at t = 1 and 10× at t = 2. The difference shows why I measure convergence at more than one time.

![Wave error across resolutions](wave-equation/results/wave-convergence.png)

## Compressible Euler shock tube

The solver evolves density, momentum, and total energy for a gamma-law gas. It uses limited piecewise-linear reconstruction, a local Lax-Friedrichs/Rusanov interface flux, RK4 time integration, and a Courant-controlled time step. The example compares density, specific internal energy, and velocity with an analytical shock-tube solution at t=0.2.

On a 200-cell grid, the [measured L1 errors](shock-tube/results/metrics.json) were 0.00354 for density, 0.0158 for specific internal energy, and 0.00592 for velocity.

![Shock tube comparison](shock-tube/results/shock-tube.png)

## Reproduce

Use Python 3 in a virtual environment, then install the dependencies:

```sh
pip install -r requirements.txt
python stellar-dynamics/reproduce.py
python wave-equation/reproduce.py
python shock-tube/reproduce.py
```

All three scripts run offline. The stellar analysis writes its figure beside its input files. The wave and shock-tube experiments run independently and write their figures and numerical summaries inside each example's `results/` folder. The original interactive `main.py` files are retained.

## Provenance

Based on Jingtian (Justin) Zhang's Fall 2026 computational physics coursework at Bowdoin College. The implementations use the course's class-based numerical framework and preserve its numerical stencils. The analytical shock-tube reference routine follows Lora-Clavijo et al., arXiv:13013.3999, as credited in `ShockTube.py`. Reproduction scripts add saved figures, numerical summaries, and basic checks. Course-provided infrastructure and reference routines are not claimed as independently authored work. No assignment PDFs or solution sets are included.
