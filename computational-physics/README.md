# Computational Physics

Two Python coursework projects demonstrating numerical PDE integration and comparison with analytical solutions.

## Wave propagation and convergence

The one-dimensional wave equation is evolved using centered spatial differences and fourth-order Runge-Kutta time integration. A Gaussian initial displacement splits into left- and right-moving pulses. The experiment compares numerical and analytic solutions on 32, 64, 128, and 256 grid cells.

The outgoing boundary stencil is first order. Interior spatial differences are second order; the convergence behavior of the full domain should be measured rather than assumed from the interior stencil.

![Wave error across resolutions](wave-equation/results/wave-convergence.png)

## Compressible Euler shock tube

The solver evolves density, momentum, and total energy for a gamma-law gas. It uses limited piecewise-linear reconstruction, a local Lax-Friedrichs/Rusanov interface flux, RK4 time integration, and a Courant-controlled time step. The example compares density, specific internal energy, and velocity with an analytical shock-tube solution at t=0.2.

![Shock tube comparison](shock-tube/results/shock-tube.png)

## Reproduce

Use Python 3 in a virtual environment, then install the dependencies:

```sh
pip install -r requirements.txt
python wave-equation/reproduce.py
python shock-tube/reproduce.py
```

Both experiments run without network access and write their figures and numerical summaries inside each example's `results/` folder. The original interactive `main.py` files are retained.

## Provenance

Based on Jingtian (Justin) Zhang's Fall 2026 computational physics coursework at Bowdoin College. The implementations use the course's class-based numerical framework and preserve its numerical stencils. The analytical shock-tube reference routine follows Lora-Clavijo et al., arXiv:13013.3999, as credited in `ShockTube.py`. Reproduction scripts add saved figures, numerical summaries, and basic checks. Course-provided infrastructure and reference routines are not claimed as independently authored work. No assignment PDFs or solution sets are included.
