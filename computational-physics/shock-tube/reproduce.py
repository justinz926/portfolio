"""Run a compact shock-tube comparison and save a figure and error summary."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from integrator import Integrator
import ShockTube

out=Path(__file__).parent/'results'
out.mkdir(exist_ok=True)
n=200
x=(np.arange(n)+.5)/n
sim=Integrator(x,gamma=1.4,courant=.4,slope_limiter='mc')
sim.initialize_step()
t=sim.integrate(.2)
rho,e,v=sim.recovery(sim.old)
if not all(np.all(np.isfinite(a)) for a in [rho,e,v]): raise RuntimeError('Nonfinite state')
if not (np.all(rho>0) and np.all(e>0)): raise RuntimeError('Nonpositive density or internal energy')
xa,pa,ra,va=ShockTube.calculate_analytical_solution()
ea=pa/(.4*ra)
fig,axes=plt.subplots(3,1,figsize=(7,7),sharex=True)
metrics={'N':n,'time':t,'min_density':float(rho.min()),'min_internal_energy':float(e.min())}
for ax,a,b,label in zip(axes,[rho,e,v],[ra,ea,va],['Density','Specific internal energy','Velocity']):
    ax.plot(x,a,label='Numerical'); ax.plot(xa,b,'--',label='Analytical')
    ax.set_ylabel(label); ax.grid(alpha=.3)
    metrics[label.lower().replace(' ','_')+'_L1']=float(np.mean(np.abs(a-np.interp(x,xa,b))))
axes[0].legend(); axes[-1].set_xlabel('Position')
fig.suptitle('Euler shock tube at t=0.2'); fig.tight_layout()
fig.savefig(out/'shock-tube.png',dpi=160)
(out/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
print(metrics)
