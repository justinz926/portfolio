"""Save the coursework wave convergence experiment without an interactive window."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from integrator import Integrator

out = Path(__file__).parent/'results'
out.mkdir(exist_ok=True)
rows=[]
fig, ax=plt.subplots(figsize=(7,4))
for n in [32,64,128,256]:
    dx=4/n
    x=-2+(np.arange(n)+.5)*dx
    sim=Integrator(x,1.,.5)
    sim.initialize(1.,.5,plot_initial=False)
    steps=round(2./sim.delta_t)
    times=np.arange(steps+1)*sim.delta_t
    errors=[]
    for step,t in enumerate(times):
        exact=.5*np.exp(-((x-t)/.5)**2)+.5*np.exp(-((x+t)/.5)**2)
        error=float(np.sqrt(np.sum((sim.old.phi.data-exact)**2)*dx))
        if not np.isfinite(error): raise RuntimeError('Nonfinite wave error')
        errors.append(error)
        if step<steps: sim.RK4()
    ax.plot(times,errors,label=f'N={n}')
    rows.append({'N':n,'L2_error_t1':errors[steps//2],'L2_error_t2':errors[-1]})
ax.set(xlabel='Time',ylabel='L2 error',title='Wave equation error across grid resolutions')
ax.legend(); ax.grid(alpha=.3); fig.tight_layout()
fig.savefig(out/'wave-convergence.png',dpi=160)
with (out/'metrics.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
print(rows)
