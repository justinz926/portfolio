import numpy as np
import state

class Integrator:
    
    def __init__(self, x, v, courant):
        self.old = state.State(x, "old")
        self.k1 = state.State(x, "k1")
        self.k2 = state.State(x, "k2")
        self.k3 = state.State(x, "k3")
        self.k4 = state.State(x, "k4")
        self.inter = state.State(x, "intermediate")
        self.delta_x = x[1] - x[0]
        self.delta_t = courant * self.delta_x / v
        self.n = np.size(x)
        self.v = v
        self.x = x
        
    def initialize(self, amp, width, plot_initial=True):
        for i in range(self.n):
            temp = self.x[i] / width
            self.old.phi[i] = amp * np.exp(-temp**2)
        if plot_initial:
            self.old.plot(0.0)
        
    def integrate(self, t_max, n_plot):
        t = 0.0
        n_step = 0
        while (t < t_max):
            self.RK4()
            t += self.delta_t
            n_step += 1
            if (n_step % n_plot == 0):
                self.old.plot(t)
        
        
    def compute_derivs(self, current, derivs):
        phi = current.phi
        psi = current.psi

        # Interior: phi_t = psi and psi_t = v^2 phi_xx.
        for i in range(1, self.n - 1):
            derivs.phi[i] = psi[i]
            derivs.psi[i] = self.v**2 * phi.ddx(i)

        # Outgoing-wave boundaries from the notes:
        # left edge:  psi_t = +v psi_x (wave leaves toward smaller x)
        # right edge: psi_t = -v psi_x (wave leaves toward larger x)
        derivs.phi[0] = psi[0]
        derivs.psi[0] = self.v * (psi[1] - psi[0]) / self.delta_x

        derivs.phi[-1] = psi[-1]
        derivs.psi[-1] = -self.v * (psi[-1] - psi[-2]) / self.delta_x
            
    def RK4(self):
        # step 1:
        self.compute_derivs(self.old, self.k1)
        # step 2:
        self.inter.equals(self.old)
        self.inter.plus(self.delta_t / 2., self.k1)
        self.compute_derivs(self.inter, self.k2)
        # step 3:
        self.inter.equals(self.old)
        self.inter.plus(self.delta_t / 2., self.k2)
        self.compute_derivs(self.inter, self.k3)
        # step 4:
        self.inter.equals(self.old)
        self.inter.plus(self.delta_t, self.k3)
        self.compute_derivs(self.inter, self.k4)
        #
        self.old.plus(self.delta_t / 6., self.k1)
        self.old.plus(self.delta_t / 3., self.k2)
        self.old.plus(self.delta_t / 3., self.k3)        
        self.old.plus(self.delta_t / 6., self.k4)            
  
