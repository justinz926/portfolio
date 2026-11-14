import gridfunction

class State:
    
    def __init__(self, x, name):
        print("Setting up state", name)
        self.name = name
        self.x = x
        #construct gridfunctions for conserved variables rho, tau, and s, which will be evolved in the intergrator
        self.rho = gridfunction.GridFunction(x, "rho")
        self.tau = gridfunction.GridFunction(x, "tau")
        self.s = gridfunction.GridFunction(x, "s")
        
    def equals(self, state):
        self.rho.equals(state.rho)
        self.tau.equals(state.tau)
        self.s.equals(state.s)
        
    def plus(self, factor, state):
        self.rho.plus(factor, state.rho)
        self.tau.plus(factor, state.tau)
        self.s.plus(factor, state.s)
        
    def plot(self, t):
        self.rho.plot(t)
        # self.psi.plot()
