import numpy as np
import state


class Integrator:
    def __init__(self, x, gamma=1.4, courant=0.4, slope_limiter="minmod"):

        # Variables needed to iterate the state and gridfunctions
        self.x = x
        self.n = len(x)
        self.delta_x = x[1] - x[0]
        self.delta_t = None
        self.gamma = gamma
        self.courant = courant
        self.limiter_name = slope_limiter

        # Variables needed for RK4 Integration
        self.old = state.State(x, "old")
        self.k1 = state.State(x, "k1")
        self.k2 = state.State(x, "k2")
        self.k3 = state.State(x, "k3")
        self.k4 = state.State(x, "k4")
        self.inter = state.State(x, "intermediate")

        # Primitive variables that will be recovered from the conserved variables in the state object
        self.rho = np.zeros(self.n)
        self.e = np.zeros(self.n)
        self.v = np.zeros(self.n)

        # Variables needed for HRSC, including reconstructed states and fluxes at interfaces
        self.rho_L = np.zeros(self.n)
        self.rho_R = np.zeros(self.n)
        self.e_L = np.zeros(self.n)
        self.e_R = np.zeros(self.n)
        self.v_L = np.zeros(self.n)
        self.v_R = np.zeros(self.n)
        self.flux_rho = np.zeros(self.n)
        self.flux_tau = np.zeros(self.n)
        self.flux_s = np.zeros(self.n)
        self.max_wave_speed = 0.0

    def initialize_step(self, rho_left=1.0, rho_right=0.125, p_left=1.0, p_right=0.1, x_center=0.5):
        self.old.rho.data[:] = np.where(self.x < x_center, rho_left, rho_right) # calls the state object which contains the gridfunction for for rho, and fills the data array with the left and right values based on the x_center
        pressure = np.where(self.x < x_center, p_left, p_right) # fills the pressure array with the left and right values based on the x_center
        self.old.tau.data[:] = pressure / (self.gamma - 1.0) # From P = (gamma - 1) * rho * e, and 1/2*rho*v^2 = 0, we have tau = rho * e = P / (gamma - 1)
        self.old.s.data[:] = 0.0 # S=0 as v=0 at the start

    def recovery(self, current):
    # Recover the primitive variables from the conserved variables in the given state object.
        rho = current.rho.data
        v = current.s.data / rho # from the definition of s in notes
        e = current.tau.data / rho - 0.5 * v**2 #from the definition of tau in notes
        return rho, e, v

    @staticmethod
    def minmod(a, b):
        if a * b <= 0.0:
            return 0.0
        return np.sign(a) * min(abs(a), abs(b))

    @staticmethod
    def mc(a, b):
        if a * b <= 0.0:
            return 0.0
        return np.sign(a) * min(2 * abs(a), 2 * abs(b), abs((a + b) / 2))

    def limited_slope(self, a, b):
    # Toggle function for the slope limiter we will use
        if self.limiter_name == "minmod":
            return self.minmod(a, b)
        if self.limiter_name == "mc":
            return self.mc(a, b)
        raise ValueError(f"Unknown slope limiter: {self.limiter_name}")

    def reconstruct(self, values, left, right):
    # Use the selected slope integrator to reconstruct the left and right states at each interface.
        slopes = np.zeros(self.n)
        for i in range(1, self.n - 1):
            slopes[i] = self.limited_slope(values[i] - values[i - 1],
                                           values[i + 1] - values[i])
        for i in range(1, self.n):
            left[i] = values[i - 1] + 0.5 * slopes[i - 1]
            right[i] = values[i] - 0.5 * slopes[i]

    def compute_fluxes(self, current):
        rho, e, v = self.recovery(current)
        self.reconstruct(rho, self.rho_L, self.rho_R) # Reconstruct rho left and rho right at each interface using the selected slope limiter
        self.reconstruct(e, self.e_L, self.e_R) # Reconstruct e left and e right at each interface using the selected slope limiter
        self.reconstruct(v, self.v_L, self.v_R)
        self.max_wave_speed = 0.0
        for i in range(1, self.n):
            # Retreive the left and right states of the primitive variables at each interface
            rho_l, e_l, v_l = self.rho_L[i], self.e_L[i], self.v_L[i]
            rho_r, e_r, v_r = self.rho_R[i], self.e_R[i], self.v_R[i]
            # Compute auxiliary gridfunction pressure from primitive variables
            p_l = (self.gamma - 1.0) * rho_l * e_l
            p_r = (self.gamma - 1.0) * rho_r * e_r
            # Compute conserved variable from reconstructed primitive variables
            tau_l = rho_l * (e_l + 0.5 * v_l**2)
            tau_r = rho_r * (e_r + 0.5 * v_r**2)
            s_l = rho_l * v_l
            s_r = rho_r * v_r
            # compute the fluxes from hw8
            f_rho_l = s_l
            f_rho_r = s_r
            f_tau_l = v_l * (tau_l + p_l)
            f_tau_r = v_r * (tau_r + p_r)
            f_s_l = s_l * v_l + p_l
            f_s_r = s_r * v_r + p_r
            #group the conserved variables and fluxes into arrays for easier manipulation
            q_l = np.array([rho_l, tau_l, s_l])
            q_r = np.array([rho_r, tau_r, s_r])
            f_l = np.array([f_rho_l, f_tau_l, f_s_l])
            f_r = np.array([f_rho_r, f_tau_r, f_s_r])
            # Sounds speed from homework 8, differentiate the quation of state and we have dP/drho = gamma * P/rho
            c_l = np.sqrt(self.gamma * p_l / rho_l)
            c_r = np.sqrt(self.gamma * p_r / rho_r)
            # HW8 gives three characteristic speeds on each side: v-c, v, v+c.
            u_minus_l = v_l - c_l
            u_zero_l = v_l
            u_plus_l = v_l + c_l
            u_minus_r = v_r - c_r
            u_zero_r = v_r
            u_plus_r = v_r + c_r
            # Approximate Riemann solver uses the fastest wave on either side.
            u_max = max(abs(u_minus_l), abs(u_zero_l), abs(u_plus_l),
                        abs(u_minus_r), abs(u_zero_r), abs(u_plus_r))
            self.max_wave_speed = max(self.max_wave_speed, u_max)
            flux = 0.5 * (f_l + f_r - u_max * (q_r - q_l))
            self.flux_rho[i], self.flux_tau[i], self.flux_s[i] = flux

    def compute_derivs(self, current, derivs):
        self.compute_fluxes(current)
        # Store time derivatives in the State passed as "derivs".
        # The endpoint derivatives remain zero, as required by HW9.3.
        derivs.rho.equals_const(0.0)
        derivs.tau.equals_const(0.0)
        derivs.s.equals_const(0.0)
        for i in range(1, self.n - 1):
            derivs.rho[i] = -current.rho.flux_dx(self.flux_rho, i)
            derivs.tau[i] = -current.tau.flux_dx(self.flux_tau, i)
            derivs.s[i] = -current.s.flux_dx(self.flux_s, i)

    def integrate(self, t_max, n_plot=None, output=False):
        # cycles through all time and integrates the state using RK4 until t_max is reached.
        t = 0.0
        n_step = 0
        if output:
            self.write_output(self.old, n_step, t)
        while t < t_max - 1e-14:
            # First RK4 derivative and current maximum wave speed.
            self.compute_derivs(self.old, self.k1)
            # Update delta t at each time step using the courant condition and umax
            self.delta_t = min(self.courant * self.delta_x / self.max_wave_speed,
                               t_max - t)
            self.RK4()
            t += self.delta_t
            n_step += 1
            if n_plot and n_step % n_plot == 0:
                self.old.plot(t)
            if output:
                self.write_output(self.old, n_step, t)
        self.n_step = n_step
        return t

    def write_output(self, state, step_number, time):
        x = self.x
        rho, eps, v = self.recovery(state)
        output_filename = "output_{0}_{1:08d}.txt".format(self.n, step_number)
        print("... writing output to file", output_filename)
        with open(output_filename, "w") as out:
            out.write("# with Gamma-law EOS (gamma = {0})\n".format(self.gamma))
            out.write("# at time t = {0:.6f}\n".format(time))
            out.write("# {0:10} {1:16} {2:16} {3:16}\n".format(
                "x", "rho", "eps", "v"))
            out.write("#=========================================")
            out.write("=========================================\n")
            for i in range(self.n):
                out.write("{0:.8f} {1:.8e} {2:.8e} {3:.8e}\n".format(
                    x[i], rho[i], eps[i], v[i]))

    def RK4(self):
        # k1 and delta_t have already been set by integrate().
        self.inter.equals(self.old)
        self.inter.plus(self.delta_t / 2, self.k1)
        self.compute_derivs(self.inter, self.k2)
        self.inter.equals(self.old)
        self.inter.plus(self.delta_t / 2, self.k2)
        self.compute_derivs(self.inter, self.k3)
        self.inter.equals(self.old)
        self.inter.plus(self.delta_t, self.k3)
        self.compute_derivs(self.inter, self.k4)
        self.old.plus(self.delta_t / 6, self.k1)
        self.old.plus(self.delta_t / 3, self.k2)
        self.old.plus(self.delta_t / 3, self.k3)
        self.old.plus(self.delta_t / 6, self.k4)
