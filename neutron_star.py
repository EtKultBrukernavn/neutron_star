import numpy as np
import matplotlib.pyplot as plt
import astropy.units as units
import astropy.constants as constants
from scipy.integrate import solve_ivp
import time

class NeutronStar:
    def __init__(self, core_pressure, equation_of_state, r_min=1e-6*units.m, r_max=3e4*units.m):

        # configs
        self.numerical_tolerance = 1e-6     # numerical tolerance for scipy ivp solver
        self.integration_points  = int(1e4) # number of integration points for interpolators
        self.display_width       = 20       # number of spaces to leave for display to line up numbers
        self.display_precision   = 4        # number of decimals shown in display

        # equation of state functions
        self.eos_density  = equation_of_state.get_density  # density as a function of pressure
        self.eos_pressure = equation_of_state.get_pressure # pressure as a function of density

        # units for solving
        self.mass_unit      = 1*units.Msun                                                   # 1 solar mass ~1.988e30 kg
        self.length_unit    = (2*constants.G*units.Msun/constants.c**2).to("m")              # Sun's Schwarzschild radius ~2953 m
        self.density_unit   = (constants.c**6/(32*np.pi*constants.G**3*self.mass_unit**2)).to("kg m-3")
        self.pressure_unit  = (self.density_unit*constants.c**2).to("Pa")

        # boundary values
        self.surface_density    = (1e10*units.g/units.cm**3).to("kg m-3")                # density at surface of neutron star, non-zero to keep numerical solver stable. 1e10 g/cm**3 ~ 0 anyway
        self.surface_pressure   = self.eos_pressure(self.surface_density)                # surface pressure from equation of state
        self.r_min              = r_min                                                  # lower bound on radius, non-zero to avoid divide-by-zero
        self.r_max              = r_max                                                  # higher bound on radius, is the upper limit to the numerical solver
        self.core_pressure      = core_pressure
        self.core_density       = self.eos_density(core_pressure)
        self.core_mass          = (4/3*np.pi*self.r_min**3*self.core_density).to("Msun") # mass of sphere of constant density core_density and radius r_min

    def solve(self, solver_method="RK45", display_values=True):
        """ Solves the spherically symmetric metric of form ds**2 = A(r)dt**2 - B(r)dr**2 - r**2*(dTheta**2 + sin**2(Theta)dPhi**2)
            for the functions A(r) and B(r), and solves for the pressure, density and mass profiles """

        if display_values:
            start_time = time.time()
            print("Modelling neutron star...")

        # set dimensionless values
        surface_density     = (self.surface_density/self.density_unit).to("")
        surface_pressure    = (self.surface_pressure/self.pressure_unit).to("")
        r_min               = (self.r_min/self.length_unit).to("")
        r_max               = (self.r_max/self.length_unit).to("")
        core_pressure       = (self.core_pressure/self.pressure_unit).to("")
        core_density        = (self.core_density/self.density_unit).to("")
        core_mass           = (self.core_mass/self.mass_unit).to("")

        # set initial values
        r_i = [r_min, r_max]
        u_i = [core_mass, core_pressure, 1]

        # solve using scipy
        sol = solve_ivp(self.derivative_function, r_i, u_i, method=solver_method,
                        rtol=self.numerical_tolerance, atol=self.numerical_tolerance,
                        dense_output=True)

        r_temp = sol.t
        r_array = np.linspace(r_temp[0], r_temp[-1], self.integration_points)
        u_array = sol.sol(r_array)

        self.radius     = r_array*self.length_unit
        self.mass       = u_array[0]*self.mass_unit
        self.pressure   = u_array[1]*self.pressure_unit
        self.density    = self.eos_density(self.pressure)

        # rescale A, we can do that since diff. eq. for A is linear
        self.A_temp         = u_array[2]
        temp_surface_A      = np.interp(self.determine_radius(), self.radius, self.A_temp)
        actual_surface_A    = 1 - self.determine_mass()/self.determine_radius()*self.length_unit/self.mass_unit
        self.A              = self.A_temp/temp_surface_A*actual_surface_A

        if display_values:
            end_time    = time.time()
            total_time  = end_time - start_time
            print("Modelling complete!\n")
            print(f"{"Solver runtime:":<{self.display_width}} {total_time*1000:.{self.display_precision}f} ms")
            print(f"{"Mass:":<{self.display_width}} {self.determine_mass():.{self.display_precision}f}")
            print(f"{"Radius:":<{self.display_width}} {self.determine_radius():.{self.display_precision}f}")
            print(f"{"Core pressure:":<{self.display_width}} {self.core_pressure:.{self.display_precision}n}")
            print(f"{"Core density:":<{self.display_width}} {self.core_density:.{self.display_precision}n}")
            print()

    def derivative_function(self, r, u):
        m, P, A = u
        rho = self.eos_density(P*self.pressure_unit)/self.density_unit

        dm_dr = rho*r**2                                # increase in mass from increase in radius
        dP_dr = -(rho + P)/r**2*(P*r**3 + m)/(1 - m/r)/2  # Tollman-Oppenheimer-Volkoff equation
        dA_dr = A/r**2*(P*r**3 + m)/(1 - m/r)

        return np.array([dm_dr, dP_dr, dA_dr])

    def determine_radius(self):
        """ determines radius of neutron star by checking when pressure crosses surface_pressure """
        P = self.pressure
        R = np.interp(self.surface_pressure, np.flip(P), np.flip(self.radius))
        return R

    def determine_mass(self):
        """ determines mass of neutron star by checking mass at radius from determine_radius """
        m = self.mass
        R = self.determine_radius()
        M = np.interp(R, self.radius, m)
        return M

    def get_density(self, r):
        if r < self.determine_radius():
            return np.interp(r, self.radius, self.density)
        return 0*self.density_unit

    def get_pressure(self, r):
        if r < self.determine_radius():
            return np.interp(r, self.radius, self.pressure)
        return 0*self.pressure_unit

    def get_mass(self, r):
        if r < self.determine_radius():
            return np.interp(r, self.radius, self.mass)
        return self.determine_mass()

    def get_A(self, r):
        if r < self.determine_radius():
            return np.interp(r, self.radius, self.A)
        return (1 - self.determine_mass()/r*self.length_unit/self.mass_unit)

    def get_B(self, r):
        return 1/(1 - self.get_mass(r)/r*self.length_unit/self.mass_unit)

class QMCEoS:
    def __init__(self, QMC_model, N_points=int(1e6), n_min=1e-6/units.fm**3, n_max=1e2/units.fm**3):
        """ a class describing various variations of Quantum Monte Carlo models for neutron star interiors (Gandolfi et al (2012)).
            N_points is the number of integration points, n is neutron number density"""

        # constants
        self.n0 = 0.16/units.fm**3 # saturation number density

        # QMC models
        QMC_model_dictionary = {"QMCNone": [12.7, 0.49,  1.78, 2.26],
                                "QMC1":    [12.7, 0.48,  3.45, 2.12],
                                "QMC5":    [13.0, 0.5,   4.71, 2.49],
                                "QMCUIX":  [13.4, 0.514, 5.62, 2.436]}

        self.QMC_model = QMC_model
        self.a, self.alpha, self.b, self.beta = QMC_model_dictionary[self.QMC_model]

        # solving pressure and density
        self.pressure_array = self.pressure(N_points, n_min, n_max)
        self.density_array  = self.density(N_points, n_min, n_max)

    def pressure(self, N_points, n_min, n_max):
        n0      = self.n0
        a       = self.a*units.MeV
        alpha   = self.alpha
        b       = self.b*units.MeV
        beta    = self.beta

        n = np.logspace(np.log10(n_min.value), np.log10(n_max.value), N_points)*n_min.unit
        return (n*(a*alpha*(n/n0)**alpha + b*beta*(n/n0)**beta)).to("Pa")

    def density(self, N_points, n_min, n_max):
        n0      = self.n0
        a       = self.a*units.MeV
        alpha   = self.alpha
        b       = self.b*units.MeV
        beta    = self.beta

        n       = np.logspace(np.log10(n_min.value), np.log10(n_max.value), N_points)*n_min.unit
        rho0    = n*constants.m_n
        return (n*(a*(n/n0)**alpha + b*(n/n0)**beta)/constants.c**2 + rho0).to("kg m-3")

    def get_pressure(self, density):
        return np.interp(density, self.density_array, self.pressure_array)

    def get_density(self, pressure):
        return np.interp(pressure, self.pressure_array, self.density_array)

def plot_mass_core_pressure(N_points=int(1e2), cp_min=1e32*units.Pa, cp_max=1e40*units.Pa, equation_of_state="QMCUIX"):
    """ Usecase example 1: plotting neutron star mass over core pressure
        One criteria for neutron star stability is that the neutron star mass
        increases with increasing core pressure, dM/dP_core > 0, and this
        plot shows maximum core pressure that fits this criteria. """

    eos = QMCEoS(equation_of_state)

    # initialize axis
    x = np.logspace(np.log10(cp_min.value), np.log10(cp_max.value), N_points)*cp_min.unit
    y = np.zeros(N_points)*units.Msun

    # fill y-array
    print("Plotting mass over core pressure")
    print("Calculating masses...")

    for i in range(N_points):
        neutron_star = NeutronStar(x[i], eos)
        neutron_star.solve(display_values=False)
        y[i] = neutron_star.determine_mass()

        print(f"{(i+1)/N_points*100:0.2f}%", end="\r")

    print("\nCalculating done!")

    # plotting
    plt.plot(x, y)
    plt.ylabel("Mass [Solar masses]")
    plt.xlabel("Core pressure [Pa]")
    plt.xscale("log")
    plt.grid()
    plt.show()

def plot_metric_functions(N_points=int(1e3), r_min=1e-4*units.m, r_max=3e4*units.m, core_pressure=1e35*units.Pa, equation_of_state="QMCUIX"):
    """ Usecase example 2: plotting neutron star metric functions A(r) and B(r), for any of your GR needs."""

    eos = QMCEoS(equation_of_state)

    # initialize axis
    x = np.linspace(r_min.value, r_max.value, N_points)*r_min.unit
    A = np.zeros(N_points)
    B = np.zeros(N_points)

    # fill y-array
    neutron_star = NeutronStar(core_pressure, eos)
    neutron_star.solve(display_values=False)

    for i in range(N_points):
        A[i] = neutron_star.get_A(x[i])
        B[i] = neutron_star.get_B(x[i])

    plt.plot(x, A, label="A(r)")
    plt.plot(x, B, label="B(r)")
    plt.xlabel("Radius [m]")
    plt.grid()
    plt.legend()
    plt.show()

def main():
    """ Example usecases for the code: modelling a single neutron star to get
        its parameters, plot the metric functions for GR needs, and plotting
        the relation between core pressure and total neutron star mass. """

    # 1. single neutron star
    EoS = QMCEoS("QMCUIX")
    neutron_star = NeutronStar(1e35*units.Pa, EoS)
    neutron_star.solve()

    # 2.
    plot_metric_functions()

    # 3.
    plot_mass_core_pressure()

if __name__ == '__main__':
    main()
