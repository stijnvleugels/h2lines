import numpy as np
import os
import astropy.units as u
import astropy.constants as c
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

class RotationDiagram:

    def __init__(self):
        self.filepath = 'C:\\Users\\stijn\\Documents\\jaar 2\\MRP\\linedata\\65144321.par' # path to HITRAN file
        self.cwd = os.getcwd()

    def ReadHITRAN(self):
        ''' Read HITRAN file and return a dictionary with all the transition properties '''
        filehandle = open(self.filepath,'r')
        all_transition_properties = {'A':[],         # Einstein A coefficient (s^{-1})
                                    'Elower':[],     # Lower state energy (cm^{-1})
                                    'gup':[],        # Upper state degeneracy
                                    'linecenter':[]} # Line center wavenumber (cm^{-1})

        for line in filehandle:
            all_transition_properties['linecenter'].append(float(line[3:15]))
            all_transition_properties['A'].append(float(line[25:35]))
            all_transition_properties['Elower'].append(float(line[45:55]))
            all_transition_properties['gup'].append(float(line[146:153]))

        for key in all_transition_properties.keys(): # convert to arrays
            all_transition_properties[key] = np.array(all_transition_properties[key])
            
        # convert wavenumber to wavelength in micron
        all_transition_properties['linecenter'] = 1 / all_transition_properties['linecenter'] *10**4
        all_transition_properties['Elower'] = 1 / all_transition_properties['linecenter'] *10**4
            
        return all_transition_properties

    def FindTransitionProperties(self, centers):
        ''' Find properties of the transition; assumes centers is a dictionary with the transition names and linecenters '''
        all_transition_properties = self.ReadHITRAN()
        select_transition_properties = {}
        
        for transition in centers:
            closest = np.argmin( np.abs(centers[transition]-all_transition_properties['linecenter']) )
            select_transition_properties[transition] = {'A':all_transition_properties['A'][closest],
                                                        'Elower':all_transition_properties['Elower'][closest],
                                                        'gup':all_transition_properties['gup'][closest],
                                                        'linecenter':all_transition_properties['linecenter'][closest]}
        return select_transition_properties

    @staticmethod
    def CalcColumnDensity(linecenter, A, flux):
        ''' What needs to be the solid angle????? 
            Equation from Gredel 1994'''
        angularsize = 0.11 # arcsec
        N = flux / (angularsize / 3600 * np.pi / 180)**2 * 4*np.pi * linecenter*u.um / (c.h*c.c*A/u.s)
        N = N.to(u.cm**-2)
        # pixel size is 0.11'' per pixel but I think we don't have single pixel data but over some annulus?
        return N

    @staticmethod
    def Boltzmann(E, C, T):
        # note that the exponent is unitless, erg/J is automatically divided out by astropy
        return C*np.exp( ( -E*u.erg/ (c.k_B * T*u.K) ) ) # this calculates N_u / g_u
    
    def FitRotationDiagram(self, centers, integrated_fluxes):
        ''' Fit the rotation diagram to find the temperature '''

        transition_properties = self.FindTransitionProperties(centers)
        E_upper = []
        Nu_gu_transitions = []

        fig, ax = plt.subplots()
        for transition in centers:
            # the upper level energy; only lower level E and E of transition are given in HITRAN
            transition_properties[transition]['Eupper'] = (c.h*c.c/transition_properties[transition]['linecenter'] / u.um).to(u.erg) \
                                                            + (c.h*c.c/transition_properties[transition]['Elower'] / u.um).to(u.erg)
            E_upper.append(transition_properties[transition]['Eupper'].value)

            # calculate and plot column density
            N = RotationDiagram.CalcColumnDensity(transition_properties[transition]['linecenter'], 
                                                  transition_properties[transition]['A'],
                                                  integrated_fluxes[transition])
            N_log = np.log(N.value / transition_properties[transition]['gup'])
            
            Nu_gu_transitions.append(N_log)
            
            ax.scatter(transition_properties[transition]['Eupper'], N_log,color='C00')
            
        ax.set_xlabel('Energy of upper level (erg)')
        ax.set_ylabel('$\ln(N_{\mathrm{upper}}$ / g)')

        permitted = np.isfinite(Nu_gu_transitions) # failed fits will give inf
        E_upper = np.array(E_upper)

        Nu_gu_transitions = np.array(Nu_gu_transitions)
        Nu_gu_sigma = 0.1*Nu_gu_transitions[permitted] # give them 10% errors on ln(Nu/gu)
        # Perform Boltzmann fit to the points
        parameters, covariance = curve_fit(RotationDiagram.Boltzmann, E_upper[permitted], Nu_gu_transitions[permitted],
                                                p0=[1,100], bounds = ([0,0],[+np.inf,+np.inf]),sigma=Nu_gu_sigma)
        C_fit, T_fit = parameters
        C_std, T_std = np.sqrt(np.diag(covariance))

        fit_E = np.linspace(np.min(E_upper),np.max(E_upper),20)
        fit_Nu_gu = RotationDiagram.Boltzmann(fit_E, C_fit, T_fit)

        ax.plot(fit_E, fit_Nu_gu,linestyle='dashed',color='grey',label='boltzmann')

        fig.savefig(f"{self.cwd}/figures/rotationdiagram.png")
        plt.show()

        print(f'Fitted temperature: {T_fit:.2f} +/- {T_std:.2f} K')