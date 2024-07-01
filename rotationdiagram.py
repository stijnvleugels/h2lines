from math import perm
from tkinter import font
import numpy as np
import os
import astropy.units as u
import astropy.constants as c
import matplotlib.pyplot as plt
from regex import E
from scipy.optimize import curve_fit
from decorators import CatchFileNotFoundError
import sys, os, io

# suppress the output text of the hapi module upon import
text_trap = io.StringIO()
sys.stdout = text_trap
from hapi import partitionSum
sys.stdout = sys.__stdout__


class RotationDiagram:
    ''' Class to fit a Boltzmann distribution to a rotation diagram to calculate the temperature and column density. '''

    def __init__(self, position:str='', plots:bool=False) -> None:
        self.filepath = 'C:\\Users\\stijn\\Documents\\jaar 2\\MRP\\linedata\\65144321.par' # path to HITRAN file
        self.exdir = 'C:/Users/stijn/Documents/jaar 2/MRP_extras/'
        self.position = position
        self.plots = plots
        self.return_plot = False

    def read_HITRAN(self) -> dict:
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

        # take from the last line the molecule number and isotopologue number; relevant for partition function
        self.molecule_number = int(line[0:2])
        self.isotopologue_number = int(line[2])

        all_transition_properties_arr = {key:np.array(all_transition_properties[key]) for key in all_transition_properties.keys()} # convert to arrays
            
        # convert Elower to Eupper 
        all_transition_properties_arr['Eupper'] = all_transition_properties_arr['linecenter'] + all_transition_properties_arr['Elower'] # in wavenumber, 1/cm
        # convert wavenumber to wavelength in micron 
        all_transition_properties_arr['linecenter'] = 1 / all_transition_properties_arr['linecenter'] *10**4
        all_transition_properties_arr['Elower'] = 1 / all_transition_properties_arr['Elower'] *10**4
        
        filehandle.close()

        return all_transition_properties_arr
    
    def set_OP_identifier(self, centers:dict):
        ''' Set the ortho-para identifier for the molecule. Only works for hydrogen, which has S(even) = ortho and S(odd) = para.
            Ortho is set to +1, para to -1.
        '''
        OP_identifier = np.ones((len(centers.keys())))
        for i, transition in enumerate(centers.keys()):
            if int(transition[-2]) % 2 == 0: # even J is para
                OP_identifier[i] = -1
            elif int(transition[-2]) % 2 == 1: # odd J is ortho
                OP_identifier[i] = +1
            else:
                raise ValueError(f'Transition {transition} not recognized')

        self.OP_identifier = OP_identifier
    
    @staticmethod
    def get_partitionfunction(molecule_number:int, isotopologue_number:int, T:float) -> float:
        ''' Find the value of the partition function for some species and temperature.
            M: molecule number (in HITRAN)
            I: isotopologue number (in HITRAN)
            T: temperature at whihc to get the partition function (K)
            Taken from HITRAN hapi, which takes them from fortran code TIPS;  Laraia et al. 2011, Goldman et al. 2000 '''
        return partitionSum(M = molecule_number, I = isotopologue_number, T = T)

    def get_transition_properties(self, centers:dict) -> dict:
        ''' Find properties of all transitions in centers, which must have the transition names to store data, and linecenters.
            NOTE: If the linecenters are not defined precisely enough, there is a chance the wrong transition is selected!! This should be obvious in the rotationdiagram. '''
        all_transition_properties = self.read_HITRAN()
        select_transition_properties = {}
        
        for transition in centers:
            closest = np.argmin( np.abs(centers[transition]-all_transition_properties['linecenter']) )
            select_transition_properties[transition] = {'A':all_transition_properties['A'][closest],
                                                        'Elower':all_transition_properties['Elower'][closest],
                                                        'gup':all_transition_properties['gup'][closest],
                                                        'linecenter':all_transition_properties['linecenter'][closest],
                                                        'Eupper':all_transition_properties['Eupper'][closest]  
                                                        }
        return select_transition_properties

    @staticmethod
    def calc_columndensity(linecenter:float, A:float, int_flux:u.quantity.Quantity, int_flux_unc:u.quantity.Quantity, pixelsize) -> tuple[u.quantity.Quantity, u.quantity.Quantity]:
        ''' Calculate column density from integrated flux of a transition.
            Take care to define the solid angle - but this should only matter for the total column density, not the temperature. 
            Assumes linecenter has no astropy unit, but is in um. A is the Einstein A coefficient in s^{-1}, without astropy unit.
            Equation from e.g. Gredel 1994 
                - FWHM: full width at half maximum of the PSF in arcsec. If not given, assumes it scales as lambda/D. 
                  This should be given if using the convolved line maps, since them FWHM is the same for all.
        '''
        if pixelsize is not None:
            pixelsize_rad = pixelsize/3600 * np.pi/180 # convert arcsec to radians
            solid_angle = pixelsize_rad**2
        else:
            aperture_size = np.pi * (0.75 / 3.5)**2 # NIRSpec aperture size is 0.75 arcsec
            conversion = 1/3600 * np.pi/180 # convert arcsec to radians
            solid_angle = aperture_size * conversion**2
        N = int_flux * 4*np.pi * linecenter*u.um/ (solid_angle * (c.h*c.c*A/u.s))
        N = N.to(u.cm**-2)

        N_unc = np.abs(N/int_flux * int_flux_unc) # this has the same unit as N; int_flux_unc and int_flux have the same units 

        return N, N_unc

    @staticmethod
    def Boltzmann(E, C, T):
        ''' Boltzmann distribution to fit to the rotation diagram; returns ln(N_u / g_u) ''' 
        return C - E*u.erg / (c.k_B * T*u.K) 

    def Boltzmann_OPR(self, E, C, T, OPR):
        ''' Boltzmann distribution to fit to the rotation diagram; returns ln(N_u / g_u) ''' 
        return C + OPR*self.OP_identifier - E*u.erg / (c.k_B * T*u.K) 
    
    def Boltzmann_sigma(self, E, T, C_unc, T_unc):
        ''' Uncertainty on ln(N_u/g_u), given the uncertainties on the fit parameters. '''
        return np.sqrt( (C_unc)**2 + (E*u.erg / (c.k_B * (T*u.K)**2) * T_unc*u.K)**2 ) 
    
    def C_convert(self, C_fit, T_fit, C_unc):
        ''' Convert the constant C to a column density; C = ln(N/Q) '''

        try: 
            self.molecule_number
            self.isotopologue_number
        except:
            raise ValueError('Must first run ReadHITRAN() to define molecule number and isotopologue number for partition function')
        
        Q = RotationDiagram.get_partitionfunction(molecule_number=self.molecule_number,isotopologue_number=self.isotopologue_number,T=T_fit)
        N = np.exp(C_fit) * Q
        N_unc = np.abs(N*C_unc)
        return N, N_unc
    
    @CatchFileNotFoundError
    def fit_rotationdiagram(self, centers:dict, integrated_fluxes:dict, integrated_fluxes_unc:dict, savestr:str, pixelsize=None, OPR:bool=False) -> tuple[np.ndarray, np.ndarray, float, float]:
        ''' Fit a Boltzmann distribution to the rotation diagram.
            `centers`: the transition names and linecenters (in micron)
            `integrated_fluxes`:  the transition names and integrated fluxes (any unit)
            `integrated_fluxes_unc`: the transition names and uncertainties on the integrated fluxes (unit same as integrated_fluxes)
            `savestr`: string to save the plot
            `pixelsize`: the pixelsize in arcsec. If not given, assumes you used a circular aperture of 0.75/3.5 arcsec radius
            returns: `fitparameters` and their `fitstd`, `N_total`, `N_total_unc` '''

        transition_properties = self.get_transition_properties(centers)
        E_upper = []
        Nu_gu_transitions = [] ; Nu_gu_transitions_unc = []
        self.set_OP_identifier(centers)           

        if self.plots:
            fig, ax = plt.subplots(figsize = (7,6))
        for transition in centers:
            E_upper.append( ((transition_properties[transition]['Eupper'] / u.cm * c.h * c.c).to(u.erg)).value) # store the erg value of the upper level energy
 
            # calculate column density of each transition upper level
            N, N_unc = RotationDiagram.calc_columndensity(transition_properties[transition]['linecenter'], 
                                                          transition_properties[transition]['A'],
                                                          integrated_fluxes[transition], integrated_fluxes_unc[transition],
                                                          pixelsize=pixelsize
                                                        )
            N_log = np.log(N.value / transition_properties[transition]['gup']) ; N_log_unc = np.abs(N_unc / N) # calculate ln(Nu/gu) and uncertainty
            Nu_gu_transitions.append(N_log) ; Nu_gu_transitions_unc.append(N_log_unc)
            
            if self.plots:
                ax.errorbar(E_upper[-1] / 1.38e-16, N_log, yerr=N_log_unc, fmt='o', markersize=5, capsize=3, markerfacecolor='k', markeredgecolor='k', color='k', linewidth=1) # plot with erg units
                if np.isfinite(N_log):
                    if transition[-4:] == 'S(1)':
                        t = ax.text(E_upper[-1] / 1.38e-16 + 75, N_log+0.15, '0-0 '+transition[-4:], ha='left', fontsize=14)
                    else:
                        t = ax.text(E_upper[-1] / 1.38e-16 + 50, N_log+0.15, transition[-4:], ha='left', fontsize=14)

        # convert to arrays, remove failed fits
        permitted = np.isfinite(Nu_gu_transitions) # failed fits will give inf ln(Nu/gu)
        self.OP_identifier = self.OP_identifier[permitted]
        E_upper = np.array(E_upper)
        Nu_gu_transitions = np.array(Nu_gu_transitions) ; Nu_gu_transitions_unc = np.array(Nu_gu_transitions_unc)

        # Perform Boltzmann fit to the points, optionally with OPR
        if OPR:
            fitparameters, covariance = curve_fit(self.Boltzmann_OPR, E_upper[permitted], Nu_gu_transitions[permitted], 
                                sigma=Nu_gu_transitions_unc[permitted], absolute_sigma=True,
                                p0=[200,2000,0], bounds = ([0,0,-2],[+np.inf,15000,0]))  
        else:
            fitparameters, covariance = curve_fit(RotationDiagram.Boltzmann, E_upper[permitted], Nu_gu_transitions[permitted], 
                                                sigma=Nu_gu_transitions_unc[permitted], absolute_sigma=True,
                                                p0=[200,2000], bounds = ([0,0],[+np.inf,10000]))
        fitstd = np.sqrt(np.diag(covariance))
        
        if fitparameters[1] > 14900: # the uncertainties are so small that I need this filter to reject bad fits and not use std of parameters for filter.
           fitparameters = (0, 0, -np.inf) ; fitstd = (0, 0, -np.inf)
        
        try:
            N_total, N_total_unc = self.C_convert(fitparameters[0], fitparameters[1], fitstd[0]) # convert constant C to a column density
        except: # T too high to get partition function
            # print('T too high to get partition function; setting N_total to 0')
            N_total, N_total_unc = 0,0

        if self.plots:
            if OPR:            
                fit_E = E_upper[permitted]
                fit_Nu_gu = self.Boltzmann_OPR(fit_E, *fitparameters)
                ax.text(0.05,0.05,f'T = {fitparameters[1]:.0f} +/- {fitstd[1]:.0f} K\nN = {N_total:.2e} +/- {N_total_unc:.2e} 1/cm2\nOPR={np.exp(fitparameters[2])*3:.3f} +/- {np.exp(fitparameters[2])*3*fitstd[2]*3:.3f}', transform=ax.transAxes, ha='left', va='bottom')
            else:
                fit_E = np.linspace(np.min(E_upper),np.max(E_upper),20)
                fit_Nu_gu = RotationDiagram.Boltzmann(fit_E, *fitparameters)
                T_fmt = fitparameters[1] ; T_unc_fmt = fitstd[1] 
                ax.text(0.05, 0.125, fr'T = {T_fmt:.0f}  $\pm$ {T_unc_fmt:.0f} K ', transform=ax.transAxes, fontsize=16)
                N_total_fmt = N_total / 1e20 ; N_total_unc_fmt = N_total_unc / 1e20
                ax.text(0.05, 0.05, fr'N = ({N_total_fmt:.1f} $\pm$ {N_total_unc_fmt:.1f}) $\cdot 10^{{{20}}}$ cm$^{{{-2}}}$', transform=ax.transAxes, fontsize=16)
                ax.add_patch(plt.Rectangle((0.03, 0.02), 0.625, 0.175, fill=True, facecolor='lightgrey', clip_on=False, transform=ax.transAxes, alpha=0.2, edgecolor='k', linewidth=1))

            boltzmann_sigma = self.Boltzmann_sigma(fit_E, fitparameters[1], fitstd[0], fitstd[1]) # uncertainty on ln(Nu/gu)
            ax.set_title(f'Rotation diagram for {self.position}')
            ax.plot(fit_E / 1.38e-16, fit_Nu_gu, linestyle='dashed', color='grey', label='boltzmann')
            ax.set_xlabel('$E_{\mathrm{u}}$ [K]', fontsize=16)
            ax.set_ylabel('$\ln(N_{\mathrm{u}}$ / $g_{\mathrm{u}})$', fontsize=16)
            ax.set_xlim(np.min(E_upper[permitted]) / 1.38e-16 - 300, np.max(E_upper[permitted]) / 1.38e-16 + 500)
            ax.set_ylim(np.min(Nu_gu_transitions[permitted]) , np.max(Nu_gu_transitions[permitted])+0.75)
            ax.set_xticks(np.arange(np.min(E_upper[permitted]) / 1.38e-16 //1000 * 1000, np.max(E_upper[permitted]) / 1.38e-16 + 501, 1000), fontsize=14)
            ax.set_yticks(np.arange( int(np.min(Nu_gu_transitions[permitted])), int(np.max(Nu_gu_transitions[permitted])+0.75)+0.01, 2), fontsize=14)

            fig.savefig(f"{self.exdir}/figures/{savestr}/{self.position}.png", dpi=50)
            if self.position == '23,14':
                ax.set_title('')
                fig.savefig(f"{self.exdir}/figures/{savestr}/{self.position}.png", dpi=500)
                plt.show()
            # if not os.path.exists(f"{self.exdir}/figures//{self.position}/{savestr}.png"):
            #     fig.savefig(f"{self.exdir}/figures//{self.position}/{savestr}.png", dpi=100)
            plt.close(fig)

        if self.return_plot:
            E_return = np.zeros(E_upper.shape)
            E_return[permitted] = E_upper[permitted]
            E_return[~permitted] = np.nan
            Nu_gu_return = np.zeros(Nu_gu_transitions.shape)
            Nu_gu_return[permitted] = Nu_gu_transitions[permitted]
            Nu_gu_return[~permitted] = np.nan
            Nu_gu_unc_return = np.zeros(Nu_gu_transitions_unc.shape)
            Nu_gu_unc_return[permitted] = Nu_gu_transitions_unc[permitted]
            Nu_gu_unc_return[~permitted] = np.nan
            Boltzmann_return = np.zeros(Nu_gu_transitions.shape)
            Boltzmann_return[permitted] = self.Boltzmann_OPR(E_upper[permitted], *fitparameters)
            Boltzmann_return[~permitted] = np.nan
            return fitparameters, N_total, E_return, Nu_gu_return, Nu_gu_unc_return, Boltzmann_return 

        return fitparameters, fitstd, N_total, N_total_unc
    

    def montecarlo_rotationdiagram(self, centers:dict, integrated_fluxes:dict, integrated_fluxes_unc:dict, savestr:str, pixelsize=None, OPR:bool=False, N:int=500) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ''' Perform a monte carlo simulation to get the uncertainties on the fit parameters. Simply runs the fit_rotationdiagram N times with Gaussian samples from the integrated fluxes.
            - `N`: number of monte carlo simulations to perform
            returns: `fitparameters`, `N_total`, `Nu_gu_transitions`, `Nu_gu_transitions_unc` '''

        fitparameters = np.zeros((N,3))
        N_total = np.zeros(N)
        Nu_gu_transitions = np.zeros((N,len(centers.keys() )))
        Nu_gu_transitions_unc = np.zeros((N,len(centers.keys() )))
        E_upper = np.zeros((N,len(centers.keys() )))
        fit_curve = np.zeros((N,len(centers.keys() )))

        self.return_plot = True
        for i in range(N):
            # draw samples from the gaussian distribution of the integrated fluxes
            integrated_fluxes_sample = {transition:np.random.normal(integrated_fluxes[transition].value, integrated_fluxes_unc[transition].value, 1)[0] * integrated_fluxes[transition].unit for transition in centers}
            fitparameters[i], N_total[i], E_upper[i], Nu_gu_transitions[i], Nu_gu_transitions_unc[i], fit_curve[i] = self.fit_rotationdiagram(centers, integrated_fluxes_sample, integrated_fluxes_unc, savestr, pixelsize=pixelsize, OPR=OPR)
        
        return fitparameters, N_total, E_upper, Nu_gu_transitions, Nu_gu_transitions_unc, fit_curve