''' 
This file contians functions to do Gaussian fitting on 1D spectra supplied as wavelength vs flux. 
Methods are for continuum subtraction, extinction correction, etc.
Note: I use the name blueshifts all the time but they are actually just redshifts; I work with blueshifted lobes hence the name
'''

import os
import numpy as np
import astropy.units as u
import matplotlib.pyplot as plt

from specutils import Spectrum1D
from specutils.analysis import line_flux

from scipy.optimize import curve_fit
from scipy.interpolate import interp1d, make_interp_spline
from scipy.signal import savgol_filter
from dataclasses import dataclass, field
from astropy.nddata import StdDevUncertainty

from decorators import CatchFileNotFoundError

@dataclass
class DataHandling:
    ''' Class to handle data for 1D spectra. 
        Inputs (all are optional, default values are given in the dataclass):
            - specfilename: file with spectrum; if not specified, need wvl/flux supplied to run_get_integrated_flux
            - extinctionfile: file with extinction values A_k/A_lambda from McClure 2009
            - fitlinewidth: width [km/s] around the line to consider for fitting (default 300 km/s)
            - uncertaintywindow_width: width [km/s] of the region within which the continuum fit & uncertainty are found, must contain all anchor points 
            - centers: dictionary with line centers for each transition in microns, by default contains 0-0 S(0)-S(8) 
            - exdir: directory with extra files (will write e.g. figures to this)
            - position: position identifier of the spectrum; e.g. the pixel number, so the plots are easily found back
            - muteplots: if True, no plots are made or saved, very significantly speeds up the code
            - source: name of the source; used to find extinction values A_k, sigma_A_k and store the extinction corrected flux
            - A_ks: dictionary with extinction values A_k for each source, by default contains HH26
            - sigma_A_ks: dictionary with uncertainties on A_k for each source, by default contains HH26
            - knots_v: dictionary with anchor points for the continuum spline fit for each transition
    '''

    specfilename: str = None                                                        # file with spectrum; if not specified, need wvl/flux supplied
    extinctionfile: str = 'C:/Users/stijn/Documents/jaar 2/MRP_data/extinction.dat' # file with extinction coefficients; McClure 2009
    fitlinewidth: int = 300                                                        # the width around the line to consider for fitting   
    uncertaintywindow_width: int = 1150                                            # width of the region to find the uncertainty in the spectrum, km/s                 
    centers: dict = field(default_factory = lambda: {                              # store wavelength centers of each transition
                     '(0,0) S(8)':5.05303,'(0,0) S(7)':5.51116,
                     '(0,0) S(6)':6.10856,'(0,0) S(5)':6.90952,
                     '(0,0) S(4)':8.02505,'(0,0) S(3)':9.66491,
                     '(0,0) S(2)':12.27861,'(0,0) S(1)':17.03483,
                     '(0,0) S(0)':28.21883} )                                      # line centers in microns
    exdir: str = 'C:/Users/stijn/Documents/jaar 2/MRP_extras/'                     # directory with extra files e.g. figures
    position: str = 'no_name'                                                      # position of the source
    muteplots: bool = True                                                         # if True, no plots made and are saved
    source: str = None                                                             # name of the source
    A_ks: dict = field(default_factory = lambda: {# 'HH26':4.256, 
                                                'HH26':2.92
                                                  }  )                 # extinction in K-band for each source; Antoniucci et al. 2008 / Davis et al. 2011 for HH26
    sigma_A_ks: dict = field(default_factory = lambda: {#'HH26':0.672, 
                                                         'HH26':0.42
                                                        }  )            # uncertainty on extinction in K-band for each source; see the same refs
    knots_v: dict = field(default_factory = lambda: {'(0,0) S(9)':[-1100, -600, -250, 500, 900],
                                                     '(0,0) S(8)':[-1100, -600, -250, 500, 900],
                                                     '(0,0) S(7)':[-800, -300, 500, 750],
                                                     '(0,0) S(6)':[-800, -450, 500, 700, 1000],
                                                     '(0,0) S(5)':[-800, -500, -300, 200, 550, 800, 1000],
                                                     '(0,0) S(4)':[-800, -500, -300, 200, 450, 800],
                                                     '(0,0) S(3)':[-1000, -800, -500, -300, 300, 500, 800, 1000],
                                                     '(0,0) S(2)':[-1000, -800, -500, -250, 250, 500, 800, 1000],
                                                     '(0,0) S(1)':[-1050, -600, -200, 400, 700, 1100],
                                                     '(0,0) S(0)':[-1000, -600, -400, -200, 350, 800, 1000],
                                                     
                                                     '(1,0) S(0)':[-1000, -650, -450, -250, 250, 500, 700, 1000], # midsource
                                                     '(1,0) S(1)':[-1000, -600, -400, -300, 250, 600],
                                                     '(1,0) S(2)':[-1000, -600, -450, -350, 250, 400, 800],
                                                     '(1,0) S(3)':[-1000, -600, -350, 300, 600, 800],
                                                    #  '(1,0) S(4)':[-700, -500, -275, 225, 550, 800],
                                                     '(1,0) S(5)':[-900, -600, -250, 200, 350, 600, 900],
                                                     '(1,0) S(4)':[-1000,-700, -500, -275, 225, 550, 800, 1000],

                                                     
                                                    # '(1,0) S(2)':[-1000, -800, -600, -450, -300, 200, 375, 700],
                                                    # '(1,0) S(4)':[-1000,-700, -500, -275, -200, 225, 550, 800, 1000],

                                                    #  '(1,0) S(2)':[-1000, -600, -450, -300, 200, 400, 600, 800, 1000], # midsource update
                                                    #  '(1,0) S(4)':[-1000, -700, -500, -250, 225, 550, 800], 
       
                                                     '(1,0) O(2)':[-1000, -600, -400, 200, 600],
                                                     '(1,0) O(3)':[-1000, -600, -400, 300, 600],
                                                     '(1,0) O(4)':[-1000, -600, -400, 300, 600],
                                                     '(1,0) O(5)':[-1000, -600, -400, 300, 600],
                                                      } ) # anchor points for the continuum spline fit

    def read_data(self) -> tuple[np.ndarray, np.ndarray]:
        ''' Read stored self.specfilename file; column 0 wavelengths, column 1 flux, set 0 values to NaN.'''
        data = np.genfromtxt(self.specfilename, skip_header=1)
        wavelengths = data[:,0] # micron
        flux = data[:,1]        # mJy
        flux[flux==0] = np.NaN  # set 0 values to NaN
        return wavelengths,flux
    
    def correct_extinction(self, wavelengths:np.ndarray, flux:np.ndarray, window_length=300) -> tuple[np.ndarray, np.ndarray]:
        ''' Correct for extinction using the extinction curve from McClure 2009.
            Uses the A_k attribute as extinction in K-band for this particular source.
            `window_length` is the length of the window for the Savitzky-Golay filter.
            Returns the extinction corrected flux and its uncertainty due to extinction uncertainty.
        '''
        
        A_k = self.A_ks[self.source] ; sigma_A_k = self.sigma_A_ks[self.source] # extinction in K-band and its uncertainty for this source
        extinction_data = np.genfromtxt(self.extinctionfile,names=['wavelength','Al/AK','Al/AK2'])

        # convert A_lambda / A_K to A_lambda; extinction curve depends on A_k
        if A_k < 1 and A_k > 0.3:
            A_l = extinction_data['AlAK']*A_k
        elif A_k > 1 and A_k < 7:
            A_l = extinction_data['AlAK2']*A_k
        else:
            raise ValueError('A_k is out of range')
        
        # interpolate to wavelength grid of flux and smooth
        try:
            A_l_intp = interp1d(extinction_data['wavelength'], A_l)(wavelengths)
        except ValueError: 
            raise ValueError('Wavelengths out of range of extinction curve.')
        
        # smoothed extinction curve; it has some spikes
        A_l_intp_smooth = savgol_filter(A_l_intp, window_length=window_length, polyorder=3)

        # extinction corrected flux and its uncertainty due to extinction uncertainty
        sigma_A_l = A_l_intp_smooth / A_k * sigma_A_k  
        flux_ext = flux*10**(A_l_intp_smooth/2.5)
        flux_ext_unc = flux_ext * np.log(10) / 2.5 * sigma_A_l  

        return flux_ext, flux_ext_unc
    
    
    #############################################
    ## Windowing and spectral axis conversions ##
    #############################################

    @staticmethod
    def convert_to_velocity(wavelengths:np.ndarray, center:float) -> np.ndarray:
        ''' Convert wavelength around center of line to velocity '''
        return (wavelengths-center)/center * 3e5 # km/s 

    @staticmethod
    def convert_to_lambda(velocities:np.ndarray, center:float) -> np.ndarray:
        ''' Convert velocities around center to wavelengths '''
        return center*(1+velocities/3e5)
    
    @staticmethod
    def window_region(velocities:np.ndarray, flux:np.ndarray, window_width:float, exclude:bool=False, center:float=0) -> tuple[np.ndarray, np.ndarray, np.ndarray[bool]]:
        ''' Window the region around a center. 
            To select the line and its surroundings, set `exclude=False`.
            To select anything but the line and its surroundings, set `exclude=True`.
            Returns velocities, flux and a boolean array with the selected channels as True.
        '''
        window = (velocities > center+window_width) | (velocities < center-window_width) if exclude \
                        else (velocities < center+window_width) & (velocities > center-window_width)
        return velocities[window], flux[window], window


    #############################################
    ## Continuum subtraction and line fitting  ##
    #############################################
    
    @CatchFileNotFoundError
    def perform_linefit(self, line_v:np.ndarray, line_reg_flux:np.ndarray, uncertainty) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        ''' Perform a Gaussian fit to the line; return the fitted Gaussian and its uncertainty.
            `line_v`: velocities of the line region
            `line_reg_flux`: fluxes of the line region
            `uncertainty`: uncertainty on the fluxes of the line region, if it's a float, it's the same for all channels
            Returns: `fit_v` (velocities of the fitted Gaussian, input units)
                     `fit_flux` (fluxes of the fitted Gaussian, input units)
                     `uncertainty_gauss` (uncertainty on the fluxes of the fitted Gaussian)
                     `blueshift` (blueshift of the line; km/s)
                     `sigma` (sigma of the gaussian; km/s)
        '''
        num_interpolated_points = 100 # number of points to interpolate the fit to
        if type(uncertainty) == float: # if uncertainty is a single value (same for every channel), make it an array so it works with curve_fit
            uncertainty = np.ones(len(line_v)) * uncertainty

        try: 
            # order is [mutliplication constant, mean, sigma] 
            fitparameters, covariance = curve_fit(self.Gauss, line_v, line_reg_flux, sigma=uncertainty, 
                                            p0=[50,0,50], bounds = ([0,-100,20],[+np.inf,+50,70]), absolute_sigma=True) 
            fitstd = np.sqrt(np.diag(covariance))

            # peak of the gaussian must be at least 5 sigma higher than the uncertainty around the center of the line or sigma/mu not too close to the bound
            if fitparameters[0] < 3*uncertainty[len(uncertainty)//2] or fitparameters[2] < 20.1 or fitparameters[1] > 49.9 or fitparameters[1] < -99.9: 
                fitparameters = (0,0,0)
                fitstd = (0,0,0)
                # print(f'Fit rejected for {self.transition} at {self.centers[self.transition]:.3f} micron')
            else:
                pass
        except (RuntimeError, ValueError) as e: # raised if the fit does not converge
            fitparameters = (0,0,0)
            fitstd = (0,0,0)

        # find fit flux and uncertainty
        fit_v = np.linspace(-self.fitlinewidth, self.fitlinewidth, num_interpolated_points)
        fit_flux = self.Gauss(fit_v, *fitparameters)
        uncertainty_gauss = self.get_gauss_uncertainty(fit_v, fit_flux, *fitparameters, *fitstd) # this is the uncertainty on each channel of the gaussian

        if not self.muteplots:
            fig, ax = plt.subplots()
            print(f'Plotting {self.transition} at {self.centers[self.transition]:.3f} micron')	
            ax.set_title(f'{self.transition} at {self.centers[self.transition]:.3f} micron')
            ax.step(line_v,line_reg_flux, where='mid')
            ax.plot(fit_v, fit_flux, '-')
            ax.fill_between(fit_v, fit_flux + uncertainty_gauss, fit_flux - uncertainty_gauss, alpha=0.5, label='fit 1$\sigma$', color='grey')
            ax.fill_between(line_v, -uncertainty, uncertainty, alpha=0.5, label='continuum uncertainty', color='orange')
            ax.set_xlabel('Velocity (km/s)')
            ax.set_ylabel('Flux (mJy)')
            ax.legend()
            plt.tight_layout()
            plt.savefig(f"{self.exdir}/figures/{self.source}/{self.transition}/{self.position}.png", dpi=40) # store at low dpi to save space; only need to see rough shape
            plt.close(fig)
 
        blueshift = fitparameters[1] # km/s
        sigma = fitparameters[2] # km/s
        return fit_v, fit_flux, uncertainty_gauss, blueshift, sigma
    
    @staticmethod
    def Gauss(X, C, mu, sigma):
        return C*np.exp(-(X-mu)**2/(2*sigma**2))

    def get_integrated_flux(self, wavelengths:u.quantity.Quantity, flux:u.quantity.Quantity, uncertainty_flux:u.quantity.Quantity) -> tuple[u.quantity.Quantity, u.quantity.Quantity]:
        ''' Integrate line flux. 
            Assumes the Gaussian is used; no window for the line is specified
            Assumes units are already given to flux and wavelength arrays.
        '''
        # convert to Spectrum1D object (which needs NDUncertainty object for uncertainties); calculate integrated flux & uncertainty
        uncertainty_flux_obj = StdDevUncertainty(uncertainty_flux) 
        spectrum_obj = Spectrum1D(flux=flux, spectral_axis=wavelengths, uncertainty=uncertainty_flux_obj)
        int_flux = line_flux(spectrum_obj)

        return int_flux, int_flux.uncertainty
    
    def slope(self, x, a, b):
        return a*x + b
    
    @CatchFileNotFoundError
    def get_continuum_splinefit(self, knots_v:np.ndarray, v_region:np.ndarray, flux_region:np.ndarray, jit_num:int=100, jit_std:float=1.5, spline_order:int=2):
        ''' Fit a spline to the continuum as described in appendix A of thesis/paper
            Input:
                `knots_v`: anchor points for the continuum fit
                `v_region`: velocities of the region around the line
                `flux_region`: fluxes of the region around the line
                `jit_num`: number of times to jitter the anchor points
                `jit_std`: standard deviation of the jitter
                `spline_order`: order of the spline fit
        '''

        flux_interpolator = interp1d(v_region, flux_region, kind='cubic') # such that we can evaluate the spline at any point
        flux_cont_subtracted = np.zeros((jit_num, len(flux_region))) # array to store the jittered continuum fits
        stepsize_v = np.mean(np.diff(v_region)) 

        for n in range(jit_num): # jitter the knots and fit a spline to the jittered knots
            jitter = np.random.normal(loc=0, scale=jit_std*stepsize_v, size=len(knots_v)) # jitter the knots
            jittered_knots = np.unique( np.clip(knots_v+jitter, np.min(v_region), np.max(v_region)).astype(int) )
            spline_jit = make_interp_spline(jittered_knots, flux_interpolator(jittered_knots), k=spline_order)

            contfit_jit = spline_jit(v_region) # evaluate the spline at the original wavelengths to subtract it
            flux_cont_subtracted[n,:] = flux_region - contfit_jit

        # get continuum fit and its uncertainty
        spline = make_interp_spline(knots_v, flux_interpolator(knots_v), k=spline_order)
        contfit = spline(v_region)
        pctile16 = np.percentile(flux_cont_subtracted, 16, axis=0)
        pctile84 = np.percentile(flux_cont_subtracted, 84, axis=0)
        flux_region_sub = flux_region - contfit
        contfit_err = np.mean( [np.abs(pctile16 - flux_region_sub), np.abs(pctile84 - flux_region_sub)], axis=0) # uncertainty is not symmetric but needs to be for propagation so estimate with median

        return contfit, contfit_err
    
    def get_gauss_uncertainty(self, velocities:np.ndarray, flux:np.ndarray, C_fit:float, mu_fit:float, sigma_fit:float, C_std:float, mu_std:float, sigma_std:float) -> np.ndarray:
        ''' Calculate the uncertainty of the Gaussian fit flux density given uncertainties in C, mu and sigma. '''
        exp_term = np.exp( -(velocities-mu_fit)**2 / (2*sigma_fit**2) )

        sigma_c_term = exp_term * C_std
        sigma_mu_term = ( C_fit * ((velocities-mu_fit)/sigma_fit**2) * exp_term ) * mu_std
        sigma_sigma_term = ( C_fit * -(velocities - mu_fit)**2 / sigma_fit**3 * exp_term ) * sigma_std
        flux_uncertainty = np.sqrt(sigma_c_term**2 + sigma_mu_term**2 + sigma_sigma_term**2)

        return flux_uncertainty # dependent on velocity, so is an array
    
    def convert_flux_units(self, fit_v:np.ndarray, fit_flux:np.ndarray, uncertainty_gauss:np.ndarray, transition:str) -> tuple[u.quantity.Quantity, u.quantity.Quantity, u.quantity.Quantity]:
        ''' Convert the flux units from mJy to erg / s / cm2 / um.
            AstroPy units conversion cannot handle Jy * um to erg / s / cm2 despite equivalencies, so do it manually.
        '''

        line_lambda = self.convert_to_lambda(fit_v,self.centers[transition])*u.um
        line_lambdaflux = (fit_flux*u.mJy).to(u.erg / u.s / u.cm**2 / u.um,u.spectral_density(self.centers[transition]*u.um))
        line_lambdaflux_unc = (uncertainty_gauss*u.mJy).to(u.erg / u.s / u.cm**2 / u.um,u.spectral_density(self.centers[transition]*u.um)) 

        return line_lambda, line_lambdaflux, line_lambdaflux_unc
    

    @CatchFileNotFoundError
    def run_get_integrated_flux(self, uncertainty_method:str='regular', wavelengths:np.ndarray=None, flux:np.ndarray=None, spline_order:int=2) \
                            -> tuple[dict[str, u.quantity.Quantity], dict[str, u.quantity.Quantity], dict[str, float], dict[str, float]]:
        ''' Finds the integrated flux for each spectral line as specified by centers by fitting a Gaussian to the line.
            - `uncertainty_method`: regular or montecarlo; if montecarlo, does not include uncertainty due to extinction in propagation
            - `wavelengths`, `flux`: if no specfilename is given, the wavelength and flux of the spectrum must be specified. Else, the spectrum is read from the specfilename.
            - `spline_order`: order of the spline fit for the continuum subtraction
                
            Returns:    
                - `integrated_fluxes` integrated fluxes of the lines in centers dict
                - `integrated_fluxes_unc` uncertainties on the integrated fluxes of the lines in centers dict
                - `blueshifts` blueshifts of the lines in centers dict
                - `sigmas` sigmas of the lines in centers dict
        '''

        integrated_fluxes =  {} ; integrated_fluxes_unc = {}
        blueshifts = {} ; sigmas = {}
        self.centers_valid = self.centers.copy() # save the centers that we are able to fit given the data

        if self.specfilename is not None:
            print(f'Reading spectrum from {self.specfilename}')	
            wavelengths,flux = self.read_data()
        elif wavelengths is None or flux is None:
            raise ValueError('If no specfilename is given, wavelengths and flux must be specified')
        if self.A_ks[self.source] is not None:
            flux, extinction_unc = self.correct_extinction(wavelengths, flux) # correct for extinction
        else:
            raise ValueError('No extinction value given for this source. Please add it to the A_ks dictionary.')

        for transition in self.centers.keys():
            self.transition = transition # to pass to other functions

            if self.centers[transition] < wavelengths.min() or self.centers[transition] > wavelengths.max(): # if line is out of range, move to next element in loop
                raise ValueError(f'Line {transition} out of wavelength range of spectrum')
            
            # Continuum subtraction
            velocities = DataHandling.convert_to_velocity(wavelengths, self.centers[transition]) 
            domain = np.abs(velocities) < self.uncertaintywindow_width 
            region_v = velocities[domain] ; region_flux = flux[domain] ; region_extinction_unc = extinction_unc[domain] 
            if transition not in self.knots_v.keys():
                raise ValueError(f'No knots given for {transition}. Please add them to the knots_v dictionary in the handler1d.py file.')
            continuumflux, continuumflux_unc = self.get_continuum_splinefit(self.knots_v[transition], region_v, region_flux, spline_order=2, jit_num=200)
            region_flux -= continuumflux
            
            ### Gaussian fit and integrated flux 
            line_v, line_reg_flux = DataHandling.window_region(region_v, region_flux,
                                                window_width=self.fitlinewidth, exclude=False)[:-1]
            _, line_reg_extinction_unc = DataHandling.window_region(region_v, region_extinction_unc,
                                                window_width=self.fitlinewidth, exclude=False)[:-1]
            _ , line_reg_continuumflux_unc = DataHandling.window_region(region_v, continuumflux_unc,
                                                window_width=self.fitlinewidth, exclude=False)[:-1]
            
            if np.sum(np.isnan(region_flux)) > 0.2*len(region_flux): # if more than 20% of the region is NaN, move to next element in loop
                del self.centers_valid[transition]
                print(f'Too many NaNs in region, skipping {transition} and deleting from centers dictionary')
                continue
            
            fit_v, fit_flux, uncertainty_gauss, blueshift, sigma = self.perform_linefit(line_v, line_reg_flux, line_reg_continuumflux_unc)
            line_reg_extinction_unc_intp = interp1d(line_v, line_reg_extinction_unc, fill_value='extrapolate')(fit_v)
            line_reg_continuumflux_unc_intp = interp1d(line_v, line_reg_continuumflux_unc, fill_value='extrapolate')(fit_v)
            uncertainty_flux = np.sqrt(uncertainty_gauss**2 + line_reg_extinction_unc_intp**2 + line_reg_continuumflux_unc_intp**2) # combine uncertainties 
            if uncertainty_method == 'montecarlo': # monte carlo already does extinction uncertainty effect by sampling
                uncertainty_flux = np.sqrt(uncertainty_gauss**2 + line_reg_continuumflux_unc_intp**2) 
            line_lambda, line_lambdaflux, line_lambdaflux_unc = self.convert_flux_units(fit_v, fit_flux, uncertainty_flux, transition)
            integrated_flux, integrated_flux_unc = self.get_integrated_flux(line_lambda, line_lambdaflux, uncertainty_flux=line_lambdaflux_unc)

            # store all parameters in their respective dictionaries
            for value, dict_ in zip([integrated_flux, integrated_flux_unc, blueshift, sigma], [integrated_fluxes, integrated_fluxes_unc, blueshifts, sigmas]):
                dict_[transition] = value

        return integrated_fluxes, integrated_fluxes_unc, blueshifts, sigmas
    