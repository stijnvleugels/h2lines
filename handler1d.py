import os
import numpy as np
import astropy.units as u
import matplotlib.pyplot as plt

from specutils import Spectrum1D
from specutils.fitting import fit_generic_continuum
from specutils.analysis import line_flux
from scipy.optimize import curve_fit
from scipy.interpolate import interp1d, make_interp_spline
from scipy.signal import savgol_filter
from dataclasses import dataclass, field
from astropy.nddata import StdDevUncertainty

from decorators import CatchFileNotFoundError, profile, CatchEmptySpecError


@dataclass
class DataHandling:
    specfilename: str = None                                                        # file with spectrum; if not specified, need wvl/flux supplied
    extinctionfile: str = 'C:/Users/stijn/Documents/jaar 2/MRP_data/extinction.dat' # file with extinction coefficients; McClure 2009
    regionwidth: int = 5000                                                        # the region around the line to consider for continuum
    fitlinewidth: int = 300                                                        # the width around the line to consider for fitting                    
    centers: dict = field(default_factory = lambda: {                              # dict is mutable, so use lambda to create a new dict
                     '(0,0) S(8)':5.05303,'(0,0) S(7)':5.51116,
                     '(0,0) S(6)':6.10856,'(0,0) S(5)':6.90952,
                     '(0,0) S(4)':8.02505,'(0,0) S(3)':9.66491,
                     '(0,0) S(2)':12.27861,'(0,0) S(1)':17.03483,
                     '(0,0) S(0)':28.21883} )                                      # line centers in microns
    continuum_bounds: dict = field(default_factory= lambda: {   
                    '(0,0) S(8)':(5.382,5.4052),'(0,0) S(7)':(5.382,5.4052),
                    '(0,0) S(6)':(6.1188,6.1412),'(0,0) S(5)':(7.1200,7.1448),
                    '(0,0) S(4)':(8.11905,8.14895),'(0,0) S(3)':(9.55465,9.65605),
                    '(0,0) S(2)':(12.14125,12.25875),'(0,0) S(1)':(17.11125,17.20625),
                    '(0,0) S(0)':(26.683,27.289)} )                                # continuum bounds in microns
    exdir: str = 'C:/Users/stijn/Documents/jaar 2/MRP_extras/'                     # directory with extra files e.g. figures
    position: str = 'unspecified'                                                  # position of the source
    mute: bool = False                                                             # if True, no print statements (on fit rejection/acception)
    muteplots: bool = True                                                         # if True, no plots made and are saved
    uncertaintywindow_width: int = 1150                                            # width of the region to find the uncertainty in the spectrum, km/s
    source: str = None                                                             # name of the source
    A_ks: dict = field(default_factory = lambda: {'HH26':4.256, 
                                                  'CED':4.256, 
                                                  'IRAS':1.16, 
                                                  'HH48':0.336}  )                 # extinction in K-band for each source; Antoniucci et al. 2008 / Davis et al. 2011 for HH26, Sturm et al. for HH48
    sigma_A_ks: dict = field(default_factory = lambda: {'HH26':0.672, 
                                                        'CED':0.672, 
                                                        'IRAS':0.672, 
                                                        'HH48':0.03}  )            # uncertainty on extinction in K-band for each source; see the same refs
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
                                                     
                                                     'Brackett gamma':[-1000, -600, -300, 400, 800],
                                                     'Na I doublet1':[-1000, -600, -300, 800, 1000],
                                                     'Na I doublet2':[-1000, -600, 400, 800],
                                                    #  '(1,0) S(0)':[-1000, -650, -450, -250, 250, 500, 700, 1000], # midsource
                                                    #  '(1,0) S(1)':[-1000, -600, -400, -300, 250, 600],
                                                    #  '(1,0) S(2)':[-1000, -600, -450, -350, 200, 400, 800],
                                                    #  '(1,0) S(3)':[-1000, -600, -350, 300, 600, 800],
                                                    #  '(1,0) S(4)':[-700, -500, -275, 225, 550, 800],
                                                    #  '(1,0) S(5)':[-1000, -600, -325, 225, 300, 600],
                                                    #  '(1,0) S(0)':[-1000, -650, -450, -250, 225, 500, 700, 1000], # onsource update
                                                    #  '(1,0) S(1)':[-1000, -600, -400, -300, 250, 600],
                                                    #  '(1,0) S(2)':[-1000, -600, -450, -300, 250, 400, 600, 800],
                                                    #  '(1,0) S(3)':[-1000, -600, -325, 250, 600, 800],
                                                    #  '(1,0) S(4)':[-700, -500, -400, 225, 550, 800],
                                                    #  '(1,0) S(5)':[-1000, -600, -325, 225, 350, 600, 900],
                                                     '(1,0) S(0)':[-1000, -650, -450, -250, 225, 500, 700, 1000], # midsource update
                                                     '(1,0) S(1)':[-1000, -600, -400, -300, 200, 500, 700],
                                                     '(1,0) S(2)':[-1000, -600, -450, -300, 200, 400, 600, 800, 1000],
                                                     '(1,0) S(3)':[-1000, -600, -325, 250, 600, 800],
                                                     '(1,0) S(4)':[-1000, -700, -500, -250, 225, 550, 800],
                                                     '(1,0) S(5)':[-1000, -600, -325, 225, 350, 600, 900],
                                                     '(1,0) O(2)':[-1000, -600, -400, 200, 600],
                                                     '(1,0) O(3)':[-1000, -600, -400, 300, 600],
                                                     '(1,0) O(4)':[-1000, -600, -400, 300, 600],
                                                     '(1,0) O(5)':[-1000, -600, -400, 300, 600],
                                                      } ) # knots for the continuum spline fit

        
    def read_data(self) -> tuple[np.ndarray, np.ndarray]:
        ''' Read .dat file; column 0 wavelengths, column 1 flux '''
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

    @staticmethod
    def fit_continuum(wavelengths_continuum:np.ndarray, flux:np.ndarray, wavelengths_all:np.ndarray) -> u.quantity.Quantity: 
        ''' Fits to continuum around the spectral line with specutils
            `wavelengths_continuum`: continuum wavelengths (excludes line)
            `wavelengths_all`: all wavelengths in the selected region (including line)'''
        
        # convert to Spectrum1D object
        spectrum = Spectrum1D(flux=flux*u.mJy, spectral_axis=wavelengths_continuum*u.um)
        
        # fit continuum
        contfit = fit_generic_continuum(spectrum)
        continuumflux = contfit(wavelengths_all*u.um)
        
        return continuumflux

    @CatchEmptySpecError
    @CatchFileNotFoundError
    def get_continuum_fit(self, v:np.ndarray, flux:np.ndarray, pctile_upper:float=90, pctile_lower:float=55, num_windows:int=10) -> np.ndarray:
        ''' Select continuum channels (i.e. channels that do not contain the line), perform continuum fit. 
            `pctile_upper`: top percentile of flux values to exclude most of the absorption
            `pctile_lower`: bottom percentile of flux values to exclude most of the absorption
            `num_windows`: number of windows to consider; within each window, the top pctile_upper and bottom pctile_lower of flux values are selected
            Returns the continuum flux for each channel in v. '''

        begin = 0; end = 0 # to loop over the channels 
        
        # exclude emission line
        excline_v, excline_flux = DataHandling.window_region(v,flux,window_width=self.fitlinewidth,exclude=True)[:-1]

        # create boolean array with all continuum channels as True
        window_channels = np.array(np.zeros(excline_v.shape),dtype=bool) # all False; select the continuum pixels as True
        region_split = np.linspace(-self.regionwidth,self.regionwidth,num_windows) # the window boundaries
        
        for i in range(num_windows-1): # there are num_windows-1 regions
            # don't select the windows that contain the line:
            if not np.abs(region_split[i]) < self.fitlinewidth and not np.abs(region_split[i+1]) < self.fitlinewidth:

                # select potential continuum channels: take top pctile of values to exclude most of the absorption
                window_width = (region_split[i+1] - region_split[i]) / 2
                window_center = (region_split[i] + region_split[i+1]) / 2
                            
                flux_window = DataHandling.window_region(excline_v,excline_flux,
                                                window_width=window_width,center=window_center)[1] # flux in the window
                continuum_level_lower = np.percentile(flux_window,pctile_lower)
                continuum_level_upper = np.percentile(flux_window,pctile_upper)
                continuum_channels = (flux_window > continuum_level_lower) & (flux_window < continuum_level_upper)

                # add the continuum channels as True to the boolean array
                end += len(continuum_channels) # end index of the window
                window_channels[begin:end] = continuum_channels
                begin += len(continuum_channels) # begin index of the next window
        
        if np.sum(window_channels) < 0.3*len(window_channels): # if less than 30% of the channels are continuum, return None
            ('Too few points for continuum')
            return None
        
        # Specutils needs wavelengths, not velocities. However, we are performing a fit and not computing statistics, so velocities are ok. 
        continuumflux = DataHandling.fit_continuum(excline_v[window_channels],excline_flux[window_channels],v)
        
        '''# if not self.muteplots:
        # plot with spectrum
        f, ax = plt.subplots()
        ax.plot(v,continuumflux)
        ax.plot(v,flux,alpha=0.5)
        ax.set_xlabel('Velocity (km/s)')
        ax.set_ylabel('Flux (mJy)')
        ax.set_title(f"Continuum fit {self.transition}")
        plt.savefig(f"{self.exdir}/figures/continuumfit/all_pixels/{self.transition}/{self.position}.png")
        plt.clf()'''
        
        return continuumflux.value
    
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
        if type(uncertainty) == float: # if uncertainty is a single value, make it an array
            uncertainty = np.ones(len(line_v)) * uncertainty

        try: 
            # p0 is initial guesses, bounds has boundaries for [mutliplication constant, mean, sigma] (in order)
            fitparameters, covariance = curve_fit(self.Gauss, line_v, line_reg_flux, sigma=uncertainty,
                                            # p0=[50,0,50], bounds = ([0,-70,20],[+np.inf,+70,70]), absolute_sigma=True) 
                                            p0=[50,0,50], bounds = ([0,-100,20],[+np.inf,+50,70]), absolute_sigma=True) 
            fitstd = np.sqrt(np.diag(covariance))

            # peak of the gaussian must be at least 5 sigma higher than the uncertainty around the center of the line or sigma/mu not too close to the bound
            if fitparameters[0] < 3*uncertainty[len(uncertainty)//2] or fitparameters[2] < 20.1 or fitparameters[1] > 49.9 or fitparameters[1] < -99.9: 
                fitparameters = (0,0,0)
                fitstd = (0,0,0)
                print(f'Fit rejected for {self.transition} at {self.centers[self.transition]:.3f} micron')
            else:
                pass
        except (RuntimeError, ValueError) as e: # raised if the fit does not converge
            fitparameters = (0,0,0)
            fitstd = (0,0,0)

        # find fit flux and uncertainty
        fit_v = np.linspace(-self.fitlinewidth, self.fitlinewidth, num_interpolated_points)
        fit_flux = self.Gauss(fit_v, *fitparameters)
        uncertainty_gauss = self.get_gauss_uncertainty(fit_v, fit_flux, *fitparameters, *fitstd) # this is the uncertainty on each channel of the gaussian

        # # if not self.muteplots:
        # fig, ax = plt.subplots()
        # ax.set_title(f'{self.transition} at {self.centers[self.transition]:.3f} micron')
        # ax.step(line_v,line_reg_flux, where='mid')
        # ax.plot(fit_v, fit_flux, '-')
        # ax.fill_between(fit_v, fit_flux + uncertainty_gauss, fit_flux - uncertainty_gauss, alpha=0.5, label='fit 1$\sigma$', color='grey')
        # ax.fill_between(line_v, -uncertainty, uncertainty, alpha=0.5, label='continuum uncertainty', color='orange')
        # ax.set_xlabel('Velocity (km/s)')
        # ax.set_ylabel('Flux (mJy)')
        # ax.legend()
        # plt.tight_layout()
        # plt.show()
        # # plt.savefig(f"{self.exdir}/figures/{self.source}/{self.transition}/{self.position}.png", dpi=40)
        # plt.close(fig)
 
        blueshift = fitparameters[1] # km/s
        sigma = fitparameters[2] # km/s
        return fit_v, fit_flux, uncertainty_gauss, blueshift, sigma
    
    @staticmethod
    def Gauss(X, C, mu, sigma):
        return C*np.exp(-(X-mu)**2/(2*sigma**2))

    def get_integrated_flux(self, wavelengths:u.quantity.Quantity, flux:u.quantity.Quantity, uncertainty_flux:u.quantity.Quantity) -> tuple[u.quantity.Quantity, u.quantity.Quantity]:
        ''' Integrate line flux. 
            Assumes the Gaussian is used; no window for the line is specified
            Assumes units are already given to flux and wavelength arrays.'''
        
        # convert to Spectrum1D object (which needs NDUncertainty object for uncertainties)
        uncertainty_flux_obj = StdDevUncertainty(uncertainty_flux) #if np.sum(~np.isnan(uncertainty_flux)) >0 else None # if uncertainty is all NaN, set to None
        spectrum_obj = Spectrum1D(flux=flux, spectral_axis=wavelengths, uncertainty=uncertainty_flux_obj)
        int_flux = line_flux(spectrum_obj)

        return int_flux, int_flux.uncertainty
    
    @CatchFileNotFoundError
    def get_uncertainty_easy(self, velocities:np.ndarray, flux:np.ndarray) -> float:
        ''' Find the uncertainty in the flux density for each line by taking the standard deviation of the flux in a region around the line.
            Consider region between +- `fitlinewidth` to +- `uncertaintywindow_width` km/s around the line. 
            Returns the uncertainty in the flux density in the region - a single value.
        '''

        flux_region = DataHandling.window_region(velocities, flux,window_width=self.fitlinewidth, exclude=True) # exclude the line itself
        flux_region = DataHandling.window_region(flux_region[0], flux_region[1], window_width=self.uncertaintywindow_width, exclude=False) # include 1000 km/s around the line

        flux_uncertainty = np.std(flux_region[1]) 

        if not self.muteplots:
            plt.title(f'Region selected for np.std; std is {flux_uncertainty/np.max(flux):.1f} of max')
            plt.plot(velocities, flux)
            plt.axvspan(-self.uncertaintywindow_width,-self.fitlinewidth,color='grey',alpha=0.5)
            plt.axvspan(self.fitlinewidth,self.uncertaintywindow_width,color='grey',alpha=0.5)
            plt.savefig(f'{self.exdir}/figures/std/{self.position}/{self.transition}.png')
            #plt.show()
            plt.clf()
            plt.close()

        return flux_uncertainty
    
    def slope(self, x, a, b):
        return a*x + b
    
    @CatchFileNotFoundError
    def get_continuum_splinefit(self, knots_v, v_region, flux_region, jit_num:int=100, jit_std:float=1.0, spline_order:int=2):
        ''' Fit a spline to the continuum:
            - jitter around the given knots jit_num times to get a distribution of continuum anchor points.
            - Note that the anchor points can also be between wavelength channels, as the spectrum is interpolated. 
            - fit a spline to those anchor points to get a distribution of continuum fits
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

        # get continuum fit and its uncertainty (with np.std, despite the fact that the distribution is not Gaussian)
        spline = make_interp_spline(knots_v, flux_interpolator(knots_v), k=spline_order)
        contfit = spline(v_region)
        # contfit_err = np.std(flux_cont_subtracted, axis=0)

        pctile16 = np.percentile(flux_cont_subtracted, 16, axis=0)
        pctile84 = np.percentile(flux_cont_subtracted, 84, axis=0)
        flux_region_sub = flux_region - contfit
        contfit_err = np.mean( [np.abs(pctile16 - flux_region_sub), np.abs(pctile84 - flux_region_sub)], axis=0) # uncertainty is not symmetric but needs to be for propagation so estimate with median

        return contfit, contfit_err

    @CatchFileNotFoundError
    def get_uncertainty_bycontinuum(self, wavelengths:np.ndarray, flux:np.ndarray, continuum_bounds_line:tuple[float,float]) -> float:
        ''' Find the uncertainty in the flux density for each line by taking the standard deviation of the flux in a region that clearly has little absorption.
            Define the relevant regions by hand (in wavelengths)! Continuum_bounds is a list of the start and end of the regions.
            Wavelengths, flux must be wavelengths and flux of whole spectrum (at least including the continuum region). '''
        
        # windowregion needs a center and width of the region, so convert continuum wavelengths (which are the start and end of the region) to center and width
        continuum_width = ( continuum_bounds_line[1] - continuum_bounds_line[0] ) /2 # width of the region
        continuum_center = ( continuum_bounds_line[1] + continuum_bounds_line[0] ) /2 # center of the region

        # extract continuum region, fit a line to remove slope
        wvl_region, flux_region, window = DataHandling.window_region(wavelengths, flux, window_width=continuum_width, exclude=False, center=continuum_center) # extract continuum fluxes
        popt, pcov = curve_fit(self.slope, wvl_region, flux_region)
        flux_region -= self.slope(wvl_region, *popt)

        flux_uncertainty = np.std(flux_region)

        return flux_uncertainty
    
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
    # @profile
    def run_get_integrated_flux(self, uncertainty_method='easy', wavelengths:np.ndarray=None, flux:np.ndarray=None, spline_order:int=2) \
                            -> tuple[dict[str, u.quantity.Quantity], dict[str, u.quantity.Quantity], dict[str, float], dict[str, float]]:
        ''' Finds the integrated flux for each spectral line as specified by centers by fitting a Gaussian to the line.
            `uncertainty_method`: easy = find the uncertainty in the flux by taking the standard deviation of the flux in a region around the line
            `wavelengths`, `flux`: if no specfilename is given, the wavelength and flux of the spectrum must be specified. Else, the spectrum is read from the specfilename.
                
            Returns:    `integrated_fluxes` (integrated fluxes of the lines in centers dict)
                        `integrated_fluxes_unc` (uncertainties on the integrated fluxes of the lines in centers dict)
                        `centers_valid`  (the centers dictionary without the lines that failed to fit)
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
            raise ValueError('No extinction value given for this source')

        for transition in self.centers.keys():
            self.transition = transition # to pass to other functions

            if self.centers[transition] < wavelengths.min() or self.centers[transition] > wavelengths.max(): # if line is out of range, move to next element in loop
                raise ValueError(f'Line {transition} out of wavelength range of spectrum')
            
            ### Continuum subtraction and uncertainty
            # convert to velocities around the center of the line and select a region of the spectrum for continuum fitting
            velocities = DataHandling.convert_to_velocity(wavelengths, self.centers[transition]) 
            domain = np.abs(velocities) < self.uncertaintywindow_width 
            region_v = velocities[domain] ; region_flux = flux[domain] ; region_extinction_unc = extinction_unc[domain]

            continuumflux, continuumflux_unc = self.get_continuum_splinefit(self.knots_v[transition], region_v, region_flux, spline_order=spline_order, jit_num=100)
            region_flux -= continuumflux
            
            ### Gaussian fit and integrated flux 
            # select the line region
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
    