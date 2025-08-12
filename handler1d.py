''' 
This file contians functions to do Gaussian fitting on 1D spectra supplied as wavelength vs flux. 
Methods are for continuum subtraction, extinction correction, etc.
Note: I use the name blueshifts all the time but they are actually just redshifts; I work with blueshifted lobes hence the name
(i.e. negative values mean blueshift, positive values mean redshift).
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
    ''' 
    Class perform Gaussian fitting on 1D spectrum data. Contains general data as well, and is therefore a dataclass.
    Can e.g. be used to run get_integrated_flux on a 1D spectrum file or on wavelengths and flux arrays, which will
    do continuum subtraction, extinction correction, Gaussian fitting and integrated flux calculation.

    Attributes
    ----------
    specfilename: str, optional
        Path to the .txt file with the 1D spectrum data. Can be created with CubeHandler.
        If not specified, wavelengths and flux must be supplied to run_get_integrated_flux.
    extinctionfile: str, optional
        Path to the file with extinction values A_k/A_lambda
        from McClure 2009. Default is './data/extinction.dat'.
    fitlinewidth: int, optional
        Width in km/s around the line to consider for fitting. Default is 300 km/s.
    uncertaintywindow_width: int, optional
        Width in km/s of the region within which the continuum fit & uncertainty are found.
        Must contain all anchor points. Default is 1150 km/s.
    centers: dict, optional
        Dictionary with line centers for each transition in microns.
        By default contains 0-0 S(0)-S(8) transitions.
    exdir: str, optional
        Directory with results files e.g. figures.
        Default is './results/figures'.
    position: str, optional
        Position identifier of the spectrum, e.g. pixel number, or aperture name.
        This is used to easily find plots back. Default is 'no_name'.
    muteplots: bool, optional
        If True, no plots are made or saved.
        Setting False significantly slows down code, but allows to save the fits for e.g. interactive visualisation.
        Default is True.
    source: str, optional
        Name of the source for which the spectrum is taken.
        Used to find extinction values A_k, sigma_A_k and store the extinction corrected flux.
    A_ks: dict, optional
        Dictionary with extinction values A_k for each source.
        By default contains HH26 with A_k = 2.92.
    sigma_A_ks: dict, optional
        Dictionary with uncertainties on A_k for each source.
        By default contains HH26 with sigma_A_k = 0.42.
    knots_v: dict, optional
        Dictionary with anchor points for the continuum spline fit for each transition.
        By default contains a set of anchor points for 0-0 S(0)-S(9), 1-0 S(0)-S(5) and 1-0 O(2)-O(5) transitions.
        Should be checked for new sources if these positions are OK (and not in an absorption/emission line)

    Example
    -------
    >>> from handler1d import DataHandling
    >>> data_handler = DataHandling(specfilename='spectrum.txt', source='HH26')
    >>> integrated_fluxes, integrated_fluxes_unc, blueshifts, sigmas = data_handler.run_get_integrated_flux()
    >>> linecenters = DataHandling().centers
    '''
    specfilename: str = None                                                       # file with spectrum; if not specified, need wvl/flux supplied
    exdir: str = './results/figures'                                               # directory with extra files e.g. figures
    extinctionfile: str = './data/extinction.dat'                                  # file with extinction coefficients; McClure 2009
    position: str = 'no_name'                                                      # position of the source
    source: str = None                                                             # name of the source
    muteplots: bool = True                                                         # if True, no plots made and are saved
    
    A_ks: dict = field(default_factory = lambda:{'HH26':2.92})                     # extinction in K-band; see Vleugels+ 2025
    sigma_A_ks: dict = field(default_factory = lambda: {'HH26':0.42})              # uncertainty on extinction in K-band
    fitlinewidth: int = 300                                                        # the width around the line to consider for fitting
    uncertaintywindow_width: int = 1150                                            # width of the region to find the uncertainty in the spectrum, km/s

    centers: dict = field(default_factory = lambda: {                              # store wavelength centers of each transition
                     '(0,0) S(8)':5.05303,'(0,0) S(7)':5.51116,
                     '(0,0) S(6)':6.10856,'(0,0) S(5)':6.90952,
                     '(0,0) S(4)':8.02505,'(0,0) S(3)':9.66491,
                     '(0,0) S(2)':12.27861,'(0,0) S(1)':17.03483,
                     '(0,0) S(0)':28.21883} )                                      # line centers in microns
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
                                                     
                                                     '(1,0) S(0)':[-1000, -650, -450, -250, 250, 500, 700, 1000],
                                                     '(1,0) S(1)':[-1000, -600, -400, -300, 250, 600],
                                                     '(1,0) S(2)':[-1000, -600, -450, -350, 250, 400, 800],
                                                     '(1,0) S(3)':[-1000, -600, -350, 300, 600, 800],
                                                     '(1,0) S(4)':[-1000,-700, -500, -275, 225, 550, 800, 1000],
                                                     '(1,0) S(5)':[-900, -600, -250, 200, 350, 600, 900],
                                                     
                                                     '(1,0) O(2)':[-1000, -600, -400, 200, 600],
                                                     '(1,0) O(3)':[-1000, -600, -400, 300, 600],
                                                     '(1,0) O(4)':[-1000, -600, -400, 300, 600],
                                                     '(1,0) O(5)':[-1000, -600, -400, 300, 600],
                                                      } ) # anchor points for the continuum spline fit; check if they are OK for each

    def read_data(self) -> tuple[np.ndarray, np.ndarray]:
        ''' Read stored self.specfilename file; column 0 wavelengths, column 1 flux, set 0 values to NaN.'''
        assert self.specfilename.endswith('.txt'), 'specfilename must be a .txt file with two columns: wavelength and flux'
        data = np.genfromtxt(self.specfilename, skip_header=1)
        wavelengths = data[:,0] # micron
        flux = data[:,1]        # mJy
        flux[flux==0] = np.NaN  # set 0 values to NaN
        return wavelengths,flux
    
    def correct_extinction(self, wavelengths:np.ndarray, flux:np.ndarray, window_length=300) -> tuple[np.ndarray, np.ndarray]:
        ''' 
        Correct for extinction using the extinction curve from McClure 2009.
        Uses the A_k attribute as extinction in K-band for this particular source.
        `window_length` is the length of the window for the Savitzky-Golay filter.
        Returns the extinction corrected flux and flux uncertainty due to extinction uncertainty.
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
        ''' Convert wavelength around center of line to velocity (km/s) '''
        return (wavelengths-center)/center * 3e5 # km/s

    @staticmethod
    def convert_to_lambda(velocities:np.ndarray, center:float) -> np.ndarray:
        ''' Convert velocities (km/s) around center to wavelengths '''
        return center*(1+velocities/3e5)
    
    @staticmethod
    def window_region(velocities:np.ndarray, flux:np.ndarray, window_width:float, exclude:bool=False, center:float=0) \
            -> tuple[np.ndarray, np.ndarray, np.ndarray[bool]]:
        ''' 
        Window the region around a center. 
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
        ''' 
        Perform a Gaussian fit to the line; return the fitted Gaussian and its uncertainty.
        Rejects the fit if the peak is not at least 3 times the uncertainty 
        or if sigma/mu is too close to the bounds (this also indicates a bad fit).
        If `self.muteplots` is False, plots the fit and saves it to the exdir/figures/source/transition/position.png with low dpi.\n

        Fitting bounds are C > 0; -100 < mu < 50; 20 < sigma < 70. Thus, red/blueshift is limited - for a new object, may have to adjust these.

        Parameters
        ----------
        line_v: np.ndarray
            velocities of the line region, in km/s
        line_reg_flux: np.ndarray
            fluxes of the line region, in mJy
        uncertainty: float or np.ndarray
            uncertainty on the fluxes of the line region, in mJy.
            If it's a float, it's the same for all channels.

        Returns
        -------
        fit_v: np.ndarray
            velocities of the fitted Gaussian, in km/s
        fit_flux: np.ndarray
            fluxes of the fitted Gaussian, in mJy
        uncertainty_gauss: np.ndarray
            uncertainty on the fluxes of the fitted Gaussian, in mJy
        blueshift: float
            blueshift of the line, in km/s (negative value means blueshift, sorry.....)
        sigma: float
            sigma (width) of the Gaussian fit, in km/s
        '''
        num_interpolated_points = 100 # number of points to interpolate the fit to
        if type(uncertainty) == float: # if uncertainty is a single value (same for every channel), make it an array so it works with curve_fit
            uncertainty = np.ones(len(line_v)) * uncertainty

        try: 
            # order is [multiplication constant, mean, sigma]
            fitparameters, covariance = curve_fit(self.Gauss, line_v, line_reg_flux, sigma=uncertainty, 
                                            p0=[50,0,50], bounds = ([0,-100,20],[+np.inf,+50,70]), absolute_sigma=True) 
            fitstd = np.sqrt(np.diag(covariance))

            # peak of the gaussian must be at least 5 sigma higher than the uncertainty around the center of the line or sigma/mu not too close to the bound
            if fitparameters[0] < 5*uncertainty[len(uncertainty)//2] or fitparameters[2] < 20.1 or fitparameters[1] > 49.9 or fitparameters[1] < -99.9: 
                fitparameters = (0,0,0)
                fitstd = (0,0,0)
                # print(f'Fit rejected for {self.transition} at {self.centers[self.transition]:.3f} micron')
            else:
                pass
        except (RuntimeError, ValueError) as e: # raised by curve_fit if the fit does not converge
            fitparameters = (0,0,0)
            fitstd = (0,0,0)

        # find fit flux and uncertainty
        fit_v = np.linspace(-self.fitlinewidth, self.fitlinewidth, num_interpolated_points)
        fit_flux = self.Gauss(fit_v, *fitparameters)
        uncertainty_gauss = self.get_gauss_uncertainty(fit_v, *fitparameters, *fitstd) # this is the uncertainty on each channel of the gaussian

        if not self.muteplots:
            fig, ax = plt.subplots()
            print(f'Plotting {self.transition} at {self.centers[self.transition]:.3f} micron')	
            ax.set_title(f'{self.transition} at {self.centers[self.transition]:.3f} micron')
            ax.step(line_v,line_reg_flux, where='mid')
            ax.plot(fit_v, fit_flux, '-')
            ax.fill_between(fit_v, fit_flux + uncertainty_gauss, fit_flux - uncertainty_gauss, alpha=0.5, label=r'fit 1$\sigma$', color='grey')
            ax.fill_between(line_v, -uncertainty, uncertainty, alpha=0.5, label='continuum uncertainty', color='orange')
            ax.set_xlabel('Velocity (km/s)')
            ax.set_ylabel('Flux (mJy)')
            ax.legend()
            plt.tight_layout()
            plt.savefig(f"{self.exdir}/figures/{self.source}/{self.transition}/{self.position}.png", dpi=40) # store at low dpi; only need to see rough shape
            plt.close(fig)
 
        blueshift = fitparameters[1] # km/s
        sigma = fitparameters[2] # km/s
        return fit_v, fit_flux, uncertainty_gauss, blueshift, sigma
    
    @staticmethod
    def Gauss(X, C, mu, sigma):
        return C*np.exp(-(X-mu)**2/(2*sigma**2))

    def get_integrated_flux(self, wavelengths:u.quantity.Quantity, flux:u.quantity.Quantity, uncertainty_flux:u.quantity.Quantity) \
            -> tuple[u.quantity.Quantity, u.quantity.Quantity]:
        ''' 
        Integrate line flux. Takes astropy quantities because that is what specutils Spectrum1D expects.
        Simply integrates area under the curve, so a Gaussian is appropriate (needs to drop to 0 at the edges).

        Parameters
        ----------
        wavelengths: u.quantity.Quantity
            Wavelengths of the line in microns.
        flux: u.quantity.Quantity
            Fluxes of the line in erg / s / cm2 / um.
        uncertainty_flux: u.quantity.Quantity
            Uncertainties on the fluxes of the line in erg / s / cm2 / um.

        Returns
        -------
        int_flux: u.quantity.Quantity
            Integrated flux of the line in erg / s / cm2 / um.
        int_flux_unc: u.quantity.Quantity
            Uncertainty on the integrated flux of the line in erg / s / cm2 / um.
        '''
        # convert to Spectrum1D object (which needs NDUncertainty object for uncertainties); calculate integrated flux & uncertainty
        uncertainty_flux_obj = StdDevUncertainty(uncertainty_flux) 
        spectrum_obj = Spectrum1D(flux=flux, spectral_axis=wavelengths, uncertainty=uncertainty_flux_obj)
        int_flux = line_flux(spectrum_obj)
        return int_flux, int_flux.uncertainty
    
    @CatchFileNotFoundError
    def get_continuum_splinefit(self, knots_v:np.ndarray, v_region:np.ndarray, flux_region:np.ndarray, jit_num:int=100, jit_std:float=1.5, spline_order:int=2):
        ''' 
        Fit a spline to the continuum as described in appendix A of Vleugels+ 2025.
        Find appropriate anchor points, store in `knots_v` and use those to fit a spline to the continuum.

        Parameters
        ----------
        knots_v: np.ndarray
            Anchor points for the continuum fit, in km/s.
        v_region: np.ndarray
            Velocities of the region around the line, in km/s.
        flux_region: np.ndarray
            Fluxes of the region around the line, in mJy.
        jit_num: int
            Number of times to jitter the anchor points to get a robust continuum fit.
        jit_std: float
            Standard deviation of the jitter in number of wavelength channels
        spline_order: int
            Order of the spline fit. Default is 2 for a quadratic spline.

        Returns
        -------
        contfit: np.ndarray
            Continuum fit for the region around the line, in mJy.
        contfit_err: np.ndarray
            Uncertainty on the continuum fit for the region around the line, in mJy.
        '''
        flux_interpolator = interp1d(v_region, flux_region, kind='cubic') # such that we can evaluate the spline at any point
        flux_cont_subtracted = np.zeros((jit_num, len(flux_region))) # store the jittered continuum fits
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
        # uncertainty is not symmetric but needs to be for propagation so estimate with pctiles
        contfit_err = np.mean( [np.abs(pctile16 - flux_region_sub), np.abs(pctile84 - flux_region_sub)], axis=0)
        return contfit, contfit_err
    
    def get_gauss_uncertainty(self, velocities:np.ndarray,
                              C_fit:float, mu_fit:float, sigma_fit:float,
                              C_std:float, mu_std:float, sigma_std:float) \
                                -> np.ndarray:
        ''' Calculate the uncertainty of the Gaussian fit flux density given uncertainties in C, mu and sigma. '''
        exp_term = np.exp( -(velocities-mu_fit)**2 / (2*sigma_fit**2) )
        sigma_c_term = exp_term * C_std
        sigma_mu_term = ( C_fit * ((velocities-mu_fit)/sigma_fit**2) * exp_term ) * mu_std
        sigma_sigma_term = ( C_fit * -(velocities - mu_fit)**2 / sigma_fit**3 * exp_term ) * sigma_std
        flux_uncertainty = np.sqrt(sigma_c_term**2 + sigma_mu_term**2 + sigma_sigma_term**2)
        return flux_uncertainty # is a function of velocity, so is an array, not float
    
    def convert_flux_units(self, fit_v:np.ndarray, fit_flux:np.ndarray, uncertainty_gauss:np.ndarray, transition:str) \
            -> tuple[u.quantity.Quantity, u.quantity.Quantity, u.quantity.Quantity]:
        ''' 
        Convert the flux units from mJy to erg / s / cm2 / um.
        AstroPy units conversion cannot handle Jy * um to erg / s / cm2 despite equivalencies, so do it manually.
        '''
        line_lambda = self.convert_to_lambda(fit_v,self.centers[transition])*u.um
        line_lambdaflux = (fit_flux*u.mJy).to(u.erg / u.s / u.cm**2 / u.um,u.spectral_density(self.centers[transition]*u.um))
        line_lambdaflux_unc = (uncertainty_gauss*u.mJy).to(u.erg / u.s / u.cm**2 / u.um,u.spectral_density(self.centers[transition]*u.um)) 
        return line_lambda, line_lambdaflux, line_lambdaflux_unc
    

    @CatchFileNotFoundError
    def run_get_integrated_flux(self, uncertainty_method:str='regular', wavelengths:np.ndarray=None, flux:np.ndarray=None, spline_order:int=2) \
                            -> tuple[dict[str, u.quantity.Quantity], dict[str, u.quantity.Quantity], dict[str, float], dict[str, float]]:
        ''' 
        Finds the integrated flux for each spectral line in `self.centers` by fitting a Gaussian to the line.
        Performs continuum subtraction, extinction correction, Gaussian fitting and integrated flux calculation.
        Linecenters with a successful fit are stored in `self.centers_valid`.
        
        Parameters
        ----------
        uncertainty_method: str, optional
            Method to calculate the uncertainty on the integrated flux. Default is 'regular', i.e. include extinction uncertainty.
            If 'montecarlo', ignores the extinction uncertainty in the propagation, because that is what I sample with Monte Carlo.
        wavelengths: np.ndarray, optional
            Wavelengths of the spectrum in microns. Must be set if `self.specfilename` is not specified (None)
        flux: np.ndarray, optional
            Fluxes of the spectrum in mJy. Must be set if `self.specfilename` is not specified (None)
        spline_order: int, optional
            Order of the spline fit for the continuum subtraction. Default is 2 (quadratic spline).
        
        Returns
        -------
        integrated_fluxes: dict
            Dictionary with integrated fluxes of the lines in `self.centers` in erg / s / cm2 / um.
        integrated_fluxes_unc: dict
            Dictionary with uncertainties on the integrated fluxes of the lines in `self.centers` in erg / s / cm2 / um.
        blueshifts: dict
            Dictionary with blueshifts of the lines in `self.centers` in km/s. Negative values indicate blueshift.
        sigmas: dict
            Dictionary with sigma widths of the Gaussian fits to lines in `self.centers` in km/s.

        Example
        -------
        >>> from handler1d import DataHandling
        >>> data_handler = DataHandling(specfilename='spectrum.txt', source='HH26')
        >>> output = data_handler.run_get_integrated_flux() # integrated flux from a 1D spectrum file
        >>> data_handler_nospec = DataHandling(source='HH26')
        >>> output = data_handler_nospec.run_get_integrated_flux(wavelengths=wavelengths, flux=flux) # from wavelengths and flux arrays (e.g. 1 spaxel)
        >>> integrated_fluxes, integrated_fluxes_unc, blueshifts, sigmas = output
        '''
        integrated_fluxes =  {} ; integrated_fluxes_unc = {}
        blueshifts = {} ; sigmas = {}
        self.centers_valid = self.centers.copy() # save the centers that we are able to fit given the data

        if self.specfilename is not None:
            print(f'Reading spectrum from {self.specfilename}')	
            wavelengths,flux = self.read_data()
        elif wavelengths is None or flux is None:
            raise ValueError('No pecfilename is given, but also no wavelengths and flux were specified.')
        if self.A_ks[self.source] is not None:
            flux, extinction_unc = self.correct_extinction(wavelengths, flux) # correct for extinction
        else:
            raise ValueError('No extinction value given for this source. Please add it to the A_ks dictionary.')

        for transition, line_center in self.centers.items():
            self.transition = transition # to pass to other functions

            if line_center < wavelengths.min() or line_center > wavelengths.max(): # if line is out of range, move to next element in loop
                raise ValueError(f'Line {transition} out of wavelength range of spectrum')
            
            # Continuum subtraction
            velocities = DataHandling.convert_to_velocity(wavelengths, line_center)
            domain = np.abs(velocities) < self.uncertaintywindow_width
            region_v = velocities[domain] ; region_flux = flux[domain] ; region_extinction_unc = extinction_unc[domain]
            if transition not in self.knots_v:
                raise ValueError(f'No knots given for {transition}. Please add them to the knots_v dictionary in the handler1d.py file.')
            continuumflux, continuumflux_unc = self.get_continuum_splinefit(self.knots_v[transition], region_v, region_flux, spline_order=2, jit_num=200)
            region_flux -= continuumflux
            
            # window to fitting region and its uncertainty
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
            
            # perform the Gaussian fit and find the integrated flux with uncertainty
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
    