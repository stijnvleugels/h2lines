import os
import numpy as np
import astropy.units as u
import matplotlib.pyplot as plt

from specutils import Spectrum1D
from specutils.fitting import fit_generic_continuum
from specutils.analysis import line_flux
from scipy.optimize import curve_fit
from scipy.interpolate import interp1d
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
    A_k: float = 3.2                                                               # extinction in K-band for this particular source; Antoniucci et al. 2007                   
    centers: dict = field(default_factory= lambda: {                               # dict is mutable, so use lambda to create a new dict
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
    uncertaintywindow_width: int = 1000                                            # width of the region to find the uncertainty in the spectrum, km/s

        
    def ReadData(self) -> tuple[np.ndarray, np.ndarray]:
        ''' Read .dat file; column 0 wavelengths, column 1 flux '''
        data = np.genfromtxt(self.specfilename, skip_header=1)
        wavelengths = data[:,0] # micron
        flux = data[:,1]        # mJy
        flux[flux==0] = np.NaN  # set 0 values to NaN
        return wavelengths,flux
    
    def ExtinctionCorrection(self, wavelengths, flux, window_length=300):
        ''' Correct for extinction using the extinction curve from McClure 2009.
            A_k: extinction in K-band. '''
        
        A_k = self.A_k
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
        except ValueError: # implemented this for whole cube implementation, want this gone....
            print('Wavelengths out of range of extinction curve. Returning original flux.')
            return flux
        
        A_l_intp_smooth = savgol_filter(A_l_intp, window_length=window_length, polyorder=3)
        flux_ext = flux*10**(A_l_intp_smooth/2.5)

        return flux_ext
    
    #############################################
    ## Windowing and spectral axis conversions ##
    #############################################

    @staticmethod
    def VConvert(wavelengths, center):
        ''' Convert wavelength around center of line to velocity '''
        return (wavelengths-center)/center * 3e5 # km/s 

    @staticmethod
    def LambdaConvert(velocities, center):
        ''' Convert velocities around center to wavelengths '''
        return center*(1+velocities/3e5)
    
    @staticmethod
    def WindowRegion(velocities, flux , window_width, exclude=False, center=0):
        ''' Window the region around a center.
            If excluding the window, set exclude=True. '''
        window = (velocities > center+window_width) | (velocities < center-window_width) if exclude \
                        else (velocities < center+window_width) & (velocities > center-window_width)
        return velocities[window], flux[window], window

    @CatchFileNotFoundError
    def PlotLine(self, v, flux):
        ''' Visually inspect if the line is there '''
        plt.title(self.transition)
        plt.plot(v,flux)
        plt.xlabel('Velocity (km/s)')
        plt.ylabel('Flux (mJy)')
        plt.axvline(0,color='k',alpha=0.7)
        plt.savefig(f"{self.exdir}/figures/original/{self.position}/{self.transition}.png")
        plt.clf()

    #############################################
    ## Continuum subtraction and line fitting  ##
    #############################################

    @staticmethod
    def FitContinuum(wavelengths_continuum, flux, wavelengths_all):
        ''' Fits to continuum around the spectral line with specutils
            wavelengths_continuum: continuum wavelengths (excludes line)
            wavelengths_all: all wavelengths in the selected region (including line)'''
        
        # convert to Spectrum1D object
        spectrum = Spectrum1D(flux=flux*u.mJy, spectral_axis=wavelengths_continuum*u.um)
        
        # fit continuum
        contfit = fit_generic_continuum(spectrum)
        continuumflux = contfit(wavelengths_all*u.um)
        
        return continuumflux

    @CatchEmptySpecError
    @CatchFileNotFoundError
    def ContinuumSubtract(self, v, flux, pctile_upper=90, pctile_lower=55, num_windows=10):
        ''' Continuum subtraction routine '''

        pctile_lower = pctile_lower # points must have a value higher than this percentile in the window to be considered
        pctile_upper = pctile_upper # same but lower (excludes emission lines)
        num_windows = num_windows # number of windows to consider
        begin = 0; end = 0 # to loop over the channels later
        
        # exclude emission line
        excline_v, excline_flux = DataHandling.WindowRegion(v,flux,window_width=self.fitlinewidth,exclude=True)[:-1]

        # create boolean array with all continuum channels as True
        window_channels = np.array(np.zeros(excline_v.shape),dtype=bool) # all False; select the continuum pixels as True
        region_split = np.linspace(-self.regionwidth,self.regionwidth,num_windows) # the window boundaries
        
        for i in range(num_windows-1): # there are num_windows-1 regions
            # don't select the windows that contain the line:
            if not np.abs(region_split[i]) < self.fitlinewidth and not np.abs(region_split[i+1]) < self.fitlinewidth:

                # select potential continuum channels: take top pctile of values to exclude most of the absorption
                window_width = (region_split[i+1] - region_split[i]) / 2
                window_center = (region_split[i] + region_split[i+1]) / 2
                            
                flux_window = DataHandling.WindowRegion(excline_v,excline_flux,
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
        # while Specutils needs wavelengths, not velocities, we are performing a fit and not computing statistics, so velocities are ok. 
        continuumflux = DataHandling.FitContinuum(excline_v[window_channels],excline_flux[window_channels],v)
        
        if not self.muteplots:
            # plot with spectrum
            f, ax = plt.subplots()
            ax.plot(v,continuumflux)
            ax.plot(v,flux,alpha=0.5)
            ax.set_xlabel('Velocity (km/s)')
            ax.set_ylabel('Flux (mJy)')
            ax.set_title(f"Continuum fit {self.transition}")
            plt.savefig(f"{self.exdir}/figures/continuumfit/{self.position}/{self.transition}.png")
            plt.clf()
        
        return continuumflux.value
    
    @CatchFileNotFoundError
    def PerformFit(self, line_v, line_reg_flux, uncertainty):
        ''' Perform a Gaussian fit to the line; return the fitted Gaussian and its uncertainty '''
        num_interpolated_points = 500 # number of points to interpolate the fit to

        try: # if fit fails, a RuntimeError will be raised; in that case, set all fit parameters to 0
            # p0 is initial guesses, bounds has boundaries for [mutliplication constant, mean, sigma] (in order)
            fitparameters, covariance = curve_fit(self.Gauss, line_v, line_reg_flux, sigma=uncertainty*np.ones(line_reg_flux.shape),
                                            p0=[50,0,50], bounds = ([0,-70,20],[+np.inf,+70,100]), absolute_sigma=True) 
            fitstd = np.sqrt(np.diag(covariance))
            
            if fitstd[0]/fitparameters[0]+fitstd[2]/fitparameters[2] > 0.6 or fitstd[1] > 30: # reject the fit if relative uncertainties on average larger than 0.3, or if uncertainty on mean is larger than 30 km/s
                if not self.mute:
                    print(f'Fit for {self.transition} rejected because of large uncertainties. {fitparameters} {fitstd}')
                fitparameters = (0,0,0)
                fitstd = (0,0,0)
            else:
                if not self.mute:
                    print(f'Fit accepted for {self.transition}')
                    print(f', '.join([str(word) + " = " + '{:.2E}'.format(param) + " +/- " + '{:.2E}'.format(std) for word,param,std in zip(['C', 'mu', 'sigma'],fitparameters,fitstd)]))
        except RuntimeError: 
            fitparameters = (0,0,0)
            fitstd = (0,0,0)

        # find fit flux and uncertainty
        fit_v = np.linspace(-self.fitlinewidth, self.fitlinewidth, num_interpolated_points)
        fit_flux = self.Gauss(fit_v, *fitparameters)
        uncertainty_gauss = self.GaussUncertainty(fit_v, fit_flux, *fitparameters, *fitstd) # this is the uncertainty on each channel of the gaussian

        if not self.muteplots:
            # plot the fit, save it
            plt.title(f'{self.transition} at {self.centers[self.transition]:.3f} micron')
            plt.step(line_v,line_reg_flux, label='data', where='mid')
            plt.plot(fit_v, fit_flux, '-', label='fit')
            plt.fill_between(fit_v, fit_flux + uncertainty_gauss, fit_flux - uncertainty_gauss, alpha=0.5, label='1$\sigma$', color='grey')
            plt.legend()
            plt.savefig(f"{self.exdir}/figures/fit/{self.position}/{self.transition}.png")
            plt.clf()

        blueshift = fitparameters[1] # km/s
        sigma = fitparameters[2] # km/s
        return fit_v, fit_flux, uncertainty_gauss, blueshift, sigma
    
    @staticmethod
    def Gauss(X, C, mu, sigma):
        return C*np.exp(-(X-mu)**2/(2*sigma**2))

    def IntegrateLine(self, wavelengths, flux, uncertainty_flux):
        ''' Integrate line flux. 
            Assumes the Gaussian is used; no window for the line is specified
            Assumes units are already given to flux and wavelength arrays.'''
        
        # convert to Spectrum1D object (which needs NDUncertainty object for uncertainties)
        uncertainty_flux_obj = StdDevUncertainty(uncertainty_flux) #if np.sum(~np.isnan(uncertainty_flux)) >0 else None # if uncertainty is all NaN, set to None
        spectrum_obj = Spectrum1D(flux=flux, spectral_axis=wavelengths, uncertainty = uncertainty_flux_obj)
        int_flux = line_flux(spectrum_obj)

        return int_flux, int_flux.uncertainty
    
    @CatchFileNotFoundError
    def FindSpectrumUncertainty_easy(self, velocities, flux):
        ''' Find the uncertainty in the flux density for each line by taking the standard deviation of the flux in a region around the line.
            Consider region between +- 300 to +- 1000 km/s around the line. 
            Velocities, flux must be velocities and flux of region around the line.'''
        window_width = self.uncertaintywindow_width 

        flux_region = DataHandling.WindowRegion(velocities, flux,window_width=self.fitlinewidth, exclude=True) # exclude the line itself
        flux_region = DataHandling.WindowRegion(flux_region[0], flux_region[1], window_width=window_width, exclude=False) # include 1000 km/s around the line

        flux_uncertainty = np.std(flux_region[1]) 

        if not self.muteplots:
            plt.title(f'Region selected for np.std; std is {flux_uncertainty/np.max(flux):.1f} of max')
            plt.plot(velocities, flux)
            plt.axvspan(-window_width,-self.fitlinewidth,color='grey',alpha=0.5)
            plt.axvspan(self.fitlinewidth,window_width,color='grey',alpha=0.5)
            plt.savefig(f'{self.exdir}/figures/std/{self.position}/{self.transition}.png')
            #plt.show()
            plt.clf()

        return flux_uncertainty
    
    def slope(self, x, a, b):
        return a*x + b

    @CatchFileNotFoundError
    def FindUncertainty_bycontinuum(self, wavelengths, flux, continuum_bounds_line):
        ''' Find the uncertainty in the flux density for each line by taking the standard deviation of the flux in a region that clearly has little absorption.
            Define the relevant regions by hand (in wavelengths)! Continuum_bounds is a list of the start and end of the regions.
            Wavelengths, flux must be wavelengths and flux of whole spectrum (at least including the continuum region). '''
        
        # windowregion needs a center and width of the region, so convert continuum wavelengths (which are the start and end of the region) to center and width
        continuum_width = ( continuum_bounds_line[1] - continuum_bounds_line[0] ) /2 # width of the region
        continuum_center = ( continuum_bounds_line[1] + continuum_bounds_line[0] ) /2 # center of the region

        # extract continuum region, fit a line to remove slope
        wvl_region, flux_region, window = DataHandling.WindowRegion(wavelengths, flux, window_width=continuum_width, exclude=False, center=continuum_center) # extract continuum fluxes
        popt, pcov = curve_fit(self.slope, wvl_region, flux_region)
        flux_region -= self.slope(wvl_region, *popt)

        flux_uncertainty = np.std(flux_region)

        if not self.muteplots:
            plt.title(f'Region selected for np.std; std is {flux_uncertainty/np.max(flux):.1f} of max')
            plt.step(wvl_region, flux_region,where='mid')
            plt.savefig(f'{self.exdir}/figures/std/{self.position}/continuum_{self.transition}.png')
            #plt.show()
            plt.clf()

        return flux_uncertainty
    
    def GaussUncertainty(self, velocities, flux, C_fit, mu_fit, sigma_fit, C_std, mu_std, sigma_std):
        ''' Calculate the uncertainty of the Gaussian fit flux density given uncertainties in C, mu and sigma. '''
        exp_term = np.exp( -(velocities-mu_fit)**2 / (2*sigma_fit**2) )

        sigma_c_term = exp_term * C_std
        sigma_mu_term = ( C_fit * ((velocities-mu_fit)/sigma_fit**2) * exp_term ) * mu_std
        sigma_sigma_term = ( C_fit * -(velocities - mu_fit)**2 / sigma_fit**3 * exp_term ) * sigma_std
        flux_uncertainty = np.sqrt(sigma_c_term**2 + sigma_mu_term**2 + sigma_sigma_term**2)

        return flux_uncertainty # dependent on velocity, so is an array
    

    @CatchFileNotFoundError
    # @profile
    def GetIntegratedFlux(self, uncertainty_method='easy', wavelengths:np.ndarray=None, flux:np.ndarray=None) -> tuple[dict, dict, dict, dict]:
        ''' Finds the integrated flux for each spectral line as specified by centers by fitting a Gaussian to the line.
            uncertainty_method: easy = find the uncertainty in the flux by taking the standard deviation of the flux in a region around the line
            wavelengths, flux: if no specfilename is given, the wavelength and flux of the spectrum must be specified
                
            Returns:    integrated_fluxes (integrated fluxes of the lines in centers dict)
                        integrated_fluxes_unc (uncertainties on the integrated fluxes of the lines in centers dict)
                        centers_valid  (the centers dictionary without the lines that failed to fit)
        '''

        integrated_fluxes =  {} ; integrated_fluxes_unc = {}
        blueshifts = {} ; sigmas = {}
        self.centers_valid = self.centers.copy() # save the centers that we are able to fit given the data

        if self.specfilename is not None:
            print(f'Reading spectrum from {self.specfilename}')	
            wavelengths,flux = self.ReadData()
        elif wavelengths is None or flux is None:
            raise ValueError('If no specfilename is given, wavelengths and flux must be specified')
        
        if self.A_k is not None:
            flux = self.ExtinctionCorrection(wavelengths, flux) # correct for extinction

        for transition in self.centers.keys():
            self.transition = transition # to pass to other functions

            if self.centers[transition] < wavelengths.min() or self.centers[transition] > wavelengths.max(): # if line is out of range, move to next element in loop
                del self.centers_valid[transition]
                # print(f'Line {transition} out of range, skipping and deleting from centers dictionary')
                continue

            #############################################
            ### Continuum subtraction and uncertainty ###
            #############################################
        
            # select a region of the spectrum, and convert to velocities around the center of the line
            velocities = DataHandling.VConvert(wavelengths, self.centers[transition]) # velocity conversion helps select the line region
            domain = np.abs(velocities) < self.regionwidth 
            region_v = velocities[domain] ; region_flux = flux[domain]

            # plot the line and its region; visually inspect if the line is there
            if not self.muteplots:
                self.PlotLine(region_v,region_flux)
            
            # continuum subtract
            continuumflux = self.ContinuumSubtract(region_v, region_flux)
            if continuumflux is None: # if continuum subtraction fails (None is returned), move to next element in loop
                del self.centers_valid[transition]
                # print(f'Continuum fit for {transition} failed, skipping and deleting from centers dictionary')
                continue

            region_flux -= continuumflux

            # find uncertainty on the flux in the spectrum; passed to the Gaussian fit later
            if uncertainty_method == 'easy':
                uncertainty_flux = self.FindSpectrumUncertainty_easy(region_v, region_flux) # this is unique per line (SNR changes with wavelength)
            elif uncertainty_method == 'bycontinuum':
                uncertainty_flux = self.FindUncertainty_bycontinuum(wavelengths, flux, self.continuum_bounds[transition]) # this is unique per line (SNR changes with wavelength)
            else:
                raise ValueError('uncertainty_method must be easy or bycontinuum')

            if not self.muteplots:
                plt.title(f"Continuum subtracted {transition}")
                plt.plot(region_v, region_flux)
                plt.errorbar(region_v, region_flux, yerr=uncertainty_flux, color='k', alpha=0.5)
                plt.xlabel('Velocity (km/s)')
                plt.ylabel('Flux (mJy)')
                plt.savefig(f"{self.exdir}/figures/continuumsubtracted/{self.position}/{transition}.png")
                plt.clf()
                #plt.show()
            
            ########################################
            ### Gaussian fit and integrated flux ###
            ########################################

            # select the line
            line_v, line_reg_flux = DataHandling.WindowRegion(region_v, region_flux,
                                                window_width=self.fitlinewidth, exclude=False)[:-1]
            
            if np.sum(np.isnan(region_flux)) > 0.2*len(region_flux): # if more than 20% of the region is NaN, move to next element in loop
                del self.centers_valid[transition]
                print(f'Too many NaNs in region, skipping {transition} and deleting from centers dictionary')
                continue
            
            fit_v, fit_flux, uncertainty_gauss, blueshift, sigma = self.PerformFit(line_v, line_reg_flux, uncertainty_flux)
            
            # astropy units conversion cannot handle Jy * um to erg / s / cm2 despite equivalencies
            # so do it manually beforehand.
            line_lambda = self.LambdaConvert(fit_v,self.centers[transition])*u.um
            line_lambdaflux = (fit_flux*u.mJy).to(u.erg / u.s / u.cm**2 / u.um,u.spectral_density(self.centers[transition]*u.um))
            line_lambdaflux_unc = (uncertainty_gauss*u.mJy).to(u.erg / u.s / u.cm**2 / u.um,u.spectral_density(self.centers[transition]*u.um)) 

            # add flux and its uncertainty to dict
            integrated_flux, integrated_flux_unc = self.IntegrateLine(line_lambda, line_lambdaflux, uncertainty_flux=line_lambdaflux_unc)
            integrated_fluxes[transition] = integrated_flux
            integrated_fluxes_unc[transition] = integrated_flux_unc
            blueshifts[transition] = blueshift
            sigmas[transition] = sigma

        return integrated_fluxes, integrated_fluxes_unc, blueshifts, sigmas
    