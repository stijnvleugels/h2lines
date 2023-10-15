import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass, field
import os
from specutils import Spectrum1D
from specutils.fitting import fit_generic_continuum
from specutils.analysis import line_flux
import astropy.units as u
from scipy.optimize import curve_fit

# the dataclass decorator allows you to initialize the class with the default values
@dataclass
class DataHandling:
    filename: str = 'HH26.dat'
    regionwidth: int = 5000                                         # the region around the line to consider for continuum
    fitlinewidth: int = 300                                         # the width around the line to consider for fitting                      
    centers: dict = field(default_factory= lambda: {                # dict is mutable, so use lambda to create a new dict
                     '(0,0) S(8)':5.05303,'(0,0) S(7)':5.51116,
                     '(0,0) S(6)':6.10856,'(0,0) S(5)':6.90952,
                     '(0,0) S(4)':8.02505,'(0,0) S(3)':9.66491,
                     '(0,0) S(2)':12.27861,'(0,0) S(1)':17.03483,
                     '(0,0) S(0)':28.21883} )                       # line centers in microns
    cwd: str = os.getcwd()                                          # current working directory

        
    def ReadData(self):
        ''' Read .dat file; column 0 wavelengths, column 1 flux '''
        data = np.genfromtxt(self.filename)
        wavelengths = data[:,0] # micron
        flux = data[:,1]        # mJy
        flux[flux==0] = np.NaN  # set 0 values to NaN
        return wavelengths,flux
    
    #############################################
    ## Windowing and spectral axis conversions ##
    #############################################
    # these are general functions so static methods are used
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

    def PlotLine(self, v, flux):
        ''' Visually inspect if the line is there '''
        plt.title(self.transition)
        plt.plot(v,flux)
        plt.xlabel('Velocity (km/s)')
        plt.ylabel('Flux (mJy)')
        plt.axvline(0,color='k',alpha=0.7)
        plt.savefig(f"{self.cwd}/figures/original/{self.transition}.png")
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

    def ContinuumSubtract(self, v, flux, pctile=60, num_windows=10):
        ''' Continuum subtraction routine '''

        pctile = pctile # points must have a value higher than this percentile in the window to be considered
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
                continuum_level = np.percentile(flux_window,pctile)
                continuum_channels = flux_window > continuum_level

                # add the continuum channels as True to the boolean array
                end += len(continuum_channels) # end index of the window
                window_channels[begin:end] = continuum_channels
                begin += len(continuum_channels) # begin index of the next window

        # ACTUALLY FITCONTINUUM TAKES WAVELENGTHS AS INPUT, NOT VELOCITIES!!!!!!!!!!! LAMBDACONVERT
        continuumflux = DataHandling.FitContinuum(excline_v[window_channels],excline_flux[window_channels],v)
        
        # plot with spectrum
        f, ax = plt.subplots()
        ax.plot(v,continuumflux)
        ax.plot(v,flux,alpha=0.5)
        ax.set_xlabel('Velocity (km/s)')
        ax.set_ylabel('Flux (mJy)')
        ax.set_title(f"Continuum fit {self.transition}")
        plt.savefig(f"{self.cwd}/figures/continuumfit/{self.transition}.png")
        plt.clf()
        
        return continuumflux.value
    
    @staticmethod
    def Gauss(X, C, mu, sigma):
        return C*np.exp(-(X-mu)**2/(2*sigma**2))

    def IntegrateLine(self, wavelengths, flux):
        ''' Integrate line flux. 
            Assumes the Gaussian is used; no window for the line is specified
            Assumes units are already given to flux and wavelength arrays.'''
        
        # convert to Spectrum1D object
        spectrum_obj = Spectrum1D(flux=flux, spectral_axis=wavelengths)
        int_flux = line_flux(spectrum_obj)
        return int_flux
    
    def GetIntegratedFlux(self):
        wavelengths,flux = self.ReadData()
        integrated_fluxes =  {}

        for transition in self.centers.keys():
            self.transition = transition # to pass to other functions

            print(f"Working on transition {transition}...........")
            # select a region of the spectrum, and convert to velocities around the center of the line
            velocities = DataHandling.VConvert(wavelengths,self.centers[transition]) #velocity conversion helps select the line region
            domain = np.abs(velocities) < self.regionwidth 
            velocities_region = velocities[domain] ; flux_region = flux[domain]
            
            # plot the line and its region
            self.PlotLine(velocities_region,flux_region)
            
            # continuum subtract
            continuumflux = self.ContinuumSubtract(velocities_region,flux_region)
            flux_region -= continuumflux

            plt.title(f"Continuum subtracted {transition}")
            plt.plot(velocities_region, flux_region)
            plt.xlabel('Velocity (km/s)')
            plt.ylabel('Flux (mJy)')
            plt.savefig(f"{self.cwd}/figures/continuumsubtracted/{transition}.png")
            #plt.show()
            plt.clf()


            ########################################
            ### Gaussian fit and integrated flux ###
            ########################################
            # I SHOULD SPLIT THIS UP IN TWO FUNCTIONS

            # select the line
            line_v, line_reg_flux = DataHandling.WindowRegion(velocities_region,flux_region,
                                                window_width=self.fitlinewidth,exclude=False)[:-1]
            
            # p0 is initial guesses, bounds has boundaries for [mutliplication constant, mean, sigma] (in order)
            try:
                parameters, covariance = curve_fit(self.Gauss, line_v, line_reg_flux,
                                                p0=[50,0,50], bounds = ([0,-300,20],[+np.inf,+300,80]))
                C_fit, mu_fit, sigma_fit = parameters
                C_std, mu_std, sigma_std = np.sqrt(np.diag(covariance))
                if C_std+mu_std+sigma_std > 100: # reject the fit if uncertainties too high; still need to choose an appropriate bound!
                    C_fit, mu_fit, sigma_fit = (0,0,0)
                
            except RuntimeError: # fit was unsuccesful
                C_fit, mu_fit, sigma_fit = (0,0,0)

            fit_v = np.linspace(-self.fitlinewidth,self.fitlinewidth,500)
            fit_flux = self.Gauss(fit_v, C_fit, mu_fit, sigma_fit)
            
            # plot the fit, save it
            plt.step(line_v,line_reg_flux, label='data')
            plt.plot(fit_v, fit_flux, '-', label='fit')
            plt.legend()
            plt.savefig(f"{self.cwd}/figures/fit/{transition}.png")
            plt.clf()
            
            # astropy units conversion cannot handle Jy * um to erg / s / cm2 despite equivalencies
            # so do it manually beforehand.
            line_lambda = self.LambdaConvert(fit_v,self.centers[transition])*u.um
            line_lambdaflux = (fit_flux*u.mJy).to(u.erg / u.s / u.cm**2 / u.um,u.spectral_density(self.centers[transition]*u.um))
            integrated_fluxes[transition] = self.IntegrateLine(line_lambda,line_lambdaflux) # add flux to dict

            # steps to add:
            #     - error on the flux (find continuum region, take std)
            #     - use covariance to accept or reject fit

        return integrated_fluxes
    