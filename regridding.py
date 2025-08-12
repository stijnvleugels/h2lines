''' 
This file contains code to loop over pixels to create 2D maps of integrated flux, redshift, etc. in the Maps class.
The Regridding class can be used to regrid the maps to the lowest resolution channel, and produce a 2D temperature map.
'''

import os
import glob
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt
from numpy import mean, ndarray
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import curve_fit
from scipy.signal import convolve2d

import cubehandler as ch
import rotationdiagram as rd
import astropy.units as u
import handler1d as dh1d
from decorators import CatchFileNotFoundError
from tqdm import tqdm

from astropy.modeling.models import Gaussian2D
from astropy.convolution import Gaussian2DKernel
from astropy.coordinates import SkyCoord

class Maps:
    ''' Class to produce line intensity maps, blueshift maps etc.
        - filenames: list of filenames of the channel data (e.g., ch1-long, ch1-short etc. for MIRI MRS)
        - linecenters: dict of transitions to use for the rotation diagram and their linecenters
    '''

    def __init__(self, filenames, linecenters:dict) -> None:
        self.filenames = filenames
        self.linecenters = linecenters

    def get_channel_data(self, linecenter:float) -> tuple:
        ''' Get the data of the channel that contains the linecenter '''

        wav = 0 ; channel = 1
        while linecenter > np.max(wav):
            wav, spec, he = ch.CubeHandler.read_channel(self.filenames[channel-1])
            channel += 1
        return wav, spec, he

    def get_coordinates(self, he) -> tuple:
        ''' Get the coordinates of the channel that contains the linecenter '''

        world_coords = ch.CubeHandler.get_coordinates(he)
        ra, dec = world_coords[0], world_coords[1]
        return ra, dec

    def get_linemap(self, transition:str, linecenter:float, source:str, muteplots:bool) -> tuple:
        ''' Get a map for a given linecenter (transition) - returning linefluxes, linefluxes_unc, blueshifts, sigmas and the coordinates of the map. '''
        wav, spec, he = self.get_channel_data(linecenter)
        ra, dec = self.get_coordinates(he)
        coordinates = {'ra': ra, 'dec': dec}

        datahandler_hh26_miri_perline = dh1d.DataHandling(centers={transition:linecenter},
                                                          position='', muteplots=muteplots, source=source)
        # TODO:
        #   - this is more efficiently done with xarray because it lets me save the data in one array with labels?
        linefluxes = np.zeros_like(spec[0,:,:])
        linefluxes_unc = np.zeros_like(spec[0,:,:])
        blueshifts = np.zeros_like(spec[0,:,:])
        sigmas = np.zeros_like(spec[0,:,:])

        for xpixel in range(spec.shape[1]):
                for ypixel in range(spec.shape[2]):
                    if np.sum(spec[:,xpixel,ypixel] == 0) / len(wav) > 0.3: # if more than 30% of the spectrum is 0, skip
                        linefluxes[xpixel, ypixel] = 0
                        linefluxes_unc[xpixel, ypixel] = 0
                        blueshifts[xpixel, ypixel] = np.nan
                        continue
                    datahandler_hh26_miri_perline.position = str(xpixel)+','+str(ypixel) # adjust name to save plots
                    int_fluxes, int_flux_unc, blueshift, sigma = datahandler_hh26_miri_perline.run_get_integrated_flux(uncertainty_method='easy',
                                                                                        wavelengths=wav,
                                                                                        flux=spec[:,xpixel,ypixel])
                    if int_fluxes != {}: # if a line was detected
                        linefluxes[xpixel, ypixel] = int_fluxes[transition].value ; linefluxes_unc[xpixel, ypixel] = int_flux_unc[transition].value
                        blueshifts[xpixel, ypixel] = blueshift[transition] ; sigmas[xpixel, ypixel] = sigma[transition]
        blueshifts[blueshifts == 0] = np.nan # store blueshift 0s as NaNs because values around 0 are plausible for this quantity
        return linefluxes, linefluxes_unc, blueshifts, sigmas, coordinates
    
    def get_T_N_map(self, linefluxes_dict:dict, linefluxes_unc_dict:dict, linecenters:dict, savestr:str, lines_minimum:int=3, pixelsize=None) -> tuple[np.ndarray, np.ndarray]:
        ''' Create temperature and column density map given dict of transitions to use and their lineflux (and uncertainty) maps.
            lines_minimum sets the minimum number of lines required to fit a rotationdiagram - else, return 0. '''

        intensity_map_shape = list(linefluxes_dict.values())[0].shape

        fit_Ts = np.zeros(intensity_map_shape)
        fit_Ns = np.zeros(intensity_map_shape)

        for xpixel in range(intensity_map_shape[0]):
            for ypixel in range(intensity_map_shape[1]):

                plots = False
                pixel = rd.RotationDiagram(position=str(xpixel)+','+str(ypixel), plots=plots)

                # create temporary dictionaries to store transitions detected in this pixel
                intensity_dict = {}
                intensity_unc_dict = {}
                centers_dict = {}

                for transition, intensity_map in linefluxes_dict.items():
                        if transition not in linecenters.keys():
                            continue # skip transitions that are not in the list
                            
                        if intensity_map[xpixel, ypixel] > 0: # a line was detected
                            intensity_dict[transition] = intensity_map[xpixel, ypixel] * u.erg / u.s / u.cm**2 
                            intensity_unc_dict[transition] =  linefluxes_unc_dict[transition][xpixel, ypixel] * u.erg / u.s / u.cm**2 
                            centers_dict[transition] = linecenters[transition]

                if len(intensity_dict) < lines_minimum: # require at least x lines to fit a rotation diagram
                    continue 

                fitparameters, fitstd, N_total, N_total_unc = pixel.fit_rotationdiagram(centers_dict, 
                                                                                        intensity_dict, 
                                                                                        intensity_unc_dict,
                                                                                        savestr=savestr,
                                                                                        pixelsize=pixelsize,
                                                                                        OPR=False
                                                                                        )

                fit_Ts[xpixel, ypixel] = fitparameters[1]
                fit_Ns[xpixel, ypixel] = N_total

        return fit_Ts, fit_Ns
    
    def looptransitions_maps(self, source:str, muteplots:bool=True) -> tuple:
        ''' Get maps for each transition; returns dict of maps for each of linefluxes, linefluxes_unc, blueshifts, sigmas, coordinates (dict w/ the transitions as keys)'''

        linefluxes = {}
        linefluxes_unc = {}
        blueshifts = {}
        sigmas = {}
        coordinates = {}

        print('Calculating line intensity maps...')
        for transition, linecenter in tqdm(self.linecenters.items()):
            linefluxes[transition], linefluxes_unc[transition], blueshifts[transition], sigmas[transition], coordinates[transition] = self.get_linemap(transition, linecenter, source, muteplots)

        return linefluxes, linefluxes_unc, blueshifts, sigmas, coordinates
    
    def looptransitions_channeldata(self) -> dict:
        ''' Get the channel data (wavelength array, header, spectrum cube) for each transition '''

        wav_spec_he = {} 
        for transition, linecenter in self.linecenters.items():
            wav_spec_he[transition] = self.get_channel_data(linecenter)

        return wav_spec_he
    
    @staticmethod
    def plot_map(fig:plt.Figure, ax:plt.Axes, 
                 coordinates:dict, map:np.ndarray,
                 empty_nans:bool=True, **kwargs) -> tuple[plt.Figure, plt.Axes]:
        ''' Plot a map with coordinates and a map array.
            coordinates: {'ra': ra, 'dec': dec}, where ra and dec are defined for each pixel
            empty_nans: if True, set 0 values to NaNs
            kwargs: keyword arguments for the pcolormesh function and the colorbar function;
            kwargs are passed to the pcolormesh function, 
            ['label'] in kwargs is passed to the colorbar function as label
        '''

        ra = coordinates['ra'][0,:]
        dec = coordinates['dec'][:,0] 
        if empty_nans:
            map[map == 0] = np.nan # set 0 values to NaNs

        im = ax.pcolormesh(ra, dec, map, **kwargs)
        fig.colorbar(im, ax=ax, label=kwargs['label'])           
        ax.set_xlabel('RA')
        ax.set_ylabel('DEC')

        return fig, ax


class Regridding(Maps):

    def __init__(self, 
                 filenames, 
                 linecenters:dict, 
                 kernel_method:str='sumfluxes', 
                 kernel_width:int=10,
                 intp_method:str='linear',
                 map_to_regrid:list=['linefluxes','linefluxes_unc'],
                 source:str=None
        ) -> None:
        ''' linecenters: dict of transitions to use for the rotation diagram and their linecenters
            Kernel method: determines how kernel is found, currently only 'sumfluxes' is implemented.
            Kernel width: the half width of the kernel in pixels.
            Intp_method is the interpolation method for regridding, e.g. 'linear', 'nearest', 'cubic'.
            Map_to_regrid is a list of maps to regrid, e.g. ['linefluxes', 'linefluxes_unc'].
        '''
        
        super().__init__(filenames, linecenters) # inherit from Maps class
        self.wav_spec_he = super().looptransitions_channeldata() # get the channel data for each transition
        self.kernel_method = kernel_method
        self.kernel_width = kernel_width
        self.intp_method = intp_method # interpolation method for regridding
        self.map_to_regrid = map_to_regrid
        self.source = source

        self.figuredir = 'C:/Users/stijn/Documents/jaar 2/MRP_extras/figures/regridding/'
        
    
    def produce_maps(self) -> None:
        ''' Produce the line intensity (and uncertainty) maps, blueshift maps and sigma maps.
            This is a slow process so we save the maps as attributes of the class 
        '''
        print('Producing maps...')
        
        linefluxes, linefluxes_unc, blueshifts, sigmas, coordinates = super().looptransitions_maps(self.source)
        # store the maps in a dictionary
        self.dict_maps = { 'linefluxes': linefluxes, 
                           'linefluxes_unc': linefluxes_unc, 
                           'blueshifts': blueshifts, 
                           'sigmas': sigmas,
                           'coordinates': coordinates}
        
    def load_maps(self, source:str, maps:list[str]) -> None:
        ''' Load the maps from a .npz file, store as attributes of the class. This prevents having to recalculate the maps every time with produce_maps().
            `source`: the source name
            `maps`: a list of maps to load, e.g. ['linefluxes', 'linefluxes_unc']
        '''
        print('Loading maps...')
        self.dict_maps = { map_name: {} for map_name in maps }
        self.dict_maps['coordinates'] = {}

        for property in maps:
            filename = os.getcwd()+f'/stored_maps/{source}_{property}.npz'
            if not os.path.isfile(filename):
                raise FileNotFoundError(f'No stored maps with property {property} found for {source}. Run produce_maps() first, or check the spelling of the property.')
            property_npz = np.load(filename, allow_pickle=True)
            for transition, map in property_npz.items():
                if transition not in self.linecenters.keys():
                    continue # skip transitions that are not in the specified list
                self.dict_maps[property][transition] = map

        # load coordinates
        coords_npz = np.load(os.getcwd()+f'/stored_maps/{source}_coordinates.npz', allow_pickle=True)
        for transition, map in coords_npz.items():
            if transition not in self.linecenters.keys():
                continue
            self.dict_maps['coordinates'][transition] = map

    @staticmethod
    def Gauss2D( xy, amp, x0, y0, sigma_x, sigma_y):
        ''' 2D Gaussian function; calls on astropy.modeling.models.Gaussian2D.evaluate().
            xy: tuple of x and y coordinates 
            Returns the 2D Gaussian evaluated at the given coordinates, as a 1D array so it can be used in curve_fit. 
        '''
        x, y = xy
        # ravel because curve_fit expects 1D arrays
        return Gaussian2D.evaluate(x.ravel(), y.ravel(), amp, x0, y0, sigma_x, sigma_y, theta=0).ravel()
    
    def fit_gaussian(self, x, y, psf, initial_guess:tuple) -> tuple:
        ''' Fit a 2D Gaussian to the data '''
        # ravel the data because curve_fit expects 1D arrays in data. Force all parameters to be positive.
        popt, pcov = curve_fit(Regridding.Gauss2D, (x, y), psf.ravel(), p0=initial_guess, bounds=([0, 0, 0, 0, 0], [np.inf, np.inf, np.inf, np.inf, np.inf]))
        return popt, pcov

    def crop_psf(self, psf:np.ndarray) -> np.ndarray:
        ''' Crop the PSF around the peak pixel with a width of 2*kernel_width pixels '''

        peakpixel = np.unravel_index(np.argmax(psf), psf.shape) # find the peak pixel of the kernel
        psf_cropped = psf[peakpixel[0]-self.kernel_width:peakpixel[0]+self.kernel_width+1, 
                                peakpixel[1]-self.kernel_width:peakpixel[1]+self.kernel_width+1
                                ] # draw a square around the peak pixel
        return psf_cropped

    def get_gauss_psf_width(self, transition:str) -> tuple[np.ndarray, np.ndarray]:
        ''' Get gaussian kernel width for a given transition. Used later to find the necessary kernel width to go between two channels.
            sigma_x and sigma_y have units of arcsec.
        '''
        _, spec, he = self.wav_spec_he[transition]
        pixelsize = he['CDELT2']*3600 # arcsec/pixel
        psf = np.nansum(spec, axis=0) # sum over the wavelength axis

        # get sigma_x, sigma_y from psf by fitting a 2D Gaussian
        y, x = np.mgrid[:psf.shape[0], :psf.shape[1]]
        y = y*pixelsize 
        x = x*pixelsize # convert to arcsec

        # p0 is (amp, x0, y0, sigma_x, sigma_y)
        popt, pcov = self.fit_gaussian(x, y, psf, initial_guess=(np.max(psf), psf.shape[0]/2 *pixelsize, psf.shape[1]/2*pixelsize, 10*pixelsize, 10*pixelsize))
        sigma_x, sigma_y = popt[3], popt[4]

        return sigma_x, sigma_y
    
    def get_gauss_conv_kernel(self, transition:str):
        ''' Get the gaussian kernel for regridding from the 2D Gaussian fit to the PSF. 
            Kernel has units of pixels; automatically converts sigma_x and sigma_y (in arcsec) to pixels.
        '''
        sigma_x, sigma_y = self.get_gauss_psf_width(transition)
        pixelsize = self.wav_spec_he[transition][2]['CDELT2']*3600 # arcsec/pixel
        if self.sigma_x_lowest is None: # if the lowest resolution channel has not been found yet
            raise ValueError('Lowest resolution channel not found yet. Run get_lowres_properties() first.')

        sigma_kernel_x = np.sqrt(self.sigma_x_lowest**2 - sigma_x**2) # width of the kernel in x direction
        sigma_kernel_y = np.sqrt(self.sigma_y_lowest**2 - sigma_y**2) # width of the kernel in y direction

        # sigma has units of arcsec, so we need to convert to pixels
        sigma_kernel_x /= pixelsize
        sigma_kernel_y /= pixelsize
        try:
            kernel = Gaussian2DKernel(x_stddev=sigma_kernel_x, y_stddev=sigma_kernel_y, 
                                      x_size=2*self.kernel_width+1, y_size=2*self.kernel_width+1)
        except ValueError: # if the kernel width is too small, raise an error
            print(sigma_x, sigma_y, 'sigma_x, sigma_y for transition', transition)
            print(self.sigma_x_lowest, self.sigma_y_lowest, 'sigma_x_lowest, sigma_y_lowest')
            raise ValueError(f'Kernel width too small for transition {transition}.')
        
        return kernel
      
    def get_sumflux_kernel(self, transition:str) -> tuple[np.ndarray, np.ndarray]:
        ''' Get the kernel for regridding from the sum of all flux in the channel, normalised.
            Does not convert for pixel size differences; clearly the wrong approach.
        '''

        spec = self.wav_spec_he[transition][1]
        psf = np.nansum(spec, axis=0) # sum over the wavelength axis
        
        psf /= np.nansum(psf) # normalise kernel such that the sum is 1
        psf[np.isnan(psf)] = 0 # set NaNs to 0; convolution does not work with NaNs

        # crop the kernel around the peak pixel, so that the center pixel of the convolution is the same location as before convolution
        psf_cropped = self.crop_psf(psf)
        
        return psf, psf_cropped

    def get_lowres_properties(self) -> None:
        ''' Find the lowest resolution channel with line detections and return its ra, dec and kernel '''
        prev_res = 0
        
        # save reference grid with lowest resolution but still a line detection
        # loop assumes we decrease in resolution with each step (i.e. linecenter wavelengths are ordered)
        for transition in self.linecenters.keys():
            header = self.wav_spec_he[transition][2]
            lineflux = self.dict_maps['linefluxes'][transition]
            
            if np.sum(lineflux == 0)/lineflux.size > 0.95: # line is not (well) detected in this channel
                continue
            
            # the grid
            world_coords = ch.CubeHandler.get_coordinates(header)
            ra_lowres, dec_lowres = world_coords[0], world_coords[1]

            if prev_res > header['CDELT2']:
                raise ValueError('The headers (and therefore the linecenters dict) are not ordered in decreasing resolution.')
            prev_res = header['CDELT2']

        lowest_res_transitions = [] # list of transitions in the lowest resolution channel
        for transition in self.linecenters.keys():
            header = self.wav_spec_he[transition][2]
            if header['CDELT2'] == prev_res: # since it is read from the header, should be exactly equal
                lowest_res_transitions.append(transition)
        self.lowest_res_transitions = lowest_res_transitions
        self.ra_lowres = ra_lowres
        self.dec_lowres = dec_lowres

        # store psf width of the lowest resolution channel; needed to calculate kernel width for other channels
        sigma_x_lowest, sigma_y_lowest = self.get_gauss_psf_width(self.lowest_res_transitions[0]) 
        self.sigma_x_lowest = sigma_x_lowest
        self.sigma_y_lowest = sigma_y_lowest
        self.FWHM = 2*np.sqrt(2*np.log(2))*np.max([sigma_x_lowest, sigma_y_lowest]) # FWHM of the kernel in arcsec; fwhm=2*sqrt(2*ln(2))*sigma for a Gaussian. Assumes it's circular.
        print('Set FHWM to', self.FWHM, 'arcsec for transition')
        
        print(f'Lowest resolution channel found with resolution {header["CDELT2"]*3600:.3f} arcsec/pixel. {lowest_res_transitions} are in the reference channel.')

    @CatchFileNotFoundError
    def convolve_img(self) -> None:
        ''' Convolve the property maps to the lowest resolution channel, assuming PSFs are Gaussian.
            Automatically finds the lowest resolution channel with line detections and uses this as the reference channel.
            Does not convolve the lowest resolution channel, as this is the reference channel.
        '''

        self.get_lowres_properties() # get the reference grid and kernel
        convolved_maps = {}
        for map in self.map_to_regrid:
            property_conv = {}
            for transition, property in self.dict_maps[map].items():
                property[np.isnan(property)] = 0 # set NaNs to 0; convolution does not work with NaNs
                if transition in self.lowest_res_transitions: # if the transition is the lowest resolution, do not convolve
                    convolved = property
                else:
                    kernel = self.get_gauss_conv_kernel(transition)
                    convolved = convolve2d(property, kernel, mode='same') # convolve with cropped kernel
                property_conv[transition] = convolved
            convolved_maps[map] = property_conv

        self.convolved_maps = convolved_maps

    def regrid(self) -> dict:
        ''' Regrid the convolved property map to the lowest resolution channel '''

        if not hasattr(self, 'convolved_maps'): # if maps were not convolved yet, raise error
            raise ValueError('No convolved maps found. Run convolve_img() first.')
        
        all_regridded_maps = {}
        print('Regridding convolved maps...')
        for mapname, convolved_map in self.convolved_maps.items():
            regridded_dict = {}
            
            for transition, property_conv in convolved_map.items():
                # get coordinates of original map
                _, _, he = self.wav_spec_he[transition]
                world_coords = ch.CubeHandler.get_coordinates(he)
                ra, dec = world_coords[0], world_coords[1]

                # get 1d arrays of each axis
                ra_onedim = ra[0,:]
                dec_onedim = dec[:,0]

                # interpolate to low resolution grid
                interpolator = RegularGridInterpolator((dec_onedim, ra_onedim), property_conv, method=self.intp_method, bounds_error=False, fill_value=np.nan)
                x, y = np.meshgrid(self.dec_lowres[:,0], self.ra_lowres[0,:], indexing='ij')
                regridded = interpolator((x, y))
                regridded_dict[transition] = regridded

            all_regridded_maps[mapname] = regridded_dict

        self.regridded_maps = all_regridded_maps
        return all_regridded_maps
    
    def get_relevant_pixels(self, linefluxes_dict, linefluxes_unc_dict) -> tuple[dict, dict]:
        ''' Due to smoothing post-line-detections, some pixels are not 0 anymore, but very close to 0. 
            Approximately filter out the pixels where we do not detect a line but we do have a non-zero value. 
            Either assume S(4) is line with limited spatial extent/detections (if used for the T map), or use the median of the linefluxes.
            Similarly, can adapt this to use contours of the original S(4) integrated flux map data.... there are many options.
        '''

        # take only the pixels with 
        if '(0,0) S(4)' in linefluxes_dict.keys():
            # plt.imshow(linefluxes_dict['(0,0) S(4)'])
            # plt.colorbar()
            # plt.show()
            mask_to_detections = linefluxes_dict['(0,0) S(4)'] > 0.25e-16 # 1e-16
            for transition, intensity_map in linefluxes_dict.items():
                if transition not in self.lowest_res_transitions:
                    intensity_map[~mask_to_detections] = 0
                    linefluxes_unc_dict[transition][~mask_to_detections] = 0
        else:
            for transition, intensity_map in linefluxes_dict.items():
                if transition not in self.lowest_res_transitions: # lowest res transition is not convolved
                    intensity_map[intensity_map == 0] = np.nan # make sure that non-detections are not counted for the mean
                    intensity_map[intensity_map < np.nanmedian(intensity_map)] = 0
                    linefluxes_unc_dict[transition][intensity_map == 0] = 0

        return linefluxes_dict, linefluxes_unc_dict
    
    def get_T_N_map(self, linecenters:dict,  savestr:str, lines_minimum:int=3) -> tuple[ndarray, ndarray]:
        ''' Create temperature and column density map by fitting a rotation diagram for each pixel, selecting 'relevant pixels' (if called for the first time).
            `linecenters`: dict of transitions to use for the rotation diagram and their linecenters
            `savestr`: string for savefig
            `lines_minimum`: minimum number of lines required to fit a rotationdiagram - else, return 0. 
        '''
        
        # we need to filter pixels that are background, but became non-zero after smoothing - these will lead to bad rotation diagram fits as there is no real data there.
        if not hasattr(self, 'called_get_T_N_map'): # only perform filtering on first call
            self.called_get_T_N_map = True
            linefluxes_dict, linefluxes_unc_dict = self.get_relevant_pixels(self.regridded_maps['linefluxes'], self.regridded_maps['linefluxes_unc'])
        else:
            linefluxes_dict, linefluxes_unc_dict = self.regridded_maps['linefluxes'], self.regridded_maps['linefluxes_unc']
        return super().get_T_N_map(linefluxes_dict, linefluxes_unc_dict, linecenters, savestr, lines_minimum, pixelsize=self.wav_spec_he[self.lowest_res_transitions[0]][2]['CDELT2']*3600)

    def plot_kernel(self, ax:plt.Axes, **kwargs) -> plt.Axes:
        ''' Plot the kernel used for regridding '''

        max_kernel = np.max(self.kernel)
        levels = [max_kernel/4, max_kernel/2] # contour at half the maximum and 1/4th the maximum
        contour = ax.contour(self.ra_lowres, self.dec_lowres, self.kernel, levels=levels, **kwargs)
        # ax.clabel(contour, inline=True, fontsize=10)
        contour.collections[0].set_label('kernel')

        handles, labels = ax.get_legend_handles_labels()
        handles.pop(0) # remove kernel from legend
        handles.append(plt.Line2D([], [], color=kwargs['colors'], linewidth=1)) # add it with the correct handle
        labels.append('kernel')

        return ax, handles, labels
    
    def plot_regridded(self, fig:plt.Figure, ax:plt.Axes, mapname:str, transition:str, kwarg_dict:dict) -> tuple[plt.Figure, plt.Axes]:
        ''' Plot the regridded map for a given map type (e.g. linefluxes, blueshifts) and transition;
            Calls the plot_map function from the Maps class.

            mapname: the name of the map to plot (e.g. linefluxes, blueshifts)
            transition: the transition to plot (e.g. '(0,0) S(1)')
            kwarg_dict: dictionary with keyword arguments for the pcolormesh function and the colorbar function;
            kwargs are passed to the pcolormesh function, ['label'] in kwargs is passed to the colorbar function as label.
            '''

        regridded_map = self.regridded_maps[mapname][transition]
        fig, ax = Maps.plot_map(fig, ax, {'ra': self.ra_lowres, 'dec': self.dec_lowres}, regridded_map, **kwarg_dict)

        return fig, ax

    @staticmethod
    def convert_coords(coordinates:str) -> tuple[float, float]:
        ''' Convert string coordinates of form xxhyymzzs aadbbmccs to degree coordinates '''

        from astropy.coordinates import SkyCoord
        coordinates_sky = SkyCoord(coordinates, frame='fk5')
        ra = coordinates_sky.ra.deg
        dec = coordinates_sky.dec.deg
            
        return ra, dec

    @staticmethod
    def plot_source_coords(ax:plt.Axes, **kwargs) -> plt.Axes:
        ''' Plot the source position on the regridded map (HH26 coordinates hardcoded) '''

        from astropy.coordinates import SkyCoord
        for position, coordinates in zip(['on source', 'off source'], ['5h46m03.631s -0d14m49.521s', '5h46m03.707s -0d14m48.354s']):
            ra, dec = Regridding.convert_coords(coordinates)
            ax.scatter(ra, dec, label=position, **kwargs)

        return ax


def read_stored_maps(source:str) -> tuple[dict, dict]:
    ''' Read stored maps from the stored_maps folder for [source] and return the miri and nirspec maps as dict'''

    dict_maps_miri = defaultdict(dict)
    dict_maps_nirspec = defaultdict(dict)
    dict_maps_miri[source] = defaultdict(dict)
    dict_maps_nirspec[source] = defaultdict(dict)

    # add miri maps to dict 
    for file in glob.glob(f'C:/Users/stijn/Documents/jaar 2/MRP/stored_maps/{source}*.npz'):
        property_name = file.split('_')[-1].split('.')[0]
        if property_name in ['unc','nirspec']: # skip these maps
            continue
        dict_maps_miri[source][property_name] = {}
        npzfile = np.load(file, allow_pickle=True)
        
        for key in npzfile.files:
            if property_name == 'coordinates':
                dict_maps_miri[source][property_name][key] = npzfile[key].item()
            else:
                dict_maps_miri[source][property_name][key] = npzfile[key]
                # set 0 values to nan so that bgcolor can be set to black
                dict_maps_miri[source][property_name][key][dict_maps_miri[source][property_name][key] == 0] = np.nan

    # add nirspec maps to dict
    properties = ['linefluxes', 'linefluxes_unc', 'blueshifts', 'sigmas', 'coordinates']
    for i, property in enumerate(properties):
        data = np.load(f'stored_maps/HH26_{property}_nirspec.npz', allow_pickle=True)
        for key in data.keys():
            dict_maps_nirspec[source][property] = data[key].item()

    return dict_maps_miri, dict_maps_nirspec

def source_coords_str():
    ''' Get string coordinates of source in degrees. '''
    source_coords_dict = {
    'HH26': ['5h46m03.631s -0d14m49.521s'], # on source; off source is '5h46m03.707s -0d14m48.354s'
    'IRAS': ['15h43m02.23s -34d09m07.0s'], # determined in carta, cannot find a proper knot in the image, literature mentions a bunch all over with different lines (CORINOS paper)
    'CED': ['11h06m46.31s -77d22m32.8s'], # determined in carta
    }
    return source_coords_dict

def get_source_coords(source:str) -> tuple[float,float]:
    ''' Get coordinates of source in degrees. '''
    source_coords_dict = source_coords_str()
    source_coords_wcs = source_coords_dict[source]
    skycoords_obj = SkyCoord(source_coords_wcs, frame='fk5')
    source_coords_deg = (skycoords_obj.ra.deg[0], skycoords_obj.dec.deg[0]) 

    return source_coords_deg

def get_source_pixel(source, im_coords):
    """ Get the pixel coordinates of the source in the map given the source name and the image coordinates. """
    source_coords = source_coords_str()

    dict_sources_coords = defaultdict(list)
    for i, coords in enumerate(source_coords[source]):
        coords = SkyCoord(coords, frame='fk5')
        dict_sources_coords[source].append( (coords.ra.deg, coords.dec.deg) )

    source_coords = dict_sources_coords[source][0]
    source_pixel_x = np.argmin(np.abs(im_coords[0] - source_coords[0]))
    source_pixel_y = np.argmin(np.abs(im_coords[1] - source_coords[1]))
    source_pixel = (source_pixel_x, source_pixel_y)
    return source_pixel

def get_offset(Sx_coords:np.ndarray, source:str):
    ''' Convert coordinates of map e.g. S(x) to offset from source in arcsec. '''
    source_coords = get_source_coords(source)

    Sx_ra = Sx_coords['ra'] ; Sx_dec = Sx_coords['dec']
    source_ra, source_dec = source_coords
    Sx_ra = Sx_ra - source_ra ; Sx_dec = Sx_dec - source_dec

    Sx_ra_offset = Sx_ra * np.cos(np.radians(source_dec)) * 3600
    Sx_dec_offset = Sx_dec * 3600
    return Sx_ra_offset, Sx_dec_offset

def shift_to_sys_v(blueshifts, inclination:float=0):
    ''' Shift blueshifts to systemic velocity. 
        Takes blueshifts in km/s (because this is what system_v has as units), inclination in degrees.
    '''
    # import blueshiftmanipulation as bm
    # system_v = bm.BlueShifts.get_systematic_velocity()
    system_v = 9.9 # km/s; from Dutta et al. 2022
    blueshifts -= system_v
    blueshifts /= np.sin(np.radians(inclination)) 
    return blueshifts

def map_to_var(source:str) -> tuple[dict, dict, tuple]:
    ''' Run utility functions to read the stored map data and save it in variables. 
        Utility functions get source coordinates, shift blueshift to v in the rest frame
        Return dict of MIRI and NIRSPEC maps and source coordinates in degrees. '''
    dict_maps_miri, dict_maps_nirspec = read_stored_maps(source=source)
    source_coords = get_source_coords(source)
    # for source in dict_maps_miri.keys():
    #     if source == 'HH26':
    #         for key in dict_maps_miri[source]['blueshifts'].keys():
    #             dict_maps_miri[source]['blueshifts'][key] = shift_to_sys_v(dict_maps_miri[source]['blueshifts'][key], inclination=40)
    #         for key in dict_maps_nirspec[source]['blueshifts'].keys():
    #             dict_maps_nirspec[source]['blueshifts'][key] = shift_to_sys_v(dict_maps_nirspec[source]['blueshifts'][key], inclination=40)
    return dict_maps_miri, dict_maps_nirspec, source_coords