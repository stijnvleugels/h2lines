
from astropy.io import fits
import numpy as np
import cubehandler as ch
import handler1d as dh1d
from tqdm import tqdm
from scipy.interpolate import RegularGridInterpolator
import plotly.express as px
import matplotlib.pyplot as plt
from scipy.signal import convolve2d

# np.bool = np.bool_ # fix for plotly express 

# TODO:
#   - add method to get coordinates for each map, not just one for regridding (so add to Maps class)

# class to produce line intensity maps, blueshift maps etc.
class Maps:

    def __init__(self, filenames, linecenters:dict) -> None:
        self.filenames = filenames
        self.linecenters = linecenters


    def get_channel_data(self, linecenter:float) -> tuple:
        ''' Get the data of the channel that contains the linecenter '''

        wav = 0 ; channel = 1
        while linecenter > np.max(wav):
            wav, spec, he = ch.CubeHandler.ReadChannel(self.filenames[channel-1])
            channel += 1
        return wav, spec, he
    
    def get_coordinates(self, he) -> tuple:
        ''' Get the coordinates of the channel that contains the linecenter '''

        world_coords = ch.CubeHandler.GetCoordinatesAstropy(he)
        ra, dec = world_coords[0], world_coords[1]
        return ra, dec

    def get_map(self, linecenter:float) -> tuple:
        ''' Get a map of a given transition: linefluxes, linefluxes_unc, blueshifts '''

        wav, spec, he = self.get_channel_data(linecenter)
        ra, dec = self.get_coordinates(he)
        coordinates = {'ra': ra, 'dec': dec}
        transition = 'temp' # we don't need the transition name

        datahandler_hh26_miri_perline = dh1d.DataHandling(A_k = 3.5, centers={transition:linecenter},
                                                        position=None, mute=True)
        
        # TODO:
        #   - this is more efficiently done with xarray because it lets me save the data in one array with labels

        linefluxes = np.zeros_like(spec[0,:,:])
        linefluxes_unc = np.zeros_like(spec[0,:,:])
        blueshifts = np.zeros_like(spec[0,:,:])
        sigma = np.zeros_like(spec[0,:,:])

        for xpixel in range(spec.shape[1]):
                for ypixel in range(spec.shape[2]):
                    if np.sum(spec[:,xpixel,ypixel] == 0) / len(wav) > 0.3: # if more than 30% of the spectrum is 0, skip
                        linefluxes[xpixel, ypixel] = 0
                        linefluxes_unc[xpixel, ypixel] = 0
                        blueshifts[xpixel, ypixel] = np.NaN
                        continue

                    int_fluxes, int_flux_unc, blueshift, sigma = datahandler_hh26_miri_perline.GetIntegratedFlux(uncertainty_method='easy',
                                                                                        wavelengths=wav,
                                                                                        flux=spec[:,xpixel,ypixel])

                    if int_fluxes != {}:

                        linefluxes[xpixel, ypixel] = int_fluxes[transition].value
                        linefluxes_unc[xpixel, ypixel] = int_flux_unc[transition].value
                        blueshifts[xpixel, ypixel] = blueshift[transition]
                        sigma[xpixel, ypixel] = sigma[transition]

        blueshifts[blueshifts == 0] = np.NaN # set 0 values to NaNs
        return linefluxes, linefluxes_unc, blueshifts, sigma, coordinates
    
    def looptransitions_maps(self) -> tuple:
        ''' Get the line intensity map for each transition '''

        linefluxes = {}
        linefluxes_unc = {}
        blueshifts = {} 
        sigmas = {}
        coordinates = {}

        print('Calculating line intensity maps...')
        for transition, linecenter in tqdm(self.linecenters.items()):
            linefluxes[transition], linefluxes_unc[transition], blueshifts[transition], sigmas[transition], coordinates[transition] = self.get_map(linecenter)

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

        if empty_nans:
            map[map == 0] = np.nan # set 0 values to NaNs
        ra = coordinates['ra'][0,:]
        dec = coordinates['dec'][:,0]
        im = ax.pcolormesh(ra, dec, map, **kwargs)
        fig.colorbar(im, ax=ax, label=kwargs['label'])

        return fig, ax


# subclass to regrid maps
class Regridding(Maps):

    def __init__(self, filenames, linecenters:dict, 
                 kernel_method:str='sumfluxes', 
                 kernel_width:int=10,
                 intp_method:str='linear',
                 map_to_regrid:list=['linefluxes','linefluxes_unc']) -> None:
        ''' Kernel method can be either 'lineintensity' or 'sumfluxes' '''

        super().__init__(filenames, linecenters) # inherit from Maps class
        self.wav_spec_he = super().looptransitions_channeldata()
        self.kernel_method = kernel_method 
        self.kernel_width = kernel_width
        self.intp_method = intp_method # interpolation method for regridding

        self.figuredir = 'C:/Users/stijn/Documents/jaar 2/MRP_extras/figures/regridding/'
        self.map_to_regrid = map_to_regrid

    def produce_maps(self):
        ''' Produce the line intensity (and uncertainty) maps, blueshift maps and sigma maps.
            This is a slow process so we save the maps as attributes of the class '''
        
        # TODO:
        #   - ideally the output of looptransitions_maps() is an xarray dataset with the linefluxes, linefluxes_unc, blueshifts, sigmas
        #   - then we can let the user decide which data map to regrid
        #   - for now, we just use the line intensity maps
        linefluxes, linefluxes_unc, blueshifts, sigmas, coordinates = super().looptransitions_maps()
        # store the maps in a dictionary
        self.dict_maps = { 'linefluxes': linefluxes, 
                           'linefluxes_unc': linefluxes_unc, 
                           'blueshifts': blueshifts, 
                           'sigmas': sigmas,
                           'coordinates': coordinates}
        
    def get_kernel(self, transition:str) -> np.ndarray:
        ''' Get the kernel for regridding - there are two options:
            1. deprecated
            2. Use some measure of the overall spectral cube in the lowest resolution channel (e.g. sum of fluxes)
            Kernel is always calculated from the line intensity map, not blueshift/uncertainty/sigmas
        '''

        if self.kernel_method == 'lineintensity':
            pass
        elif self.kernel_method == 'sumfluxes':
            spec = self.wav_spec_he[transition][1]
            kernel = np.nansum(spec, axis=0) # sum over the wavelength axis
        else:
            raise ValueError('kernel_method must be either "lineintensity" or "sumfluxes".')
        
        kernel /= np.nansum(kernel) # normalise kernel such that the sum is 1
        kernel[np.isnan(kernel)] = 0 # set NaNs to 0; convolution does not work with NaNs

        # crop the kernel around the peak pixel, so that the center pixel of the convolution is the same location as before convolution
        peakpixel = np.unravel_index(np.argmax(kernel), kernel.shape) # find the peak pixel of the kernel
        kernel_cropped = kernel[peakpixel[0]-self.kernel_width:peakpixel[0]+self.kernel_width+1, 
                                peakpixel[1]-self.kernel_width:peakpixel[1]+self.kernel_width+1
                                ] # draw a square around the peak pixel
        
        return kernel, kernel_cropped

    def get_lowres_properties(self) -> None:
        ''' Find the lowest resolution channel with line detections and return its ra, dec and kernel '''
        prev_res = 0
        
        # save reference grid with lowest resolution but still a line detection
        # loop assumes we decrease in resolution with each step (i.e. linecenter wavelengths are ordered)
        for transition, lineflux in self.dict_maps['linefluxes'].items():
            header = self.wav_spec_he[transition][2]
            
            if np.sum(lineflux == 0)/lineflux.size > 0.95: # line is not (well) detected in this channel
                continue
            
            # the grid
            world_coords = ch.CubeHandler.GetCoordinatesAstropy(header)
            ra_lowres, dec_lowres = world_coords[0], world_coords[1]

            # the kernel (normalised such that the sum of the kernel is 1)
            kernel, kernel_cropped = self.get_kernel(transition)

            if prev_res > header['CDELT2']:
                raise ValueError('The headers (and therefore the linecenters dict) are not ordered in decreasing resolution.')
            prev_res = header['CDELT2']

        self.ra_lowres = ra_lowres
        self.dec_lowres = dec_lowres
        self.kernel = kernel
        self.kernel_cropped = kernel_cropped

    def convolve_img(self) -> None:
        ''' Convolve the property maps to the lowest resolution channel.
            input: a dictionary with the property to convolve (e.g. linefluxes, blueshifts, sigmas)
        '''

        self.get_lowres_properties() # get the reference grid and kernel

        convolved_maps = {}
        for map in self.map_to_regrid:
            print(f'Convolving map {map}...')
            property_conv = {}
            for transition, property in self.dict_maps[map].items():
                # convolution kernel

                property[np.isnan(property)] = 0 # set NaNs to 0; convolution does not work with NaNs
                convolved = convolve2d(property, self.kernel_cropped, mode='same') # convolve with cropped kernel
                property_conv[transition] = convolved
            convolved_maps[map] = property_conv
    
        self.convolved_maps = convolved_maps

    def regrid(self) -> dict:
        ''' Regrid the convolved property map to the lowest resolution channel '''

        # if maps were already convolved, if not raise error
        try:
            self.convolved_maps
        except:
            raise ValueError('No convolved maps found. Run convolve_img() first.')
        
        all_regridded_maps = {}
        for mapname, convolved_map in self.convolved_maps.items():
            regridded_dict = {}
            
            print(f'Regridding convolved {mapname} map...')
            for transition, property_conv in convolved_map.items():
                # get coordinates of original map
                _, _, he = self.wav_spec_he[transition]
                world_coords = ch.CubeHandler.GetCoordinatesAstropy(he)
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

    def plot_kernel(self, ax:plt.Axes, **kwargs) -> plt.Axes:
        ''' Plot the kernel used for regridding '''

        contour = ax.contour(self.ra_lowres, self.dec_lowres, self.kernel, **kwargs)
        ax.clabel(contour, inline=True, fontsize=10)
        contour.collections[0].set_label('kernel')

        handles, labels = ax.get_legend_handles_labels()
        handles.append(plt.Line2D([], [], color=kwargs['colors'], linewidth=1))
        labels.append('kernel')

        return ax, handles, labels
    
    def plot_regridded(self, fig:plt.Figure, ax:plt.Axes, mapname:str, transition:str, **kwargs) -> plt.Axes:
        ''' Plot the regridded map for a given map type (e.g. linefluxes, blueshifts) and transition '''

        regridded = self.regridded_maps[mapname][transition]
        im = ax.pcolormesh(self.ra_lowres, self.dec_lowres, regridded, **kwargs)
        fig.colorbar(im, ax=ax, label=mapname)

        return fig, ax

    @staticmethod
    def convert_coords(coordinates:str) -> tuple[float, float]:
        ''' Convert string coordinates of form xxhyymzzs aadbbmccs to degree coordinates '''

        from astropy.coordinates import SkyCoord
        coordinates = SkyCoord(coordinates, frame='fk5')
        ra = coordinates.ra.deg
        dec = coordinates.dec.deg
            
        return ra, dec

    def plot_source_coords(self, ax:plt.Axes, **kwargs) -> plt.Axes:
        ''' Plot the source position on the regridded map '''

        from astropy.coordinates import SkyCoord
        for position, coordinates in zip(['on source', 'off source'], ['5h46m03.631s -0d14m49.521s', '5h46m03.707s -0d14m48.354s']):
            ra, dec = Regridding.convert_coords(coordinates)
            ax.scatter(ra, dec, label=position, **kwargs)

        return ax
