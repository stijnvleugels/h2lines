
from astropy.io import fits
import numpy as np
import cubehandler as ch
import handler1d as dh1d
from tqdm import tqdm
from scipy.interpolate import RegularGridInterpolator
import plotly.express as px
import matplotlib.pyplot as plt
from scipy.signal import convolve2d

np.bool = np.bool_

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

    def get_map(self, linecenter:float) -> tuple:
        ''' Get a map of a given transition: linefluxes, linefluxes_unc, blueshifts '''

        wav, spec, _ = self.get_channel_data(linecenter)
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
                        if blueshift == 0:
                            blueshift = np.NaN

                        linefluxes[xpixel, ypixel] = int_fluxes[transition].value
                        linefluxes_unc[xpixel, ypixel] = int_flux_unc[transition].value
                        blueshifts[xpixel, ypixel] = blueshift[transition]
                        sigma[xpixel, ypixel] = sigma[transition]

        return linefluxes, linefluxes_unc, blueshifts, sigma
    
    def looptransitions_maps(self) -> tuple:
        ''' Get the line intensity map for each transition '''

        linefluxes = {}
        linefluxes_unc = {}
        blueshifts = {} 
        sigmas = {}

        print('Calculating line intensity maps...')
        for transition, linecenter in tqdm(self.linecenters.items()):
            linefluxes[transition], linefluxes_unc[transition], blueshifts[transition], sigmas[transition] = self.get_map(linecenter)

        return linefluxes, linefluxes_unc, blueshifts, sigmas
    
    def looptransitions_channeldata(self) -> dict:
        ''' Get the channel data (wavelength array, header, spectrum cube) for each transition '''

        wav_spec_he = {} 
        for transition, linecenter in self.linecenters.items():
            wav_spec_he[transition] = self.get_channel_data(linecenter)

        return wav_spec_he


# subclass to regrid maps
class Regridding(Maps):

    def __init__(self, filenames, linecenters:dict, kernel_method:str='sumfluxes') -> None:
        ''' Kernel method can be either 'lineintensity' or 'sumfluxes' '''
        super().__init__(filenames, linecenters) # inherit from Maps class
        self.wav_spec_he = super().looptransitions_channeldata()
        self.kernel_method = kernel_method 

        self.figuredir = 'C:/Users/stijn/Documents/jaar 2/MRP_extras/figures/regridding/'

    def produce_maps(self):
        ''' Produce the line intensity (and uncertainty) maps, blueshift maps and sigma maps.
            This is a slow process so we save the maps as attributes of the class '''
        
        # TODO:
        #   - ideally the output of looptransitions_maps() is an xarray with the linefluxes, linefluxes_unc, blueshifts, sigmas
        #   - then we can let the user decide which data map to regrid
        #   - for now, we just use the line intensity maps
        self.linefluxes, self.linefluxes_unc, self.blueshifts, self.sigmas = super().looptransitions_maps()
        
    def get_kernel(self, transition:str) -> np.ndarray:
        ''' Get the kernel for regridding - there are two options:
            1. Use the line intensity map with the lowest resolution
            2. Use some measure of the overall spectral cube in the lowest resolution channel (e.g. sum of fluxes)
            Kernel is always calculated from the line intensity map, not blueshift/uncertainty/sigmas
        '''

        if self.kernel_method == 'lineintensity':
            kernel = self.linefluxes[transition]
        elif self.kernel_method == 'sumfluxes':
            spec = self.wav_spec_he[transition][1]
            kernel = np.nansum(spec, axis=0) # sum over the wavelength axis
        else:
            raise ValueError('kernel_method must be either "lineintensity" or "sumfluxes".')
        
        kernel /= np.nansum(kernel) # normalise kernel such that the sum is 1
        kernel[np.isnan(kernel)] = 0 # set NaNs to 0; convolution does not work with NaNs
        
        return kernel

    def get_lowres_properties(self) -> None:
        ''' Find the lowest resolution channel with line detections and return its ra, dec and kernel '''
        prev_res = 0
        
        # save reference grid with lowest resolution but still a line detection
        # loop assumes we decrease in resolution with each step (i.e. linecenter wavelengths are ordered)
        for transition, lineflux in self.linefluxes.items():
            header = self.wav_spec_he[transition][2]
            
            if np.sum(lineflux == 0)/lineflux.size > 0.95: # line is not (well) detected in this channel
                continue
            
            # the grid
            world_coords = ch.CubeHandler.GetCoordinatesAstropy(header)
            ra_lowres, dec_lowres = world_coords[0], world_coords[1]

            # the kernel (normalised such that the sum of the kernel is 1)
            kernel = self.get_kernel(transition)

            if prev_res > header['CDELT2']:
                raise ValueError('The headers (and therefore the linecenters dict) are not ordered in decreasing resolution.')
            prev_res = header['CDELT2']

        self.ra_lowres = ra_lowres
        self.dec_lowres = dec_lowres
        self.kernel = kernel

    def convolve_img(self) -> None:
        ''' Convolve the line intensity maps to the lowest resolution channel '''

        self.get_lowres_properties() # get the reference grid and kernel
        linefluxes_conv = {}
        emptypix_masks = {}

        print('Convolving line intensity maps...')
        for transition, lineflux in self.linefluxes.items():
            # convolution kernel

            lineflux[np.isnan(lineflux)] = 0 # set NaNs to 0; convolution does not work with NaNs
            emptypix_mask = lineflux == 0 # save for later because convolution gives the NaNs and zeroes a value, but we need to filter them out again

            # convolve lineflux to reference with the kernel
            convolved = convolve2d(lineflux, self.kernel, mode='same')
            # convolved[emptypix_mask] = np.nan # set the NaNs and zeroes back to NaNs
            linefluxes_conv[transition] = convolved

            # plot the linefluxes
            # fig = px.imshow(linefluxes_conv[transition], origin='lower', color_continuous_scale='Blues')
            # fig.update_layout(plot_bgcolor='rgba(0,0,0,1)')
            # fig.update_xaxes(title_text=f'Convolved line intensity map ({transition})')
            # fig.write_image(f'{self.figuredir}convolved_{transition}.png')
    
        self.linefluxes_conv = linefluxes_conv
        self.emptypix_masks = emptypix_masks

    def regrid(self, plot:bool=True) -> dict:
        ''' Regrid the convolved line intensity maps to the lowest resolution channel '''

        # if self.lineflux_conv is not defined, raise error
        try:
            self.linefluxes_conv
        except:
            raise ValueError('No convolved maps found. Run convolve_img() first.')
        
        spec_regrid_dict = {}
        
        print('Regridding convolved line intensity map...')
        for transition, lineflux_conv  in self.linefluxes_conv.items():
            # get coordinates of original line intensity map
            _, _, he = self.wav_spec_he[transition]
            world_coords = ch.CubeHandler.GetCoordinatesAstropy(he)
            ra, dec = world_coords[0], world_coords[1]

            # get 1d arrays of each axis
            ra_onedim = ra[0,:]
            dec_onedim = dec[:,0]

            # interpolate to low resolution grid
            interpolator = RegularGridInterpolator((dec_onedim, ra_onedim), lineflux_conv, method='linear', bounds_error=False, fill_value=np.nan)
            x, y = np.meshgrid(self.dec_lowres[:,0], self.ra_lowres[0,:], indexing='ij')
            spec_regrid = interpolator((x, y))
            spec_regrid_dict[transition] = spec_regrid

            if plot:
                # get onsource coordinates and produce plot
                from astropy.coordinates import SkyCoord
                onsource_coordinates = SkyCoord("5h46m03.631s -0d14m49.521s", frame='fk5')
                self.source_ra = onsource_coordinates.ra.deg
                self.source_dec = onsource_coordinates.dec.deg

                plt.title(transition)
                plt.pcolormesh(self.ra_lowres, self.dec_lowres, spec_regrid, cmap='cividis')
                plt.scatter(self.source_ra, self.source_dec, marker='x', color='red', s=100)
                plt.gca().invert_xaxis()
                plt.xlabel("RA")
                plt.ylabel("Dec")
                plt.colorbar()
                plt.savefig(f'{self.figuredir}regridded_{transition}_{self.kernel_method}.png')
                plt.show()

        return spec_regrid_dict



