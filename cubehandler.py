''' 
This file contains functions to handle NIRSpec/MIRI cubes and extract spectra from them. 
Two options: (1) aperture extraction or (2) reading in separate channels (for per-spaxel analysis)
'''

import glob
import os
import numpy as np
import pandas as pd
import astropy.units as u
from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
from decorators import CatchFileNotFoundError

class CubeHandler:
    ''' 
    Class for handling NIRSpec/MIRI cubes and extracting spectra from them. 
    
    Parameters
    ----------
    instrument : str
        The instrument to use, either 'NIRSpec' or 'MIRI'.
    instr_dir : str
        The directory where the instrument data is stored. Probably ./data/nirspec/ or ./data/miri/.
    annuluscoords_dict : dict, optional
        A dictionary with the positions and coordinates of the annulus in the format
        {'_pos0': 'hhmmss.sss ddmmss.sss', '_pos1': 'hhmmss.sss ddmmss.sss', ...}.
        If not provided, the default is an empty dict; this is because it is not necessary for reading in the channels.

    Example
    -------
    >>> from cubehandler import CubeHandler
    >>> nirspec_handler = CubeHandler('NIRSpec', './data/nirspec/', annuluscoords_dict={'_pos0': 'ra dec', '_pos1': 'ra dec'})
    >>> miri_handler = CubeHandler('MIRI', './data/miri/', annuluscoords_dict={'_pos0': 'ra dec', '_pos1': 'ra dec'})
    >>> spec_cube_allcoords = nirspec_handler.extract_aperture(norm=True) # extract spectra in aperture from the cube
    >>> binned_spec = nirspec_handler.get_binned_spec(spec_cube_allcoords) # get the rebinned (1D) spectrum
    >>> nirspec_handler.write_1d_to_txt(binned_spec['_pos0'][0], binned_spec['_pos0'][1], 'nirspec_pos0_spectrum') # write the spectrum to a txt file
    >>> wav, data, he = nirspec_handler.read_channel('./data/nirspec/spectrum_ch1.fits') # read a single channel spectrum (not aperture extracted)
    '''

    def __init__(self, instrument:str, instr_dir:str, annuluscoords_dict:dict={}) -> None:
        self.instrument = instrument
        self.instr_dir = instr_dir
        self.annuluscoords_dict = annuluscoords_dict
        self.savetxtdir = './data/txt_spectra/' # directory to save the txt files with 1D spectra

        assert len(glob.glob(os.path.join(instr_dir,"*s3d.fits"))) > 0, f"No *s3d.fits files found in {instr_dir}. Please check the directory."

    ###################################
    ### Aperture extraction methods ###
    ###################################

    @staticmethod
    def get_coordinates(he:fits.header.Header) -> list:
        ''' 
        Find grid of coordinates in the image using the fits header.
        
        Parameters
        ----------
        he : fits.header.Header
            The header of the fits file containing WCS information.

        Returns
        -------
        world_coords : list
            Image coordinates in the format [ra, dec].
        '''
        wcs_obj = WCS(he)
        ny,nx = he['NAXIS2'],he['NAXIS1']
        y,x = np.mgrid[:ny,:nx]
        nz = np.zeros_like(x) # third axis is zeroes because it's the wavelength axis; does not matter for pixel coordinates
        world_coords = wcs_obj.wcs_pix2world(x,y,nz,0) # 0 is origin
        return world_coords

    @staticmethod
    def find_aperture_center(coords:str, he:fits.header.Header) -> tuple[int, int]:
        ''' Find the center of the aperture in the image, given coordinates in the format 'hhmmss.sss ddmmss.sss' as str. '''
        w = WCS(he)
        coord = SkyCoord(coords, frame='fk5')
        xcent,ycent,_ = w.world_to_pixel(coord,0*u.m)
        return xcent,ycent

    @staticmethod
    def rmask(im, r:float, xc:float, yc:float):
        ''' Create a mask with radius r around the center xc,yc in the image im '''
        rs = CubeHandler.rinpix(im, xc=xc, yc=yc)
        return rs<r
    
    @staticmethod
    def rinpix(im, xc:float, yc:float):
        ''' 
        Create a 2D array with the radius of each pixel from the center xc,yc in the image im.
        If xc and yc are not given, the center of the image is used. 
        '''
        ny,nx = np.shape(im)
        y,x = np.mgrid[:ny,:nx]
        r = np.sqrt((y-yc)**2+(x-xc)**2)
        return r
    
    @staticmethod
    def wfits(im, fname, he=None):
        ''' 
        Write im to file fname, automatically overwriting any old file;
        if header is a dictionary, it will be used to create the header
        '''
        if isinstance(he, dict):
            fits.writeto(fname, im, header=None, overwrite=True)
            _,basicheader = fits.getdata(fname, header=True)
            for key,value in he.items():
                basicheader[key] = value
            he = basicheader
        fits.writeto(fname, im, he, overwrite=True)

    ################################
    ### Spectrum reading methods ###
    ################################

    @staticmethod
    def read_channel(filename:str):
        ''' Reads NIRSpec/MIRI spectra fits files given filename. The filename refers to a single channel (ch1 short, ch2 long, etc.) '''
        data,he = fits.getdata(filename, header=True)
        data = np.nan_to_num(data)*he["PIXAR_SR"]*1e9 # convert to mJy
        wav = np.arange(0,he["naxis3"])* he['CDELT3'] + he["CRVAL3"]
        return wav, data, he

    def extract_aperture(self, norm:bool=True):
        ''' 
        Performs aperture extraction for NIRSpec/MIRI. Optionally normalises the spectra to each other in the overlap region.
        Finds files with *s3d.fits in `self.instr_dir` and extracts the spectra for each position in `self.annuluscoords_dict`.
        '''
        dic_cube_allcoords = {position:{} for position in self.annuluscoords_dict.keys()}
        
        # define variables based on instrument
        if self.instrument == 'NIRSpec':
            names = glob.glob(os.path.join(self.instr_dir,"*s3d.fits"))
            radius_scale = 3.5
        elif self.instrument == 'MIRI':
            names = np.sort(glob.glob(os.path.join(self.instr_dir,"*s3d.fits"))).reshape((4,3))[:,::-1].reshape((12))
            radius_scale = 1.5
        else:
            raise ValueError("Instrument must be either 'NIRSpec' or 'MIRI'.")

        for i, name in enumerate(names): # loop this way because we only want to read the data once
            wav, data, he = CubeHandler.read_channel(name)
            for position, coords in self.annuluscoords_dict.items():
                mask = np.zeros_like(data)
                data_masked = data.copy()
                wav_copy = wav.copy()
                xcent, ycent = CubeHandler.find_aperture_center(coords, he)

                # mask aperture in each order
                for mask_frame_i,mask_frame in enumerate(mask):
                    mask_radius = 0.75/(he['cdelt1']*3600*radius_scale) # mask aperture with radius 0.75/radius_scale arcsec
                    data_masked[mask_frame_i,~CubeHandler.rmask(mask_frame, mask_radius, xcent-1, ycent)] = np.nan # set everything outside aperture to nan

                spec = np.nansum(data_masked, axis = (1,2))
                if self.instrument == 'NIRSpec' and i == 0:
                    spec = spec[wav < 2.9]
                    wav_copy = wav_copy[wav_copy < 2.9] # because after 3 micron it becomes insanely noisy, while the next detector also has it but with better SNR.
                dic_cube_allcoords[position][f"ch{i+1}"] = (wav_copy, data, spec)
            
        if not norm: # no normalisation; can return already!
            return dic_cube_allcoords
    
        # normalise channels to each other in overlap region
        spec_cube_allcoords = {position:{} for position in self.annuluscoords_dict.keys()}

        for position, coords in self.annuluscoords_dict.items():
            spec_cube_allcoords[position]['ch1'] = (dic_cube_allcoords[position]['ch1'][0],
                                                    dic_cube_allcoords[position]['ch1'][2],
                                                    dic_cube_allcoords[position]['ch1'][2]
                                                 )

            for i in np.arange(1,len(names)):
                level_wav,_,level_flux = spec_cube_allcoords[position][f'ch{i}']
                data_wav, data_cube, data_flux = dic_cube_allcoords[position][f'ch{i+1}']

                level_mask = level_wav > data_wav.min()
                data_mask  = data_wav < level_wav.max()

                normfac = np.nanmedian(level_flux[level_mask]) / np.nanmedian(data_flux[data_mask])
                # print(f"normfac of order ch{i+1}: {normfac}")
                spec_cube_allcoords[position][f'ch{i+1}'] = data_wav,data_flux,data_flux*normfac
        return spec_cube_allcoords
    
    ###############################
    ### Merging spectra methods ###
    ###############################

    @staticmethod
    def rebin(wav, data, rebinfac = 10):
        ''' 
        Rebin a spectrum using a tophat function with rebinfac as width
        Note that this assumes a smooth R to work properly
        '''
        try:
            wavout = np.nanmedian(wav[:-(len(wav)%rebinfac)].reshape((len(wav)//rebinfac,rebinfac)),axis = -1)
            dataout = np.nanmedian(data[:-(len(data)%rebinfac)].reshape((len(data)//rebinfac,rebinfac)),axis = -1)
        except:
            wavout = np.nanmedian(wav.reshape((int(len(wav)/rebinfac),rebinfac)),axis = -1)
            dataout = np.nanmedian(data.reshape((int(len(data)/rebinfac),rebinfac)),axis = -1)
        return wavout,dataout
    
    @staticmethod
    def merge_orders(spec_cube):
        ''' Merge the spectral orders into single spectrum, given a dictionary with the orders '''
        wbin1,fbin1 = [],[]
        
        for key, item  in spec_cube.items():
            wav_binned,flux_binned = CubeHandler.rebin(item[0], item[2], 1)
            wbin1 += list(wav_binned)
            fbin1 += list(flux_binned)

        #order wavelength
        wbin1,fbin1 = pd.DataFrame(np.array([wbin1,fbin1]).T,columns = ['wav','flux']).sort_values('wav').values.T
        return wbin1,fbin1
    
    #################################
    ### Using the spectra methods ###
    #################################

    def get_binned_spec(self, spec_cube_allcoords:dict) -> dict:
        '''
        Get the rebinned (1D) spectrum from the input dict for each position in the annuluscoords_dict.

        Parameters
        ----------
        spec_cube_allcoords : dict
            A dictionary with the spectra for each position (aperture centre) in the annuluscoords_dict.
            The keys are the positions and the values are dictionaries with the channels.
        
        Returns
        -------
        binned_spec : dict
            A dictionary with the binned spectra for each position in the annuluscoords_dict.
            The keys are the positions and the values are tuples with the wavelength and flux arrays.

        Example
        -------
        >>> binned_spec = get_binned_spec(spec_cube_allcoords)
        >>> print(binned_spec['_pos0'])
        (array([1.0, 1.1, 1.2, ...]), array([10.0, 11.0, 12.0, ...]))
        '''
        binned_spec = {}
        for position, coords in self.annuluscoords_dict.items():
            spec_cube = spec_cube_allcoords[position]
            wbin1,fbin1 = CubeHandler.merge_orders(spec_cube)
            binned_spec[position] = (wbin1,fbin1)
        return binned_spec

    @CatchFileNotFoundError
    def write_1d_to_txt(self, wav, flux, filename):
        ''' Write the 1D spectrum to a txt file in the format 'wl (micron)  Flux (mJy)'; location `self.savetxtdir` '''
        n_wls=np.size(wav)
        print(f'Writing to txt file... {self.savetxtdir+filename}.txt')
        with open(self.savetxtdir+filename+'.txt', 'w') as f:
            f.write('wl (micron)  Flux (mJy)\n')
            for i in range(n_wls):
                f.write('{:.8f}    {:.8f}\n'.format(wav[i], flux[i]))