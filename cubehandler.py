import glob
import os
import numpy as np
import pandas as pd
import astropy.units as u
from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord

import matplotlib.pyplot as plt

class CubeHandler:
    ''' Class for handling NIRSpec/MIRI cubes and extracting spectra from them. '''

    def __init__(self, instrument:str, instr_dir:str, annuluscoords_dict:dict=None) -> None:
        ''' Init parameters:
            - instrument (str): 'NIRSpec' or 'MIRI'
            - instr_dir (str): path to instrument data directory
            - annuluscoords_dict (dict): dictionary with the positions and coordinates of the annulus in the format 
                                         {'_pos0': 'hhmmss.sss ddmmss.sss', '_pos1': 'hhmmss.sss ddmmss.sss', ...}
        '''

        self.instrument = instrument
        self.instr_dir = instr_dir
        self.annuluscoords_dict = annuluscoords_dict
        self.savetxtdir = 'C:/Users/stijn/Documents/jaar 2/MRP_data/txtfiles/'

    ###################################
    ### Aperture extraction methods ###
    ###################################

    @staticmethod
    def get_coordinates(he:fits.header.Header) -> list:
        ''' Find grid of coordinates in the image using the fits header.
            Returns a list of coordinates, where element 0 is ra and element 1 is dec.
        '''
        
        wcs_obj = WCS(he)
        ny,nx = he['NAXIS2'],he['NAXIS1']
        y,x = np.mgrid[:ny,:nx]
        nz = np.zeros_like(x) # third axis is zeroes because it's the wavelength axis; does not matter for pixel coordinates
        world_coords = wcs_obj.wcs_pix2world(x,y,nz,0) # 0 is origin 

        return world_coords

    @staticmethod
    def find_aperture_center(coords:str, he:fits.header.Header):
        ''' Find the center of the aperture in the image, given coordinates in the format 'hhmmss.sss ddmmss.sss' as str.
        '''

        w = WCS(he)
        coord = SkyCoord(coords, frame='fk5')
        xcent,ycent,_ = w.world_to_pixel(coord,0*u.m)

        return xcent,ycent

    def intp_aperture(self, position1:str, position2:str, num_intp:int=10) -> None:
        ''' Interpolate the aperture coordinates between two positions
            `position1`, `position2`: positions in format 'hhmmss.sss ddmmss.sss'
            `num_intp`: number of interpolated positions between the two positions
            Saves the interpolated coordinates to `annuluscoords_dict` attribute
        '''

        annuluscoords_dict = {}

        position1_obj = SkyCoord(position1, frame='fk5') ; position2_obj = SkyCoord(position2, frame='fk5')

        dec_intp = np.linspace(position1_obj.dec, position2_obj.dec, num=num_intp)
        ra_intp = np.linspace(position1_obj.ra, position2_obj.ra, num=num_intp)

        # write interpolated coordinates to dictionary
        for i, (ra, dec) in enumerate(zip(ra_intp, dec_intp)):
            annuluscoords_dict[f"_pos{i}"] = f"{ra} {dec}"

        self.annuluscoords_dict = annuluscoords_dict

    @staticmethod
    def rmask(im, r:float, xc:float, yc:float) -> np.ndarray:
        ''' Create a mask with radius r around the center xc,yc in the image im '''
        rs = CubeHandler.rinpix(im, xc=xc, yc=yc)
        return rs<r
    
    @staticmethod
    def rinpix(im, xc:float=None, yc:float=None) -> np.ndarray:
        ''' Create a 2D array with the radius of each pixel from the center xc,yc in the image im.
            If xc and yc are not given, the center of the image is used. '''	
        ny,nx = np.shape(im)
        if not xc:
            xc = (nx-1)/2.
        if not yc:
            yc = (ny-1)/2.
        y,x = np.mgrid[:ny,:nx]
        r = np.sqrt((y-yc)**2+(x-xc)**2)
        return r
    
    @staticmethod
    def wfits(im, fname, he=None):
        ''' Write im to file fname, automatically overwriting any old file;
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
        ''' Reads NIRSpec/MIRI spectra fits files given filename '''

        data,he = fits.getdata(filename, header=True) 
        data = np.nan_to_num(data)*he["PIXAR_SR"]*1e9
        wav = np.arange(0,he["naxis3"])* he['CDELT3'] + he["CRVAL3"]
        
        return wav, data, he

    def extract_aperture(self, norm:bool=True):
        ''' Perfroms aperture extraction for NIRSpec/MIRI '''

        dic_cube_allcoords = {position:{} for position in self.annuluscoords_dict.keys()}
        
        # define variables based on instrument
        if self.instrument == 'NIRSpec':
            names = glob.glob(os.path.join(self.instr_dir,"*s3d.fits"))
            radius_scale = 2.0
            # radius_scale = 3.0
            radius_scale = 3.5

        elif self.instrument == 'MIRI':
            names = np.sort(glob.glob(os.path.join(self.instr_dir,"*s3d.fits"))).reshape((4,3))[:,::-1].reshape((12))
            radius_scale = 1.5

        for i in range(len(names)): # loop this way because we only want to read the data once
            wav, data, he = CubeHandler.read_channel(names[i])
            
            # data,he = fits.getdata(names[i], header=True)
            # data = np.nan_to_num(data)*he["PIXAR_SR"]*1e9
            # wav = np.arange(0,he["naxis3"])* he['CDELT3'] + he["CRVAL3"]

            for position, coords in self.annuluscoords_dict.items():

                mask = np.zeros_like(data)
                data_masked = data.copy()

                xcent, ycent = CubeHandler.find_aperture_center(coords, he)

                # mask aperture in each order
                for mask_frame_i,mask_frame in enumerate(mask):
                    mask_radius = 0.75/(he['cdelt1']*3600*radius_scale) # mask aperture with constant radius of 0.5 arcsec (MIRI)
                    data_masked[mask_frame_i,~CubeHandler.rmask(mask_frame, mask_radius, xcent-1, ycent)] = np.nan # set everything outside aperture to nan

                spec = np.nansum(data_masked, axis = (1,2))  
                if self.instrument == 'NIRSpec' and i == 0:
                    spec = spec[wav < 2.9]
                    wav = wav[wav < 2.9] # because after 3 micron it becomes insanely noisy, while the next detector also has it but with better SNR.
                dic_cube_allcoords[position][f"ch{i+1}"] = (wav, data, spec)

            # dic_cube[f"ch{i+1}"] = (wav, data, spec)

            # CubeHandler.wfits(data_masked, names[i].strip('.fits')+"data_masked"+position+".fits")
            
        if not norm:
            return dic_cube_allcoords
    
        # normalise channels to each other in overlap region
        spec_cube_allcoords = {position:{} for position in self.annuluscoords_dict.keys()}

        for position, coords in self.annuluscoords_dict.items():
            spec_cube_allcoords[position]['ch1'] = (dic_cube_allcoords[position][f'ch1'][0],
                                                    dic_cube_allcoords[position][f'ch1'][2],
                                                    dic_cube_allcoords[position][f'ch1'][2]
                                                 )

            for i in np.arange(1,len(names)):
                level_wav,_,level_flux = spec_cube_allcoords[position][f'ch{i}']
                data_wav,data_cube,data_flux = dic_cube_allcoords[position][f'ch{i+1}']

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
    def Rebin(wav, data, rebinfac = 10):
        ''' Rebin a spectrum using a tophat function with rebinfac as width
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
            wav_binned,flux_binned = CubeHandler.Rebin(item[0], item[2], 1)
            wbin1 += list(wav_binned) 
            fbin1 += list(flux_binned)

        #order wavelength
        wbin1,fbin1 = pd.DataFrame(np.array([wbin1,fbin1]).T,columns = ['wav','flux']).sort_values('wav').values.T

        return wbin1,fbin1
    
    #################################
    ### Using the spectra methods ###
    #################################

    def get_binned_spec(self, spec_cube_allcoords:dict) -> dict:
        ''' Get the spectrum from the spec_cube_allcoords dictionary '''

        binned_spec = {}
        for position, coords in self.annuluscoords_dict.items():
            
            spec_cube = spec_cube_allcoords[position]
            wbin1,fbin1 = CubeHandler.merge_orders(spec_cube)
            binned_spec[position] = (wbin1,fbin1)

        return binned_spec

    def write_1d_to_txt(self, wav, flux, filename):
        ''' Write the 1D spectrum to a txt file '''
        n_wls=np.size(wav)
        print(f'Writing to txt file... {self.savetxtdir+filename}.txt')
        with open(self.savetxtdir+filename+'.txt', 'w') as f:
            f.write('wl (micron)  Flux (mJy)\n')
            for i in range(n_wls):
                f.write('{:.8f}    {:.8f}\n'.format(wav[i], flux[i]))
            

    
