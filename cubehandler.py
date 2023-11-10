import glob
import os
import numpy as np
import astropy.units as u
from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord

class CubeHandler:

    def __init__(self, nir_dir, miri_dir, coords):
        ''' Init parameters:
            - nir_dir: path to NIRSpec cube
            - miri_dir: path to MIRI cube
        '''
        self.nir_dir = nir_dir
        self.miri_dir = miri_dir

    def Read_MIRI():
        pass

    def Read_NIRSpec(self, coords, addon = ''):
        ''' Reads spectra and does aperture extraction '''

        names = glob.glob(os.path.join(self.nir_dir,"*s3d.fits"))
        dic_cube = {}
        for i in range(2): # because there are 2 channels
            data,he = fits.getdata(names[i],header=True)
            data = np.nan_to_num(data)*he["PIXAR_SR"]*1e9
            wav = np.arange(0,he["naxis3"])* he['CDELT3'] + he["CRVAL3"]
            w = WCS(he)
            resolution = wav*1e-6/6.5*206265 #is used to scale the mask with the resolution at each wavelength 

            mask = np.zeros_like(data)
            data_masked = data.copy()
            coord = SkyCoord(coords, frame='fk5')

            xcent,ycent,_ = w.world_to_pixel(coord,0*u.m)
    #         print("="*15,f"CH{i+1}","="*15)
    #         print(f"X:{xcent:.2f} Y:{ycent:.2f}")
    #         print(f"wav min:{min(wav):.2f} wav max:{max(wav):.2f}")
    #         print(he['crval1'],he['crval2'])
    #         print(f"pixelscale: {he['cdelt1']*3600:.2f}")
    #         print("="*35)
            for mask_frame_i,mask_frame in enumerate(mask):
        #        if resolution[mask_frame_i] < 0.5:
                mask_radius = 1/(he['cdelt1']*3600*2.0) #mask aperture with constant radius of 1 arcsec
        #        else:
        #        mask_radius = resolution[mask_frame_i]*6/(he['cdelt1']*3600*1.0) #mask aperture based on resolution (is what they do in CORINOS)
                data_masked[mask_frame_i,~rmask(mask_frame,mask_radius,xcent-1,ycent)] = np.nan #set everything outside aperture to nan

            spec = np.nansum(data_masked,axis = (1,2))    
            dic_cube[f"ch{i+1}"] = (wav,data,spec)

            wfits(data_masked,names[i].strip('.fits')+"data_masked"+addon+".fits")
            
        spec_cube = {}
        #spec_cube['ch1'] = (dic_cube[f'ch1'][0],dic_cube[f'ch1'][2],dic_cube[f'ch1'][2])
        spec_cube['ch1'] = (dic_cube[f'ch1'][0],dic_cube[f'ch1'][2],dic_cube[f'ch1'][2])

        for i in np.arange(1,2):
            level_wav,_,level_flux = spec_cube[f'ch{i}']
            data_wav,data_cube,data_flux = dic_cube[f'ch{i+1}']

            level_mask = level_wav > data_wav.min()
            data_mask  = data_wav < level_wav.max()

            normfac = np.nanmedian(level_flux[level_mask]) / np.nanmedian(data_flux[data_mask])
        #    print(f"normfac of order ch{i+1}: {normfac}")
            spec_cube[f'ch{i+1}'] = data_wav,data_flux,data_flux#*normfac

        return spec_cube


        pass

    def Get1DSpectrum():
        pass

    
