import numpy as np
from scipy.ndimage import rotate

# TODO:
# - subtract systematic velocity from blueshift image if user wants to

class BlueShifts:

    def __init__(self, blueshift_image:np.ndarray, xcenter:int, ycenter:int) -> None:
        self.blueshift_image = blueshift_image # in km/s
        self.xcenter = xcenter # source pixel coordinates 
        self.ycenter = ycenter 

        self.vlimit = None
        self.blueshift_rot = None
        self.blueshift_vlim = None

    @staticmethod
    def get_systematic_velocity() -> float:
        ''' Find systematic velocity based on Na doublet and Brackett gamma lines in NIRSpec'''

        import cubehandler as ch
        import handler1d as dh1d

        annuluscoords_dict = {"_onsource":"5h46m03.631s -0d14m49.521s"} # measure systematic velocity with on source lines 
        nirspec_centers_na = {'Na I doublet1':2.206242 , 'Na I doublet2':2.208969, 'Brackett gamma':2.16612 } # in microns
        nir_dir = r'C:/Users/stijn/Documents/jaar 2/MRP_data/NIRSpec'

        # extract spectrum in aperture 
        cube_handler = ch.CubeHandler(instrument="NIRSpec", instr_dir=nir_dir)
        cube_handler.annuluscoords_dict = annuluscoords_dict
        spec_cube = cube_handler.ApertureExtract(norm=False)
        binned_spec = cube_handler.GetBinnedSpec(spec_cube) 
        spectrum = binned_spec['_onsource']

        # get integrated fluxes 
        datahandler_hh26 = dh1d.DataHandling(position='_onsource_NIRSpec', mute=True, muteplots=True)
        datahandler_hh26.centers = nirspec_centers_na
        # change the following values because it is a doublet and the lines are close together
        datahandler_hh26.uncertaintywindow_width = 2000 # in km/s
        datahandler_hh26.fitlinewidth = 500 # in km/s
        
        _, _, blueshifts, _ = datahandler_hh26.GetIntegratedFlux(uncertainty_method='easy',
                                                                        wavelengths=spectrum[0],
                                                                        flux=spectrum[1])
        print(f'Found blueshifts: {blueshifts}')
        blueshifts = np.array(list(blueshifts.values()))
        systemv = np.mean(blueshifts[blueshifts != 0]) # average over detected lines (if fit fails, blueshift is 0. Remove these values)

        return systemv # km/s
    
    def correct_systematic_velocity(self) -> None:
        ''' Subtract systematic velocity from blueshift image '''
        self.blueshift_image -= BlueShifts.get_systematic_velocity()

    def pad_array(self) -> np.ndarray:
        ''' Pad around the image so xcenter and ycenter are in the middle of the array '''

        yshape, xshape = self.blueshift_image.shape
        xcenter, ycenter = int(self.xcenter), int(self.ycenter)
        xdif = int(xshape - xcenter) ; ydif = int(yshape - ycenter)

        if xdif > xcenter:
            x_padded_arr = np.pad(self.blueshift_image, ((0,0),(xdif-xcenter,0)), mode='constant', constant_values=np.nan)
            xcenter = xdif
        else:
            x_padded_arr = np.pad(self.blueshift_image, ((0,0),(0,xcenter-xdif)), mode='constant', constant_values=np.nan)
        
        if ydif > ycenter:
            padded_arr = np.pad(x_padded_arr, ((ydif-ycenter,0),(0,0)), mode='constant', constant_values=np.nan)
            ycenter = ydif
        else:
            padded_arr = np.pad(x_padded_arr, ((0,ycenter-ydif),(0,0)), mode='constant', constant_values=np.nan)
    
        self.xcenter = xcenter ; self.ycenter = ycenter
        return padded_arr
    
    def rotate_image(self, angle:float) -> None:
        ''' Rotate the image by a certain angle. Stores the rotated image in self.blueshift_rot '''

        import matplotlib.pyplot as plt
        blueshift_padded = self.pad_array()
        blueshift_rot = rotate(blueshift_padded, angle, reshape=False, order=0, cval=np.nan) # order=0 means nearest neighbour interpolation
        self.blueshift_rot = blueshift_rot

        # plt.imshow(blueshift_rot, origin='lower')
        # plt.title('Rotated blueshift image')
        # plt.show()


    def mask_velocity(self, blueshift_image:np.ndarray) -> None:
        ''' Crop the cube to only include the outflow below the velocity limit '''

        if self.vlimit is None:
            raise ValueError('self.vlimit is not defined. Run set_vlim() first.')
        blueshift_vlim = blueshift_image.copy()
        blueshift_vlim[blueshift_vlim > self.vlimit] = np.nan
        self.blueshift_vlim = blueshift_vlim

    def set_vlim(self, vlimit:float) -> None:
        ''' Set the velocity limit below which to mask the outflow '''
        self.vlimit = vlimit
    
    def split_image(self, maxwidth=11) -> tuple[np.ndarray, np.ndarray]:
        ''' Split the image into two halves, one for each side of the outflow.
            Works only if the outflow is symmetric about the horizontal axis drawn from the source. '''
        
        blueshift_up = self.blueshift_vlim[self.ycenter:, self.xcenter-maxwidth:self.xcenter]
        blueshift_down = self.blueshift_vlim[:self.ycenter, self.xcenter-maxwidth:self.xcenter]
        return blueshift_up, blueshift_down

    def get_opening_angle(self) -> float:
        ''' Finds the opening angle of the outflow below the set velocity limit '''
        import matplotlib.pyplot as plt
        angles = []

        if self.blueshift_rot is None:
            raise ValueError('self.blueshift_rot is not defined. Run rotate_image() first.')
        self.mask_velocity(self.blueshift_rot)
        blueshift_up, blueshift_down = self.split_image()
        self.blueshift_up = blueshift_up ; self.blueshift_down = blueshift_down

        for blueshift_half, orientation in zip([blueshift_up, blueshift_down],['up','down']):
            
            indices = np.indices(blueshift_half.shape).astype(float) 
            if orientation == 'down': # flip indices because now we count from the top
                indices[0,:,:] = np.flipud(indices[0,:,:])
            indices[0,:,:][np.isnan(blueshift_half)] = np.nan ; indices[1,:,:][np.isnan(blueshift_half)] = np.nan 

            height = np.nanmax(indices[0,:,:], axis=0) 
            width = np.abs( np.indices(height.shape) - np.shape(blueshift_half)[1] )[0] 
            angles.append(np.arctan(height/width) * 180 / np.pi)

            # fig, ax = plt.subplots()
            # ax.imshow(blueshift_half, origin='lower')
            # ax.set_title(f'Opening angle {orientation}')
            # plt.show()
        
        return np.nanmedian(angles[0] + angles[1])
    
 