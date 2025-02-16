from matplotlib import axes
import numpy as np
from scipy.ndimage import rotate
from skimage.measure import profile_line
import matplotlib.pyplot as plt
from typing import Union
from astropy.coordinates import SkyCoord
from collections import defaultdict
from regridding import get_source_pixel
from scipy.optimize import curve_fit
from scipy.interpolate import interp1d
import handler1d as dh1d
from decorators import CatchFileNotFoundError

class BlueShifts:

    def __init__(self, blueshift_image:np.ndarray, xcenter:int, ycenter:int) -> None:
        self.blueshift_image = blueshift_image # in km/s
        self.xcenter = xcenter # source pixel coordinates 
        self.ycenter = ycenter 

        # update: use get_source_pixel() to get xcenter, ycenter

        self.vlimit = None
        self.blueshift_rot = None
        self.blueshift_vlim = None

    @staticmethod
    def get_systematic_velocity() -> float:
        ''' Find systematic velocity based on Na doublet and Brackett gamma lines in NIRSpec.
            Returns the average of the blueshifts of the detected lines.
            NOTE: currently only works for HH26: hardcoded annulus coordinates for it, and this is the only source with NIRSpec data from which we take the systematic velocity.
        '''

        import cubehandler as ch
        import handler1d as dh1d

        annuluscoords_dict = {"_onsource":"5h46m03.631s -0d14m49.521s"} # measure systematic velocity with on source lines 
        nirspec_centers_na = {'Na I doublet1':2.206242 , 'Na I doublet2':2.208969, 'Brackett gamma':2.16612 } # in microns
        nir_dir = r'C:/Users/stijn/Documents/jaar 2/MRP_data/NIRSpec'

        # extract spectrum in aperture 
        cube_handler = ch.CubeHandler(instrument="NIRSpec", instr_dir=nir_dir)
        cube_handler.annuluscoords_dict = annuluscoords_dict
        spec_cube = cube_handler.extract_aperture(norm=False)
        binned_spec = cube_handler.get_binned_spec(spec_cube)
        spectrum = binned_spec['_onsource']

        # get integrated fluxes 
        datahandler_hh26 = dh1d.DataHandling(position='_onsource_NIRSpec', mute=True, muteplots=True, source='HH26')
        datahandler_hh26.centers = nirspec_centers_na
        # change the following values because it is a doublet and the lines are close together
        datahandler_hh26.uncertaintywindow_width = 2000 # in km/s
        datahandler_hh26.fitlinewidth = 500 # in km/s
        
        _, _, blueshifts, _ = datahandler_hh26.run_get_integrated_flux( wavelengths=spectrum[0],
                                                                    flux=spectrum[1],
                                                                    )
        # print(f'Found blueshifts: {blueshifts}')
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

        blueshift_padded = self.pad_array()
        blueshift_rot = rotate(blueshift_padded, angle, reshape=False, order=0, cval=np.nan) # order=0 means nearest neighbour interpolation
        self.blueshift_rot = blueshift_rot

        # plt.imshow(blueshift_rot, origin='lower')
        # plt.title('Rotated blueshift image')
        # plt.show()

    def crop_to_outflow(self, width:int=11) -> np.ndarray:
        ''' Crop the rotated image to the outflow. '''
        xcenter = self.xcenter
        ycenter = self.ycenter
        self.blueshift_rot_crop = self.blueshift_rot[ycenter:,xcenter-width:xcenter+width+1]
        
    def velocity_across(self, pixelsize:float, ax, shift:float, **kwargs):
        ''' Plot the velocity across the jet axis. '''
        median_vrads = np.nanmedian(self.blueshift_rot_crop, axis=0)
        distance = np.arange(-self.blueshift_rot_crop.shape[1]//2, self.blueshift_rot_crop.shape[1]//2) * pixelsize
        # only plot poins with at least 5 non-nan values along axis
        valid_vrads = np.sum(~np.isnan(self.blueshift_rot_crop), axis=0) > 7
        distance_valid = distance[valid_vrads]
        median_vrads_valid = median_vrads[valid_vrads]
        ax.scatter(distance_valid, - median_vrads_valid + shift, alpha=0.6, **kwargs)

        parabola_mask = (distance_valid > -800) & (distance_valid < 450) # plot parabola fit near the jet axis
        poly = np.polyfit(distance_valid[parabola_mask], median_vrads_valid[parabola_mask], 2,)

        if np.isnan(poly).any():
            return ax
        ax.plot(distance_valid[parabola_mask], - np.polyval(poly, distance_valid[parabola_mask]) + shift, color=kwargs['color'], linewidth=3)
        if shift < 0:
            ax.text(800, np.median(- median_vrads_valid) + shift, fr'{shift} km/s', fontsize=13, color=kwargs['color'])
        else:
            ax.text(800, np.median(- median_vrads_valid) + shift, fr'+{shift} km/s', fontsize=13, color=kwargs['color'])
        return ax
    
    def velocity_along(self, pixelsize:float, ax, shift:float, **kwargs):
        ''' Plot the velocity along the jet axis. '''
        distance = np.arange(0, self.blueshift_rot_crop.shape[0]) * pixelsize
        # only include axes with at least 5 non-nan values
        valid_vrads = np.sum(~np.isnan(self.blueshift_rot_crop), axis=1) > 5
        distance = distance[valid_vrads] / np.sin(40*np.pi/180)
        velocities = - np.nanmedian(self.blueshift_rot_crop, axis=1)[valid_vrads] + shift
        ax.scatter(distance, velocities, alpha=0.6, **kwargs)

        if shift==-30: 
            ax.text(2250, velocities[-1] - 17, fr'{shift} km/s', fontsize=13, color=kwargs['color'])
        elif shift == -10:
            ax.text(2250, velocities[-1] + 5, fr'{shift} km/s', fontsize=13, color=kwargs['color'])
        else:
            ax.text(2250, velocities[-1], fr'+{shift} km/s', fontsize=13, color=kwargs['color'])

        # poly = np.polyfit(distance, velocities, 2,)
        # ax.plot(distance, - np.polyval(poly, distance) + shift, color=kwargs['color'], linewidth=2)
        plot_dists = np.linspace(np.min(distance), np.max(distance), 50)
        if shift == 15:
            fit = curve_fit(lambda x,a,b,c: a*np.exp(-b*x) + c, distance, velocities, p0=(-20,1/500, 10), bounds=([-100, 0, -100], [1000, np.inf, 100]))
        else:
            fit = curve_fit(lambda x,a,b,c: a*np.exp(-b*x) + c, distance, velocities, p0=(5,1/500, 50))
        ax.plot(plot_dists, fit[0][0]*np.exp(-fit[0][1]*plot_dists) + fit[0][2], color=kwargs['color'], linewidth=2)
        return ax


def v_across_jet(blueshift_map:np.ndarray, source_pixel:tuple, jet_angle:float, jet_length:int, halfwidth:int=5, n_points:int=10, ax=None) -> Union[np.ndarray,tuple[np.ndarray,axes.Axes]]:
    ''' Calculate the velocity across the jet axis.
        Parameters:
        - blueshift_map: 2D array with the blueshift map
        - source_pixel: tuple with the x and y pixel coordinates of the source, from which the jet originates
        - jet_angle: angle of the jet in degrees (converted to radians in the function)
        - jet_length: length of the jet in pixels
        - n_points: number of points along the jet axis to calculate the velocity across the jet (evenly spaced)
        - width: width of the jet velocity profile to measure in pixels (in either direction from the jet axis)
        - ax: matplotlib axis to plot the jet axis and perpendicular lines on the blueshift map (optional)
    '''

    vrads = []
    jet_angle = jet_angle / 180 * np.pi # convert to radians
    blueshift_map = blueshift_map.copy()
    blueshift_map[np.isnan(blueshift_map)] = 0 # because profile_line does not accept nan values

    # draw line in direction of jet
    jet_axis_end = ( source_pixel + np.array([-np.cos(jet_angle), +np.sin(jet_angle)]) * jet_length ).astype(int)
    jet_axis_start = source_pixel 

    # get n_points along the jet axis
    jet_axis_interp = np.array([np.linspace(jet_axis_start[0], jet_axis_end[0], n_points), np.linspace(jet_axis_start[1], jet_axis_end[1], n_points)]).astype(int)
        
    # get line perpendicular to jet axis
    across_jet = np.array([np.sin(jet_angle), np.cos(jet_angle)]) * halfwidth

    for i in range(jet_axis_interp.shape[1]): # find the velocity across the jet axis at each point
        jet_axis_point = jet_axis_interp[:,i]
        start_pix = jet_axis_point - across_jet
        end_pix = jet_axis_point + across_jet

        vrad_axis = profile_line(blueshift_map, start_pix[::-1], end_pix[::-1], linewidth=2, order=0, mode='constant')
        vrads.append(vrad_axis)

        if ax is not None:
            ax.plot([start_pix[0],end_pix[0]], [start_pix[1],end_pix[1]], label='perpendicular', color='black')

    if ax is not None:
        ax.imshow(blueshift_map, origin='lower', cmap='RdBu_r', vmin=-60, vmax=60)
        ax.plot([source_pixel[0],jet_axis_end[0]], [source_pixel[1],jet_axis_end[1]], label='jet axis', color='black')
        
    if ax is not None:
        return np.array(vrads), ax
    return np.array(vrads)

def median_v_across(vrads:np.ndarray, jet_width:int, pixelsize:float, ax=None, ax_kwargs_line:Union[dict,None]=None, ax_kwargs_scat:Union[dict,None]=None, shift:int=0) -> Union[axes.Axes,None]: 
    ''' Calculate the median velocity across the jet axis and plot it with a 2nd degree polynomial fit.
        `Shift` (n*10 km/s) is a vertical shift in the plot so that the lines do not overlap.
    '''

    axis_dists = np.zeros(vrads.shape[1])
    median_vrads = np.zeros(vrads.shape[1])

    for across_jet_idx in range(vrads.shape[1]): # take median of all points at some distance from the jet axis
        column_vrads = vrads[:,across_jet_idx]
        vrads_valid = column_vrads[column_vrads != 0] 
        axis_dists[across_jet_idx] = across_jet_idx *pixelsize - jet_width/2*pixelsize # correction for pixel size is included
        if len(vrads_valid) == 0:
            median_vrads[across_jet_idx] = np.nan
            continue
        median_vrads[across_jet_idx] = np.median(vrads_valid)
    
    # poly = np.polyfit(axis_dists, median_vrads, 2, )
    parabola_mask = (axis_dists > -300) & (axis_dists < 250) # plot parabola fit near the jet axis
    poly = np.polyfit(axis_dists[parabola_mask], median_vrads[parabola_mask], 2,)
    
    if ax is not None:
        if np.isnan(poly).any():
            return ax
        ax.scatter(axis_dists, median_vrads + shift*10, **ax_kwargs_scat)
        # ax.plot(axis_dists,median_vrads, **ax_kwargs_line)
        ax.plot(axis_dists[parabola_mask], np.polyval(poly, axis_dists[parabola_mask]) + shift*10, **ax_kwargs_line)
        return ax
    
def across_jet_params(line):
    ''' Get the across jet velocity profile parameters for the line. (angle, length of line, width of across-profile) in units (degrees, pixels, pixels) '''
    angle = 47
    jet_params_all = {'(0,0) S(0)':{'angle':angle, 'length':20, 'width':13}, 
                      '(0,0) S(1)':{'angle':angle, 'length':20, 'width':19},
                      '(0,0) S(2)':{'angle':angle, 'length':20, 'width':19},
                      '(0,0) S(3)':{'angle':angle, 'length':15, 'width':19},
                      '(0,0) S(4)':{'angle':angle, 'length':15, 'width':13},
                      '(0,0) S(5)':{'angle':angle, 'length':20, 'width':13},
                      '(0,0) S(6)':{'angle':angle, 'length':20, 'width':13},
                      '(0,0) S(7)':{'angle':angle, 'length':20, 'width':13},
                      '(0,0) S(8)':{'angle':angle, 'length':20, 'width':13},
                      '(1,0) S(1)':{'angle':angle, 'length':20, 'width':13},
    }

    if line not in jet_params_all:
        raise ValueError(f'Jet parameters for line {line} are not defined.')
    return jet_params_all[line]

def plot_median_v_across(dict_maps_miri:dict, line:str, 
                             color:Union[str,None]=None, marker:Union[str,None]=None, ax:Union[axes.Axes,None]=None, shift:int=0) -> Union[axes.Axes,None]:
    ''' Plot the median velocity across the jet axis for a certain line in the blueshift map. 
        `Shift` (n*10 km/s) is a vertical shift in the plot so that the lines do not overlap.
    '''
    jet_angle, jet_length, jet_width = across_jet_params(line).values()
    blueshift_map = dict_maps_miri['HH26']['blueshifts'][line]
    
    ra = dict_maps_miri['HH26']['coordinates'][line]['ra'][0,:]
    dec = dict_maps_miri['HH26']['coordinates'][line]['dec'][:,0] # access using .item() because npzfile stores the dict as a numpy array
    source_pixel = get_source_pixel('HH26', (ra, dec))

    # convert axis to au instead of arcsec
    pixelsize = np.abs(ra[1] - ra[0]) * 3600 # in arcsec
    d = 400 # pc; distance to HH26
    pixelsize = pixelsize * d # in au

    fig_lines, ax_lines = plt.subplots(1,1, figsize=(8,6))
    vrads, ax_lines = v_across_jet(blueshift_map, source_pixel, jet_angle, jet_length=jet_length, halfwidth=jet_width//2, n_points=10, ax=ax_lines)
    plt.savefig(f'C:/Users/stijn/Documents/jaar 2/MRP_extras/figures/velocity/v_jet_lines_{line}.png')
    plt.close(fig_lines)

    ax = median_v_across(vrads, jet_width=jet_width, pixelsize=pixelsize, ax=ax, shift=shift,
                            ax_kwargs_scat={'color':color, 'marker':marker, 's':25, 'alpha':0.8}, ax_kwargs_line={'color':color, 'linewidth':3})
    return ax

def along_jet_params(line):
    ''' Get the along jet velocity profile parameters for the line. (angle, length of line) in units (degrees, pixels) '''
    angle = 47
    jet_params_all = {'(0,0) S(0)':{'angle':angle, 'length':20}, 
                      '(0,0) S(1)':{'angle':angle, 'length':20},
                      '(0,0) S(2)':{'angle':angle, 'length':20},
                      '(0,0) S(3)':{'angle':angle, 'length':13},
                      '(0,0) S(4)':{'angle':angle, 'length':15},
                      '(0,0) S(5)':{'angle':angle, 'length':20},
                      '(0,0) S(6)':{'angle':angle, 'length':20},
                      '(0,0) S(7)':{'angle':angle, 'length':12},
                      '(0,0) S(8)':{'angle':angle, 'length':20},
                      '(1,0) S(1)':{'angle':angle, 'length':12},
    }
    return jet_params_all[line]

def v_along_jet(blueshift_map:np.ndarray, source_pixel:tuple,jet_angle:float,jet_length:int, ax=None) -> Union[np.ndarray,tuple[np.ndarray,axes.Axes]]:
    ''' Calculate the velocity along the jet axis.
    '''
    jet_angle = jet_angle / 180 * np.pi # convert to radians
    blueshift_map_copy = blueshift_map.copy()
    blueshift_map_copy[np.isnan(blueshift_map_copy)] = -99999 # because profile_line does not accept nan values

    # draw line in direction of jet, profile it
    jet_axis_end = ( source_pixel + np.array([-np.cos(jet_angle), +np.sin(jet_angle)]) * jet_length ).astype(int)
    jet_axis_start = source_pixel 
    vrad_along = profile_line(blueshift_map_copy, jet_axis_start[::-1], jet_axis_end[::-1], linewidth=3, order=0, mode='constant')

    if ax is not None:
        ax.imshow(blueshift_map, origin='lower', cmap='RdBu_r', vmin=-60, vmax=60)
        ax.plot([source_pixel[0],jet_axis_end[0]], [source_pixel[1],jet_axis_end[1]], label='jet axis', color='black')
        
    if ax is not None:
        return np.array(vrad_along), ax
    return np.array(vrad_along)

def plot_v_along(dict_maps_miri:dict, line:str, 
                color:Union[str,None]=None, marker:Union[str,None]=None, ax:Union[axes.Axes,None]=None) -> Union[axes.Axes,None]:
    ''' Plot the velocity along the jet axis for a certain line in the blueshift map. '''
    jet_angle, jet_length, = along_jet_params(line).values()
    blueshift_map = dict_maps_miri['HH26']['blueshifts'][line]
    
    ra = dict_maps_miri['HH26']['coordinates'][line]['ra'][0,:]
    dec = dict_maps_miri['HH26']['coordinates'][line]['dec'][:,0] # access using .item() because npzfile stores the dict as a numpy array
    source_pixel = get_source_pixel('HH26', (ra, dec))

    # convert axis to au instead of arcsec
    pixelsize = np.abs(ra[1] - ra[0]) * 3600 # in arcsec
    d = 400 # pc; distance to HH26
    pixelsize = pixelsize * d # in au

    fig_lines, ax_lines = plt.subplots(1,1, figsize=(8,6))
    vrads_along, ax_lines = v_along_jet(blueshift_map, source_pixel, jet_angle, jet_length=jet_length, ax=ax_lines)
    plt.savefig(f'C:/Users/stijn/Documents/jaar 2/MRP_extras/figures/velocity/v_jet_lines_{line}.png')
    plt.close(fig_lines)

    if ax is not None:
        valid_vrads = vrads_along > -200 # if there's -999 in the profile, it means there's no data there, but profile cannot handle nans
        ax.plot(np.arange(len(vrads_along))[valid_vrads] * pixelsize, vrads_along[valid_vrads], color=color, marker=marker, label=line)
    return ax


def plot_v_profile(dict_maps_miri:dict, line:str, mode:str, shift:float=0.,
                     color:Union[str,None]=None, marker:Union[str,None]=None, ax:Union[axes.Axes,None]=None, angle:float=47) -> Union[axes.Axes,None]:
    ''' Plot velocity profile of given `line`, `mode` is either 'across' or 'along' the jet axis. '''
    blueshift_img = dict_maps_miri['HH26']['blueshifts'][line]
    ra = dict_maps_miri['HH26']['coordinates'][line]['ra'][0,:]
    dec = dict_maps_miri['HH26']['coordinates'][line]['dec'][:,0]
    source_pixel = get_source_pixel('HH26', (ra, dec))

    pixelsize = np.abs(ra[1] - ra[0]) * 3600 # in arcsec
    d = 400 # pc; distance to HH26
    pixelsize = pixelsize * d # in au

    blueshift_obj = BlueShifts(blueshift_img, source_pixel[0], source_pixel[1])
    blueshift_obj.rotate_image(angle)
    blueshift_obj.crop_to_outflow()
    if mode == 'across':
        ax = blueshift_obj.velocity_across(pixelsize, ax, color=color, marker=marker, shift=shift)
    elif mode == 'along':
        ax = blueshift_obj.velocity_along(pixelsize, ax, color=color, marker=marker, shift=shift)

    # fig, ax = plt.subplots(1,1, figsize=(8,6))
    # ax.set_title(f'{line}')
    # ax.imshow(blueshift_obj.blueshift_rot_crop, origin='lower', cmap='RdBu_r', vmin=-60, vmax=60)
    # plt.show()

    return ax

def gaussian(x, a, x0, sigma):
    return a*np.exp(-(x-x0)**2/(2*sigma**2))

def miri_psf(wvl:float) -> float:
    ''' Return MIRI PSF FWHM at given wavelength. '''
    line_origin = (5,0.27)
    line_end = (25, 1.0) # read off miri jwst docs linear psf plot
    interp_psf = interp1d([line_origin[0], line_end[0]], [line_origin[1], line_end[1]], kind='linear')
    return interp_psf(wvl)

def natural_width(line:str, outflow_fwhm) -> float:
    centers = dh1d.DataHandling().centers
    line_wvl = centers[line]
    miri_fwhm = miri_psf(line_wvl)
    return np.sqrt(outflow_fwhm**2 - miri_fwhm**2)

@CatchFileNotFoundError
def fit_width_gaussians(dict_maps_miri:dict, line:str, angle:float=47, ax:Union[axes.Axes,None]=None):
    ''' Fit gaussians perpendicular to the jet axis to find the natural width of the outflow. 
        Returns the distances and HALF(!) widths of the fitted gaussians.
    '''
    distances = [] ; widths = []
    line_img = dict_maps_miri['HH26']['linefluxes'][line]
    ra = dict_maps_miri['HH26']['coordinates'][line]['ra'][0,:]
    dec = dict_maps_miri['HH26']['coordinates'][line]['dec'][:,0]
    source_pixel = get_source_pixel('HH26', (ra, dec))
    pixel_size = np.abs(ra[1] - ra[0]) * 3600 # in arcsec

    blueshift_obj = BlueShifts(line_img, source_pixel[0], source_pixel[1])
    blueshift_obj.rotate_image(angle)
    blueshift_obj.crop_to_outflow()

    # fit gaussians perpendicular to the jet axis
    for i in range(3,blueshift_obj.blueshift_rot_crop.shape[0]): # start at 3 to avoid region close to the object
        column = blueshift_obj.blueshift_rot_crop[i,:]
        if np.sum(~np.isnan(column)) < len(column)*.6: # bad fit when many nans
            continue
        column[np.isnan(column)] = 0
        xdata = np.arange(len(column))
        try:
            popt, pcov = curve_fit(gaussian, xdata, column, p0=[np.nanmax(column), np.nanargmax(column), 1])
        except RuntimeError:
            continue
        param_unc = np.sqrt(np.diag(pcov))
        fig, ax = plt.subplots(1,1, figsize=(8,6))
        ax.scatter(xdata, column, alpha=0.6)
        ax.plot(xdata, gaussian(xdata, *popt), color='black', alpha=0.6)
        if param_unc[2] > 0.75 or np.abs(popt[1] - blueshift_obj.blueshift_rot_crop.shape[1]//2) > 4:
            plt.savefig(f'C:/Users/stijn/Documents/jaar 2/MRP_extras/figures/widthfits/{line}/FAIL_gaussian_fit_{line}_{i}.png')
            plt.close(fig)
            continue
        plt.savefig(f'C:/Users/stijn/Documents/jaar 2/MRP_extras/figures/widthfits/{line}/gaussian_fit_{line}_{i}.png')
        plt.close(fig)

        outflow_fwhm = popt[2] * 2.355 * pixel_size # in arcsec
        hwhm = natural_width(line, outflow_fwhm) / 2
        distance = i * pixel_size
        distances.append(distance) ; widths.append(hwhm)
    return np.array(distances), np.array(widths)

