'''
With this file, we read the maps from the .npz files. 
This file exists exclusively to use for the run_app.ipynb, as there are some hardcoded values so as not to run the whole algorithm.
E.g., don't fit the lines for systemic velocity each run; just use a hardcoded value.
'''

import numpy as np
import glob
from collections import defaultdict
from astropy.coordinates import SkyCoord

def read_stored_maps(source:str) -> tuple[dict, dict]:
    ''' Read stored maps from the stored_maps folder for [source] and return the miri and nirspec maps as dict'''

    dict_maps_miri = defaultdict(dict)
    dict_maps_nirspec = defaultdict(dict)
    dict_maps_miri[source] = defaultdict(dict)
    dict_maps_nirspec[source] = defaultdict(dict)

    # add miri maps to dict 
    for file in glob.glob(f'stored_maps/{source}*.npz'):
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

    # add nirspec maps to dict (only for HH26)
    if source == 'HH26': 
        properties = ['linefluxes', 'linefluxes_unc', 'blueshifts', 'sigmas', 'coordinates']
        for i, property in enumerate(properties):
            data = np.load(f'stored_maps/HH26_{property}_nirspec.npz', allow_pickle=True)
            for key in data.keys():
                dict_maps_nirspec[source][property] = data[key].item()
                for line in dict_maps_nirspec[source][property].keys():
                    # set 0 values to nan so that bgcolor can be set to black
                    dict_maps_nirspec[source][property][line][dict_maps_nirspec[source][property][line] == 0] = np.nan

    return dict_maps_miri, dict_maps_nirspec

def source_coords_str() -> dict[str, list[str]]:
    ''' Get string coordinates of source in format 'ra dec' for each source. '''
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
    """ Get the pixel coordinates of the source in the map given the source name and the image coordinates.
        im_coords must be passed as a tuple of (ra, dec) coordinates. """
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

def shift_to_sys_v(blueshifts, inclination:float=40):
    ''' Shift blueshift images to systemic velocity. 
        Takes blueshifts in km/s (because this is what system_v has as units), inclination in degrees.
    '''
    system_v = 9.9 # hardcoded value for systemic velocity: this is where I fit lines in the full codebase
    blueshifts -= system_v
    blueshifts /= np.cos(np.radians(inclination)) 
    return blueshifts

def map_to_var(source:str) -> tuple[dict, dict, tuple]:
    ''' Run utility functions to read the stored map data and save it in variables. 
        Utility functions get source coordinates, shift blueshift to v in the rest frame \\
        Return dict of MIRI and NIRSPEC maps and source coordinates in degrees. '''
    dict_maps_miri, dict_maps_nirspec = read_stored_maps(source=source)
    source_coords = get_source_coords(source)
    # for source in dict_maps_miri.keys():
    #     if source == 'HH26':
    #         for key in dict_maps_miri[source]['blueshifts'].keys():
    #             dict_maps_miri[source]['blueshifts'][key] = shift_to_sys_v(dict_maps_miri[source]['blueshifts'][key])
    #         for key in dict_maps_nirspec[source]['blueshifts'].keys():
    #             dict_maps_nirspec[source]['blueshifts'][key] = shift_to_sys_v(dict_maps_nirspec[source]['blueshifts'][key])
                
    return dict_maps_miri, dict_maps_nirspec, source_coords