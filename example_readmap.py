import numpy as np
from collections import defaultdict

def readmaps_nirspec(path_base, source):
    '''
    Read .npz files and store them in a dictionary.
    '''

    maps_nirspec = defaultdict(dict)
    properties = ['linefluxes', 'linefluxes_unc', 'blueshifts', 'sigmas', 'coordinates']
    for i, property in enumerate(properties):
        data = np.load(f'stored_maps/HH26_{property}_nirspec.npz', allow_pickle=True)
        for key in data.keys():
            maps_nirspec[source][property] = data[key].item()
            for line in maps_nirspec[source][property].keys():
                # set 0 values to nan so that bgcolor can be set to black
                maps_nirspec[source][property][line][maps_nirspec[source][property][line] == 0] = np.nan
    return maps_nirspec

def print_dict_structure(maps):
    print('Structure of dictionary:')
    for key in maps.keys():
        print(f'All the sources (now only HH26): {key}')
        print(f'All the properties for {key}: \n {maps[key].keys()}')
        print(f'All the keys for each property: \n {maps[key]["coordinates"].keys()}')
        
    # therefore to access the (1,0) S(1) integrated line fluxes map you should do:
    s1_map = maps['HH26']['linefluxes']['(1,0) S(1)']
    # and to access the coordinates of the map:
    s1_coords = maps['HH26']['coordinates']['(1,0) S(1)']
    s1_coords_ra = s1_coords['ra']
    s1_coords_dec = s1_coords['dec']
    print(f'So each pixel has flux, ra coord, dec coord: \n {s1_map.shape} \n {s1_coords_ra.shape} \n {s1_coords_dec.shape}')


def main():
    path_base = 'stored_maps/' # path to folder where .npz files are stored
    source = 'HH26'
    maps_nirspec = readmaps_nirspec(path_base, source)
    print_dict_structure(maps_nirspec)

if __name__ == '__main__':
    main()