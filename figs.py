''' In this file, we create figures for the paper. Therefore, this code contains a lot of hard-coded values. '''

import matplotlib as mpl
import numpy as np
import matplotlib.pyplot as plt
import warnings

import cubehandler as ch
import handler1d as h1d
import apertures as ap
from regridding import map_to_var, get_offset, get_source_pixel
import blueshiftmanipulation as bm

def set_defaults():
    ''' Set default values for matplotlib rcParams. '''
    # set default font size for axis labels
    mpl.rcParams['axes.labelsize'] = 16
    mpl.rcParams['xtick.labelsize'] = 12
    mpl.rcParams['ytick.labelsize'] = 12

    # set default legend font size
    mpl.rcParams['legend.fontsize'] = 12

########################
### Aperture figures ###
########################
    
def ap_spec_overview(paper_fig_dir:str) -> None:
    ''' Make figure of spectra overview in the apertures with linecenters marked.'''
    binned_spec = ap.aperture_int_flux('HH26','MIRI')[0]

    datahandler_hh26 = h1d.DataHandling(position=None, mute=True, muteplots=False, source=None)
    linecenters = datahandler_hh26.centers
    for position, lims in zip(['_onsource', '_offsource'], [(-100, 2500), (-20, 200)]):

        fig, ax = plt.subplots(1, 1, figsize=(12, 6))
        wvl = binned_spec[position][0]
        flux = binned_spec[position][1]
        ax.step(wvl, flux, where='mid')
        # plot all linecenters
        for line, center in linecenters.items():
            ax.axvspan(center-0.1, center+0.1, alpha=0.1, color='grey')
            ax.text(center, lims[1]*0.8, line, rotation=90, verticalalignment='bottom', horizontalalignment='center', fontsize=12)
        ax.set_ylim(*lims)
        ax.set_xlabel('Wavelength [micron]')
        ax.set_ylabel('Flux [mJy]')
        plt.savefig(f'{paper_fig_dir}{position}.png', dpi=700, bbox_inches='tight')

#######################
##### Map figures #####
#######################

def HH26_S2_map(paper_fig_dir:str, dict_maps_miri:dict):
    ''' Make figure of S(2) map with source position marked. Bunch of custom settings to make it look nice. '''

    S2_img = dict_maps_miri['HH26']['linefluxes']['(0,0) S(2)'] / 10**(-16)
    S2_coords = dict_maps_miri['HH26']['coordinates']['(0,0) S(2)'].item()
    S2_ra_offset, S2_dec_offset = get_offset(S2_coords, 'HH26')

    fig, ax = plt.subplots(1, 1, figsize=(8, 8))

    img = ax.imshow(S2_img, origin='lower', cmap='Reds', extent=[S2_ra_offset.max(), S2_ra_offset.min(), S2_dec_offset.min(), S2_dec_offset.max()], vmin=0, vmax=5.5)
    ax.scatter(0,0, color='white', marker='o', label='Source', s=200)
    # ax.contour(S2_img, levels=[2.5, 4], alpha=1, extent=[S2_ra_offset.max(), S2_ra_offset.min(), S2_dec_offset.min(), S2_dec_offset.max()], colors='white', linewidths=2)	

    cbar = plt.colorbar(img, ax=ax, orientation='horizontal', pad=0.05, aspect=20, shrink=0.6, ticks=[0, 1, 2, 3, 4, 5], location='top')
    cbar.ax.tick_params(labelsize=12)
    cbar.set_label('Flux [$10^{-16}$ erg/s/cm$^2$]', fontsize=16)

    ax.set_facecolor('black')
    ax.grid(color='white', linestyle='--', alpha=0.2)
    ax.set_xlabel('RA offset [arcsec]')
    ax.set_ylabel('Dec offset [arcsec]')
    ax.legend(loc='upper right')

    ax.set_xticks(np.arange(-2, 5, 2))
    ax.set_yticks(np.arange(-2, 5, 2))
    ax.set_yticklabels(ax.get_yticks())
    ax.set_xticklabels(ax.get_xticks())
    ax.set_xlim(4.1, -2.1)
    ax.set_ylim(-2.1, 5.1)

    # plt.savefig(f'{paper_fig_dir}HH26_S2.png', dpi=1000, bbox_inches='tight')
    plt.show()

def HH26_Sx_map(paper_fig_dir:str, dict_maps_miri:dict):
    ''' Make figure of S(x) map with source position marked. Bunch of custom settings to make it look nice. '''

    for lineflux_map in dict_maps_miri['HH26']['blueshifts'].keys():
        Sx_img = dict_maps_miri['HH26']['blueshifts'][lineflux_map]
        Sx_coords = dict_maps_miri['HH26']['coordinates'][lineflux_map].item()
        Sx_ra_offset, Sx_dec_offset = get_offset(Sx_coords, 'HH26')

        fig, ax = plt.subplots(1, 1, figsize=(8, 8))
        img = ax.imshow(Sx_img, origin='lower', cmap='RdBu_r', extent=[Sx_ra_offset.max(), Sx_ra_offset.min(), Sx_dec_offset.min(), Sx_dec_offset.max()], vmin=-90, vmax=90)
        ax.scatter(0,0, color='white', marker='o', label='Source', s=200)
        # ax.contour(S2_img, levels=[2.5, 4], alpha=1, extent=[S2_ra_offset.max(), S2_ra_offset.min(), S2_dec_offset.min(), S2_dec_offset.max()], colors='white', linewidths=2)	

        cbar = plt.colorbar(img, ax=ax, orientation='vertical', pad=0.05, aspect=20, shrink=0.6, location='right')
        cbar.ax.tick_params(labelsize=12)
        cbar.set_label('Redshift [km/s]', fontsize=16)

        ax.set_facecolor('black')
        ax.grid(color='white', linestyle='--', alpha=0.2)
        ax.set_xlabel('RA offset [arcsec]')
        ax.set_ylabel('Dec offset [arcsec]')
        ax.set_title(f'{lineflux_map}')
        ax.legend(loc='upper right')

        ax.set_xticks(np.arange(-2, 5, 2))
        ax.set_yticks(np.arange(-2, 5, 2))
        ax.set_yticklabels(ax.get_yticks())
        ax.set_xticklabels(ax.get_xticks())
        ax.set_xlim(4.1, -2.1)
        ax.set_ylim(-2.1, 5.1)

        plt.savefig(f'{paper_fig_dir}HH26_{lineflux_map}.png', dpi=200, bbox_inches='tight')
        plt.show()

def T_map(paper_fig_dir:str, dict_maps_miri:dict):
    ''' Make figure of temperature map S(1)-S(5) '''

    t_map = dict_maps_miri['HH26']['Temperature']['Temperature_S(5)_S(1)']
    t_ra_offset, t_dec_offset = get_offset(dict_maps_miri['HH26']['coordinates']['Temperature_S(5)_S(1)'].item(), 'HH26')

    S2_map = dict_maps_miri['HH26']['linefluxes']['(0,0) S(5)'] / 10**(-16)
    S2_ra_offset, S2_dec_offset = get_offset(dict_maps_miri['HH26']['coordinates']['(0,0) S(5)'].item(), 'HH26')

    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    img = ax.imshow(t_map, origin='lower', cmap='Reds', extent=[t_ra_offset.max(), t_ra_offset.min(), t_dec_offset.min(), t_dec_offset.max()], vmin=350, vmax=625)
    ax.contour(S2_map, alpha=1, levels=[np.nanmax(S2_map)/20], extent=[S2_ra_offset.max(), S2_ra_offset.min(), S2_dec_offset.min(), S2_dec_offset.max()], 
               colors='white', linewidths=2, label='S(5) contour')
    ax.scatter(0,0, color='white', marker='o', label='Source', s=200)

    cbar = plt.colorbar(img, ax=ax, orientation='vertical', pad=0.05, aspect=20, shrink=0.6, ticks=[400, 500, 600], location='right')
    cbar.ax.tick_params(labelsize=12)
    cbar.set_label('Temperature [K]', fontsize=16)
    ax.set_facecolor('black')
    ax.grid(color='white', linestyle='--', alpha=0.2)
    ax.set_xlabel('RA offset [arcsec]')
    ax.set_ylabel('Dec offset [arcsec]')

    ax.set_xticks(np.arange(-2, 5, 2))
    ax.set_yticks(np.arange(-2, 5, 2))
    ax.set_xlim(4.1, -2.1)
    ax.set_ylim(-2.1, 4.1)

    # add contour label to legend and add legend to plot
    contour_handle = mpl.lines.Line2D([0], [0], color='white', label='S(5) contour')
    handles, labels = ax.get_legend_handles_labels()
    handles.append(contour_handle)
    ax.legend(handles=handles, loc='upper right')

    plt.savefig(f'{paper_fig_dir}HH26_T.png', bbox_inches='tight', dpi=1000)

def fig_large_T_map(paper_fig_dir:str, dict_maps_miri:dict):
    ''' Make figure of temperature map with only S(2) and S(1). '''

    t_map = dict_maps_miri['HH26']['Temperature']['Temperature_S(2)_S(1)']
    t_ra_offset, t_dec_offset = get_offset(dict_maps_miri['HH26']['coordinates']['Temperature_S(2)_S(1)'].item(), 'HH26')

    S2_map = dict_maps_miri['HH26']['linefluxes']['(0,0) S(2)'] / 10**(-16)
    S2_ra_offset, S2_dec_offset = get_offset(dict_maps_miri['HH26']['coordinates']['(0,0) S(2)'].item(), 'HH26')

    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    img = ax.imshow(t_map, origin='lower', cmap='Reds', extent=[t_ra_offset.max(), t_ra_offset.min(), t_dec_offset.min(), t_dec_offset.max()], vmin=400, vmax=750)
    ax.contour(S2_map, alpha=1, levels=[np.nanmax(S2_map)/3], extent=[S2_ra_offset.max(), S2_ra_offset.min(), S2_dec_offset.min(), S2_dec_offset.max()], 
               colors='white', linewidths=2, label='S(2) contour')
    ax.scatter(0,0, color='white', marker='o', label='Source', s=200)

    cbar = plt.colorbar(img, ax=ax, orientation='vertical', pad=0.05, aspect=20, shrink=0.6, ticks=[400, 500, 600, 700, 800], location='right')
    cbar.ax.tick_params(labelsize=12)
    cbar.set_label('Temperature [K]', fontsize=16)
    ax.set_facecolor('black')
    ax.grid(color='white', linestyle='--', alpha=0.2)
    ax.set_xlabel('RA offset [arcsec]')
    ax.set_ylabel('Dec offset [arcsec]')

    ax.set_xticks(np.arange(-2, 5, 2))
    ax.set_yticks(np.arange(-2, 5, 2))
    ax.set_xlim(4.1, -2.1)
    ax.set_ylim(-2.1, 4.1)

    # add contour label to legend and add legend to plot
    contour_handle = mpl.lines.Line2D([0], [0], color='white', label='S(5) contour')
    handles, labels = ax.get_legend_handles_labels()
    handles.append(contour_handle)
    ax.legend(handles=handles, loc='upper right')

    plt.savefig(f'{paper_fig_dir}HH26_T2.png', bbox_inches='tight', dpi=200)

def fig_N_map(paper_fig_dir:str, dict_maps_miri:dict):
    ''' Make figure of temperature map. '''

    t_map = dict_maps_miri['HH26']['density']['Column density_S(5)_S(1)'] / 1e19
    t_ra_offset, t_dec_offset = get_offset(dict_maps_miri['HH26']['coordinates']['Temperature_S(5)_S(1)'].item(), 'HH26')

    S2_map = dict_maps_miri['HH26']['linefluxes']['(0,0) S(5)'] / 10**(-16)
    S2_ra_offset, S2_dec_offset = get_offset(dict_maps_miri['HH26']['coordinates']['(0,0) S(5)'].item(), 'HH26')

    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    img = ax.imshow(t_map, origin='lower', cmap='Blues', extent=[t_ra_offset.max(), t_ra_offset.min(), t_dec_offset.min(), t_dec_offset.max()])
    ax.contour(S2_map, levels=[np.nanmax(S2_map)/20], alpha=1, extent=[S2_ra_offset.max(), S2_ra_offset.min(), S2_dec_offset.min(), S2_dec_offset.max()], 
               colors='white', linewidths=2)
    ax.scatter(0,0, color='white', marker='o', label='Source', s=200)

    cbar = plt.colorbar(img, ax=ax, orientation='vertical', pad=0.05, aspect=20, shrink=0.6, location='right')
    cbar.ax.tick_params(labelsize=12)
    cbar.set_label('Column density [$10^{19}$ cm$^{-2}$]', fontsize=16)
    ax.set_facecolor('black')
    ax.grid(color='white', linestyle='--', alpha=0.2)
    ax.set_xlabel('RA offset [arcsec]')
    ax.set_ylabel('Dec offset [arcsec]')

    ax.set_xticks(np.arange(-2, 5, 2))
    ax.set_yticks(np.arange(-2, 5, 2))
    ax.set_xlim(4.1, -2.1)
    ax.set_ylim(-2.1, 4.1)

    # add contour label to legend and add legend to plot
    contour_handle = mpl.lines.Line2D([0], [0], color='white', label='S(5) contour')
    handles, labels = ax.get_legend_handles_labels()
    handles.append(contour_handle)
    ax.legend(handles=handles, loc='upper right')

    plt.savefig(f'{paper_fig_dir}HH26_N.png', bbox_inches='tight', dpi=1000)

def fig_nirspec_map(paper_fig_dir:str, dict_maps_nirspec:dict):
    ''' Make figure of NIRSpec map. '''

    for lineflux_map in dict_maps_nirspec['HH26']['linefluxes'].keys():
        Sx_img = dict_maps_nirspec['HH26']['linefluxes'][lineflux_map]
        Sx_coords = dict_maps_nirspec['HH26']['coordinates'][lineflux_map]
        Sx_ra_offset, Sx_dec_offset = get_offset(Sx_coords, 'HH26')

        fig, ax = plt.subplots(1, 1, figsize=(8, 8))
        img = ax.imshow(Sx_img, origin='lower', cmap='RdBu_r', extent=[Sx_ra_offset.max(), Sx_ra_offset.min(), Sx_dec_offset.min(), Sx_dec_offset.max()])
        ax.scatter(0,0, color='white', marker='o', label='Source', s=200)

        cbar = plt.colorbar(img, ax=ax, orientation='vertical', pad=0.05, aspect=20, shrink=0.6, location='right')
        cbar.ax.tick_params(labelsize=12)
        cbar.set_label('Line flux [erg/s/cm$^2$]', fontsize=16)

        ax.set_facecolor('black')
        ax.grid(color='white', linestyle='--', alpha=0.2)
        ax.set_xlabel('RA offset [arcsec]')
        ax.set_ylabel('Dec offset [arcsec]')
        ax.set_title(f'{lineflux_map}')
        ax.legend(loc='upper right')

        ax.set_xticks(np.arange(-2, 5, 2))
        ax.set_yticks(np.arange(-2, 5, 2))
        ax.set_yticklabels(ax.get_yticks())
        ax.set_xticklabels(ax.get_xticks())
        ax.set_xlim(4.1, -2.1)
        ax.set_ylim(-2.1, 5.1)

        plt.savefig(f'{paper_fig_dir}HH26_{lineflux_map}_nirspec.png', dpi=200, bbox_inches='tight')
        plt.show()

def velocity_across_axis(dict_maps_miri:dict):
    # make the figure of jet axis distance vs radial velocity
    from matplotlib.pyplot import grid, jet
    from skimage.measure import profile_line

    source = 'HH26'
    jet_angle = 47
    jet_length = 20
    colors = plt.cm.viridis(np.linspace(0,1,len(dict_maps_miri[source]['linefluxes'].keys())))
    markers = ['^', 's', '^', 'v', 'd', 'p', '^']
    linestyles = [':', '--', '-.', '-', ':', '--', '-.']

    fig, ax = plt.subplots(nrows=1, ncols=len(dict_maps_miri[source]['linefluxes'].keys()), figsize=(30,6), gridspec_kw={'wspace':0.3, 'hspace':0.3})
    fig2, ax2 = plt.subplots(figsize=(6,8))
    ax2.axvline(0, color='black', linestyle='--')
    for i,line in enumerate(dict_maps_miri[source]['linefluxes'].keys()):
        ax[i].set_title(f'{source} {line}')
        blueshift_map = dict_maps_miri[source]['blueshifts'][line]

        ra = dict_maps_miri['HH26']['coordinates'][line].item()['ra'][0,:] # access using .item() because npzfile stores the dict as a numpy array
        dec = dict_maps_miri['HH26']['coordinates'][line].item()['dec'][:,0] # access using .item() because npzfile stores the dict as a numpy array
        source_pixel = get_source_pixel('HH26', (ra, dec))

        # convert axis to au instead of arcsec
        pixelsize = np.abs(ra[1] - ra[0]) * 3600 # in arcsec
        d = 400 # pc; distance to HH26
        pixelsize = pixelsize * d # in au

        vrads, ax[i] = bm.v_across_jet(blueshift_map, source_pixel, jet_angle, jet_length=jet_length, width=6, n_points=10, ax=ax[i])
        ax2 = bm.median_v_across(vrads, jet_width=13, pixelsize=pixelsize, ax=ax2, 
                                ax_kwargs_scat={'color':colors[i], 'marker':markers[i%6], 's':25, 'alpha':0.8}, ax_kwargs_line={'color':colors[i], 'linewidth':3})
        ax2.set_xlabel('distance from jet [au]')
        ax2.set_ylabel('radial velocity [km/s]')

    ax2.set_xlim([-700, 500])
    plt.show()

def main():
    paper_fig_dir = 'C:/Users/stijn/Documents/jaar 2/MRP_extras/figures/paper_figs/'
    set_defaults()

    # ap_spec_overview('HH26')
    warnings.filterwarnings('ignore')
    dict_maps_miri, dict_maps_nirspec, source_coords = map_to_var('HH26')
    # HH26_S2_map(paper_fig_dir, dict_maps_miri)
    # fig_nirspec_map(paper_fig_dir, dict_maps_nirspec)
    velocity_across_axis(dict_maps_miri)

if __name__ == '__main__':
    main()