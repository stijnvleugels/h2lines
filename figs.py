''' In this file, we create figures for the paper. Therefore, this code contains a lot of hard-coded values. '''

import matplotlib as mpl
import numpy as np
import matplotlib.pyplot as plt
import warnings
import os

from pyproj import transform

import cubehandler as ch
import handler1d as h1d
import apertures as ap
from regridding import map_to_var, get_offset
import blueshiftmanipulation as bm

def set_defaults():
    ''' Set default values for matplotlib rcParams. '''
    # set default font size for axis labels
    mpl.rcParams['axes.labelsize'] = 16
    mpl.rcParams['xtick.labelsize'] = 12
    mpl.rcParams['ytick.labelsize'] = 12

    # set default legend font size
    mpl.rcParams['legend.fontsize'] = 12

def standard_layout(fig, ax, img, lim_range = (-2, 4),
                    cbar_label='Empty',
                    cbar_kwargs={'orientation':'vertical', 'pad':0.05, 'aspect':20, 'shrink':0.6, 'location':'right'},
                    grid_kwargs={'color':'white', 'linestyle':'--', 'alpha':0.4},
                    ):
    ''' Set standard layout for all figures: 
        - add source scatterpoint at (0,0)
        - custom colorbar, on the right of the image, slightly shrunk and padded
        - black background color (NaNs) with white grid
        - axis RA and Dec offset [arcsec] 
        - ticks every 1 arcsec labels
        - limits

        Input:
        `fig`: plt.figure object,
        `ax`: plt.axis object,
        `img`: output of ax.imshow(),
        `lim_range`: tuple with min and max range for both axes,
        `cbar_label`: label for colorbar,
        `cbar_kwargs`: dictionary with keyword arguments for colorbar,
        `grid_kwargs`: dictionary with keyword arguments for grid. \\
        Output:
        `fig`: plt.figure object,
        `ax`: plt.axis object.
    '''

    ax.scatter(0,0, color='grey', marker='*', label='Source', s=500, edgecolors='white',zorder=10)

    cbar = plt.colorbar(img, ax=ax, **cbar_kwargs)
    cbar.ax.tick_params(labelsize=12)
    cbar.set_label(cbar_label, fontsize=16)

    ax.set_facecolor('black')
    ax.grid(**grid_kwargs)
    ax.set_xlabel('RA offset [arcsec]')
    ax.set_ylabel('Dec offset [arcsec]')

    ax.set_xticks(np.arange(lim_range[0], lim_range[1]+1, 1))
    ax.set_yticks(np.arange(lim_range[0], lim_range[1]+1, 1))
    ax.set_xlim(lim_range[1]+0.1, lim_range[0]-0.1)
    ax.set_ylim(lim_range[0]-0.1, lim_range[1]+0.1)

    return fig, ax

def categorical_sequential_colorbar(fig, lines_to_plot, cmap):
    ''' Create colorbar for categorical data with sequential colors.
        Uses fig to add a new axis on which the colorbar is plotted; 
        sets lines_to_plot as ticks on the colorbar in the middle of each bin.
    '''
    ax2 = fig.add_axes([0.95, 0.2, 0.03, 0.6])
    bounds = np.arange(0, len(lines_to_plot)+1, 1)
    norm = mpl.colors.BoundaryNorm(bounds, cmap.N)
    cb = mpl.colorbar.ColorbarBase(ax2, cmap=cmap, norm=norm,
        spacing='proportional', boundaries=bounds, format='%1i')
    cb.set_ticks(np.arange(0.5, len(lines_to_plot), 1)) # set colorbar ticks in middle of each bin
    cb.set_ticklabels(lines_to_plot)
    return fig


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
        plt.close()

def ap_spec_overview_nirspec(paper_fig_dir:str) -> None:
    ''' Make figure of spectra overview in the apertures with linecenters marked.'''
    binned_spec = ap.aperture_int_flux('HH26', 'NIRSpec')[0]
    linecenters = {'(1,0) S(5)':1.8358, '(1,0) S(4)':1.8920, '(1,0) S(3)':1.9576, '(1,0) S(2)':2.0338, '(1,0) S(1)':2.1218, '(1,0) S(0)':2.2233}

    for position, xlims, ylims in zip(['_offsource', '_midsource'], [(1.7,5.0), (1.7,5.0)] ,[(-0.5, 1.3), (-0.5, 4)]):
        fig, ax = plt.subplots(1, 1, figsize=(12, 6))
        wvl = binned_spec[position][0]
        flux = binned_spec[position][1]
        ax.step(wvl, flux, where='mid')
        for line, center in linecenters.items():
            ax.axvspan(center-0.01, center+0.01, alpha=0.1, color='grey')
            ax.text(center, ylims[1]*0.6, line, rotation=90, verticalalignment='bottom', horizontalalignment='center', fontsize=12)
        ax.set_ylim(*ylims)
        ax.set_xlim(*xlims)
        ax.set_xlabel('Wavelength [micron]')
        ax.set_ylabel('Flux [mJy]')
        plt.savefig(f'{paper_fig_dir}{position}_nirspec.png', dpi=700, bbox_inches='tight')
        plt.show()
        plt.close()

#######################
##### Map figures #####
#######################

def CO_parabola() -> np.ndarray:
    ''' Create parabola for CO jet. Returns coordinates of parabola as array[ra, dec] in arcsec.'''
    jet_angle = 47
    ra = np.linspace(-10, 10, 100)
    parabola = 0.2 * ra ** 2
    parabola_rotated = parabola * np.cos(-np.radians(jet_angle)) + ra * np.sin(-np.radians(jet_angle))
    new_ra = ra * np.cos(-np.radians(jet_angle)) - parabola * np.sin(-np.radians(jet_angle))
    parabola_coords = np.array([new_ra, parabola_rotated])
    
    return parabola_coords

def HH26_S2_map(paper_fig_dir:str, dict_maps_miri:dict):
    ''' Make figure of S(2) map with source position marked. Bunch of custom settings to make it look nice. '''

    S2_img = dict_maps_miri['HH26']['linefluxes']['(0,0) S(2)'] / 10**(-16)
    S2_coords = dict_maps_miri['HH26']['coordinates']['(0,0) S(2)']
    S2_ra_offset, S2_dec_offset = get_offset(S2_coords, 'HH26')

    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    img = ax.imshow(S2_img, origin='lower', cmap='Reds', extent=[S2_ra_offset.max(), S2_ra_offset.min(), S2_dec_offset.min(), S2_dec_offset.max()], vmin=0, vmax=5.5)
    CO_parabola_coords = CO_parabola()
    ax.plot(CO_parabola_coords[0], CO_parabola_coords[1], color='white', linestyle='--', linewidth=2)
    # ax.contour(S2_img, levels=[2.5, 4], alpha=1, extent=[S2_ra_offset.max(), S2_ra_offset.min(), S2_dec_offset.min(), S2_dec_offset.max()], colors='white', linewidths=2)	
    fig, ax = standard_layout(fig, ax, img, cbar_label='Flux [$10^{-16}$ erg/s/cm$^2$]', lim_range=(-2, 4.8), cbar_kwargs={'orientation':'horizontal', 'pad':0.13, 'aspect':20, 'shrink':0.7, 'location':'bottom'})
    ax.text(3.8, -1.5, r'$^{12}$CO extent', color='white', fontsize=16, verticalalignment='bottom', horizontalalignment='left')
    ax.text(-0.3, -0.2, 'HH26 IRS', color='white', fontsize=16, verticalalignment='bottom', horizontalalignment='left')
    ax.text(4.3, 4.2, 'Jet axis', color='white', fontsize=16, verticalalignment='bottom', horizontalalignment='left')
    # plot jet axis, straight line from source 
    ax.plot([0, 5.6*np.cos(47/180*np.pi)], [0, 5.6*np.sin(47/180 *np.pi)], color='white', linestyle='dotted', linewidth=2)
    ax.set_title('0-0 S(2)', fontsize=16)
    plt.savefig(f'{paper_fig_dir}HH26_S2.png', dpi=1000, bbox_inches='tight')
    plt.show()

def HH26_10S1_map(paper_fig_dir:str, dict_maps_nirspec:dict):
    ''' Make figure of (1,0) S(1) map with source position marked. Bunch of custom settings to make it look nice. '''

    S1_img = dict_maps_nirspec['HH26']['linefluxes']['(1,0) S(1)'] / 10**(-15)
    S1_img[S1_img==0] = np.nan
    S1_coords = dict_maps_nirspec['HH26']['coordinates']['(1,0) S(1)']
    S1_ra_offset, S1_dec_offset = get_offset(S1_coords, 'HH26')

    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    img = ax.imshow(S1_img, origin='lower', cmap='Reds', extent=[S1_ra_offset.max(), S1_ra_offset.min(), S1_dec_offset.min(), S1_dec_offset.max()], vmin=0, vmax=9)
    fig, ax = standard_layout(fig, ax, img, cbar_label='Flux [$10^{-15}$ erg/s/cm$^2$]', lim_range=(-1, 2.5), cbar_kwargs={'orientation':'horizontal', 'pad':0.13, 'aspect':20, 'shrink':0.7, 'location':'bottom'})
    ax.set_title('1-0 S(1)', fontsize=16)
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position('right')
    ax.plot([0, 6*np.cos(47/180*np.pi)], [0, 6*np.sin(47/180 *np.pi)], color='white', linestyle='dotted', linewidth=2)
    plt.savefig(f'{paper_fig_dir}HH26_10S1.png', dpi=1000, bbox_inches='tight')
    plt.show()

def map10s1_with_apertures(paper_fig_dir:str, dict_maps_nirspec:dict):
    ''' Make figure of NIRSpec map. Circles indicate NIRSpec apertures for near onsource, and for offsource. '''

    for lineflux_map in ['(1,0) S(1)']:
        Sx_img = dict_maps_nirspec['HH26']['linefluxes'][lineflux_map] / 10**(-14)
        Sx_img[Sx_img==0] = np.nan
        Sx_coords = dict_maps_nirspec['HH26']['coordinates'][lineflux_map]
        Sx_ra_offset, Sx_dec_offset = get_offset(Sx_coords, 'HH26')

        fig, ax = plt.subplots(1, 1, figsize=(8, 8))
        img = ax.imshow(Sx_img, origin='lower', cmap='Reds', extent=[Sx_ra_offset.max(), Sx_ra_offset.min(), Sx_dec_offset.min(), Sx_dec_offset.max()],
                        vmin=0, vmax=np.nanpercentile(Sx_img, 90))
        fig, ax = standard_layout(fig, ax, img, lim_range=(-1, 2), cbar_label='Line flux [$10^{-14}$ erg/s/cm$^2$]',cbar_kwargs={'orientation':'horizontal', 'location':'top', 'pad':0.05, 'aspect':20, 'shrink':0.8})
        # add circle for NIRSpec aperture
        ap_center_offsets = ap.get_aperture_offsets('HH26')
        for i in range(ap_center_offsets.shape[0]):
            coords = ap_center_offsets[i]
            if i == 0:
                continue # skip onsource aperture
            if i == 2:
                NIRSpec_aperture = mpl.patches.Circle(coords, 0.75/3.5, edgecolor='C00', facecolor='none', linewidth=5, linestyle='dashed')
            else:
                NIRSpec_aperture = mpl.patches.Circle(coords, 0.75/3.5, edgecolor='C00', facecolor='none', linewidth=5)
            ax.add_patch(NIRSpec_aperture)
        plt.savefig(f'{paper_fig_dir}HH26_{lineflux_map}_nirspec.png', dpi=400, bbox_inches='tight')
        plt.show()

def HH26_S4_contour(paper_fig_dir:str, dict_maps_miri:dict):
    ''' Make figure of S(4) map with source position marked. Bunch of custom settings to make it look nice. '''
    npzfile = np.load(os.getcwd()+f'/stored_maps/HH26_S4reg.npz')
    S4_reg_map = npzfile['S4_reg'] / 10**(-16)
    S4_img = dict_maps_miri['HH26']['linefluxes']['(0,0) S(4)'] / 10**(-16)
    S4_coords = dict_maps_miri['HH26']['coordinates']['(0,0) S(4)']
    S1_coords = dict_maps_miri['HH26']['coordinates']['(0,0) S(1)']
    S4_ra_offset, S4_dec_offset = get_offset(S4_coords, 'HH26')
    S1_ra_offset, S1_dec_offset = get_offset(S1_coords, 'HH26')

    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    img = ax.imshow(S4_img, origin='lower', cmap='Reds', extent=[S4_ra_offset.max(), S4_ra_offset.min(), S4_dec_offset.min(), S4_dec_offset.max()], vmin=0, vmax=5.5)
    ax.contour(S4_reg_map, levels=[1, 2.5, 4], alpha=1, extent=[S1_ra_offset.max(), S1_ra_offset.min(), S1_dec_offset.min(), S1_dec_offset.max()], colors='white', linewidths=2)	
    fig, ax = standard_layout(fig, ax, img, cbar_label='Flux [$10^{-16}$ erg/s/cm$^2$]')
    # plt.savefig(f'{paper_fig_dir}HH26_S4.png', dpi=1000, bbox_inches='tight')
    plt.show()

def HH26_lineflux_maps(paper_fig_dir:str, dict_maps_miri:dict):
    ''' Make figure of lineflux maps with source position marked. Bunch of custom settings to make it look nice. '''

    for lineflux_map in dict_maps_miri['HH26']['linefluxes'].keys():
        Sx_img = dict_maps_miri['HH26']['linefluxes'][lineflux_map] / 10**(-16)
        Sx_coords = dict_maps_miri['HH26']['coordinates'][lineflux_map]
        Sx_ra_offset, Sx_dec_offset = get_offset(Sx_coords, 'HH26')

        fig, ax = plt.subplots(1, 1, figsize=(8, 8))
        img = ax.imshow(Sx_img, origin='lower', cmap='Reds', extent=[Sx_ra_offset.max(), Sx_ra_offset.min(), Sx_dec_offset.min(), Sx_dec_offset.max()], vmax=np.nanpercentile(Sx_img, 95))
        # ax.contour(S2_img, levels=[2.5, 4], alpha=1, extent=[S2_ra_offset.max(), S2_ra_offset.min(), S2_dec_offset.min(), S2_dec_offset.max()], colors='white', linewidths=2)	
        fig, ax = standard_layout(fig, ax, img, cbar_label=r'Flux [$10^{-16}$ erg/s/cm$^2]')
        ax.legend()
        ax.set_title(f'{lineflux_map}')
        # plt.savefig(f'{paper_fig_dir}HH26_{lineflux_map}.png', dpi=200, bbox_inches='tight')
        plt.savefig(f'{paper_fig_dir}HH26_{lineflux_map}_lineflux.pdf', bbox_inches='tight')
        # plt.show()

def HH26_blueshift_maps(paper_fig_dir:str, dict_maps_miri:dict):
    ''' Make figure of blueshift maps with source position marked. Bunch of custom settings to make it look nice. '''

    for lineflux_map in dict_maps_miri['HH26']['blueshifts'].keys():
        Sx_blueshift_img = dict_maps_miri['HH26']['blueshifts'][lineflux_map]
        Sx_coords = dict_maps_miri['HH26']['coordinates'][lineflux_map]
        Sx_ra_offset, Sx_dec_offset = get_offset(Sx_coords, 'HH26')

        fig, ax = plt.subplots(1, 1, figsize=(8, 8))
        img = ax.imshow(Sx_blueshift_img, origin='lower', cmap='RdBu_r', extent=[Sx_ra_offset.max(), Sx_ra_offset.min(), Sx_dec_offset.min(), Sx_dec_offset.max()], vmin=-90, vmax=90)
        # ax.contour(S2_img, levels=[2.5, 4], alpha=1, extent=[S2_ra_offset.max(), S2_ra_offset.min(), S2_dec_offset.min(), S2_dec_offset.max()], colors='white', linewidths=2)	
        fig, ax = standard_layout(fig, ax, img, cbar_label='Velocity [km/s]')
        ax.legend()
        ax.set_title(f'{lineflux_map}')
        plt.savefig(f'{paper_fig_dir}HH26_{lineflux_map}.png', dpi=200, bbox_inches='tight')
        # plt.savefig(f'{paper_fig_dir}HH26_{lineflux_map}_vel.pdf', bbox_inches='tight')
        # plt.show()

def T_map(paper_fig_dir:str, dict_maps_miri:dict):
    ''' Make figure of temperature map S(1)-S(5) '''

    t_map = dict_maps_miri['HH26']['Temperature']['Temperature_S(5)_S(1)']
    t_ra_offset, t_dec_offset = get_offset(dict_maps_miri['HH26']['coordinates']['Temperature_S(5)_S(1)'], 'HH26')

    npzfile = np.load(os.getcwd()+f'/stored_maps/HH26_S4reg.npz')
    S4_reg_map = npzfile['S4_reg'] / 10**(-16)
    S1_coords = dict_maps_miri['HH26']['coordinates']['(0,0) S(1)']
    S1_ra_offset, S1_dec_offset = get_offset(S1_coords, 'HH26')

    S2_map = dict_maps_miri['HH26']['linefluxes']['(0,0) S(2)'] / 10**(-16)
    S2_ra_offset, S2_dec_offset = get_offset(dict_maps_miri['HH26']['coordinates']['(0,0) S(2)'], 'HH26')

    mask_detections = S4_reg_map > 1
    t_map[~mask_detections] = np.nan # display only where S(4) is detected - by eye determined that this is for regridded S4 > 1e-16

    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    img = ax.imshow(t_map, origin='lower', cmap='Reds', extent=[t_ra_offset.max(), t_ra_offset.min(), t_dec_offset.min(), t_dec_offset.max()], vmin=480, vmax=600)
    # ax.contour(S4_reg_map, levels=[1, 2.5, 4], alpha=1, extent=[S1_ra_offset.max(), S1_ra_offset.min(), S1_dec_offset.min(), S1_dec_offset.max()], colors='white', linewidths=2)
    ax.contour(S2_map, alpha=1, levels=[np.nanmax(S2_map)/3], extent=[S2_ra_offset.max(), S2_ra_offset.min(), S2_dec_offset.min(), S2_dec_offset.max()], 
               colors='white', linewidths=2, label='S(5) contour')
    fig, ax = standard_layout(fig, ax, img, cbar_label='Temperature [K]', lim_range=(-0.5, 3))

    # add contour label to legend and add legend to plot
    contour_handle = mpl.lines.Line2D([0], [0], color='white', label='S(2) contour')
    handles, labels = ax.get_legend_handles_labels()
    handles.append(contour_handle)
    ax.legend(handles=handles, loc='upper right')

    plt.savefig(f'{paper_fig_dir}HH26_T.png', bbox_inches='tight', dpi=300)
    plt.show()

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
    fig, ax = standard_layout(fig, ax, img, cbar_label='Temperature [K]')

    # add contour label to legend and add legend to plot
    contour_handle = mpl.lines.Line2D([0], [0], color='white', label='S(5) contour')
    handles, labels = ax.get_legend_handles_labels()
    handles.append(contour_handle)
    ax.legend(handles=handles, loc='upper right')
    plt.savefig(f'{paper_fig_dir}HH26_T2.png', bbox_inches='tight', dpi=200)

def fig_N_map(paper_fig_dir:str, dict_maps_miri:dict):
    ''' Make figure of column density map. '''

    N_map = dict_maps_miri['HH26']['density']['Column density_S(5)_S(1)'] / 10**19
    N_ra_offset, N_dec_offset = get_offset(dict_maps_miri['HH26']['coordinates']['Temperature_S(5)_S(1)'], 'HH26')

    npzfile = np.load(os.getcwd()+f'/stored_maps/HH26_S4reg.npz')
    S4_reg_map = npzfile['S4_reg'] / 10**(-16)
    S1_coords = dict_maps_miri['HH26']['coordinates']['(0,0) S(1)']
    S1_ra_offset, S1_dec_offset = get_offset(S1_coords, 'HH26')

    S2_map = dict_maps_miri['HH26']['linefluxes']['(0,0) S(2)'] / 10**(-16)
    S2_ra_offset, S2_dec_offset = get_offset(dict_maps_miri['HH26']['coordinates']['(0,0) S(2)'], 'HH26')

    mask_detections = S4_reg_map > 1
    N_map[~mask_detections] = np.nan # display only where S(4) is detected - by eye determined that this is for regridded S4 > 1e-16

    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    img = ax.imshow(N_map, origin='lower', cmap='Blues', extent=[N_ra_offset.max(), N_ra_offset.min(), N_dec_offset.min(), N_dec_offset.max()])
    # ax.contour(S4_reg_map, levels=[1, 2.5, 4], alpha=1, extent=[S1_ra_offset.max(), S1_ra_offset.min(), S1_dec_offset.min(), S1_dec_offset.max()], colors='white', linewidths=2)
    ax.contour(S2_map, alpha=1, levels=[np.nanmax(S2_map)/3], extent=[S2_ra_offset.max(), S2_ra_offset.min(), S2_dec_offset.min(), S2_dec_offset.max()], 
               colors='white', linewidths=2, label='S(5) contour')
    fig, ax = standard_layout(fig, ax, img, cbar_label=r'Column density [$10^{19}$ cm$^{-2}$]', lim_range=(-0.5, 3),
                              cbar_kwargs={'orientation':'vertical', 'pad':0.05, 'aspect':20, 'shrink':0.8, 'location':'right',
                                           'ticks':np.arange(0, 2.51, 0.5)})

    # add contour label to legend and add legend to plot
    contour_handle = mpl.lines.Line2D([0], [0], color='white', label='S(2) contour')
    handles, labels = ax.get_legend_handles_labels()
    handles.append(contour_handle)
    ax.legend(handles=handles, loc='upper right')

    plt.savefig(f'{paper_fig_dir}HH26_N.png', bbox_inches='tight', dpi=1000)
    plt.show()

def nirspec_lineflux_map(paper_fig_dir:str, dict_maps_nirspec:dict):
    ''' Make figure of NIRSpec map. Circles indicate NIRSpec apertures for near onsource, and for offsource. '''

    for lineflux_map in dict_maps_nirspec['HH26']['linefluxes'].keys():
        Sx_img = dict_maps_nirspec['HH26']['linefluxes'][lineflux_map] / 10**(-14)
        Sx_img[Sx_img==0] = np.nan
        Sx_coords = dict_maps_nirspec['HH26']['coordinates'][lineflux_map]
        Sx_ra_offset, Sx_dec_offset = get_offset(Sx_coords, 'HH26')

        fig, ax = plt.subplots(1, 1, figsize=(8, 8))
        img = ax.imshow(Sx_img, origin='lower', cmap='Reds', extent=[Sx_ra_offset.max(), Sx_ra_offset.min(), Sx_dec_offset.min(), Sx_dec_offset.max()],
                        vmin=0, vmax=np.nanpercentile(Sx_img, 90))
        fig, ax = standard_layout(fig, ax, img, lim_range=(-1, 2), cbar_label='Line flux [$10^{-14}$ erg/s/cm$^2$]')
        ax.legend(loc='upper right')
        ax.set_title(f'{lineflux_map}')
        plt.savefig(f'{paper_fig_dir}HH26_{lineflux_map}_nirspec.png', dpi=200, bbox_inches='tight')
        # plt.savefig(f'{paper_fig_dir}HH26_{lineflux_map}_nirspec.pdf', bbox_inches='tight')
        plt.show()

def nirspec_velocity_map(paper_fig_dir:str, dict_maps_nirspec:dict):
    ''' Make figure of NIRSpec map. '''

    for line in dict_maps_nirspec['HH26']['blueshifts'].keys():
        Sx_img = dict_maps_nirspec['HH26']['blueshifts'][line]
        Sx_img[Sx_img==0] = np.nan
        Sx_coords = dict_maps_nirspec['HH26']['coordinates'][line]
        Sx_ra_offset, Sx_dec_offset = get_offset(Sx_coords, 'HH26')

        fig, ax = plt.subplots(1, 1, figsize=(8, 8))
        img = ax.imshow(Sx_img, origin='lower', cmap='RdBu_r', extent=[Sx_ra_offset.max(), Sx_ra_offset.min(), Sx_dec_offset.min(), Sx_dec_offset.max()],
                        vmin=-120, vmax=120)
        fig, ax = standard_layout(fig, ax, img, lim_range=(-1, 2), cbar_label='Velocity [km/s]')
        ax.legend(loc='upper right')
        ax.set_title(f'{line}')
        # plt.savefig(f'{paper_fig_dir}HH26_{line}_v_nirspec.png', dpi=200, bbox_inches='tight')
        plt.savefig(f'{paper_fig_dir}HH26_{line}_v_nirspec.pdf', bbox_inches='tight')
        # plt.show()

def velocity_across_jetaxis(paper_fig_dir:str, dict_maps_miri:dict, lines_to_plot:list=['(0,0) S(5)', '(0,0) S(2)', '(0,0) S(1)']) -> None:
    ''' Make figure of jet axis distance vs radial velocity. '''
    # colors = plt.cm.viridis(np.linspace(0.3,1,len(lines_to_plot)))
    cmap = plt.cm.get_cmap('viridis', len(lines_to_plot))
    markers = ['^', 's', '^', 'v', 'd', 'p', '^']

    fig, ax = plt.subplots(figsize=(6,8))
    for i,line in enumerate(lines_to_plot[::-1]):
        color = cmap.colors[i]
        marker = markers[i%6]
        # ax = bm.plot_median_v_across(dict_maps_miri, line, color, marker, ax, shift=2*(i-1))
        ax = bm.plot_v_profile(dict_maps_miri, line, mode='across', color=color, marker=marker, ax=ax, shift=i*10)
    if ax is not None:
        ax.set_xlabel('Distance to jet [au]')
        ax.set_ylabel('Velocity + offset [km/s]')
        ax.axvline(0, color='black', linestyle='--')
        ax.set_xlim(-1100, 1100)
        fig = categorical_sequential_colorbar(fig, lines_to_plot[::-1], cmap)
        # plt.savefig(f'{paper_fig_dir}HH26_vacross_yesfit.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'{paper_fig_dir}HH26_vacross_yesfit.pdf', bbox_inches='tight')
        plt.show()

def velocity_along_jetaxis(paper_fig_dir:str, dict_maps_miri:dict, lines_to_plot:list=['(0,0) S(5)', '(0,0) S(4)', '(0,0) S(3)', '(0,0) S(2)', '(0,0) S(1)']) -> None:
    cmap = plt.cm.get_cmap('viridis', len(lines_to_plot))
    markers = ['^', 's', '^', 'v', 'd', 'p', '^']

    fig, ax = plt.subplots(figsize=(8,6))
    for i,line in enumerate(lines_to_plot[::-1]):
        color = cmap.colors[i]
        marker = markers[i%6]
        ax = bm.plot_v_profile(dict_maps_miri, line, mode='along', color=color, marker=marker, ax=ax, shift=i*10)
        # ax = bm.plot_v_along(dict_maps_miri, line, color, marker, ax)
    if ax is not None:
        ax.set_xlabel('Distance to source-disk plane [au]')
        ax.set_ylabel('Velocity + offset [km/s]')
        fig = categorical_sequential_colorbar(fig, lines_to_plot[::-1], cmap)
        # plt.savefig(f'{paper_fig_dir}HH26_valong.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'{paper_fig_dir}HH26_valong.pdf', bbox_inches='tight')
        plt.show()


def main():
    paper_fig_dir = 'C:/Users/stijn/Documents/jaar 2/MRP_extras/figures/paper_figs/'
    warnings.filterwarnings('ignore')
    set_defaults()

    dict_maps_miri, dict_maps_nirspec, source_coords = map_to_var('HH26')
    ap_spec_overview_nirspec(paper_fig_dir)
    map10s1_with_apertures(paper_fig_dir, dict_maps_nirspec)
    # HH26_S2_map(paper_fig_dir, dict_maps_miri)
    # HH26_10S1_map(paper_fig_dir, dict_maps_nirspec)
    # fig_N_map(paper_fig_dir, dict_maps_miri)
    # T_map(paper_fig_dir, dict_maps_miri)
    # HH26_S4_contour(paper_fig_dir, dict_maps_miri)
    # HH26_blueshift_maps(paper_fig_dir, dict_maps_miri)
    # HH26_lineflux_maps(paper_fig_dir, dict_maps_miri)
    # nirspec_lineflux_map(paper_fig_dir, dict_maps_nirspec)
    # nirspec_velocity_map(paper_fig_dir, dict_maps_nirspec)
    # velocity_across_jetaxis(paper_fig_dir, dict_maps_miri, lines_to_plot=['(0,0) S(5)','(0,0) S(4)','(0,0) S(3)','(0,0) S(2)','(0,0) S(1)'])
    # velocity_along_jetaxis(paper_fig_dir, dict_maps_miri)

if __name__ == '__main__':
    main()