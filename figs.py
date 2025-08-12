''' This file is to create the paper figures'''

import matplotlib as mpl
import numpy as np
import matplotlib.pyplot as plt
import warnings
import os
from scipy.optimize import curve_fit
import handler1d as h1d
import apertures as ap
import regridding as rg
from regridding import map_to_var, get_offset
import blueshiftmanipulation as bm
import glob

def set_defaults():
    ''' Set default values for matplotlib rcParams. '''
    # set default font size for axis labels
    mpl.rcParams['axes.labelsize'] = 16
    mpl.rcParams['xtick.labelsize'] = 14
    mpl.rcParams['ytick.labelsize'] = 14

    # set default legend font size
    mpl.rcParams['legend.fontsize'] = 14

def standard_layout(fig:mpl.figure.Figure, ax:mpl.axes.Axes, img:mpl.image.AxesImage, lim_range:tuple=(-2, 4), cbar_label:str='Empty',
                    cbar_kwargs:dict={'orientation':'vertical', 'pad':0.05, 'aspect':20, 'shrink':0.6, 'location':'right'},
                    grid_kwargs:dict={'color':'white', 'linestyle':'--', 'alpha':0.4},
                    ):
    ''' 
    Set standard layout for all figures: 
    - add source scatterpoint at (0,0)
    - custom colorbar, on the right of the image, slightly shrunk and padded
    - black background color (NaNs) with white grid
    - axis RA and Dec offset [arcsec] 
    - ticks every 1 arcsec labels
    - limits

    Parameters
    ----------
    fig: plt.figure object
    ax: plt.axis object
    img: output of ax.imshow()
    lim_range: tuple
        Tuple with min and max range for both axes, i.e. (-2, 4) for RA and Dec offsets in arcsec.
    cbar_label: str (optional)
        Label for the colorbar, default is 'Empty'.
    cbar_kwargs: dict (optional)
        Dictionary with keyword arguments for colorbar, default is:
        {'orientation':'vertical', 'pad':0.05, 'aspect':20, 'shrink':0.6, 'location':'right'}.
    grid_kwargs: dict (optional)
        Dictionary with keyword arguments for grid, default is:
        {'color':'white', 'linestyle':'--', 'alpha':0.4}.

    Returns
    -------
    fig: plt.figure object
    ax: plt.axis object
    '''
    fig, ax = plt.subplots()
    img = ax.imshow()
    ax.scatter(0,0, color='grey', marker='*', s=500, edgecolors='white',zorder=10)

    cbar = plt.colorbar(img, ax=ax, **cbar_kwargs)
    cbar.ax.tick_params(labelsize=14)
    cbar.set_label(cbar_label, fontsize=16)

    ax.set_facecolor('black')
    ax.grid(**grid_kwargs)
    ax.set_xlabel(r"$\Delta$ RA ['']")
    ax.set_ylabel(r"$\Delta$ Dec ['']")

    ax.set_xticks(np.arange(lim_range[0], lim_range[1]+1, 1))
    ax.set_yticks(np.arange(lim_range[0], lim_range[1]+1, 1))
    ax.set_xlim(lim_range[1]+0.1, lim_range[0]-0.1)
    ax.set_ylim(lim_range[0]-0.1, lim_range[1]+0.1)

    return fig, ax, cbar

def categorical_sequential_colorbar(fig, lines_to_plot, cmap):
    ''' 
    Create colorbar for categorical data with sequential colors.
    Uses fig to add a new axis on which the colorbar is plotted; 
    sets lines_to_plot as ticks on the colorbar in the middle of each bin.
    '''

    ax2 = fig.add_axes([0.95, 0.2, 0.03, 0.6])
    bounds = np.arange(0, len(lines_to_plot)+1, 1)
    norm = mpl.colors.BoundaryNorm(bounds, len(lines_to_plot))
    cb = mpl.colorbar.ColorbarBase(ax2, cmap=cmap, norm=norm,
        spacing='proportional', boundaries=bounds, format='%1i')
    cb.set_ticks(np.arange(0.5, len(lines_to_plot), 1)) # set colorbar ticks in middle of each bin
    cb.set_ticklabels(lines_to_plot, fontsize=14)
    # cb.set_label("Distance to source ['']", fontsize=16, labelpad=10)
    return fig

def find_miri_psf_width(transition:str, source:str):
    ''' Find the PSF width for a given transition and source. '''
    miri_dir = r'C:/Users/stijn/Documents/jaar 2/MRP_data/MIRI_'+source
    filenames_miri = np.sort(glob.glob(os.path.join(miri_dir,"*s3d.fits"))).reshape((4,3))[:,::-1].reshape((12))
    linecenters = h1d.DataHandling().centers
    linecenter = {transition: linecenters[transition]}
    psf_finder = rg.Regridding(filenames=filenames_miri, linecenters=linecenter, source=source)
    psf_x, psf_y = psf_finder.get_gauss_psf_width(transition)
    return psf_x, psf_y

def find_nirspec_psf_width(source:str='HH26'):
    ''' Find the PSF width for (1,0) S(1) in NIRSpec. '''
    nirspec_dir = r'C:/Users/stijn/Documents/jaar 2/MRP_data/NIRSpec'
    filenames_nirspec = glob.glob(os.path.join(nirspec_dir,"*s3d.fits"))
    linecenter = {'(1,0) S(1)':2.1218}
    psf_finder = rg.Regridding(filenames=filenames_nirspec, linecenters=linecenter, source=source)
    psf_x, psf_y = psf_finder.get_gauss_psf_width('(1,0) S(1)')
    print(psf_x*2.355, psf_y*2.355)
    return psf_x, psf_y

def psf_in_corner(ax, psf_x, psf_y, offset, color='white'):
    ''' Add PSF to the bottom right corner of the plot as ellipse. '''
    # get axis limits
    xlims = ax.get_xlim() ; ylims = ax.get_ylim()
    psf = mpl.patches.Ellipse((xlims[1] + offset, ylims[0] + offset),
                              width=psf_x*2.355, height=psf_y*2.355,
                              edgecolor=color, facecolor='white', linewidth=2)
    ax.add_patch(psf)
    # draw box around psf so it is visible
    # box = mpl.patches.Rectangle((xlims[1] + offset - psf_x*2.355*1.25, ylims[0] + offset - psf_y*2.355*1.25),
    #                             width=psf_x*2.355*2.5, height=psf_y*2.355*2.5,
    #                             edgecolor='yellow', facecolor='none', linewidth=2)
    # ax.add_patch(box)
    # ax.text(xlims[1] + offset + psf_x*2.355*2, ylims[0] + offset + psf_y*2.355*2.5, 'PSF', fontsize=14, color='yellow')
    return ax

########################
### Aperture figures ###
########################
    
def ap_spec_overview(paper_fig_dir:str) -> None:
    ''' Make figure of spectra overview in the apertures with linecenters marked.'''
    binned_spec = ap.aperture_int_flux('HH26','MIRI')[0]

    datahandler_hh26 = h1d.DataHandling(position=None, mute=True, muteplots=False, source=None)
    linecenters = datahandler_hh26.centers
    for position, lims in zip(['_onsource', '_offsource'], [(-10, 1600), (-10, 100)]):

        fig, ax = plt.subplots(1, 1, figsize=(10, 4))
        wvl = binned_spec[position][0]
        flux = binned_spec[position][1]
        ax.step(wvl, flux, where='mid', color='black')
        # plot all linecenters
        for line, center in linecenters.items():
            if line[-4:] == 'S(0)':
                continue
            ax.axvspan(center-0.1, center+0.1, alpha=0.1, color='grey')
            ax.text(center, lims[1]*0.78, line[-4:], rotation=90, verticalalignment='bottom', horizontalalignment='center', fontsize=16, color='green')
        ax.text(0.935, 0.9, 'H$_2$ 0-0', verticalalignment='bottom', horizontalalignment='center', fontsize=16, color='green', transform=ax.transAxes)
        ax.set_ylim(*lims)
        ax.set_xlabel(r'Wavelength [$\mu$m]')
        ax.set_ylabel('Flux [mJy]')
        ax.set_xlim((4.7, 20))
        # plt.savefig(f'{paper_fig_dir}{position}.png', dpi=700, bbox_inches='tight')
        plt.savefig(f'{paper_fig_dir}{position}_miri.pdf', bbox_inches='tight')
        # plt.show()
        plt.close()

def ap_spec_overview_nirspec(paper_fig_dir:str) -> None:
    ''' Make figure of spectra overview in the apertures with linecenters marked.'''
    binned_spec = ap.aperture_int_flux('HH26', 'NIRSpec')[0]
    linecenters = {'(1,0) S(5)':1.8358, '(1,0) S(4)':1.8920, '(1,0) S(3)':1.9576, '(1,0) S(2)':2.0338, '(1,0) S(1)':2.1218, '(1,0) S(0)':2.2233,
                   '(1,0) S(6)':1.7880, '(1,0) S(7)':1.7480, '(1,0) S(8)':1.7147, '(1,0) Q(7)':2.4999}

    for position, xlims, ylims in zip(['_offsource', '_midsource'], [(1.69,2.53), (1.69,2.53)] ,[(-0.35, 1.0), (-0.35, 2.5)]):
        fig, ax = plt.subplots(1, 1, figsize=(10, 4))
        wvl = binned_spec[position][0]
        flux = binned_spec[position][1]
        flux[flux==0] = np.nan
        ax.step(wvl, flux, where='mid', color='black')
        for line, center in linecenters.items():
            ax.axvspan(center-0.005, center+0.005, alpha=0.1, color='grey')
            ax.text(center, ylims[1]*0.6, line[-4:], rotation=90, verticalalignment='bottom', horizontalalignment='center', fontsize=16, color='blue')
        ax.text(0.935, 0.9, 'H$_2$ 1-0', verticalalignment='bottom', horizontalalignment='center', fontsize=16, color='blue', transform=ax.transAxes)
        ax.set_ylim(*ylims)
        ax.set_xlim(*xlims)
        ax.set_xlabel(r'Wavelength [$\mu$m]')
        ax.set_ylabel('Flux [mJy]')
        # plt.savefig(f'{paper_fig_dir}{position}_nirspec.png', dpi=700, bbox_inches='tight')
        plt.savefig(f'{paper_fig_dir}{position}_nirspec.pdf', bbox_inches='tight')
        # plt.show()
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

def HH26_S2_map(paper_fig_dir:str, dict_maps_miri:dict, dict_maps_nirspec:dict):
    ''' Make figure of S(2) map with source position marked. Bunch of custom settings to make it look nice. '''

    S2_img = dict_maps_miri['HH26']['linefluxes']['(0,0) S(2)'] / 10**(-16)
    S2_coords = dict_maps_miri['HH26']['coordinates']['(0,0) S(2)']
    S2_ra_offset, S2_dec_offset = get_offset(S2_coords, 'HH26')

    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    img = ax.imshow(S2_img, origin='lower', cmap='Blues', extent=[S2_ra_offset.max(), S2_ra_offset.min(), S2_dec_offset.min(), S2_dec_offset.max()], vmin=0, vmax=np.nanpercentile(S2_img, 95))
    CO_parabola_coords = CO_parabola()
    ax.plot(CO_parabola_coords[0], CO_parabola_coords[1], color='white', linestyle='--', linewidth=2)
    fig, ax, cbar = standard_layout(fig, ax, img, cbar_label='Flux [$10^{-16}$ erg/s/cm$^2$]', lim_range=(-2, 4.8), cbar_kwargs={'orientation':'horizontal', 'pad':0.13, 'aspect':20, 'shrink':0.7, 'location':'bottom'})
    ax.text(4.6, -1.5, r'$^{12}$CO extent', color='white', fontsize=16, verticalalignment='bottom', horizontalalignment='left')
    ax.text(-0.2, -0.52, 'Source', color='white', fontsize=16, verticalalignment='bottom', horizontalalignment='left')
    ax.text(4.3, 4.2, 'Jet axis', color='white', fontsize=16, verticalalignment='bottom', horizontalalignment='left')
    # plot jet axis, straight line from source 
    ax.plot([0, 5.6*np.cos(47/180*np.pi)], [0, 5.6*np.sin(47/180 *np.pi)], color='white', linestyle='dotted', linewidth=2)
    ax.text(0.65, 0.92, r'H$_2$ 0-0 S(2)', fontsize=18, transform=ax.transAxes, color='deepskyblue', backgroundcolor='black')
    psf_x, psf_y = find_miri_psf_width('(0,0) S(2)', 'HH26')
    ax = psf_in_corner(ax, psf_x, psf_y, offset=psf_y*2.355/2+0.1)

    S1_img = dict_maps_nirspec['HH26']['linefluxes']['(1,0) S(1)'] / 10**(-15)
    S1_img[S1_img==0] = np.nan
    S1_coords = dict_maps_nirspec['HH26']['coordinates']['(1,0) S(1)']
    S1_ra_offset, S1_dec_offset = get_offset(S1_coords, 'HH26')
    ax.contour(S1_img, levels=[np.nanmax(S1_img)/15, np.nanmax(S1_img)/3.5], extent=[S1_ra_offset.max(), S1_ra_offset.min(), S1_dec_offset.min(), S1_dec_offset.max()], colors='white', linewidths=2)
    plt.savefig(f'{paper_fig_dir}HH26_S2.png', dpi=1000, bbox_inches='tight')

def HH26_10S1_map(paper_fig_dir:str, dict_maps_nirspec:dict):
    ''' Make figure of (1,0) S(1) map with source position marked. Bunch of custom settings to make it look nice. '''

    S1_img = dict_maps_nirspec['HH26']['linefluxes']['(1,0) S(1)'] / 10**(-15)
    S1_img[S1_img==0] = np.nan
    S1_coords = dict_maps_nirspec['HH26']['coordinates']['(1,0) S(1)']
    S1_ra_offset, S1_dec_offset = get_offset(S1_coords, 'HH26')

    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    img = ax.imshow(S1_img, origin='lower', cmap='Blues', extent=[S1_ra_offset.max(), S1_ra_offset.min(), S1_dec_offset.min(), S1_dec_offset.max()], vmin=0, vmax=np.nanpercentile(S1_img, 90))
    fig, ax, cbar = standard_layout(fig, ax, img, cbar_label='Flux [$10^{-15}$ erg/s/cm$^2$]', lim_range=(-1, 2.5), cbar_kwargs={'orientation':'horizontal', 'pad':0.13, 'aspect':20, 'shrink':0.7, 'location':'bottom'})
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position('right')
    ax.plot([0, 6*np.cos(47/180*np.pi)], [0, 6*np.sin(47/180 *np.pi)], color='white', linestyle='dotted', linewidth=2)
    ax.text(0.65, 0.92, r'H$_2$ 1-0 S(1)', fontsize=18, transform=ax.transAxes, color='deepskyblue', backgroundcolor='black')
    psf_x, psf_y = find_nirspec_psf_width()
    ax = psf_in_corner(ax, psf_x, psf_y, offset=0.3)
    plt.savefig(f'{paper_fig_dir}HH26_10S1.png', dpi=1000, bbox_inches='tight')

def map00s2_with_apertures(paper_fig_dir:str, dict_maps_miri:dict):
    ''' Make figure of S(2) map with source position marked. Bunch of custom settings to make it look nice. '''

    S2_img = dict_maps_miri['HH26']['linefluxes']['(0,0) S(2)'] / 10**(-16)
    S2_coords = dict_maps_miri['HH26']['coordinates']['(0,0) S(2)']
    S2_ra_offset, S2_dec_offset = get_offset(S2_coords, 'HH26')

    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    img = ax.imshow(S2_img, origin='lower', cmap='Blues', extent=[S2_ra_offset.max(), S2_ra_offset.min(), S2_dec_offset.min(), S2_dec_offset.max()], vmin=0, vmax=np.nanpercentile(S2_img, 90))
    fig, ax, cbar = standard_layout(fig, ax, img, cbar_label='Flux [$10^{-16}$ erg/s/cm$^2$]', lim_range=(-2, 4.8), cbar_kwargs={'orientation':'vertical', 'location':'right', 'pad':0.05, 'aspect':20, 'shrink':0.8})

    ap_center_offsets = ap.get_aperture_offsets('HH26')
    for i in range(ap_center_offsets.shape[0]):
        coords = ap_center_offsets[i]
        if i < 2:
            aperture = mpl.patches.Circle(coords, 0.75/1.5, edgecolor='green', facecolor='none', linewidth=5)
            ax.add_patch(aperture)
    plt.savefig(f'{paper_fig_dir}HH26_S2_apt.png', dpi=1000, bbox_inches='tight')
    plt.show()

def map10s1_with_apertures(paper_fig_dir:str, dict_maps_nirspec:dict):
    ''' Make figure of NIRSpec map. Circles indicate NIRSpec apertures for near onsource, and for offsource. '''

    for lineflux_map in ['(1,0) S(1)']:
        cmap = plt.cm.get_cmap('Greens_r', 5)
        colors = cmap(np.arange(5))
        Sx_img = dict_maps_nirspec['HH26']['linefluxes'][lineflux_map] / 10**(-15)
        Sx_img[Sx_img==0] = np.nan
        Sx_coords = dict_maps_nirspec['HH26']['coordinates'][lineflux_map]
        Sx_ra_offset, Sx_dec_offset = get_offset(Sx_coords, 'HH26')

        fig, ax = plt.subplots(1, 1, figsize=(8, 8))
        img = ax.imshow(Sx_img, origin='lower', cmap='Blues', extent=[Sx_ra_offset.max(), Sx_ra_offset.min(), Sx_dec_offset.min(), Sx_dec_offset.max()],
                        vmin=0, vmax=np.nanpercentile(Sx_img, 90))
        fig, ax, cbar = standard_layout(fig, ax, img, lim_range=(-1, 2), cbar_label='Flux [$10^{-15}$ erg/s/cm$^2$]', cbar_kwargs={'orientation':'horizontal', 'location':'top', 'pad':0.04, 'aspect':20, 'shrink':0.8})
        # add circle for NIRSpec aperture
        ap_center_offsets = ap.get_aperture_offsets('HH26')
        for i in range(ap_center_offsets.shape[0]):
            coords = ap_center_offsets[i]
            if i in [2,4]:
                NIRSpec_aperture = mpl.patches.Circle(coords, 0.75/3.5, edgecolor=colors[-i-1], facecolor='none', linewidth=3, linestyle='dashed')
            elif i in [3]:
                NIRSpec_aperture = mpl.patches.Circle(coords, 0.75/3.5, edgecolor=colors[-i-1], facecolor='none', linewidth=3)
            else: continue
            ax.add_patch(NIRSpec_aperture)
        ax.text(0.63, 0.92, r'H$_2$ 1-0 S(1)', fontsize=22, transform=ax.transAxes, color='deepskyblue', backgroundcolor='black')
        ax.tick_params(axis='both', labelsize=18)
        ax.set_xlabel(r"$\Delta$ RA ['']", fontsize=20)
        ax.set_ylabel(r"$\Delta$ Dec ['']", fontsize=20)
        psf_x, psf_y = find_nirspec_psf_width()
        ax = psf_in_corner(ax, psf_x, psf_y, offset=0.3)
        cbar.ax.tick_params(labelsize=18)
        cbar.set_label('Flux [$10^{-15}$ erg/s/cm$^2$]', fontsize=20)
        plt.savefig(f'{paper_fig_dir}HH26_{lineflux_map}_nirspec.png', bbox_inches='tight', dpi=800)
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
    fig, ax, cbar = standard_layout(fig, ax, img, cbar_label='Flux [$10^{-16}$ erg/s/cm$^2$]')
    # plt.savefig(f'{paper_fig_dir}HH26_S4.png', dpi=1000, bbox_inches='tight')
    plt.show()

def HH26_lineflux_maps(paper_fig_dir:str, dict_maps_miri:dict):
    ''' Make figure of lineflux maps with source position marked. Bunch of custom settings to make it look nice. '''
    map_counter = 0
    fig, axes = plt.subplots(2, 3, figsize=(15, 10), sharex=True, sharey=True, gridspec_kw={'hspace':-0.3, 'wspace':0.3})
    for lineflux_map in list(dict_maps_miri['HH26']['linefluxes'].keys())[::-1]:
        if lineflux_map in ['(0,0) S(0)', '(0,0) S(6)', '(0,0) S(8)']:
            continue
        map_counter += 1
        ax = axes.flatten()[map_counter-1]

        Sx_img = dict_maps_miri['HH26']['linefluxes'][lineflux_map] / 10**(-16)
        Sx_coords = dict_maps_miri['HH26']['coordinates'][lineflux_map]
        Sx_ra_offset, Sx_dec_offset = get_offset(Sx_coords, 'HH26')

        img = ax.imshow(Sx_img, origin='lower', cmap='Blues', extent=[Sx_ra_offset.max(), Sx_ra_offset.min(), Sx_dec_offset.min(), Sx_dec_offset.max()], vmax=np.nanpercentile(Sx_img, 95))
        fig, ax, cbar = standard_layout(fig, ax, img, cbar_label=r'Flux [$10^{-16}$ erg/s/cm$^2$]')
        ax.text(0.05, 0.065, fr'H$_2$ 0-0 {lineflux_map[-4:]}', fontsize=14, transform=ax.transAxes, color='deepskyblue', backgroundcolor='black')
        if map_counter not in [1, 4]:
            ax.set_ylabel('')
        if map_counter not in [4, 5, 6]:
            ax.set_xlabel('')
        psf_label = '(0,0) S(2)' if lineflux_map=='(0,0) S(1)' else lineflux_map # S1 psf fitting doesnt work, use S(2) which is in same channel.
        psf_x, psf_y = find_miri_psf_width(psf_label, 'HH26')
        ax = psf_in_corner(ax, psf_x, psf_y, offset=psf_y*2.355/2+0.1)

        # add circle for NIRSpec aperture
        if map_counter == 1:
            ap_center_offsets = ap.get_aperture_offsets('HH26')
            for i in range(ap_center_offsets.shape[0]):
                coords = ap_center_offsets[i]
                if i == 1:
                    NIRSpec_aperture = mpl.patches.Circle(coords, 0.75/1.5, edgecolor='green', facecolor='none', linewidth=5)
                else: continue
                ax.add_patch(NIRSpec_aperture)
    plt.savefig(f'{paper_fig_dir}HH26_lineflux_maps.pdf', bbox_inches='tight')

def HH26_blueshift_maps(paper_fig_dir:str, dict_maps_miri:dict):
    ''' Make figure of blueshift maps with source position marked. Bunch of custom settings to make it look nice. '''
    map_counter = 0
    fig, axes = plt.subplots(2, 3, figsize=(15, 10), sharex=True, sharey=True, gridspec_kw={'hspace':0.00, 'wspace':0.2})
    for lineflux_map in list(dict_maps_miri['HH26']['linefluxes'].keys())[::-1]:
        if lineflux_map in ['(0,0) S(0)', '(0,0) S(6)', '(0,0) S(8)']:
            continue
        map_counter += 1
        ax = axes.flatten()[map_counter-1]

        Sx_img = dict_maps_miri['HH26']['blueshifts'][lineflux_map]
        Sx_coords = dict_maps_miri['HH26']['coordinates'][lineflux_map]
        Sx_ra_offset, Sx_dec_offset = get_offset(Sx_coords, 'HH26')

        img = ax.imshow(Sx_img, origin='lower', cmap='RdBu_r', extent=[Sx_ra_offset.max(), Sx_ra_offset.min(), Sx_dec_offset.min(), Sx_dec_offset.max()], vmin=-50, vmax=50)
        fig, ax, cbar = standard_layout(fig, ax, img, cbar_label=r'Velocity [km/s]')
        cbar.remove()
        ax.text(0.05, 0.065, fr'H$_2$ 0-0 {lineflux_map[-4:]}', fontsize=14, transform=ax.transAxes, color='deepskyblue', backgroundcolor='black')
        if map_counter not in [1, 4]:
            ax.set_ylabel('')
        if map_counter not in [4, 5, 6]:
            ax.set_xlabel('')
        psf_label = '(0,0) S(2)' if lineflux_map=='(0,0) S(1)' else lineflux_map # S1 psf fitting doesnt work, use S(2) which is in same channel.
        psf_x, psf_y = find_miri_psf_width(psf_label, 'HH26')
        ax = psf_in_corner(ax, psf_x, psf_y, offset=psf_y*2.355/2+0.1)
    # add colorbar for whole figure
    fig.subplots_adjust(right=0.9)
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    cbar = fig.colorbar(img, cax=cbar_ax)
    cbar.set_label(r'v$_{\mathrm{rad}}$ [km/s]', fontsize=16)
    plt.savefig(f'{paper_fig_dir}HH26_blueshiftmaps.pdf', bbox_inches='tight')

def T_map(paper_fig_dir:str, dict_maps_miri:dict):
    ''' Make figure of temperature map S(1)-S(5) '''

    t_map = dict_maps_miri['HH26']['Temperature']['Temperature_S(5)_S(1)']
    t_ra_offset, t_dec_offset = get_offset(dict_maps_miri['HH26']['coordinates']['Temperature_S(5)_S(1)'], 'HH26')

    npzfile = np.load(os.getcwd()+f'/stored_maps/HH26_S4reg.npz')
    S4_reg_map = npzfile['s4_regridded'] / 10**(-16)
    S1_coords = dict_maps_miri['HH26']['coordinates']['(0,0) S(1)']
    S1_ra_offset, S1_dec_offset = get_offset(S1_coords, 'HH26')

    S2_map = dict_maps_miri['HH26']['linefluxes']['(0,0) S(2)'] / 10**(-16)
    S2_ra_offset, S2_dec_offset = get_offset(dict_maps_miri['HH26']['coordinates']['(0,0) S(2)'], 'HH26')

    mask_detections = S4_reg_map > 0.25
    t_map[~mask_detections] = np.nan # display only where S(4) is detected - by eye determined that this is for regridded S4 > 0.25e-16

    fig, ax = plt.subplots(1, 1, figsize=(5.5, 5.5))
    img = ax.imshow(t_map, origin='lower', cmap='Reds', extent=[t_ra_offset.max(), t_ra_offset.min(), t_dec_offset.min(), t_dec_offset.max()], vmin=450, vmax=600)
    ax.contour(S2_map, alpha=1, levels=[np.nanmax(S2_map)/3.5], extent=[S2_ra_offset.max(), S2_ra_offset.min(), S2_dec_offset.min(), S2_dec_offset.max()], 
               colors='white', linewidths=2, label='S(5) contour')
    fig, ax, cbar = standard_layout(fig, ax, img, cbar_label='Temperature [K]', lim_range=(-0.5, 3), cbar_kwargs={'orientation':'horizontal', 'pad':0.05, 'aspect':20, 'shrink':0.8, 'location':'top', 'ticks':np.arange(450, 601, 50)})

    # add contour label to legend and add legend to plot
    contour_handle = mpl.lines.Line2D([0], [0], color='white', label='0-0 S(2)')
    handles, labels = ax.get_legend_handles_labels()
    handles.append(contour_handle)
    ax.legend(handles=handles, loc='upper right')
    psf_x, psf_y = find_miri_psf_width('(0,0) S(2)', 'HH26')
    ax = psf_in_corner(ax, psf_x, psf_y, offset=psf_y*2.355/2+0.1)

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
    fig, ax, cbar = standard_layout(fig, ax, img, cbar_label='Temperature [K]')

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
    fig, ax, cbar = standard_layout(fig, ax, img, cbar_label=r'Column density [$10^{19}$ cm$^{-2}$]', lim_range=(-0.5, 3),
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
        fig, ax, cbar = standard_layout(fig, ax, img, lim_range=(-1, 2), cbar_label='Line flux [$10^{-14}$ erg/s/cm$^2$]')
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
        fig, ax, cbar = standard_layout(fig, ax, img, lim_range=(-1, 2), cbar_label=r'v$_{\mathrm{rad}}$ [km/s]')
        ax.legend(loc='upper right')
        ax.set_title(f'{line}')
        # plt.savefig(f'{paper_fig_dir}HH26_{line}_v_nirspec.png', dpi=200, bbox_inches='tight')
        plt.savefig(f'{paper_fig_dir}HH26_{line}_v_nirspec.pdf', bbox_inches='tight')
        # plt.show()

def velocity_across_jetaxis(paper_fig_dir:str, dict_maps_miri:dict, lines_to_plot:list=['(0,0) S(5)', '(0,0) S(4)', '(0,0) S(3)', '(0,0) S(2)', '(0,0) S(1)']) -> None:
    ''' Make figure of jet axis distance vs radial velocity. '''
    # colors = plt.cm.viridis(np.linspace(0.3,1,len(lines_to_plot)))
    cmap = plt.cm.get_cmap('viridis', len(lines_to_plot))
    markers = ['^', 's', 'p', 'v', 'd']
    shifts = [-30, 0, 20, 30, 40]

    fig, ax = plt.subplots(figsize=(6,8))
    for i,line in enumerate(lines_to_plot[::-1]):
        color = cmap.colors[i]
        marker = markers[i]
        ax = bm.plot_v_profile(dict_maps_miri, line, mode='across', color=color, marker=marker, ax=ax, shift=shifts[i])
    if ax is not None:
        ax.set_xlabel('Distance to jet [au]')
        ax.set_ylabel(r'v$_{\mathrm{rad}}$ + offset [km/s]')
        ax.axvline(0, color='black', linestyle='--')
        ax.set_xlim(-1100, 1280)
        fig = categorical_sequential_colorbar(fig, lines_to_plot[::-1], cmap)
        plt.savefig(f'{paper_fig_dir}HH26_vacross_yesfit.pdf', bbox_inches='tight')
        plt.show()

def velocity_along_jetaxis(paper_fig_dir:str, dict_maps_miri:dict, lines_to_plot:list=['(0,0) S(5)', '(0,0) S(4)', '(0,0) S(3)', '(0,0) S(2)', '(0,0) S(1)']) -> None:
    cmap = plt.cm.get_cmap('viridis', len(lines_to_plot))
    markers = ['^', 's', 'p', 'v', 'd']
    shifts = [-30, -10, 0, 15, 30]

    fig, axs = plt.subplots(nrows=2, ncols=1, figsize=(6,8), sharex=True, gridspec_kw={'height_ratios': [1, 3], 'hspace':0.075})
    for i,line in enumerate(lines_to_plot[::-1]):
        color = cmap.colors[i]
        marker = markers[i]
        axs[1] = bm.plot_v_profile(dict_maps_miri, line, mode='along', color=color, marker=marker, ax=axs[1], shift=shifts[i])
        # ax = bm.plot_v_along(dict_maps_miri, line, color, marker, ax)
    if axs is not None:
        # add 1-0 S(1) manually to the plot and colormap, should pretty simple to compute and plot automatically but not feeling it
        s1_dists = np.array([0,0.34,0.78,1.14,1.63]) * 400 / np.sin(40*np.pi/180)
        s1_vels = [34.8,60.2,79.5,93.2,103]
        axs[0].scatter(s1_dists, s1_vels, color='red', marker='o', alpha=0.6)
        plot_dists = np.linspace(min(s1_dists),max(s1_dists)+1000,50)
        fit = curve_fit(lambda x,a,b,c: a*np.exp(-b*x) + c, s1_dists, s1_vels, p0=(5,1/200, 50))
        axs[0].plot(plot_dists, fit[0][0]*np.exp(-fit[0][1]*plot_dists) + fit[0][2], color='red', linewidth=2)
        axs[0].axhline(120, color='black', linestyle='--', alpha=0.5)
        for element in ['1.0', '0.0', '0.0', '1.0']:
            cmap.colors = np.append(cmap.colors, element)
        line_labels = [f'0-0 {line[-4:]}' for line in lines_to_plot[::-1]] + ['1-0 S(1)']
        cmap.colors = [float(i) for i in cmap.colors]
        cmap = mpl.colors.ListedColormap([ tuple(cmap.colors[i:i+4]) for i in range(0, len(cmap.colors), 4)])
        axs[1].set_xlabel('Deprojected distance to source [au]')
        axs[1].set_ylabel(r'v$_{\mathrm{rad}}$ + offset [km/s]')
        axs[0].set_ylabel(r'v$_{\mathrm{corr}}$ [km/s]')
        axs[0].set_yticks(np.arange(40, 121, 40))
        axs[0].set_ylim(25, 130)
        fig = categorical_sequential_colorbar(fig, line_labels, cmap)
        plt.savefig(f'{paper_fig_dir}HH26_valong.pdf', bbox_inches='tight')
        # plt.show()

def opening_angle(paper_fig_dir:str, dict_maps_miri:dict, lines:list=['(0,0) S(1)', '(0,0) S(2)', '(0,0) S(3)', '(0,0) S(5)']):
    ''' Make figure of opening angle vs distance to source. '''
    cmap = plt.cm.get_cmap('viridis', len(lines)+1)
    cmap = mpl.colors.ListedColormap([cmap.colors[i] for i in range(len(cmap.colors)) if i != 3]) # we don't plot S(4) so skip color
    cmap.colors = cmap.colors[::-1] # revert because S(5) will be on the bottom in the figure
    markers = ['^', 's', 'p', 'v', 'd']

    fig, axs = plt.subplots(figsize=(6,10), nrows=2, ncols=1, sharex=True, gridspec_kw={'height_ratios': [1.5, 2.5], 'hspace':0.075})
    for i,line in enumerate(lines):
        distances, widths = bm.fit_width_gaussians(dict_maps_miri, line)
        distances = distances / np.sin(40*np.pi/180) # deproject distances

        axs[0].scatter(distances, widths, label=line, color=cmap.colors[-i-1], marker=markers[i])
        if line == '(0,0) S(5)': # recollimation very fast so only line fit first 5 points
            anglefit = np.polyfit(distances[:6], widths[:6], 1)
        else:
            anglefit = np.polyfit(distances, widths, 1)
        axs[0].plot(distances, anglefit[0]*distances + anglefit[1], color=cmap.colors[-i-1], linestyle='--')

        x_intercept = -anglefit[1] / anglefit[0]
        angle_distances = distances - x_intercept
        opening_angles = np.arctan(widths/angle_distances) * 180/np.pi * 2
        axs[1].scatter(distances, opening_angles, label=line, color=cmap.colors[-i-1], marker=markers[i]) # -i-1 because reversed
        fit = np.polyfit(distances, opening_angles, 1)
        axs[1].plot(distances, fit[0]*distances + fit[1], color=cmap.colors[-i-1], linestyle='--')
    fig = categorical_sequential_colorbar(fig, lines[::-1], cmap)
    axs[1].set_xlabel(r"z ['']")
    axs[1].set_ylabel(r'$\theta_{\mathrm{FWHM}}$ [$\degree$]')
    axs[0].set_ylabel(r"Flow FWHM ['']")
    plt.savefig(f'{paper_fig_dir}HH26_opening_angle.pdf', bbox_inches='tight')
    plt.show()

def main():
    paper_fig_dir = 'C:/Users/stijn/Documents/jaar 2/MRP_extras/figures/paper_figs/'
    warnings.filterwarnings('ignore')
    set_defaults()

    dict_maps_miri, dict_maps_nirspec, source_coords = map_to_var('HH26')
    # ap_spec_overview(paper_fig_dir)
    ap_spec_overview_nirspec(paper_fig_dir)
    # HH26_10S1_map(paper_fig_dir, dict_maps_nirspec)
    # map10s1_with_apertures(paper_fig_dir, dict_maps_nirspec)

    # T_map(paper_fig_dir, dict_maps_miri)

    # HH26_S2_map(paper_fig_dir, dict_maps_miri, dict_maps_nirspec)
    # map00s2_with_apertures(paper_fig_dir, dict_maps_miri)
    # HH26_lineflux_maps(paper_fig_dir, dict_maps_miri)
    # HH26_blueshift_maps(paper_fig_dir, dict_maps_miri)

    # opening_angle(paper_fig_dir, dict_maps_miri)
    # velocity_across_jetaxis(paper_fig_dir, dict_maps_miri)
    # velocity_along_jetaxis(paper_fig_dir, dict_maps_miri)

if __name__ == '__main__':
    main()