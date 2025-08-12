'''
Perform analysis of MIRI and NIRSpec data in apertures, instead of per-pixel.
'''

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.style as style
import matplotlib as mpl
import handler1d as dh1d
import cubehandler as ch
import rotationdiagram as rd
import plotly.express as px
from figs import categorical_sequential_colorbar

def set_defaults():
    ''' Set default values for matplotlib rcParams. '''
    # set default font size for axis labels
    mpl.rcParams['axes.labelsize'] = 16
    mpl.rcParams['xtick.labelsize'] = 12
    mpl.rcParams['ytick.labelsize'] = 12

    # set default legend font size
    mpl.rcParams['legend.fontsize'] = 12
    style.use('tableau-colorblind10')

def get_constants(source) -> tuple[str, str, dict, dict]:
    ''' 
    Set bunch of constants e.g. directories, coordinates, line centers, etc.

    Parameters
    ----------
    source : str
        Name of the source for which to get the constants

    Returns
    -------
    miri_dir : str
        Directory with MIRI data
    nir_dir : str
        Directory with NIRSpec data
    annuluscoords_dict : dict
        Dictionary with coordinates for each annulus
    nirspec_centers_manual : dict
        Dictionary with manually determined line centers for NIRSpec
    '''
    if source == 'HH26':
        miri_dir = "./data/MIRI_HH26"
        nir_dir = "./data/NIRSpec_HH26"
        annuluscoords_dict = {  "_onsource":"5h46m03.631s -0d14m49.521s", 
                                "_offsource":"5h46m03.707s -0d14m48.354s",
                                "_midsource":"5h46m03.660s -0d14m49.070s",
                            } 
    else:
        raise ValueError(f'source {source} not recognized; no annulus or data dirs defined. Please set in `get_constants` function.')

    nirspec_centers_manual = {  
                            #    '(1,0) S(9)':1.687, '(1,0) S(8)':1.714, '(1,0) S(7)':1.748, '(1,0) S(6)':1.7880, 
                               '(1,0) S(5)':1.8358, '(1,0) S(4)':1.8920, '(1,0) S(3)':1.9576, '(1,0) S(2)':2.0338, '(1,0) S(1)':2.1218, '(1,0) S(0)':2.2233, 
                            #    '(1,0) O(2)':2.62688, '(1,0) O(3)':2.8025, '(1,0) O(4)':3.0039, '(1,0) O(5)':3.23499,
                            #    '(3,2) S(5)':2.065, '(3,2) S(4)':2.127, '(3,2) S(3)':2.201, '(3,2) S(2)':2.286, '(3,2) S(1)':2.386,
                            #    '(2,1) S(3)':2.072, '(2,1) S(2)':2.154, '(2,1) S(1)':2.247, '(2,1) S(0)':2.355, 
                            #    '(1,0) Q(1)':2.407, '(1,0) Q(2)':2.413, '(1,0) Q(3)':2.423, '(1,0) Q(4)':2.437, '(1,0) Q(5)':2.454, 
                            #    '(0,0) S(9)':4.6947, '(0,0) S(8)':5.0529,
                            #    'Na I doublet1':2.206242, 
                            #    'Na I doublet2':2.208969, 
                            #    'Brackett gamma':2.16612, 
                            }
    
    return miri_dir, nir_dir, annuluscoords_dict, nirspec_centers_manual


def aperture_int_flux(source, instrument_to_use) \
        -> tuple[dict, dict, dict, dict, dict, dict, dict, dict]:
    '''
    Extract integrated fluxes for each annulus in the specified instrument.

    Parameters
    ----------
    source : str
        Name of the source for which to extract the integrated fluxes
    instrument_to_use : str
        Instrument to use for the extraction, either 'NIRSpec' or 'MIRI'

    Returns
    -------
    binned_spec : dict
        Dictionary with wavelength and flux for each position
    fluxes_positions : dict
        Dictionary with integrated fluxes for each position
    fluxes_unc_positions : dict
        Dictionary with integrated flux uncertainties for each position
    blueshifts_positions : dict
        Dictionary with blueshifts for each position
    sigmas_positions : dict
        Dictionary with gauss-fit sigmas for each position
    centers_positions : dict
        Dictionary with line centers for each position
    rd_Ts : dict
        Dictionary with rotational temperature for each position
    rd_Ns : dict
        Dictionary with column density for each position
    '''
    miri_dir, nir_dir, annuluscoords_dict, nirspec_centers_manual = get_constants(source)

    # store all properties for each position in dict with structure {position:value}
    fluxes_positions = {position:{} for position in annuluscoords_dict.keys()}
    fluxes_unc_positions = {position:{} for position in annuluscoords_dict.keys()}
    blueshifts_positions = {position:{} for position in annuluscoords_dict.keys()}
    sigmas_positions = {position:{} for position in annuluscoords_dict.keys()}
    centers_positions = {position:{} for position in annuluscoords_dict.keys()}
    flux_positions = {position:[] for position in annuluscoords_dict.keys()}
    wvl_positions = {position:[] for position in annuluscoords_dict.keys()}
    rd_Ts = {}
    rd_Ns = {}

    for instrument, instr_dir, norm in zip(['NIRSpec', 'MIRI'], [nir_dir, miri_dir], [False, True]): # nirspec norm is false because it gives weird results and is only 2 channels anyway

        if instrument_to_use != instrument: 
            continue # the rest

        # extract spectrum in aperture 
        cube_handler = ch.CubeHandler(instrument=instrument, instr_dir=instr_dir)
        cube_handler.annuluscoords_dict = annuluscoords_dict
        spec_cube = cube_handler.extract_aperture(norm=norm)
        binned_spec = cube_handler.get_binned_spec(spec_cube) # dict with wavelength, flux

        # get integrated fluxes for each position
        for position, spectrum in binned_spec.items():
            datahandler_hh26 = dh1d.DataHandling(position=position+'_'+instrument, muteplots=False, source=source)
            if instrument == 'NIRSpec':
                datahandler_hh26.centers = nirspec_centers_manual
                OPR = True
            elif instrument == 'MIRI':
                miri_centers = datahandler_hh26.centers
                # only take (0,0) S(1) to (0,0) S(5) for rotation diagram fitting for MIRI 
                datahandler_hh26.centers = {key:val for key, val in miri_centers.items() if 'S' in key and int(key[-2]) < 6}
                OPR = False
            
            int_fluxes, int_flux_unc, blueshifts, sigmas = datahandler_hh26.run_get_integrated_flux(uncertainty_method='easy',
                                                                        wavelengths=spectrum[0],
                                                                        flux=spectrum[1])
            fluxes_positions[position].update(int_fluxes)
            fluxes_unc_positions[position].update(int_flux_unc)
            blueshifts_positions[position].update(blueshifts)
            sigmas_positions[position].update(sigmas)
            wvl_positions[position].append(spectrum[0])
            flux_positions[position].append(spectrum[1])

            diagram = rd.RotationDiagram(position=position+'_'+instrument, plots=True)
            fitparameters, fitstd, N_total, N_total_unc = diagram.fit_rotationdiagram(datahandler_hh26.centers_valid, int_fluxes, 
                                                                                      int_flux_unc, savestr=position+'_'+instrument, OPR=OPR)
            rd_Ts[position+'_'+instrument] = fitparameters[1]
            rd_Ns[position+'_'+instrument] = N_total

            centers_positions[position].update(datahandler_hh26.centers_valid)
    print(blueshifts_positions)
    return binned_spec, fluxes_positions, fluxes_unc_positions, blueshifts_positions, sigmas_positions, centers_positions, rd_Ts, rd_Ns

def aperture_montecarlo(source:str, position:str) \
        -> tuple[float, float, float, float, float, float, float, float, float]:
    ''' 
    Perform a sampling to get the OPR and its uncertainty for the near source aperture. Sampling helps correctly take into account the effect of extinction uncertainty.
    
    Parameters
    ----------
    source : str
        Name of the source for which to perform the montecarlo sampling
    position : str
        Position of the aperture for which to perform the montecarlo sampling, e.g. '_onsource', '_offsource', etc.
    
    Returns
    -------
    median_OPR : float
        Median OPR value from the montecarlo sampling
    upper_error_OPR : float
        Upper error on the OPR value from the montecarlo sampling
    lower_error_OPR : float
        Lower error on the OPR value from the montecarlo sampling
    ... and similar for temperature and column density
    '''
    miri_dir, nir_dir, annuluscoords_dict, nirspec_centers_manual = get_constants(source)

    instrument = 'NIRSpec'
    instr_dir = nir_dir
    norm = False

    # extract spectrum in aperture 
    cube_handler = ch.CubeHandler(instrument=instrument, instr_dir=instr_dir)
    cube_handler.annuluscoords_dict = annuluscoords_dict
    spec_cube = cube_handler.extract_aperture(norm=norm)
    binned_spec = cube_handler.get_binned_spec(spec_cube) # dict with wavelength, flux
    spectrum = binned_spec[position]

    datahandler_hh26 = dh1d.DataHandling(position=position+'_'+instrument, muteplots=True, source=source)
    datahandler_hh26.centers = nirspec_centers_manual
    
    OPRs = []
    temps = []
    Ns = []
    from tqdm import tqdm
    for i in tqdm(range(300)):
        A_k = np.random.normal(datahandler_hh26.A_ks['HH26'], datahandler_hh26.sigma_A_ks['HH26'], 1)[0]
        if A_k < 0.35 or A_k > 6.5:
            continue
        
        datahandler_hh26.A_ks['HH26'] = A_k
        int_fluxes, int_flux_unc, blueshifts, sigmas = datahandler_hh26.run_get_integrated_flux(uncertainty_method='montecarlo',
                                                                    wavelengths=spectrum[0],
                                                                    flux=spectrum[1])
        diagram = rd.RotationDiagram(position=position+'_'+instrument, plots=False)
        fitparameters, N_total, E_upper, Nu_gu_transitions, Nu_gu_transitions_unc, fit_curve = diagram.montecarlo_rotationdiagram(datahandler_hh26.centers, int_fluxes, int_flux_unc, savestr=f'run_{i}', OPR=True, N=100)

        OPR_run = np.exp(fitparameters[:,2])*3
        if np.sum(OPR_run == 0) > 0: # default opr is zero, so if we get a zero it means fits have failed so we discard the run
            continue
        mean_OPR = np.mean(OPR_run)
        OPRs.append(mean_OPR)
        temps.append(np.mean(fitparameters[:,1]))
        Ns.append(np.mean(N_total))

    median_OPR = np.median(OPRs)
    upper_error_OPR = np.percentile(OPRs, 84) - median_OPR
    lower_error_OPR = median_OPR - np.percentile(OPRs, 16)
    print(f'We get: {median_OPR:.3f} + {upper_error_OPR:.3f} - {lower_error_OPR:.3f} ')

    median_T = np.median(temps)
    upper_error_T = np.percentile(temps, 84) - median_T
    lower_error_T = median_T - np.percentile(temps, 16)
    print(f'We get: {median_T:.2e} + {upper_error_T:.2e} - {lower_error_T:.2e} K')

    median_N = np.median(Ns)
    upper_error_N = np.percentile(Ns, 84) - median_N
    lower_error_N = median_N - np.percentile(Ns, 16)
    print(f'We get: {median_N:.2e} + {upper_error_N:.2e} - {lower_error_N:.2e} cm^-2')

    fig, ax = plt.subplots(1, 3, figsize=(18, 6))
    ax[0].hist(OPRs)
    ax[0].set_xlabel('OPR')
    ax[0].set_title('OPR distribution')
    ax[1].hist(temps)  
    ax[1].set_xlabel('Temperature [K]')
    ax[1].set_title('Temperature distribution')
    ax[2].hist(Ns)
    ax[2].set_xlabel('Column density [cm^-2]')
    plt.savefig(f'./results/figures/OPR_montecarlo_{source}{position}.png')
    plt.close()

    return median_OPR, upper_error_OPR, lower_error_OPR, median_T, upper_error_T, lower_error_T, median_N, upper_error_N, lower_error_N

def format_results(median_OPR, upper_error_OPR, lower_error_OPR, median_T, upper_error_T, lower_error_T, median_N, upper_error_N, lower_error_N):
    ''' 
    Format the montecarlo results to nice strings that can be written in super / subscript in the plot.
    Returns strings for OPR, temperature and column density with upper and lower errors.
    '''
    median_OPR = str( np.round(median_OPR, 2) )
    if len(median_OPR) == 3: median_OPR += '0' # add a zero if there is only one decimal
    # round upwards for the error
    upper_error_OPR = '+' + str( np.ceil(upper_error_OPR*100)/100 )
    lower_error_OPR = '-' + str( np.ceil(lower_error_OPR*100)/100 )
    # upper_error_OPR = '+' + str( np.round(upper_error_OPR, 2) )
    # lower_error_OPR = '-' + str( np.round(lower_error_OPR, 2) )
    median_T = str( int(median_T // 100 * 100) ) # round to nearest 100 K
    upper_error_T = '+' + str( int(upper_error_T // 100 * 100) )
    lower_error_T = '-' + str( int(lower_error_T // 100 * 100) )
    median_N = str( np.round(median_N/ 10**18, 1) ) 
    upper_error_N = '+' + str( np.round(upper_error_N/ 10**18, 1) )
    lower_error_N = '-' + str( np.round(lower_error_N/ 10**18, 1) )
    return median_OPR, upper_error_OPR, lower_error_OPR, median_T, upper_error_T, lower_error_T, median_N, upper_error_N, lower_error_N	

def montecarlo_figure(source:str, position:str):
    ''' Make a figure of the montecarlo run for the OPR. '''
    cmap = plt.cm.get_cmap('YlOrBr_r', 4)
    cmap.colors = cmap(np.arange(0,cmap.N))
    miri_dir, nir_dir, annuluscoords_dict, nirspec_centers_manual = get_constants(source)

    instrument = 'NIRSpec'
    instr_dir = nir_dir
    norm = False
    cube_handler = ch.CubeHandler(instrument=instrument, instr_dir=instr_dir)
    cube_handler.annuluscoords_dict = annuluscoords_dict
    spec_cube = cube_handler.extract_aperture(norm=norm)
    binned_spec = cube_handler.get_binned_spec(spec_cube) # dict with wavelength, flux
    spectrum = binned_spec[position]

    datahandler_hh26 = dh1d.DataHandling(position=position+'_'+instrument, muteplots=True, source=source)
    datahandler_hh26.centers = nirspec_centers_manual
    OPR = True
    
    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    for i,A_k in enumerate([datahandler_hh26.A_ks[source] - 2*datahandler_hh26.sigma_A_ks[source], 
                            datahandler_hh26.A_ks[source], 
                            datahandler_hh26.A_ks[source] + 2*datahandler_hh26.sigma_A_ks[source]]):
        datahandler_hh26.A_ks[source] = A_k
        int_fluxes, int_flux_unc, _, _ = datahandler_hh26.run_get_integrated_flux(uncertainty_method='montecarlo',
                                                                                                wavelengths=spectrum[0],
                                                                                                flux=spectrum[1])
        diagram = rd.RotationDiagram(position=position+'_'+instrument, plots=False)
        fitparameters, N_total, E_upper, Nu_gu_transitions, Nu_gu_transitions_unc, fit_curve = diagram.montecarlo_rotationdiagram(datahandler_hh26.centers, 
                                                                                                                                  int_fluxes, int_flux_unc, 
                                                                                                                                  savestr=f'run_{i}', OPR=OPR, N=100)

        mean_Nu_gu = np.nanmedian(Nu_gu_transitions, axis=0)
        error_Nu_gu = np.nanmax(Nu_gu_transitions_unc, axis=0) 
        ax.errorbar(E_upper[0,:]/1.38e-16, mean_Nu_gu, yerr=error_Nu_gu, label=f'A_k = {A_k:.2f}', 
                    fmt='o', markersize=5, capsize=3, markerfacecolor=cmap.colors[i], markeredgecolor='k', color='k', linewidth=1)
        for j in range(len(fitparameters)):
            ax.plot(E_upper[j,:]/1.38e-16, fit_curve[j,:], label='Fit curve', color=cmap.colors[i], alpha=0.02)
        OPR_run = np.exp(fitparameters[:,2])*3
        median_OPR = np.median(OPR_run)
        upper_error_OPR = np.percentile(OPR_run, 84) - median_OPR
        lower_error_OPR = median_OPR - np.percentile(OPR_run, 16)
        print(f'We get: {median_OPR:.3f} + {upper_error_OPR:.3f} - {lower_error_OPR:.3f} for A_k = {A_k:.2f}')
        ax.text(E_upper[2,2]/1.38e-16 + 300, mean_Nu_gu[2] -0.5, fr'OPR = {median_OPR:.2f}', fontsize=14, color=cmap.colors[i], horizontalalignment='center')

        if i == 2: # only add the line labels once
            for j, linename in enumerate(datahandler_hh26.centers.keys()):
                if linename[-4:] != 'S(0)':
                    ax.text(E_upper[0,j]/1.38e-16, mean_Nu_gu[j]+error_Nu_gu[j] + 0.1, linename[-4:], fontsize=12)

    # nice formatting.....
    ax.set_xlabel('$E_{\mathrm{u}}$ [K]')
    ax.set_ylabel('$\ln(N_{\mathrm{u}}$ / $g_{\mathrm{u}})$')
    ax.set_xticks(np.arange(6500, 10750, 1000))
    yticks = ax.get_yticks()[:-1]
    ax.set_yticks(np.arange(yticks[1], yticks[-1]+1, 1))
    ax.set_xlim(6000, 10750)
    current_ylim = ax.get_ylim()
    ax.set_ylim(current_ylim[0]-1.5, current_ylim[1]+0.2)
    
    fig = categorical_sequential_colorbar(fig, [r'$\bar{A}_\mathrm{K} - 2\sigma$', r'$\bar{A}_\mathrm{K}$', r'$\bar{A}_\mathrm{K} +2\sigma$'], cmap)
    results = aperture_montecarlo(source, position)
    median_OPR, upper_error_OPR, lower_error_OPR, median_T, upper_error_T, lower_error_T, median_N, upper_error_N, lower_error_N = format_results(*results)
    ax.text(E_upper[0,-1]/1.38e-16 - 375, mean_Nu_gu[-1] + error_Nu_gu[-1] + 0.1, '1-0 S(0)', fontsize=12)
    ax.text(0.05, 0.2, fr'OPR = {median_OPR} $^{{{upper_error_OPR}}}_{{{lower_error_OPR}}}$', transform=ax.transAxes, fontsize=16)
    ax.text(0.05, 0.125, fr'T = {median_T} $^{{{upper_error_T}}}_{{{lower_error_T:}}}$ K', transform=ax.transAxes, fontsize=16)
    ax.text(0.05, 0.05, fr'N = {median_N} $^{{{upper_error_N}}}_{{{lower_error_N}}} \cdot 10^{{{18}}}$ cm$^{{{-2}}}$', transform=ax.transAxes, fontsize=16)
    ax.add_patch(plt.Rectangle((0.03, 0.02), 0.65, 0.25, fill=True, facecolor='lightgrey', clip_on=False,
                               transform=ax.transAxes, alpha=0.2, edgecolor='k', linewidth=1))

    plt.savefig(f'./results/figures/montecarlo_{source}{position}.pdf', bbox_inches='tight')
    plt.show()

def OPR_figure(source:str):
    ''' Make the paper figure that shows the OPR is lower further from the source. '''
    from figs import categorical_sequential_colorbar
    cmap = plt.cm.get_cmap('Greens_r', 5)
    # get colors of cmap
    cmap.colors = cmap(np.arange(0,cmap.N)) # we use a linearsegmented colormap so need to get the colors like this
    
    color_counter = -1
    OPRs = ['2.49','2.71','3.00'] # measured using montecarlo approach, hardcode for figure layout stuff
    offsets = [0.25, 0.25, 0.5]
    miri_dir, nir_dir, annuluscoords_dict, nirspec_centers_manual = get_constants(source)

    cube_handler = ch.CubeHandler(instrument='NIRSpec', instr_dir=nir_dir)
    cube_handler.annuluscoords_dict = annuluscoords_dict
    spec_cube = cube_handler.extract_aperture(norm=False)
    binned_spec = cube_handler.get_binned_spec(spec_cube) # dict with wavelength, flux

    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    for position in list(annuluscoords_dict.keys())[::-1]:
        datahandler_hh26 = dh1d.DataHandling(position=position+'_NIRSpec', muteplots=True, source=source)
        datahandler_hh26.centers = nirspec_centers_manual
        if position == '_midsource': # set knots for continuum subtraction depending on source
            datahandler_hh26.knots_v['(1,0) S(2)'] = [-1000, -600, -450, -350, 250, 400, 800]
            datahandler_hh26.knots_v['(1,0) S(5)'] = [-900, -600, -250, 200, 350, 600, 900]
        elif position == '_nearonsource_update':
            datahandler_hh26.knots_v['(1,0) S(0)'] = [-1000, -650, -450, -300, 225, 500, 700, 1000]
            datahandler_hh26.knots_v['(1,0) S(2)'] = [-1000, -800, -600, -450, -300, 200, 400, 700, 900]
            datahandler_hh26.knots_v['(1,0) S(4)'] = [-900, -700, -500, -250, 200, 550, 800]
            datahandler_hh26.knots_v['(1,0) S(5)'] = [-1000, -600, -325, 225, 350, 600, 900]
        elif position == '_midsource_update':
            datahandler_hh26.knots_v['(1,0) S(2)'] = [-1000, -600, -450, -300, 200, 400, 600, 800, 1000]
            datahandler_hh26.knots_v['(1,0) S(4)'] = [-1000, -700, -500, -250, 225, 550, 800]
        else:
            continue
        color_counter += 1

        spectrum = binned_spec[position]
        int_fluxes, int_flux_unc, blueshifts, sigmas = datahandler_hh26.run_get_integrated_flux(uncertainty_method='montecarlo',
                                                                        wavelengths=spectrum[0],
                                                                        flux=spectrum[1])
        diagram = rd.RotationDiagram(position='', plots=False)
        diagram.return_plot = True
        fitparameters, N_total, E_return, Nu_gu_return, Nu_gu_unc_return, Boltzmann_return = diagram.fit_rotationdiagram(datahandler_hh26.centers, int_fluxes, int_flux_unc, savestr=f'{position}', OPR=True)

        if color_counter == 2:
            for j, linename in enumerate(datahandler_hh26.centers.keys()):
                if linename[-4:] != 'S(0)':
                    ax.text(E_return[j]/1.38e-16, Nu_gu_return[j]+Nu_gu_unc_return[j] + 0.1, linename[-4:], fontsize=12)
        ax.errorbar(E_return/1.38e-16, Nu_gu_return, yerr=Nu_gu_unc_return, label=position, fmt='o', markersize=5, capsize=3, markerfacecolor=cmap.colors[color_counter], markeredgecolor='k', color='k', linewidth=1)
        ax.plot(E_return/1.38e-16, Boltzmann_return, color=cmap.colors[color_counter], alpha=0.8)
        ax.text(E_return[2]/1.38e-16 + 100, Nu_gu_return[2] - offsets[color_counter], f'OPR = {OPRs[color_counter]}', fontsize=14, color=cmap.colors[color_counter], horizontalalignment='center')

    ax.set_xlabel('$E_{\mathrm{u}}$ [K]')
    ax.set_ylabel('$\ln(N_{\mathrm{u}}$ / $g_{\mathrm{u}})$')
    ax.set_xticks(np.arange(6500, 10750, 1000))
    ax.set_xlim(6050, 10800)
    yticks = ax.get_yticks()[:-1]
    ax.set_yticks(np.arange(yticks[1], yticks[-1]+1, 1))
    ax.set_ylim(yticks[1]-0.4, yticks[-1]+0.4)
    fig = categorical_sequential_colorbar(fig, [r'0.78', r'0.63', r'0.34'], cmap)
    ax.text(E_return[-1]/1.38e-16 - 300, Nu_gu_return[-1] + Nu_gu_unc_return[-1] + 0.1, '1-0 S(0)', fontsize=12)

    plt.savefig(f'C:/Users/stijn/Documents/jaar 2/MRP_extras/figures/paper_figs/OPR_{source}.pdf', bbox_inches='tight')
    plt.show()

def plot_nirspec_spectrum(position:str='_onsource'):
    ''' Make plot of the NIRSpec spectrum to show in paper. '''
    source = 'HH26'
    binned_spec = aperture_int_flux(source, 'NIRSpec')[0]
    wvl = binned_spec[position][0]
    flux = binned_spec[position][1]
    ch_obj = ch.CubeHandler(instrument='NIRSpec', instr_dir=r'C:/Users/stijn/Documents/jaar 2/MRP_data/NIRSpec')
    ch_obj.write_1d_to_txt(wvl, flux, f'{source}{position}_NIRSpec')
    lines = get_constants(source)[3]
    lines = {  
            '(1,0) S(9)':1.687, '(1,0) S(8)':1.714, '(1,0) S(7)':1.748, '(1,0) S(6)':1.7880, '(1,0) S(5)':1.8358, 
            '(1,0) S(4)':1.8920, '(1,0) S(3)':1.9576, '(1,0) S(2)':2.0338, '(1,0) S(1)':2.1218, '(1,0) S(0)':2.2233, 
            '(1,0) O(2)':2.6269, '(1,0) O(3)':2.8025, '(1,0) O(4)':3.0039, '(1,0) O(5)':3.23499,
            '(3,2) S(5)':2.065, '(3,2) S(4)':2.127, '(3,2) S(3)':2.201, '(3,2) S(2)':2.286, '(3,2) S(1)':2.386,
            '(2,1) S(3)':2.072, '(2,1) S(2)':2.154, '(2,1) S(1)':2.247, '(2,1) S(0)':2.355, 
            '(1,0) Q(1)':2.407, '(1,0) Q(2)':2.413, '(1,0) Q(3)':2.423, '(1,0) Q(4)':2.437, '(1,0) Q(5)':2.454, 
            '(0,0) S(9)':4.6947, '(0,0) S(8)':5.0529,
            }	

    fig = px.line(x=wvl, y=flux, title=f'{position} NIRSpec spectrum', labels={'x':'Wavelength [micron]', 'y':'Flux [mJy]'})
    for line, center in lines.items():
        fig.add_vline(x=center, line_dash='dash', line_color='red', annotation_text=line)
    fig.write_html(f'C:/Users/stijn/Documents/jaar 2/MRP_extras/figures/interactive_spectra/{position}_nirspec.html')

    print(get_aperture_offsets('HH26'))
    fig.show()

    # get rotation diagram of this spectrum
    datahandler_hh26 = dh1d.DataHandling(position=position+'_NIRSpec', muteplots=True, source='HH26')
    datahandler_hh26.centers = { '(1,0) S(5)':1.8358, '(1,0) S(4)':1.8920, '(1,0) S(3)':1.9576, '(1,0) S(2)':2.0338, '(1,0) S(1)':2.1218, '(1,0) S(0)':2.2233 }
    int_fluxes, int_flux_unc, blueshifts, sigmas = datahandler_hh26.run_get_integrated_flux(uncertainty_method='easy', wavelengths=wvl, flux=flux)
    diagram = rd.RotationDiagram(position=position+'_NIRSpec', plots=True)
    fitparameters, fitstd, N_total, N_total_unc = diagram.fit_rotationdiagram(datahandler_hh26.centers_valid, int_fluxes, 
                                                                              int_flux_unc, savestr=position+'_NIRSpec', OPR=False)

def plot_miri_spectrum(source:str, position:str='_onsource'):
    ''' Plot the MIRI spectrum to show in paper. '''
    binned_spec = aperture_int_flux(source, 'MIRI')[0]
    wvl = binned_spec[position][0]
    flux = binned_spec[position][1]
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    ax.step(wvl, flux, where='mid')
    ax.set_title(f'{position} MIRI spectrum')
    ax.set_xlabel('Wavelength [micron]')
    ax.set_ylabel('Flux [mJy]')
    plt.show()

    fig = px.line(x=wvl, y=flux, title=f'{position} NIRSpec spectrum', labels={'x':'Wavelength [micron]', 'y':'Flux [mJy]'})
    # fig.write_html(f'C:/Users/stijn/Documents/jaar 2/MRP_extras/figures/interactive_spectra/{position}_nirspec.html')
    fig.show()

def get_aperture_offsets(source) -> tuple[float,float]:
    ''' Get offset of aperture center from onsource coordinates, so we can draw the circles using offset on the figures. '''
    from astropy.coordinates import SkyCoord
    coords = get_constants(source)[2]
    onsource_coords = coords['_onsource']
    onsource_obj = SkyCoord(onsource_coords, frame='fk5')
    onsource_deg = (onsource_obj.ra.deg, onsource_obj.dec.deg)

    offsets = np.zeros((len(coords), 2))
    for i, (position, coord) in enumerate(coords.items()):
        source_coords_wcs = coord
        skycoords_obj = SkyCoord(source_coords_wcs, frame='fk5')
        source_coords_deg = (skycoords_obj.ra.deg, skycoords_obj.dec.deg) 
        offsets[i,0] = (source_coords_deg[0]-onsource_deg[0])*3600
        offsets[i,1] = (source_coords_deg[1]-onsource_deg[1])*3600
    return offsets

def main():
    import warnings
    warnings.filterwarnings("ignore")
    set_defaults()

    # montecarlo_figure('HH26', '_nearonsource_update')
    # montecarlo_figure('HH26', '_midsource')
    # montecarlo_figure('HH26', '_midsource_update')
    # montecarlo_figure('HH26', '_onsource')

    OPR_figure('HH26')
    # plot_nirspec_spectrum(position='_onsource')

    # plot_miri_spectrum('HH26', position='_offsource')
    # plot_nirspec_spectrum(position='_midsource')

if __name__ == '__main__':
    main()
    