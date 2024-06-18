from matplotlib import markers
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.style as style
import handler1d as dh1d
import cubehandler as ch
import rotationdiagram as rd
import plotly.express as px
import matplotlib as mpl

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
    ''' Set bunch of constants e.g. directories, coordinates, line centers, etc. 
        Returns:
            - miri_dir: directory with MIRI data
            - nir_dir: directory with NIRSpec data
            - annuluscoords_dict: dictionary with coordinates for each annulus
            - nirspec_centers_manual: dictionary with manually determined line centers for NIRSpec
    '''
    if source == 'HH26':
        miri_dir = r'C:/Users/stijn/Documents/jaar 2/MRP_data/MIRI_HH26'
        nir_dir = r'C:/Users/stijn/Documents/jaar 2/MRP_data/NIRSpec'
        annuluscoords_dict = {   "_onsource":"5h46m03.631s -0d14m49.521s", 
                                "_offsource":"5h46m03.707s -0d14m48.354s",
                                # "_nearonsource":"5h46m03.658s -0d14m49.000s",	
                                "_nearonsource_update":"5h46m03.643s -0d14m49.300s",
                                "_nearonsource_update2":"5h46m03.654s -0d14m49.170s",
                                "_midsource_update":"5h46m03.670s -0d14m48.950s",
                                "_midsource":"5h46m03.660s -0d14m49.070s",
                                "_nearoffsource":"5h46m03.684s -0d14m48.700s",
                            } 
    elif source == 'IRAS':
        miri_dir = r'C:/Users/stijn/Documents/jaar 2/MRP_data/MIRI_IRAS'
        nir_dir = '' # no NIRSpec data for IRAS
        annuluscoords_dict = {"_onsource":"15h43m02.23s -34d09m07.0s",
         } # determined in carta by me, cannot find a proper knot in the image, literature mentions a bunch all over with different lines (CORINOS paper)
    elif source == 'CED':
        miri_dir = r'C:/Users/stijn/Documents/jaar 2/MRP_data/MIRI_CED'
        nir_dir = ''
        annuluscoords_dict = {"_onsource":"11h06m46.31s -77d22m32.8s",
         } # determined in carta by me
    else:
        raise ValueError(f'source {source} not recognized')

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


def aperture_int_flux(source, instrument_to_use):
    ''' Extracts the integrated fluxes for each annulus as defined in get_constants. 
        Returns: 
            - binned_spec: dict with wavelength, flux for each position
            - fluxes_positions: dict with integrated fluxes 
            - fluxes_unc_positions: dict with integrated flux uncertainties 
            - blueshifts_positions: dict with blueshifts 
            - sigmas_positions: dict with sigmas 
            - centers_positions: dict with line centers 
            - rd_Ts: dict with rotational temperature 
            - rd_Ns: dict with column density 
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
            datahandler_hh26 = dh1d.DataHandling(position=position+'_'+instrument, mute=True, muteplots=False, source=source)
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
            fitparameters, fitstd, N_total, N_total_unc = diagram.fit_rotationdiagram(datahandler_hh26.centers_valid, int_fluxes, int_flux_unc, savestr=position+'_'+instrument, OPR=OPR)
            rd_Ts[position+'_'+instrument] = fitparameters[1]
            rd_Ns[position+'_'+instrument] = N_total

            centers_positions[position].update(datahandler_hh26.centers_valid)
    print(blueshifts_positions)
    return binned_spec, fluxes_positions, fluxes_unc_positions, blueshifts_positions, sigmas_positions, centers_positions, rd_Ts, rd_Ns

def aperture_montecarlo(source:str, position:str):
    ''' Perform a sampling to get the OPR and its uncertainty for the near source aperture. Sampling helps correctly take into account the effect of extinction uncertainty. '''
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

    datahandler_hh26 = dh1d.DataHandling(position=position+'_'+instrument, mute=True, muteplots=True, source=source)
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
    plt.savefig(f'C:/Users/stijn/Documents/jaar 2/MRP_extras/figures/OPR_montecarlo_{source}{position}.png')
    plt.close()

    return median_OPR, upper_error_OPR, lower_error_OPR, median_T, upper_error_T, lower_error_T, median_N, upper_error_N, lower_error_N

def format_results(median_OPR, upper_error_OPR, lower_error_OPR, median_T, upper_error_T, lower_error_T, median_N, upper_error_N, lower_error_N):
    ''' Format the montecarlo results to nice strings that can be written in super / subscript in the plot '''
    median_OPR = str( np.round(median_OPR, 2) )
    upper_error_OPR = '+' + str( np.round(upper_error_OPR, 2) )
    lower_error_OPR = '-' + str( np.round(lower_error_OPR, 2) )
    median_T = str( int(median_T // 100 * 100) ) # round to nearest 100 K
    upper_error_T = '+' + str( int(upper_error_T // 100 * 100) )
    lower_error_T = '-' + str( int(lower_error_T // 100 * 100) )
    median_N = str( np.round(median_N/ 10**19, 1) ) 
    upper_error_N = '+' + str( np.round(upper_error_N/ 10**19, 1) )
    lower_error_N = '-' + str( np.round(lower_error_N/ 10**19, 1) )
    return median_OPR, upper_error_OPR, lower_error_OPR, median_T, upper_error_T, lower_error_T, median_N, upper_error_N, lower_error_N	

def montecarlo_figure(source:str, position:str):
    ''' Make a figure of the montecarlo run for the OPR. '''
    from figs import categorical_sequential_colorbar
    cmap = plt.cm.get_cmap('viridis', 3)
    miri_dir, nir_dir, annuluscoords_dict, nirspec_centers_manual = get_constants(source)

    instrument = 'NIRSpec'
    instr_dir = nir_dir
    norm = False
    cube_handler = ch.CubeHandler(instrument=instrument, instr_dir=instr_dir)
    cube_handler.annuluscoords_dict = annuluscoords_dict
    spec_cube = cube_handler.extract_aperture(norm=norm)
    binned_spec = cube_handler.get_binned_spec(spec_cube) # dict with wavelength, flux
    spectrum = binned_spec[position]
    # cube_handler.write_1d_to_txt(spectrum[0], spectrum[1], f'{source}{position}_{instrument}')

    datahandler_hh26 = dh1d.DataHandling(position=position+'_'+instrument, mute=True, muteplots=True, source=source)
    if instrument == 'NIRSpec':
        datahandler_hh26.centers = nirspec_centers_manual
        OPR = True
    
    fig, ax = plt.subplots(1, 1, figsize=(7, 6))
    for i,A_k in enumerate([datahandler_hh26.A_ks['HH26'] - 2*datahandler_hh26.sigma_A_ks['HH26'], datahandler_hh26.A_ks['HH26'], datahandler_hh26.A_ks['HH26'] + 2*datahandler_hh26.sigma_A_ks['HH26']]):
        datahandler_hh26.A_ks['HH26'] = A_k
        int_fluxes, int_flux_unc, blueshifts, sigmas = datahandler_hh26.run_get_integrated_flux(uncertainty_method='montecarlo',
                                                                    wavelengths=spectrum[0],
                                                                    flux=spectrum[1])
        diagram = rd.RotationDiagram(position=position+'_'+instrument, plots=False)
        fitparameters, N_total, E_upper, Nu_gu_transitions, Nu_gu_transitions_unc, fit_curve = diagram.montecarlo_rotationdiagram(datahandler_hh26.centers, int_fluxes, int_flux_unc, savestr=f'run_{i}', OPR=OPR, N=100)

        mean_Nu_gu = np.nanmedian(Nu_gu_transitions, axis=0)
        error_Nu_gu = np.nanmax(Nu_gu_transitions_unc, axis=0) 
        ax.errorbar(E_upper[0,:]/1.38e-16, mean_Nu_gu, yerr=error_Nu_gu, label=f'A_k = {A_k:.2f}', fmt='o', markersize=5, capsize=3, markerfacecolor=cmap.colors[i], markeredgecolor='k', color='k', linewidth=1)
        for j in range(len(fitparameters)):
            ax.plot(E_upper[j,:]/1.38e-16, fit_curve[j,:], label='Fit curve', color=cmap.colors[i], alpha=0.02)
        OPR_run = np.exp(fitparameters[:,2])*3
        median_OPR = np.median(OPR_run)
        upper_error_OPR = np.percentile(OPR_run, 84) - median_OPR
        lower_error_OPR = median_OPR - np.percentile(OPR_run, 16)
        ax.text(E_upper[0,0]/1.38e-16 + 500, mean_Nu_gu[0], fr'OPR = {median_OPR:.2f} $\pm$ {(upper_error_OPR + lower_error_OPR)/2:.2f}', fontsize=10)
        
    ax.set_xlabel('$E_{\mathrm{u}}$ [K]')
    ax.set_ylabel('$\ln(N_{\mathrm{u}}$ / $g_{\mathrm{u}})$')
    ax.set_xticks(np.arange(6500, 11000, 1000))
    # get yticks, ignore last one
    yticks = ax.get_yticks()[:-1]
    ax.set_yticks(np.arange(yticks[1], yticks[-1]+1, 1))
    ax.set_xlim(6000, 13500)
    current_ylim = ax.get_ylim()
    ax.set_ylim(current_ylim[0]-1.5, current_ylim[1]+0.15)
    ax.text(E_upper[0,-1]/1.38e-16 - 275, mean_Nu_gu[-1] + 0.26, '1-0 S(0)', fontsize=8)
    for i, linename in enumerate(datahandler_hh26.centers.keys()):
        if linename[-4:] == 'S(0)': continue
        ax.text(E_upper[0,i]/1.38e-16 - 125, mean_Nu_gu[i]+0.27, linename[-4:], fontsize=8)
    fig = categorical_sequential_colorbar(fig, [r'$\bar{\mathrm{A}}_k - 2\sigma$', r'$\bar{\mathrm{A}}_k$', r'$\bar{\mathrm{A}}_k +2\sigma$'], cmap)
    # results = aperture_montecarlo(source, position)
    results = (2.72, 0.02, 0.02, 1234, 1223, 1234, 1.23e19, 1.23e19, 1.23e19)
    median_OPR, upper_error_OPR, lower_error_OPR, median_T, upper_error_T, lower_error_T, median_N, upper_error_N, lower_error_N = format_results(*results)

    ax.text(0.05, 0.2, fr'OPR = {median_OPR} $^{{{upper_error_OPR}}}_{{{lower_error_OPR}}}$', transform=ax.transAxes, fontsize=14)
    ax.text(0.05, 0.125, fr'T = {median_T} $^{{{upper_error_T}}}_{{{lower_error_T:}}}$ K', transform=ax.transAxes, fontsize=14)
    ax.text(0.05, 0.05, fr'N = {median_N} $^{{{upper_error_N}}}_{{{lower_error_N}}} \cdot 10^{{{19}}}$ cm$^{{{-2}}}$', transform=ax.transAxes, fontsize=14)
    ax.add_patch(plt.Rectangle((0.03, 0.02), 0.5, 0.25, fill=True, facecolor='lightgrey', clip_on=False, transform=ax.transAxes, alpha=0.2, edgecolor='k', linewidth=1))

    # it's nearly impossible to put custom superscript and subscript in a formatted string automatically as far as I can see. So let's just add that text later in powerpoint and not in Python.
    plt.savefig(f'C:/Users/stijn/Documents/jaar 2/MRP_extras/figures/paper_figs/montecarlo_{source}{position}.pdf', bbox_inches='tight')
    # plt.savefig(f'C:/Users/stijn/Documents/jaar 2/MRP_extras/figures/paper_figs/montecarlo_{source}{position}.png', bbox_inches='tight', dpi=700)
    plt.show()

    
def select_continuum_channels(wvl, flux, num_windows:int, pctile_upper:float=95, pctile_lower:float=70):
    ''' Select continuum channels (i.e. channels that do not contain the line), perform continuum fit. 
        `pctile_upper`: top percentile of flux values to exclude most of the absorption
        `pctile_lower`: bottom percentile of flux values to exclude most of the absorption
        `num_windows`: number of windows to consider; within each window, the top pctile_upper and bottom pctile_lower of flux values are selected
        Returns the continuum flux for each channel in v. '''
    
    begin = 0; end = 0 # to loop over the channels 
    
    # create boolean array with all continuum channels as True
    window_channels = np.array(np.zeros(wvl.shape),dtype=bool) # all False; select the continuum pixels as True
    region_split = np.linspace(np.min(wvl), np.max(wvl),num_windows) # the window boundaries
    
    for i in range(num_windows-1): # there are num_windows-1 regions
        # don't select the windows that contain the line:

        # select potential continuum channels: take top pctile of values to exclude most of the absorption
        window_start = region_split[i]
        window_end = region_split[i+1]
        window = (wvl > window_start) & (wvl < window_end)
        flux_window = flux[window]
                    
        continuum_level_lower = np.percentile(flux_window,pctile_lower)
        continuum_level_upper = np.percentile(flux_window,pctile_upper)
        continuum_channels = (flux_window > continuum_level_lower) & (flux_window < continuum_level_upper)

        # add the continuum channels as True to the boolean array
        end += len(continuum_channels) # end index of the window
        window_channels[begin:end] = continuum_channels
        begin += len(continuum_channels) # begin index of the next window
    
    return window_channels

def silicate_extinction(source:str, *args, **kwargs):
    ''' Measure the silicate extinction in the MIRI spectrum. 
        Returns the optical depth at 9.7 micron and the Av and Ak upper and lower limits. 
        The extinction is measured using the onsource position.
        *args are passed to select_continuum_channels and should contain the number of windows to consider, kwargs can contain the pctile_upper and pctile_lower values.
    '''
    Av_over_Ak = 7.75
    binned_spec = aperture_int_flux(source,'MIRI')[0]
    wvl = binned_spec['_onsource'][0]
    flux = binned_spec['_onsource'][1] # always use onsource position for silicate extinction fit, because the feature is not detected offsource

    continuum_fit_regions1 = ( (wvl > 4.9) & (wvl < 5.3) ) 
    continuum_fit_regions2 = ( (wvl > 23.8) & (wvl < 23.9) )
    continuum_fit_regions3 = ( (wvl > 25) & (wvl < 28) ) # manually defined three regions to fit the continuum

    continuum_wvl = [] ; continuum_flux = []
    for region in [continuum_fit_regions1, continuum_fit_regions2, continuum_fit_regions3]:
        continuum_channels_mask = select_continuum_channels(wvl[region], flux[region], *args, **kwargs)
        continuum_wvl.append(wvl[region][continuum_channels_mask])
        continuum_flux.append(flux[region][continuum_channels_mask])

    continuum_wvl = np.concatenate(continuum_wvl) ; continuum_flux = np.concatenate(continuum_flux)

    continuum_fit = np.polyfit(continuum_wvl, continuum_flux, 3) # fit a 3rd order polynomial to the continuum
    continuum = np.polyval(continuum_fit, wvl)
    flux_norm = binned_spec['_onsource'][1] / continuum
    tau = -np.log(flux_norm)

    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    ax.set_title('Silicate extinction fit')
    ax.step(wvl, flux, where='mid')
    ax.set_xlabel('Wavelength [micron]')
    ax.set_ylabel('Flux [mJy]')
    ax.plot(wvl, continuum, label='Continuum fit')
    ax.set_xlim(5, 28)
    plt.show()

    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    ax.set_title('Silicate optical depth')
    ax.step(wvl, tau, where='mid')
    ax.axhline(0, color='k', linestyle='--')
    ax.axvline(9.7, color='y', linestyle='--')
    ax.set(xlabel='Wavelength [micron]', ylabel='Optical depth')
    ax.invert_yaxis()
    plt.show()

    # measure optical depth around 9.7 micron
    wvl_selection = (wvl > 9.6) & (wvl < 9.8)
    tau_9_7 = np.mean(tau[wvl_selection])

    Av_upper_limit = tau_9_7 * 18.5 # for the ISM
    Av_lower_limit = tau_9_7 * 9 # for dense clouds

    # convert to A_k 
    Ak_upper_limit = Av_upper_limit / Av_over_Ak
    Ak_lower_limit = Av_lower_limit / Av_over_Ak

    print(f'Optical depth at 9.7 micron: {tau_9_7:.2f}')
    print(f'Av upper limit: {Av_upper_limit:.2f} mag')
    print(f'Av lower limit: {Av_lower_limit:.2f} mag')
    print(f'A_k upper limit: {Ak_upper_limit:.2f} mag')
    print(f'A_k lower limit: {Ak_lower_limit:.2f} mag')

    return Ak_lower_limit, Ak_upper_limit


def plot_nirspec_spectrum(position:str='_onsource'):
    ''' Make plot of the NIRSpec spectrum. '''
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
    # fig.show()

def plot_miri_spectrum(source:str, position:str='_onsource'):
    ''' Plot the MIRI spectrum. '''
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
    # montecarlo_figure('HH26', '_nearonsource_update2')
    montecarlo_figure('HH26', '_midsource_update')
    # montecarlo_figure('HH26', '_onsource')
    # montecarlo_figure('HH26', '_nearoffsource')

    # plot_miri_spectrum('HH26', position='_offsource')
    # plot_nirspec_spectrum(position='_nearoffsource')
  
if __name__ == '__main__':
    main()
    