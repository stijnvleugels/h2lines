from lib2to3.fixes import fix_tuple_params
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
        annuluscoords_dict = {  # "_onsource":"5h46m03.631s -0d14m49.521s", 
                                "_offsource":"5h46m03.707s -0d14m48.354s",
                                # "_midsource":"5h46m03.675s -0d14m48.800s",
                                # "_nearonsource":"5h46m03.658s -0d14m49.000s",	
                                # "_nearoffsource":"5h46m03.684s -0d14m48.700s",
                                # "_southofknot":"5h46m03.707s -0d14m48.846s",
                                # "_northofknot":"5h46m03.707s -0d14m48.000s",
                                # "_eastofknot":"5h46m03.660s -0d14m48.354s",
                                # "_westofknot":"5h46m03.740s -0d14m48.354s",
                                # "_southwestofknot":"5h46m03.740s -0d14m48.846s",
                                # "_northeastofknot":"5h46m03.660s -0d14m48.000s",
                                # "_northwestofknot":"5h46m03.740s -0d14m48.000s",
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
                OPR = True
            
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

    return binned_spec, fluxes_positions, fluxes_unc_positions, blueshifts_positions, sigmas_positions, centers_positions, rd_Ts, rd_Ns

def aperture_montecarlo(source:str, instrument:str):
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

    position = '_nearonsource'
    spectrum = binned_spec[position]

    datahandler_hh26 = dh1d.DataHandling(position=position+'_'+instrument, mute=True, muteplots=True, source=source)
    if instrument == 'NIRSpec':
        datahandler_hh26.centers = nirspec_centers_manual
        OPR = True
    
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
        fitparameters, N_total = diagram.montecarlo_rotationdiagram(datahandler_hh26.centers, int_fluxes, int_flux_unc, savestr=f'run_{i}', OPR=OPR, N=75)

        OPR_run = np.exp(fitparameters[:,2])*3
        if np.sum(OPR_run == 0) > 0:
            # print(OPR_run)
            continue
        mean_OPR = np.mean(OPR_run)
        OPRs.append(mean_OPR)
        temps.append(np.mean(fitparameters[:,1]))
        Ns.append(np.mean(N_total))
        # print(OPR_run)

    mean_OPR = np.mean(OPRs)
    std_OPR = np.std(OPRs)
    print(f'We get: {mean_OPR:.3f} with std: {std_OPR:.3f}')

    mean_T = np.mean(temps)
    std_T = np.std(temps)
    print(f'We get: {mean_T:.3f} with std: {std_T:.3f}')

    mean_N = np.mean(Ns)
    std_N = np.std(Ns)
    print(f'We get: {mean_N:.2e} with std: {std_N:.2e}')

    fig, ax = plt.subplots(1, 3, figsize=(18, 6))
    ax[0].hist(OPRs)
    ax[0].set_xlabel('OPR')
    ax[0].set_title('OPR distribution')
    ax[1].hist(temps)  
    ax[1].set_xlabel('Temperature [K]')
    ax[1].set_title('Temperature distribution')
    ax[2].hist(Ns)
    ax[2].set_xlabel('Column density [cm^-2]')
    plt.savefig(f'C:/Users/stijn/Documents/jaar 2/MRP_extras/figures/OPR_montecarlo_{source}.png')
    plt.close()

    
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


def plot_interactive_nirspec(position:str='_onsource'):
    ''' Make interactive plotly plot of the NIRSpec spectrum. '''
    source = 'HH26'
    binned_spec = aperture_int_flux(source, 'NIRSpec')[0]
    wvl = binned_spec[position][0]
    flux = binned_spec[position][1]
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
    fig.show()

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

def main():
    import warnings
    warnings.filterwarnings("ignore")
    set_defaults()

    # aperture_montecarlo('HH26', 'NIRSpec')

    plot_miri_spectrum('HH26', position='_offsource')
    # plot_interactive_nirspec(position='_nearonsource')
    # plot_interactive_nirspec(position='_offsource')
    # plot_interactive_nirspec(position='_onsource')
    # plot_interactive_nirspec(position='_nearoffsource')

        
if __name__ == '__main__':
    main()
    