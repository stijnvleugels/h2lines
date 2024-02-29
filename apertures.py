import numpy as np
import matplotlib.pyplot as plt
import matplotlib.style as style
import handler1d as dh1d
import cubehandler as ch
import rotationdiagram as rd

style.use('tableau-colorblind10')
plt.rcParams.update({'font.size': 14})


def get_constants(source):
    ''' Set bunch of constants e.g. directories, coordinates, line centers, etc. '''
    if source == 'HH26':
        miri_dir = r'C:/Users/stijn/Documents/jaar 2/MRP_data/MIRI_HH26'
        nir_dir = r'C:/Users/stijn/Documents/jaar 2/MRP_data/NIRSpec'
    else:
        raise ValueError('source not recognized')

    if source == 'HH26':
        annuluscoords_dict = {"_onsource":"5h46m03.631s -0d14m49.521s", 
                            "_offsource":"5h46m03.707s -0d14m48.354s",
                            "_midsource":"5h46m03.675s -0d14m48.800s"
                            } 
    else:
        raise ValueError('source not recognized')
    
    nirspec_centers_manual = {  
                            '(1,0) S(9)':1.687, '(1,0) S(8)':1.714, '(1,0) S(7)':1.748, '(1,0) S(6)':1.7880, '(1,0) S(5)':1.8358, 
                            '(1,0) S(4)':1.8920, '(1,0) S(3)':1.9576, '(1,0) S(2)':2.0338, '(1,0) S(1)':2.1218, '(1,0) S(0)':2.2233, 
                            '(1,0) O(2)':2.6269, '(1,0) O(3)':2.8025, '(1,0) O(4)':3.0039,
                            # '(3,2) S(5)':2.065, '(3,2) S(4)':2.127, '(3,2) S(3)':2.201, '(3,2) S(2)':2.286, '(3,2) S(1)':2.386,
                            '(2,1) S(3)':2.072, '(2,1) S(2)':2.154, '(2,1) S(1)':2.247, '(2,1) S(0)':2.355, 
                            '(1,0) Q(1)':2.407, '(1,0) Q(2)':2.413, '(1,0) Q(3)':2.423, '(1,0) Q(4)':2.437, '(1,0) Q(5)':2.454, 
                            '(0,0) S(9)':4.6947, '(0,0) S(8)':5.0529,
                            }	

    nirspec_centers_manual = {  'Na I doublet1':2.206242 , 
                                'Na I doublet2':2.208969, 
                                'Brackett gamma':2.16612, 
                                '(1,0) S(1)':2.1218 # add the Na doublet ?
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

            fitparameters, fitstd, N_total, N_total_unc = diagram.fit_rotationdiagram(datahandler_hh26.centers_valid, int_fluxes, int_flux_unc, savestr=position+'_'+instrument)
            rd_Ts[position+'_'+instrument] = fitparameters[1]
            rd_Ns[position+'_'+instrument] = N_total

            centers_positions[position].update(datahandler_hh26.centers_valid)

    return binned_spec, fluxes_positions, fluxes_unc_positions, blueshifts_positions, sigmas_positions, centers_positions, rd_Ts, rd_Ns