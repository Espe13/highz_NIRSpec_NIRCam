# Standard Library Imports
import os
import glob
import pickle
from copy import deepcopy
from prospect.models.sedmodel import SpecModel
import pandas as pd
import pickle as pkl
import importlib.util
from pathlib import Path

def open_pickled_file(file_path):
    try:
        with open(file_path, 'rb') as file:
            data = pkl.load(file)
        return data
    except FileNotFoundError:
        print(f"Error: File not found at {file_path}")
    except Exception as e:
        print(f"Error: {e}")

# External Package Imports
import numpy as np
import matplotlib.pyplot as plt
from astropy.cosmology import FlatLambdaCDM
# Cosmology Setup
cosmo = FlatLambdaCDM(H0=67.4, Om0=0.315, Tcmb0=2.726)

from sedpy.observate import load_filters
from prospect.io import read_results as reader
from prospect.utils.stats import get_best
from prospect.observation.observation import Spectrum, Lines, Photometry

# Custom Imports
from .output import build_output



# Matplotlib Setup: LaTeX Consistency
plt.rc('text', usetex=True)
plt.rc('font', family='serif')


import sys
import importlib.util
from pathlib import Path
from contextlib import contextmanager

@contextmanager
def prepend_sys_path(path: Path):
    path = str(path)
    sys.path.insert(0, path)
    try:
        yield
    finally:
        # remove only the one we added (safe even if duplicates exist)
        if sys.path and sys.path[0] == path:
            sys.path.pop(0)
        else:
            # fallback: remove first occurrence
            try:
                sys.path.remove(path)
            except ValueError:
                pass

def load_function_from_file(path, func_name, module_name=None, add_to_syspath=None):
    path = Path(path).resolve()
    if module_name is None:
        module_name = path.stem

    # If not provided, add the directory containing the file
    # (Often sufficient; in your case we want the prospector dir)
    if add_to_syspath is None:
        add_to_syspath = path.parent
    add_to_syspath = Path(add_to_syspath).resolve()

    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)

    with prepend_sys_path(add_to_syspath):
        spec.loader.exec_module(module)

    if not hasattr(module, func_name):
        raise AttributeError(f"{func_name} not found in {path}")

    return getattr(module, func_name)

class PostProcess:

    def __init__(self, NIRCam_DR5_ID, path_output, path_prospector, path_model, model_type, **kwargs):
        self.kwargs = kwargs
        self.path_output = path_output
        self.path_prospector = path_prospector
        self.NIRCam_DR5_ID = NIRCam_DR5_ID
        self.path_model=path_model,
        self.model_type=model_type,
        self.path_h5 = os.path.join(path_output, 'h5/done')
        self.path_results = os.path.join(path_output, 'res')
        self.path_plots = os.path.join(path_output, 'plots')

        self.obs_kwargs = {'NIRCam_DR5_ID': self.NIRCam_DR5_ID,
                           'filters': ['F070W', 'F090W', 'F115W', 'F140M', 'F150W',
                                        'F162M', 'F182M', 'F200W', 'F210M',
                                        'F250M', 'F277W', 'F300M', 'F335M',
                                        'F356W', 'F360M', 'F410M', 'F430M', 'F444W',
                                        'F460M', 'F480M' #, 'F560W', 'F770W', 'F1000W' MIRI filters
                                    ],
                            'lines': [ 'C4_1549', 'Blnd_He2_O3_1650', 'C3_1907', 'Ne4_2424', 'Mg2_2796', 'Ne5_3426', 'O2_3727', 'Ne3_3869', 'Blnd_Ne3_3968_H1', 
                                        'HBaD_4102', 'HBaG_4340', 'Blnd_HBaG_O3_4340', 'O3_4363', 'He2_4686', 'HBaB_4861', 'O3_4959', 'O3_5007', 'He1_5875', 'O1_6302', 'O1_6363', 'Blnd_HBaA_N2',
                                        'S2_6725', 'He1_7065', 'O2_7323', 'O2_7332', 'HPaD_10049', 'He1_10829', 'HPaG_10938', 'Fe2_12570', 'HPaB_12818', 'Fe2_16440', 'HPaA_18751', 'HBrD_19446',
                                        'HBrG_21655', 'HBrB_26252', 'HBrA_40512', 'Ne3_3968', 'S3_9069', 'S3_9532']}



        file_pattern = f'{NIRCam_DR5_ID}_*.h5'
        full_pattern = os.path.join(self.path_h5, file_pattern)

        print(f"Looking for files matching pattern: {full_pattern}")
        matched_files = glob.glob(full_pattern)

        if not matched_files:
            print("No matching files found! Checking if directory exists...")
            print(f"Does {self.path_h5} exist? {os.path.exists(self.path_h5)}")
            print(f"Files in directory: {os.listdir(self.path_h5) if os.path.exists(self.path_h5) else 'Directory does not exist'}")

        self.result_file = matched_files[0] if matched_files else None

        if self.result_file is None:
            raise FileNotFoundError(f"Could not find any file matching {file_pattern} in {self.path_h5}")

        self.fname = os.path.basename(self.result_file)[:-3]

        print(f'\nLooking at NIRCam_DR5_ID {self.NIRCam_DR5_ID}, file {self.result_file}\n'
            f'in the output directory {self.path_output}\nwith name {self.fname}.\n')

        res, obs, mod = reader.results_from(self.result_file)
        self.res = res
        self.mod = mod
        print(f"Checking if {self.path_prospector} exists: {os.path.exists(self.path_prospector)}")
        # build_fiducial_model
        self.build_model = load_function_from_file(
            path_model,
            f"build_{model_type}",
            module_name="sed_models_dynamic"
        )
        print('loaded build_model function.')

        self.build_sps = load_function_from_file(
            path_model,
            "build_sps",
            module_name="prospector_sps"
        )
        self.sps = self.build_sps()
        print('loaded build_sps function.')

        # build_obs
        prospector_root = Path(path_prospector).resolve().parent  # .../prospector

        self.build_obs = load_function_from_file(
            path_prospector,
            "build_obs",
            module_name="prospector_dynamic",
            add_to_syspath=prospector_root
        )
        print('loaded build_obs function.')

        self.get_zspec = load_function_from_file(
            path_prospector,
            "get_redshift",
            module_name="prospector_dynamic",
            add_to_syspath=prospector_root
        )
        print('loaded get_redshift function.')
        
        # Modify observation object with spectrum if missing to activate prediction of spectrum
        self.obs = deepcopy(obs)
    
        if obs is None:
            print('obs is none, lets build it.')
            obs = self.build_obs(**self.obs_kwargs)
            self.obs = obs
            
        self.obs.append(Spectrum(wavelength=self.sps.wavelengths, units='flam'))

        self.res['theta_labels'], self.res['thetamap'] = get_best(self.res)
        print(self.res['theta_labels'])

        self.res['theta_labels'] = [f"{name}{i+1}" if self.res['chain'][0][name].size > 1 else name 
                       for name in self.res['chain'][0].dtype.names 
                       for i in range(self.res['chain'][0][name].size)]
        
        # Flatten the chain for analysis
        self.res['bumpychain'] = np.array(self.res['chain'])
        self.res['chain'] = np.array([np.concatenate([entry[name].flatten() for name in entry.dtype.names]) 
                                for entry in self.res['chain']])
        
        print('CHAIN SHAPE:::', self.res['bumpychain'].shape)
    

        def normalise_weights(weights):
            total_weight = np.sum(weights)
            normalised_weights = weights / total_weight
            return normalised_weights
    
        def fnu2flam(lam,fnu): # fnu in erg/s/cm2/Hz
            c = 2.998e18 #A/s
            flam = c* fnu / lam**2
            return flam
        
        self.fnu2flam = fnu2flam
        self.normalise_weights = normalise_weights

        # Normalize weights
        self.res['weights'] = normalise_weights(self.res['weights'])

    def add_model(self, **model_params):
        # Define default model parameters
        default_params = {
            'NIRCam_DR5_ID': self.NIRCam_DR5_ID,
            'fit_el': True,
            'sfh_template': "continuity_sfh",
            'add_frac_obrun': True,
            'add_IGM_model': False,
            'add_neb': True,
            'nbins_sfh': 8,
            'student_t_width': 0.3,
            'z_limit_sfh': 10.0,
            'only_lowz': False,
            'only_highz': False,
            'add_eline_scaling': True,
            'fix_redshift': True
        }
        
        
        # Overwrite defaults with provided parameters
        self.model_params = {**default_params, **model_params}
        self.model_params = {**self.model_params, **self.obs_kwargs}

        if model_params.get('fix_redshift', True):
            zred = self.get_zspec(**self.model_params)
            self.model_params['zred'] = zred
            print('Setting redshift to:', zred)
        
        # Build model if it's not already defined
        if self.mod is None:
            print('The model was None, we have to build one.')
            self.mod = self.build_model(**self.model_params)
            print('Here the res thetas:', self.res['theta_labels'], 'length ', len(self.res['theta_labels']))
            print('Here the model parameters', self.mod.ndim)
        else:
            print('Model was not None, could get recovered from h5 file.')

    def prepare_sampling(self, ncalc=1000):

        # MAP index (treat non-finite as -inf)
        lnprob = np.asarray(self.res["lnprobability"], dtype=float)
        lnprob = np.where(np.isfinite(lnprob), lnprob, -np.inf)
        imax = int(np.argmax(lnprob))
        print(f"Index of maximum log probability: {imax}")

        # Safe weights
        w = np.asarray(self.res["weights"], dtype=float)
        w[~np.isfinite(w)] = 0.0
        w[w < 0] = 0.0
        s = w.sum()
        if s <= 0:
            w[:] = 1.0 / w.size
        else:
            w /= s

        # Sample indices
        nsample = self.res["chain"].shape[0]
        ncalc = min(ncalc, nsample)
        self.sample_idx = np.random.choice(np.arange(nsample), size=ncalc, p=w, replace=False)

        # Force MAP sample
        self.sample_idx[0] = imax

        # Output
        print("Parameter names:", self.res["theta_labels"])
        print(f"Done reading {self.result_file}.")


    def output(self, **output_params):
        # Save file path for results
        self.file_path = os.path.join(self.path_results, f"{self.fname}.pkl")

        try:
            with open(self.file_path, 'rb') as file:
                self.output_gal = pickle.load(file)
                print(f"Pickle file {self.file_path} loaded successfully.\n")
        except:
            from typing import Dict, List, Union, Optional, Any
            print(f"\nNo pickle file found at {self.file_path}. Continuing with output build.\n")

            default_params = {
                'res': self.res,
                'mod': self.mod,
                'sps': self.sps,
                'obs': self.obs,
                'NIRCam_DR5_ID': self.NIRCam_DR5_ID,
                'sample_idx': self.sample_idx,
                'ncalc': 1000,
                'non_param': True,
                'slim_down': False,
                'shorten_spec': False,
                'abslines': None,
                'isolate_young_stars': False,
                'time_bins_sfh': np.append(1e-3 * np.linspace(0.1, 50.0, num=500), 
                                            np.logspace(np.log10(0.05), 1.3, num=100)[1:]),
                'show_progress': True
            }

            # Overwrite defaults with provided parameters
            self.output_params = {**default_params, **output_params}
            self.output_gal = build_output(**self.output_params)

            # Classify observations by type
            lines, spec, phot = None, None, None
            for i, ob in enumerate(self.obs):
                if ob._kind == 'lines': lines, lindex = ob, i
                elif ob._kind == 'spectrum': spec, spindex = ob, i
                elif ob._kind == 'photometry': phot, phindex = ob, i
        
            # Store classified observations in output
            self.output_gal.update({'obs_spec': spec, 'obs_lines': lines, 'obs_phot': phot})
            
            # Collect 50th percentile of parameters
            self.output_gal['theta_q50'] = [self.output_gal['thetas'][param]['q50'] for param in self.output_gal['thetas']]

            # Add photometry wavelength if available
            photometry_entry = next((ob for ob in self.obs if getattr(ob, '_kind', None) == 'photometry'), None)
            if photometry_entry:
                self.output_gal['phot_wave'] = np.array([f.wave_effective for f in photometry_entry.filters])
            else:
                print("No photometry entry found in obs list.")

            # Additional outputs
            self.output_gal.update({
                'path_file': self.result_file, 'file_name': self.fname, 'thetamap': self.res['thetamap'],
                'parnames': self.res['theta_labels']
            })
            
            # Build overall chain
            self.output_gal['chain'] = np.array([
                [self.output_gal['thetas'][param]['chain'][i] for param in self.output_gal['thetas'].keys()]
                for i in range(len(self.output_gal['thetas']['logmass']['chain']))
            ])

            # Model predictions
            a = 1.0 + self.mod.params['zred'][0]
            self.output_gal['z_spec'] = self.mod.params['zred'][0]
            wave = np.array(self.output_gal['phot_wave'])

            # Now update output_gal without referencing non-existing keys
            pred_from_thetas_q50, _ = self.mod.predict(theta=self.output_gal['theta_q50'], observations=self.obs, sps=self.sps)
            model_spectrum_from_thetas_q50 = self.mod._norm_spec

            pred_map, _ = self.mod.predict(theta=self.output_gal['thetamap'], observations=self.obs, sps=self.sps)
            model_spectrum_map = self.mod._norm_spec

            # get intrinsic properties:
            model_params = deepcopy(self.mod.config_list)
            for j in range(len(model_params)):
                if model_params[j]['name'] == 'add_neb_emission':
                    model_params[j]['init'] = False
                elif model_params[j]['name'] == 'add_neb_continuum':
                    model_params[j]['init'] = False
            intrinsic_model = SpecModel(model_params)
            
            self.intrinsic_thetas_q50 =  deepcopy(self.output_gal['theta_q50'])
            self.intrinsic_thetas_q50[self.output_gal['parnames'].index('dust2')] = 0.0
            self.intrinsic_thetas_q50[self.output_gal['parnames'].index('dust1_fraction')] = 0.0
            print(type(self.output_gal['parnames']))
            print(self.output_gal['parnames'])
            if 'frac_obrun' in self.output_gal['parnames']:
                self.intrinsic_thetas_q50[self.output_gal['parnames'].index('frac_obrun')] = 1.0

            self.intrinsic_thetas_map =  deepcopy(self.output_gal['thetamap'])
            self.intrinsic_thetas_map[self.output_gal['parnames'].index('dust2')] = 0.0
            self.intrinsic_thetas_map[self.output_gal['parnames'].index('dust1_fraction')] = 0.0
            if 'frac_obrun' in self.output_gal['parnames']:
                self.intrinsic_thetas_map[self.output_gal['parnames'].index('frac_obrun')] = 1.0

            self.dust_free_thetas_q50 =  deepcopy(self.output_gal['theta_q50'])
            self.dust_free_thetas_q50[self.output_gal['parnames'].index('dust2')] = 0.0
            self.dust_free_thetas_q50[self.output_gal['parnames'].index('dust1_fraction')] = 0.0

            self.dust_free_thetas_map =  deepcopy(self.output_gal['thetamap'])
            self.dust_free_thetas_map[self.output_gal['parnames'].index('dust2')] = 0.0
            self.dust_free_thetas_map[self.output_gal['parnames'].index('dust1_fraction')] = 0.0

            pred_intrinsic_from_thetas_q50, _ = intrinsic_model.predict(theta = self.intrinsic_thetas_q50, observations=self.obs, sps=self.sps)
            model_spectrum_intrinsic_from_thetas_q50 = intrinsic_model._norm_spec
            pred_intrinsic_map, _ = intrinsic_model.predict(theta = self.intrinsic_thetas_map, observations=self.obs, sps=self.sps)
            model_spectrum_intrinsic_map = intrinsic_model._norm_spec

            pred_dust_free_from_thetas_q50, _ = self.mod.predict(theta=self.dust_free_thetas_q50, observations=self.obs, sps=self.sps)
            dust_free_spectrum_from_thetas_q50 = self.mod._norm_spec
            pred_dust_free_map, _ = self.mod.predict(theta=self.dust_free_thetas_map, observations=self.obs, sps=self.sps)
            dust_free_spectrum_map = self.mod._norm_spec

            model_wave = self.sps.wavelengths

            model_spectrum_q16, model_spectrum_q50, model_spectrum_q84 = weighted_quantiles_spectra(self.output_gal['modeled_spectrum']['chain'], quantiles=np.array([0.16, 0.5, 0.84]), weights=self.output_gal['weights'])
            intrinsic_model_spectrum_q16, intrinsic_model_spectrum_q50, intrinsic_model_spectrum_q84 = weighted_quantiles_spectra(self.output_gal['modeled_intrinsic_spectrum']['chain'], quantiles=np.array([0.16, 0.5, 0.84]), weights=self.output_gal['weights'])

            model_spectrum_q16, model_spectrum_q50, model_spectrum_q84 = weighted_quantiles_spectra(self.output_gal['modeled_spectrum']['chain'], weights=self.output_gal['weights'], quantiles=[0.16, 0.5, 0.84])
            intrinsic_model_spectrum_q16, intrinsic_model_spectrum_q50, intrinsic_model_spectrum_q84 = weighted_quantiles_spectra(self.output_gal['modeled_intrinsic_spectrum']['chain'], weights=self.output_gal['weights'], quantiles=[0.16, 0.5, 0.84])
            
            modeled_phot_q16, modeled_phot_q50, modeled_phot_q84 = weighted_quantiles_spectra(self.output_gal['modeled_phot']['chain'], weights=self.output_gal['weights'], quantiles=[0.16, 0.5, 0.84])

            modeled_lines_q16, modeled_lines_q50, modeled_lines_q84 = weighted_quantiles_spectra(self.output_gal['modeled_lines']['chain'], weights=self.output_gal['weights'], quantiles=[0.16, 0.5, 0.84])



            self.output_gal.update({
                'wave': wave,
                'model_wave': model_wave, # already including the redshift
                'model_spectrum_q50': model_spectrum_q50,
                'model_spectrum_q16': model_spectrum_q16,
                'model_spectrum_q84': model_spectrum_q84,
                'intrinsic_model_spectrum_q50': intrinsic_model_spectrum_q50,
                'intrinsic_model_spectrum_q16': intrinsic_model_spectrum_q16,
                'intrinsic_model_spectrum_q84': intrinsic_model_spectrum_q84,
                'model_maggies_q50': modeled_phot_q50,
                'model_maggies_q16': modeled_phot_q16,
                'model_maggies_q84': modeled_phot_q84,
                'model_lines_q50': modeled_lines_q50,
                'model_lines_q16': modeled_lines_q16,
                'model_lines_q84': modeled_lines_q84
            })  
           
            #mapa['model_spectrum_q50']= self.fnu2flam(model_wave/a, model_spectrum_q50 * 3631 * 1e-23)
            #mapa['model_spectrum_q16']= self.fnu2flam(model_wave/a, model_spectrum_q16 * 3631 * 1e-23)
            #mapa['model_spectrum_q84']= self.fnu2flam(model_wave/a, model_spectrum_q84 * 3631 * 1e-23)
            #mapa['intrinsic_model_spectrum_q50']= self.fnu2flam(model_wave/a, intrinsic_model_spectrum_q50 * 3631 * 1e-23)
            #mapa['intrinsic_model_spectrum_q16']= self.fnu2flam(model_wave/a, intrinsic_model_spectrum_q16 * 3631 * 1e-23)
            #mapa['intrinsic_model_spectrum_q84']= self.fnu2flam(model_wave/a, intrinsic_model_spectrum_q84 * 3631 * 1e-23)
            #mapa['model_maggies_q50']= self.fnu2flam(wave/a, modeled_phot_q50 * 3631 * 1e-23)
            #mapa['model_maggies_q16']= self.fnu2flam(wave/a, modeled_phot_q16 * 3631 * 1e-23)
            #mapa['model_maggies_q84']= self.fnu2flam(wave/a, modeled_phot_q84 * 3631 * 1e-23)
            #mapa['model_lines_q50']= modeled_lines_q50
            #mapa['model_lines_q16']= modeled_lines_q16
            #mapa['model_lines_q84']= modeled_lines_q84

            #self.mapa = mapa.copy()

            #self.output_gal.update({
            #    'phot_from_thetas_q50': pred_from_thetas_q50[phindex], 'spec_from_thetas_q50': pred_from_thetas_q50[spindex], 'lines_from_thetas_q50': pred_from_thetas_q50[lindex],
            #    'phot_map': pred_map[phindex], 'spec_map': pred_map[spindex], 'lines_map': pred_map[lindex],
            #    'wave': wave,
            #    'model_wave': model_wave, # already including the redshift
            #    'model_spectrum': self.fnu2flam(model_wave/a, model_spectrum_from_thetas_q50 * 3631 * 1e-23),
            #    'model_spectrum_map': self.fnu2flam(model_wave/a, model_spectrum_map * 3631 * 1e-23),
            #    'model_maggies_from_thetas_q50':  self.fnu2flam(wave/a, pred_from_thetas_q50[phindex] * 3631 * 1e-23),
            #    'model_maggies_map':  self.fnu2flam(wave/a, pred_map[phindex] * 3631 * 1e-23),
            #    'dust_free_maggies_from_thetas_q50': self.fnu2flam(wave/a, pred_dust_free_from_thetas_q50[phindex] * 3631 * 1e-23),
            #    'dust_free_maggies_map': self.fnu2flam(wave/a, pred_dust_free_map[phindex] * 3631 * 1e-23),
            #    'intrinsic_model_spectrum_intrinsic_from_thetas_q50': self.fnu2flam(model_wave/a, model_spectrum_intrinsic_from_thetas_q50 * 3631 * 1e-23),
            #    'intrinsic_model_maggies_from_thetas_q50': self.fnu2flam(wave/a, pred_intrinsic_from_thetas_q50[phindex] * 3631 * 1e-23),
            #    'intrinsic_model_spectrum_map': self.fnu2flam(model_wave/a, model_spectrum_intrinsic_map * 3631 * 1e-23),
            #    'intrinsic_model_maggies_map': self.fnu2flam(wave/a, pred_intrinsic_map[phindex] * 3631 * 1e-23),
            #    'dust_free_spectrum_from_thetas_q50': self.fnu2flam(model_wave/a, dust_free_spectrum_from_thetas_q50 * 3631 * 1e-23),
            #    'dust_free_spectrum_map': self.fnu2flam(model_wave/a, dust_free_spectrum_map * 3631 * 1e-23)
            #})
            #self.output_gal.update(mapa)
            
            # Save the output to file
            with open(self.file_path, 'wb') as file:
                pickle.dump(self.output_gal, file)
                print(f"Output saved to {self.file_path}.")
            
        data = self.output_gal
        
        self.thetas: Dict = data.get('thetas', {})
        self.extras: Dict = data.get('extras', {})
        self.sfh: Dict = data.get('sfh', {})
        self.obs: Dict = data.get('obs', {})
        self.name: Optional[str] = data.get('name', '-')
        self.sample_idx: Optional[np.ndarray] = data.get('sample_idx', None)
        self.weights: Optional[np.ndarray] = data.get('weights', None)
        self.obs_spec: Optional[Spectrum] = data.get('obs_spec', None)
        self.obs_lines: Optional[Lines] = data.get('obs_lines', None)
        self.obs_phot: Optional[Photometry] = data.get('obs_phot', None)
        self.theta_q50: Optional[List] = data.get('theta_q50', [])
        self.phot_wave: Optional[np.ndarray] = data.get('phot_wave', None)
        self.path_file: Optional[str] = data.get('path_file', "")
        self.file_name: Optional[str] = data.get('file_name', "")
        self.thetamap: Optional[np.ndarray] = data.get('thetamap', None)
        self.parnames: Optional[List[str]] = data.get('parnames', [])
        self.chain: Optional[np.ndarray] = data.get('chain', None)
        self.theta_labels: Optional[List[str]] = data.get('theta_labels', [])
        self.z_spec: Optional[np.float64] = data.get('z_spec', None)
        self.spec: Optional[np.ndarray] = data.get('spec', None)
        self.phot: Optional[np.ndarray] = data.get('phot', None)
        self.wave: Optional[np.ndarray] = data.get('wave', None)
        self.model_wave: Optional[np.ndarray] = data.get('model_wave', None)
        self.model_spectrum: Optional[np.ndarray] = data.get('model_spectrum', None)
        self.model_maggies: Optional[np.ndarray] = data.get('model_maggies', None)
        
        try:
            self.name = self.obs_lines.name.split('_')[-1]
        except:
            self.name = self.obs_phot.name.split('_')[-1]

    def plot_spec(self):
        import numpy as np
        import os
        import matplotlib.pyplot as plt
        emline_translate = {
            # UV
            "C4_1549": "C IV 1548",
            "Blnd_He2_O3_1650": None,              # no entry at 1650
            "C3_1907": "[C III] 1907",
            "Ne4_2424": "Blnd 2424",                      # the table lists this as "Blnd 2424"
            "Mg2_2796": "Mg II] 2795.53A",
            "Ne5_3426": "[Ne V] 3426",

            # Optical forbidden + Balmer
            "O2_3727": "[O II] 3726",                     
            "Ne3_3869": "[Ne III] 3869",
            "Blnd_Ne3_3968_H1": None, #"[Ne III] 3968",          # + Balmer-5/ε blend but table only has clean [Ne III] 3968
            "HBaD_4102": "Ba-delta 4101.76A",
            "HBaG_4340": "Ba-gamma 4341",               
            "Blnd_HBaG_O3_4340": None, #"Ba-gamma 4341",
            "O3_4363": "[O III] 4363",
            "He2_4686": "He II 4685.64A",
            "HBaB_4861": "Ba-beta 4861",
            "O3_4959": "[O III] 4959",
            "O3_5007": "[O III] 5007",
            "He1_5875": "He I 5875.64A",
            "O1_6302": "[O I] 6300",
            "O1_6363": "[O I] 6363",
            "Blnd_HBaA_N2": "Ba-alpha 6563",              # dominant Hα, consistent with the table
            "S2_6725": "[S II] 6716",                     # table lists 6716 and 6731; this is the typical blend centroid
            "He1_7065": "He I 7065.22A",
            "O2_7323": "[O II] 7323",
            "O2_7332": "[O II] 7332",

            # Paschen series
            "HPaD_10049": "Pa-delta 1.00494um",
            "He1_10829": "He II 1.01233um",               # table has He I 10830 & He II 1.01233um → your 10829 is He I 10830? confirm.
            "HPaG_10938": "Pa-gamma 1.09381um",
            "Fe2_12570": "Fe II 1.25668um",
            "HPaB_12818": "Pa-beta 1.28181um",
            "Fe2_16440": None,            
            "HPaA_18751": "Pa-alpha 1.8751um",

            # Brackett series
            "HBrD_19446": "Br-delta 1.94456um",
            "HBrG_21655": "Br-gamma 2.16553um",
            "HBrB_26252": "Br-beta 2.62515um",
            "HBrA_40512": "Br-alpha 4.05116um",

            # Additional optical / near-IR lines
            "Ne3_3968": "[Ne III] 3968",
            "S3_9069": "[S III] 9069",
            "S3_9532": "[S III] 9532",
        }


        # --- Select only "present" (masked=True) lines ---
        m = np.asarray(self.obs_lines.mask, dtype=bool)
        try:
            names = np.asarray(self.obs_lines.line_names)[m]
        except:
            line_info = np.genfromtxt(os.path.join(os.getenv("SPS_HOME"), "data/emlines_info.dat"), dtype=[('wave', 'f8'), ('name', '<U20')], delimiter=',')
            names  =   [t[1] for i, t in enumerate(line_info[self.obs_lines.line_ind]) if m[i]]
        # Model line luminosities: index consistently to observed lines (then apply mask)
        # If your eline arrays are already aligned with obs_lines, keep your old slicing.
        q16_all = np.asarray(self.obs["elines"]["eline_lum"]["q16"])[:len(m)]
        q50_all = np.asarray(self.obs["elines"]["eline_lum"]["q50"])[:len(m)]
        q84_all = np.asarray(self.obs["elines"]["eline_lum"]["q84"])[:len(m)]
        # If qXX_all is full SPS list, use line_ind mapping:
        if q50_all.shape[0] != m.shape[0] and hasattr(self.obs_lines, "line_ind"):
            ind = np.asarray(self.obs_lines.line_ind)
            q16, q50, q84 = q16_all[ind][m], q50_all[ind][m], q84_all[ind][m]
        else:
            q16, q50, q84 = q16_all[: m.size][m], q50_all[: m.size][m], q84_all[: m.size][m]

        obs = np.asarray(self.obs_lines.flux)[m]
        unc = np.asarray(self.obs_lines.uncertainty)[m]

        # --- Ratio and asymmetric uncertainty propagation ---
        ratio = obs / q50
        sig_lo = np.sqrt((unc / q50) ** 2 + (ratio * (q50 - q16) / q50) ** 2)
        sig_hi = np.sqrt((unc / q50) ** 2 + (ratio * (q84 - q50) / q50) ** 2)

        # --- Plot (single axis) ---
        fig, ax = plt.subplots(figsize=(12/3, 3))
        y = np.arange(ratio.size)

        for i in range(ratio.size):
            xerr = np.array([[sig_lo[i]], [sig_hi[i]]])  # shape (2,1) for asymmetric errorbars
            ax.errorbar(ratio[i], y[i], xerr=xerr, fmt="o", color="black", capsize=4)

        ax.axvline(1.0, lw=1, color="red")
        ax.set_ylim(-0.5, ratio.size - 0.5)
        ax.set_xlabel("Observation / Model", fontsize=12)

        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=10)

        ax.text(0.65, 0.9, f"ID {self.NIRCam_DR5_ID}",
                    transform=ax.transAxes, fontsize=12, ha="left")
        ax.text(0.65, 0.8, fr"$z_\mathrm{{spec}} = {self.z_spec:.3f}$",
                transform=ax.transAxes, fontsize=12, ha="left")
        fscale = np.array(self.theta_q50)[np.array(self.parnames) == 'linespec_scaling'][0]
        ax.text(0.65, 0.7, fr"$f_\mathrm{{scale}} = {fscale:.3f}$",
                transform=ax.transAxes, fontsize=12, ha="left")
        
        chi_square = np.sum( ((obs - q50) / unc) ** 2 ) / (np.sum(self.obs_lines.mask) + np.sum(self.obs_phot.mask) - len(self.parnames))
        ax.text(0.65, 0.6, fr"$\chi^2_{{red}} = {chi_square:.3f}$",
                transform=ax.transAxes, fontsize=12, ha="left")

        ax.legend(handles=[
            plt.Line2D([0], [0], marker="o", color="w",
                    markerfacecolor="black", markersize=8, label="fitted")
        ], loc="best")
        x0, x1 = ax.get_xlim()
        ax.set_xlim(x0, x1 *2)

        ax.tick_params(axis="both", which="both", direction="in", top=True, right=True)
        fig.tight_layout()

        import os

        os.makedirs(os.path.join(self.path_plots, "spec"), exist_ok=True)

        plt.savefig(os.path.join(self.path_plots, f"spec/{self.fname}_spec.pdf"),
                    bbox_inches="tight")

        return fig

    def plot_phot(self):
        import numpy as np
        import matplotlib.pyplot as plt
        from matplotlib.ticker import FixedLocator, FixedFormatter

        a = 1.0 + self.z_spec

        # Wavelengths: Å → µm
        wave = np.asarray(self.wave)[self.obs_phot.mask] * 1e-4
        model_wave = np.asarray(self.model_wave) * 1e-4

        # Fluxes: Jy → nJy
        model_spec = np.asarray(self.output_gal["model_spectrum_q50"]) / 1e-9
        model_phot = np.asarray(self.output_gal["model_maggies_q50"])[self.obs_phot.mask] / 1e-9

        obs_phot = np.asarray(self.obs_phot.flux)[self.obs_phot.mask] / 1e-9
        obs_unc  = np.asarray(self.obs_phot.uncertainty)[self.obs_phot.mask] / 1e-9

        # Pulls
        pull = (obs_phot - model_phot) / obs_unc

        fig, (ax, pax) = plt.subplots(
            2, 1,
            figsize=(15/3, 3),
            gridspec_kw={"height_ratios": [3, 1], "hspace": 0.01},
            sharex=True
        )

        # ----- Top panel: spectrum + photometry -----
        ax.plot(model_wave, model_spec, lw=1, color="red",
                label=r"Model spectrum, $\theta_\mathrm{MAP}$")

        ax.plot(wave, model_phot, "s", ms=9, mfc="none", mew=1, color="orange",
                label=r"Model photometry, $\theta_\mathrm{MAP}$")

        ax.errorbar(
            wave, obs_phot, yerr=obs_unc, fmt="o", ms=3,
            color="dodgerblue", markeredgecolor="black",
            ecolor="black", capsize=3, markeredgewidth=0.3,
            label="Observed photometry"
        )

        ax.text(0.05, 0.9, f"ID {self.NIRCam_DR5_ID}",
                transform=ax.transAxes, fontsize=12, ha="left")
        ax.text(0.05, 0.8, fr"$z_\mathrm{{spec}} = {self.z_spec:.3f}$",
                transform=ax.transAxes, fontsize=12, ha="left")

        ax.set_yscale("log")
        # --- robust y-limits for log plot ---
        obs = np.asarray(obs_phot, float)
        unc = np.asarray(obs_unc, float)
        mspec = np.asarray(model_spec, float)

        # only positive finite points for log scale
        good_obs = np.isfinite(obs) & np.isfinite(unc) & (obs - unc > 0)
        good_mspec = np.isfinite(mspec) & (mspec > 0)

        # typical observed scale (downweights outliers)
        if np.any(good_obs):
            y_typ = np.nanpercentile(obs[good_obs], 50)          # median
            y_lo_ref = np.nanpercentile(obs[good_obs], 10)       # low-but-not-tail
        else:
            y_typ = np.nanmedian(mspec[good_mspec]) if np.any(good_mspec) else 1.0
            y_lo_ref = y_typ

        # top from model spectrum (or phot)
        y_hi = np.nanmax(mspec[good_mspec]) if np.any(good_mspec) else np.nanmax(obs[good_obs])

        # multiplicative padding in log space
        ymin = max(y_lo_ref / 30.0, y_hi * 1e-8)   # floor avoids the crazy tail
        ymax = y_hi * 0.1

        ax.set_yscale("log")
        ax.set_ylim(ymin, ymax)
        ax.set_ylabel(r"Flux [nJy]", fontsize=14)

        # ----- FIXED Y TICKS WITH NORMAL NUMBERS -----
        yticks = [1e-3, 1e-2, 1e-1, 1]
        ax.yaxis.set_major_locator(FixedLocator(yticks))
        ax.yaxis.set_major_formatter(FixedFormatter(
            ["0.001", "0.01", "0.1", "1"]
        ))

        y0, y1 = ax.get_ylim()
        scale = y0 * (y1 / y0) ** 0.4
        filterlist = [filter for filter, i in zip(self.obs_phot.filters, range(len(self.obs_phot.filters))) if self.obs_phot.mask[i]]

        for filt in filterlist:
            w = np.asarray(filt.wavelength)
            t = np.asarray(filt.transmission)
            if np.nanmax(t) > 0:
                t = (t / np.nanmax(t)) * scale
                ax.plot(w * 1e-4 , t, alpha=0.4, lw = 0.5, color ='gray')
                ax.fill_between(w * 1e-4 , t, alpha=0.05, color ='gray')


        # ----- Bottom panel: pulls -----
        pax.axhspan(-1, 1, alpha=0.2, color="red")
        pax.axhline(0, color="black", lw=1)
        pax.plot(wave, pull, "o", ms=5, color="dodgerblue",
                markeredgecolor="black", markeredgewidth=0.3)
        chi_squared = np.nansum(pull**2) / (np.sum(self.obs_phot.mask) + np.sum(self.obs_lines.mask) - len(self.parnames))
        print(pull)
        print('npsum obs phot mask', np.sum(self.obs_phot.mask))
        print('npsum obbslinesemask', np.sum(self.obs_lines.mask))
        print('len self parnames', len(self.parnames))
        print(self.parnames)
        pax.text(0.02, 0.7, fr"$\chi^2_\mathrm{{q50}} = {chi_squared:.1f}$", transform=pax.transAxes, ha = 'left')
        pax.set_ylim(-5.9, 7)

        pax.set_ylabel(r"$\chi$", fontsize=14)
        pax.set_xlabel(r"Restframe Wavelength [$\mu$m]", fontsize=14)

        # ----- Log x-axis with fixed "normal-number" ticks -----
        xticks = [0.5, 1, 2, 3, 4, 5]
        pax.set_xscale("log")
        pax.set_xlim(0.4, 5.5)

        pax.xaxis.set_major_locator(FixedLocator(xticks))
        pax.xaxis.set_major_formatter(FixedFormatter([str(t) for t in xticks]))

        # show ticks on both axes but labels only on bottom
        ax.tick_params(axis="x", which="both", labelbottom=False)
        ax.tick_params(axis="x", which="both", bottom=True)

        for a in (ax, pax):
            a.tick_params(axis="both", which="both", direction="in")
        
        
        import os

        os.makedirs(os.path.join(self.path_plots, "phot"), exist_ok=True)

        plt.savefig(os.path.join(self.path_plots, f"phot/{self.fname}_phot.pdf"),
                    bbox_inches="tight")

        return fig
    
    def plot_corner(self, show_range=True, range=None, showpars=None, truths=None,
                start=0, thin=1, chains=slice(None),
                logify=["mass", "tau"], **kwargs):
        try:
            import corner as triangle
        except(ImportError):
            import triangle
        except:
            raise ImportError("Please install the `corner` package.")
        
        if show_range == True:
            if range is None:
                from dynesty.plotting import _quantile as weighted_quantile

                """Compute the parameter ranges for corner plots."""
                ranges = []  # Initialize an empty list to store the ranges

                # Assuming `output.chain` is an array where each column is the chain for a parameter.
                for i, param in enumerate(self.parnames):
                    # Access the ith parameter's chain from `output.chain`.
                    param_chain = self.chain[:, i]  # Assuming each parameter has its own column
                    q02, q98 = weighted_quantile(param_chain, [0.02, 0.98], weights=self.weights)
                    
                    # Append the quantiles as a tuple to the ranges list
                    ranges.append((q02, q98))
            elif range is not None:
                ranges = range

        parnames = np.array(self.parnames, dtype='U20')
        # Restrict to desired parameters
        if showpars is not None:
            ind_show = np.array([parnames.tolist().index(p) for p in showpars])
            parnames = parnames[ind_show]
        else:
            ind_show = slice(None)

        # Get the arrays we need (trace, wghts)
        trace = self.chain[..., ind_show]
        if trace.ndim == 2:
            trace = trace[None, :]
        trace = trace[chains, start::thin, :]
        wghts = self.weights
        print('trace shape', trace.shape)
        if wghts is not None:
            wghts = wghts[start::thin]
        samples = trace.reshape(trace.shape[0] * trace.shape[1], trace.shape[2])
        print('samples shape', samples.shape)
        print('samples', samples)   

        # logify some parameters
        xx = samples.copy()

        if truths is not None:
            xx_truth = np.array(truths).copy()
        else:
            xx_truth = None
        for p in logify:
            if p in parnames:
                idx = parnames.tolist().index(p)
                xx[:, idx] = np.log10(xx[:, idx])
                parnames[idx] = "log({})".format(parnames[idx])
                if truths is not None:
                    xx_truth[idx] = np.log10(xx_truth[idx])

        # mess with corner defaults
        corner_kwargs = {"plot_datapoints": False, "plot_density": False,
                        "fill_contours": True, "show_titles": True, "color": "b"}
        #corner_kwargs.update(kwargs)
        fig = triangle.corner(xx, labels=parnames, truths=xx_truth, range=ranges,
                            quantiles=[0.16, 0.5, 0.84], weights=wghts, **corner_kwargs)
        
        import os

        outdir = os.path.join(self.path_plots, "corner")
        os.makedirs(outdir, exist_ok=True)

        plt.savefig(os.path.join(outdir, f"{self.fname}_corner.pdf"),
                    bbox_inches="tight")

        return fig
    
    def plot_sfh(self):
        from custom.plotting.sfh import Plot_SFH
        fig = Plot_SFH(self.output_gal)
        import os

        outdir = os.path.join(self.path_plots, "sfh")
        os.makedirs(outdir, exist_ok=True)

        plt.savefig(os.path.join(outdir, f"{self.fname}_sfh.pdf"),
                    bbox_inches="tight")

        return fig
    
    def plot_trace(self):
        outdir = os.path.join(self.path_plots, "trace")
        os.makedirs(outdir, exist_ok=True)

        tracefig = reader.traceplot(self.res, figsize=(20,10),
                                    color="blue", alpha=0.7)

        plt.savefig(os.path.join(outdir, f"{self.fname}_trace.pdf"),
                    bbox_inches="tight")
        return tracefig
    
    def plot_all(self):
        figs = []
        figs.append(self.plot_spec())
        #figs.append(self.plot_escape())
        #figs.append(self.plot_phot_post())
        #figs.append(self.plot_phot_dustfree())
        figs.append(self.plot_phot())
        figs.append(self.plot_sfh())
        figs.append(self.plot_corner())
        figs.append(self.plot_trace())
        return figs
        



def weighted_quantiles_spectra(spectra_chain, weights=None, quantiles=[0.16, 0.5, 0.84]):
    """
    Compute weighted quantiles across the chain dimension (axis=0)
    for a set of spectra of shape (n_chain, n_wavelength).
    
    Parameters
    ----------
    spectra_chain : ndarray
        Shape (n_chain, n_wavelength)
    weights : ndarray or None
        Shape (n_chain,). If None, uniform weights are assumed.
    quantiles : list of float
        Desired quantiles in [0,1]
    
    Returns
    -------
    quantile_array : ndarray
        Shape (len(quantiles), n_wavelength)
    """
    spectra_chain = np.asarray(spectra_chain)
    n_chain, n_wave = spectra_chain.shape

    if weights is None:
        weights = np.ones(n_chain)
    else:
        weights = np.asarray(weights)
        if weights.shape != (n_chain,):
            raise ValueError("weights must be of shape (n_chain,)")

    # Normalize weights
    weights = weights / np.sum(weights)

    # Output array
    q_array = np.zeros((len(quantiles), n_wave))

    for j in range(n_wave):
        vals = spectra_chain[:, j]
        sorter = np.argsort(vals)
        vals_sorted = vals[sorter]
        w_sorted = weights[sorter]

        # Cumulative sum of weights
        cdf = np.cumsum(w_sorted) - 0.5 * w_sorted
        cdf = np.clip(cdf, 0, 1)  # Ensure within [0,1] for interpolation

        q_array[:, j] = np.interp(quantiles, cdf, vals_sorted)

    return q_array