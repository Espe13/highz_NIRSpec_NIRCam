# Standard Library Imports
import os
import pickle as pkl
from tqdm import tqdm
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import seaborn as sns
from astropy.table import Table


#set up paths:
#output_dir = '/rds/user/aas208/rds-dirac-dp379-tDirFGnfw5k/aas208/highz_NIRSpec_NIRCam/fiducial100'
#output_dir2 = '/rds/user/aas208/rds-dirac-dp379-tDirFGnfw5k/aas208/highz_NIRSpec_NIRCam/fiducial10'
output_dir = '/Users/amanda/Desktop/PhD/Tools/highz_NIRSpec_NIRCam/results/fiducial'  

output_dir_list = [output_dir]#, output_dir2]
#summary_file = os.path.join('/rds/user/aas208/rds-dirac-dp379-tDirFGnfw5k/aas208/highz_NIRSpec_NIRCam/', 'summary.pkl')
summary_file = os.path.join('/Users/amanda/Desktop/PhD/Tools/highz_NIRSpec_NIRCam/results/', 'summary_fiducial.pkl')

# Matplotlib Setup: LaTeX Consistency
plt.rc('text', usetex=True)
plt.rc('font', family='serif')

included_params = { 'sfr_5', 'sfr_10', 'sfr_50', 'sfr_100', 'sfr_2000', 'ssfr_5', 'ssfr_10', 'ssfr_50', 'ssfr_100', 'ssfr_2000',
                   'mag_1500', 'mag_1500_intrinsic', 'time_50', 'time_5', 'time_10', 'time_20', 'time_80', 'time_90',
                   'nion', 'nion_intrinsic', 'escape', 'beta_slope_global', 'beta1200', 'beta1550', 'beta_slope'}

def process_galaxy(result_dict, data):

    # Update result_dict with properties
    for param in data['thetas']:
        result_dict[param] = data['thetas'][param]['chain'][0]
        result_dict[f'{param}_q50'] = data['thetas'][param]['q50']
        result_dict[f'e_{param}_q50'] = data['thetas'][param]['q50'] - data['thetas'][param]['q16']
        result_dict[f'E_{param}_q50'] = data['thetas'][param]['q84'] - data['thetas'][param]['q50']
                
    for param in data['extras']:
        if param in included_params:
            result_dict[param] = data['extras'][param]['chain'][0]
            try:
                result_dict[f'{param}_q50'] = data['extras'][param]['q50']
                result_dict[f'e_{param}_q50'] = data['extras'][param]['q50'] - data['extras'][param]['q16']
                result_dict[f'E_{param}_q50'] = data['extras'][param]['q84'] - data['extras'][param]['q50']
            except:
                print(f'no q50 for {param}')
                continue

    
    return result_dict

def get_flux_at_wavelength(wavelengths, flux, target_wavelength, return_nearest=False):
    from scipy.interpolate import interp1d
    """
    Interpolate the flux at a target wavelength.

    Parameters
    ----------
    wavelengths : array_like
        Array of wavelengths (in Ångströms).
    flux : array_like
        Corresponding flux array (same length as wavelengths).
    target_wavelength : float
        Wavelength at which to evaluate the flux.
    return_nearest : bool, optional
        If True, also return the closest sampled wavelength and its flux.

    Returns
    -------
    flux_at_target : float
        Interpolated flux at the target wavelength.

    If return_nearest is True:
    (flux_at_target, wavelength_closest, flux_closest)
    """
    # Interpolation
    interp_func = interp1d(wavelengths, flux, kind='linear',
                           bounds_error=False, fill_value='extrapolate')
    flux_at_target = interp_func(target_wavelength)

    if return_nearest:
        idx = np.abs(wavelengths - target_wavelength).argmin()
        wavelength_closest = wavelengths[idx]
        flux_closest = flux[idx]
        return flux_at_target, wavelength_closest, flux_closest

    return flux_at_target

def integrate_flux_around_line(wave, flux, center, width=10.0):
    """
    Integrate flux around a central wavelength ±width (default ±10 Å).
    
    Parameters
    ----------
    wave : array_like
        Wavelength array in Ångström (must be same units as `center`).
    flux : array_like
        Flux density array in same shape as wave.
    center : float
        Central wavelength in Ångström.
    width : float, optional
        Half-width of the integration window (default 10 Å).
    
    Returns
    -------
    integrated_flux : float
        Integrated flux over the window using the trapezoidal rule.
    """
    wave = np.asarray(wave)
    flux = np.asarray(flux)

    mask = (wave >= center - width) & (wave <= center + width)
    if not np.any(mask):
        return np.nan  # no data in range

    return np.trapz(flux[mask], wave[mask])

def weighted_quantile_spectrum(values, quantiles, sample_weight=None):
    """
    Compute weighted quantiles along axis=0 for a 2D array (e.g. spectra).
    
    Parameters
    ----------
    values : ndarray, shape (n_samples, n_wavelengths)
    quantiles : array_like
        Quantiles to compute, e.g., [0.16, 0.5, 0.84].
    sample_weight : ndarray, shape (n_samples,)
        Sample weights for each sample.
    
    Returns
    -------
    quantile_spectra : ndarray, shape (len(quantiles), n_wavelengths)
        The quantile spectra.
    """
    values = np.asarray(values)
    quantiles = np.asarray(quantiles)

    if sample_weight is None:
        sample_weight = np.ones(values.shape[0])
    else:
        sample_weight = np.asarray(sample_weight)

    n_samples, n_wavelengths = values.shape
    sorted_indices = np.argsort(values, axis=0)
    sorted_values = np.take_along_axis(values, sorted_indices, axis=0)
    sorted_weights = np.take_along_axis(np.tile(sample_weight[:, None], (1, n_wavelengths)), sorted_indices, axis=0)

    cum_weights = np.cumsum(sorted_weights, axis=0)
    cum_weights /= cum_weights[-1, :]  # normalize to 1 per wavelength

    quantile_spectra = np.empty((len(quantiles), n_wavelengths))
    for i in range(n_wavelengths):
        quantile_spectra[:, i] = np.interp(
            quantiles, cum_weights[:, i], sorted_values[:, i]
        )

    return quantile_spectra

def compute_pull_and_chi2(obs_flux, model_flux, sigma):
    pull = (obs_flux - model_flux) / sigma
    return pull, np.nansum(pull**2)


# Load the Prospector/FSPS emission line info table
linfo = np.genfromtxt(
    os.path.join(os.getenv("SPS_HOME"), "data/emlines_info.dat"),
    dtype=[('wave', 'f8'), ('name', '<U50')],
    delimiter=','
)

ninfo = np.array([line['name'] for line in linfo])


def main():

    data_list = []
    for outdir in output_dir_list:
        result_files = os.path.join(outdir, 'res')
        for filename in tqdm(os.listdir(result_files), desc="Processing files"):
            if filename.endswith('_NIRCam_DR5.pkl'):
                filepath = os.path.join(result_files, filename)

                with open(filepath, 'rb') as file:
                    data = pkl.load(file)

                oid = filename.split('_')[0]
                obs_phot = data['obs_phot']
                obs_lines = data['obs_lines']

                result_dict = {'NIRCam_DR5_ID': oid, 'evidence': data['evidence'], 'z_Spec': data['z_spec']}
                result_dict = process_galaxy(result_dict, data)

                for i, filt in enumerate(obs_phot.filters):
                    fname = filt.name
                    result_dict[f'{fname}'] = obs_phot.flux[i]
                    result_dict[f'e_{fname}'] = obs_phot.uncertainty[i]
                    result_dict[f'pred_{fname}'] = data['model_maggies_q50'][i]  # maggies
                    result_dict[f'e_pred_{fname}'] = data['model_maggies_q50'][i] - data['model_maggies_q16'][i]
                    result_dict[f'E_pred_{fname}'] = data['model_maggies_q84'][i] - data['model_maggies_q50'][i]
                
                for i, line in enumerate(ninfo[obs_lines.line_ind]):
                    lname = line
                    result_dict[f'{lname}'] = obs_lines.flux[i]
                    result_dict[f'e_{lname}'] = obs_lines.uncertainty[i]
                    result_dict[f'pred_{lname}'] = data['model_lines_q50'][i]  # flux
                    result_dict[f'e_pred_{lname}'] = data['model_lines_q50'][i] - data['model_lines_q16'][i]
                    result_dict[f'E_pred_{lname}'] = data['model_lines_q84'][i] - data['model_lines_q50'][i]

                obs_phot = data['obs_phot']
                obs_lines = data['obs_lines']

                elines_mask = data['obs_lines'].mask
                phot_mask = data['obs_phot'].mask

                # --- Photometry (posterior median) ---
                pull_phot, chi2_phot = compute_pull_and_chi2(
                    data['obs_phot'].flux[phot_mask], data['model_maggies_q50'][phot_mask], data['obs_phot'].uncertainty[phot_mask]
                )

                # --- Spectroscopy (posterior median) ---
                pull_spec, chi2_spec = compute_pull_and_chi2(
                    data['obs_lines'].flux[elines_mask], data['model_lines_q50'][elines_mask], data['obs_lines'].uncertainty[elines_mask]
                )

                # Counts and totals
                n_phot, n_spec = len(pull_phot), len(pull_spec)
                n_params = len(data['parnames'])
                chi2_total = chi2_phot + chi2_spec
                reduction = np.max(((np.sum(data['obs_phot'].mask) + np.sum(data['obs_lines'].mask) - len(data['parnames'])), 1))

                # --- Fill result dict ---
                result_dict.update({
                    # Posterior (median) pulls and chi²
                    'pull_phot_q50': pull_phot,
                    'pull_spec_q50': pull_spec,
                    'chi2_phot_q50': chi2_phot,
                    'chi2_phot_reduced_q50': chi2_phot / reduction,
                    'chi2_spec_q50': chi2_spec,
                    'chi2_spec_reduced_q50': chi2_spec  / reduction,
                    'chi2_q50': chi2_total,
                    'chi2_reduced_q50': chi2_total / (n_spec + n_phot - n_params),

                    # Meta info
                    'theta_labels': data['parnames'],
                    'extras':  list(included_params),
                    'weights': data['weights'],
                })

                data_list.append(result_dict)
            else:
                continue    

    df = pd.DataFrame(data_list)
    pkl.dump(df, open(summary_file, 'wb'))
    print(f"Saving summary to {summary_file}")
    
if __name__ == "__main__":
    main()
    print('Done!')