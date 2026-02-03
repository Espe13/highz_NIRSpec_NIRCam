import numpy as np
import os
import sys
from astropy.cosmology import FlatLambdaCDM
cosmo = FlatLambdaCDM(H0=67.4, Om0=0.315, Tcmb0=2.726)

from prospect.observation import Photometry, Lines
from prospect.utils import prospect_args
from prospect.fitting import fit_model
from prospect.io import write_results as writer
from astropy.table import Table, join

from models.sed_models import build_fiducial_model as build_model
from utils.load_data import get_photometry, expand_modules_as_independent_filters, get_emission_lines, print_photometry_table, print_lines_table, get_zspec
from models.sed_models import build_sps

filters_jwst = [
            'F070W', 'F090W', 'F115W', 'F140M', 'F150W',
            'F162M', 'F182M', 'F200W', 'F210M',
            'F250M', 'F277W', 'F300M', 'F335M',
            'F356W', 'F360M', 'F410M', 'F430M', 'F444W',
            'F460M', 'F480M' #, 'F560W', 'F770W', 'F1000W' MIRI filters
        ]

emission_lines = [ 'C4_1549', 'Blnd_He2_O3_1650', 'C3_1907', 'Ne4_2424', 'Mg2_2796', 'Ne5_3426', 'O2_3727', 'Ne3_3869', 'Blnd_Ne3_3968_H1', 
                    'HBaD_4102', 'HBaG_4340', 'Blnd_HBaG_O3_4340', 'O3_4363', 'He2_4686', 'HBaB_4861', 'O3_4959', 'O3_5007', 'He1_5875', 'O1_6302', 'O1_6363', 'Blnd_HBaA_N2',
                    'S2_6725', 'He1_7065', 'O2_7323', 'O2_7332', 'HPaD_10049', 'He1_10829', 'HPaG_10938', 'Fe2_12570', 'HPaB_12818', 'Fe2_16440', 'HPaA_18751', 'HBrD_19446',
                    'HBrG_21655', 'HBrB_26252', 'HBrA_40512', 'Ne3_3968', 'S3_9069', 'S3_9532'] 

def build_obs( **obs_kwargs):

    filters_jwst = [
                'F070W', 'F090W', 'F115W', 'F140M', 'F150W',
                'F162M', 'F182M', 'F200W', 'F210M',
                'F250M', 'F277W', 'F300M', 'F335M',
                'F356W', 'F360M', 'F410M', 'F430M', 'F444W',
                'F460M', 'F480M' #, 'F560W', 'F770W', 'F1000W' MIRI filters
            ]

    emission_lines = [ 'C4_1549', 'Blnd_He2_O3_1650', 'C3_1907', 'Ne4_2424', 'Mg2_2796', 'Ne5_3426', 'O2_3727', 'Ne3_3869', 'Blnd_Ne3_3968_H1', 
                        'HBaD_4102', 'HBaG_4340', 'Blnd_HBaG_O3_4340', 'O3_4363', 'He2_4686', 'HBaB_4861', 'O3_4959', 'O3_5007', 'He1_5875', 'O1_6302', 'O1_6363', 'Blnd_HBaA_N2',
                        'S2_6725', 'He1_7065', 'O2_7323', 'O2_7332', 'HPaD_10049', 'He1_10829', 'HPaG_10938', 'Fe2_12570', 'HPaB_12818', 'Fe2_16440', 'HPaA_18751', 'HBrD_19446',
                        'HBrG_21655', 'HBrB_26252', 'HBrA_40512', 'Ne3_3968', 'S3_9069', 'S3_9532'] 

    obs_kwargs['filters'] = filters_jwst
    obs_kwargs['lines'] = emission_lines
    photometry = get_photometry(**obs_kwargs)
    photometry = expand_modules_as_independent_filters(photometry, mode="KRON")

    emission_lines = get_emission_lines(**obs_kwargs)
    err_floor = obs_kwargs.get('err_floor', 0.05)
    err_floor_el = obs_kwargs.get('err_floor_el', 0.05)

    flux     = photometry['kron_flux'] * 1e-9 / 3631.0
    unc_meas = photometry['kron_flux_ei'] * 1e-9 / 3631.0

    unc = np.where(
        (unc_meas / flux) > err_floor,   # per-filter boolean condition
        unc_meas,                        # use measured uncertainty
        err_floor * flux                 # enforce floor
    )

    # convert photometry flux to maggies
    phot = Photometry(
        id=photometry['id'],
        filters=photometry['filternames'],
        flux=flux,
        uncertainty=unc,
        mask=photometry['kron_mask'],
        name = f"{photometry['id']}_phot"
    )

    flux_el = emission_lines['flux']*1e-20
    unc_meas_el = emission_lines['flux_err']*1e-20
    unc_el = np.where(
        (unc_meas_el / flux_el) > err_floor_el,   # per-filter boolean condition
        unc_meas_el,                        # use measured uncertainty
        err_floor_el * flux_el                 # enforce floor
    )

    # conver emission line flux to erg/s/cm2
    lines = Lines(
        id=emission_lines['id'],
        line_names=emission_lines['line_names'],
        spectrum=flux_el,
        unc=unc_el,
        mask=emission_lines['mask'],
        line_ind=emission_lines['line_indices'],
        name = f"{emission_lines['id']}_lines",
        wavelength=emission_lines['wavelengths']
    )
    if np.sum(emission_lines['mask']) == 0:
        return [phot]
    else:
        return [phot, lines]


def build_noise(observations, **extras):
    # use the defaults
    return observations


def build_all(**config):

    observations = build_obs(**config)
    observations = build_noise(observations, **config)
    model = build_model(**config)
    sps = build_sps(**config)

    return (observations, model, sps)

def get_redshift(**config):
    zred = None
    if config['fix_redshift']:
        zred = get_zspec(**config)
    return zred


if __name__ == '__main__':

#INPUT PARAMETERS________________________________________________
    parser = prospect_args.get_parser()

    parser.add_argument('--path_output', type=str, default="/Users/amanda/Desktop/PhD/Papers/highz_escape/results/test_fiducial",
                        help="Name of the output directory.")
    #parser.add_argument('--cat_path', type=str, default="/Users/amanda/Desktop/PhD/Papers/highz_escape/data/combined/dr5_dr4_merged_catalog.parquet",
    #                    help="Name of input data catalog.")
    parser.add_argument('--sfh_template', type=str, default="continuity_sfh",
                        help="SFH template assumed: continuity_sfh, dirichlet_sfh or s.")
    parser.add_argument('--add_neb', action="store_true",
                        help="If set, add nebular emission in the model (and mock).")
    parser.add_argument('--add_frac_obrun', action="store_true",
                        help="If set, add fraction of starlight that is not attenuated by the birth cloud dust component.")
    parser.add_argument('--add_IGM_model', action="store_true",
                        help="If set, add flexibility to IGM model (scaling of Madau attenuation).")
    parser.add_argument('--add_eline_scaling', action="store_true",
                        help="If set, add flexibility to IGM model (scaling of Madau attenuation).")
    parser.add_argument('--NIRCam_DR5_ID', type=int, default=1132524, #1000033,
                        help="zero-index row number in the table to fit.")
    parser.add_argument('--nbins_sfh', type=int, default=8,
                        help="Number of SFH bins.")
    parser.add_argument('--student_t_width', type=np.float64, default=0.3,
                        help="Width of student-t distribution.")
    parser.add_argument('--err_floor', type=np.float64, default=0.05,
                        help="Error floor for photometry.")
    parser.add_argument('--err_floor_el', type=np.float64, default=0.05,
                        help="Error floor for EL.")
    parser.add_argument('--fix_redshift', action="store_true", default=True,
                        help="If set, the redshift is fixed to spectroscopic or photometric redshift.")
    parser.add_argument('--delete_checkpoints', action="store_true", default=True,
                        help="If set, delete checkpoints after run is finished.")

    args = parser.parse_args()
    config = vars(args)

    print('Fitting galaxy with NIRCam_DR5_ID:', args.NIRCam_DR5_ID)


#ADD SAMPLER PARAMETERS_________________________________________________________________

    # add in dynesty settings
    config['nested_sampler']        = 'dynesty'
    config['nested_weight_kwargs']  = {'pfrac': 1.0}
    config['nested_nlive_batch']    = 200
    config['nested_walks']          = 48
    config['nested_nlive_init']     = 2000
    config['nested_dlogz_init']     = 0.05
    config['nested_maxcall']        = 2100000
    config['nested_maxcall_init']   = 2100000
    config['nested_maxiter_init']   = None
    config['nested_maxcall_batch']  = None
    config['nested_sample']         = 'rwalk'
    config['nested_maxbatch']       = None
    config['nested_save_bounds']    = False
    config['nested_target_n_effective'] = 400000
    config['nested_first_update']   = {'min_ncall': 20000, 'min_eff': 7.5}  
    config["param_file"]            =  __file__  
    config['checkpoint_file']       =  f"{args.path_output}/{args.NIRCam_DR5_ID}_dynesty_checkpoint.save"
    if os.path.exists(config['checkpoint_file']):
        print(f"File {config['checkpoint_file']} exists. Will resume from last checkpoint.")

    config['filters']          = filters_jwst
    config['lines']   = emission_lines

    config['zred'] = get_redshift(**config)

    obs, model, sps  = build_all(**config)
    config["n_dim"] = model.ndim

    config["sps_libraries"] = sps.ssp.libraries
    config["param_file"] = __file__
    

    # PRINT SUMMARY OF OBSERVATIONS AND MODEL_______________________________
    for o in obs:
        if o.kind == "photometry":
            print_photometry_table(o)
        if o.kind == "lines":
            print_lines_table(o)
    
    print(model)

    # RUN FITTING_____________________________________________________________
    hfile   =   os.path.join(args.path_output, "done/{0}_NIRCam_DR5.h5".format(args.NIRCam_DR5_ID))
    output  =   fit_model(obs, model, sps, **config)

    print(output)

    print("writing to {}".format(hfile))
    #writer.write_hdf5(hfile, config, model, obs, output)
    writer.write_hdf5(hfile,
                      config,
                      model,
                      obs,
                      output["sampling"],
                      output["optimization"],
                      sps=sps
                      )

    try:
        hfile.close()
    except(AttributeError):
        pass







