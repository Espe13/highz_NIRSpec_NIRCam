import argparse
import os
from multiprocessing import Lock
from utils.PostProcess import PostProcess



def process_objid(NIRCam_DR5_ID, path_output, path_data, path_prospector, path_model, model_type):
    """Post processes a single object."""

    post  = PostProcess(
            NIRCam_DR5_ID=NIRCam_DR5_ID,
            path_output=path_output,
            path_data=path_data,
            path_prospector=path_prospector,
            path_model=path_model,
            model_type=model_type
        )

    model_params = {
        'NIRCam_DR5_ID': NIRCam_DR5_ID,
        'fit_el': True,
        'sfh_template': "continuity_sfh",
        'add_frac_obrun': False,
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

    # Run the postprocessing steps
    post.add_model(**model_params)
    #post.add_escape()
    post.prepare_sampling()
    post.output()
    post.plot_all()



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--NIRCam_DR5_ID", type=int, required=True)
    parser.add_argument("--path_output", type=str, required=True)
    parser.add_argument("--path_data", type=str, required=True)
    parser.add_argument("--path_prospector", type=str, required=True)
    parser.add_argument("--path_model", type=str, required=True)
    parser.add_argument("--model_type", type=str, required=True)

    args = parser.parse_args()

    process_objid(args.NIRCam_DR5_ID, args.path_output, args.path_data, args.path_prospector, args.path_model, args.model_type)