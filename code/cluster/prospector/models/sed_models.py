from prospect.models.templates import TemplateLibrary
import numpy as np
from astropy.cosmology import FlatLambdaCDM
cosmo = FlatLambdaCDM(H0=67.4, Om0=0.315, Tcmb0=2.726)
from prospect.models import priors
from prospect.models.sedmodel import SpecModel



def build_sps(zcontinuous=1, sfh_template="continuity_sfh", compute_vega_mags=False, **extras):
    if (sfh_template == "continuity_sfh") or (sfh_template == "dirichlet_sfh"):
        from prospect.sources import FastStepBasis
        sps = FastStepBasis(zcontinuous=zcontinuous,
                            compute_vega_mags=compute_vega_mags,
                            reserved_params=['tage', 'sigma_smooth'])
    else:
        from prospect.sources import CSPSpecBasis
        sps = CSPSpecBasis(zcontinuous=zcontinuous,
                           compute_vega_mags=compute_vega_mags,
                           reserved_params=['sigma_smooth'])
    return sps


def zred_to_agebins(zred=TemplateLibrary["continuity_sfh"]["zred"]["init"], agebins=None, z_limit_sfh=10.0, nbins_sfh=8, **extras):
    tuniv = cosmo.age(zred).value*1e9
    tbinmax = tuniv-cosmo.age(z_limit_sfh).value*1e9
    agelims = np.append(np.array([0.0, 6.7, 7.0]), np.linspace(7.0, np.log10(tbinmax), int(nbins_sfh-1))[1:])
    agebins = np.array([agelims[:-1], agelims[1:]])
    return agebins.T
    
def logmass_to_masses(logmass=None, logsfr_ratios=None, zred=TemplateLibrary["continuity_sfh"]["zred"]["init"], nbins_sfh=8, z_limit_sfh=None, **extras):
    agebins = zred_to_agebins(zred=zred, nbins_sfh=nbins_sfh)
    logsfr_ratios = np.clip(logsfr_ratios, -10, 10)  # numerical issues...
    nbins = agebins.shape[0]
    sratios = 10**logsfr_ratios
    dt = (10**agebins[:, 1]-10**agebins[:, 0])
    coeffs = np.array([(1./np.prod(sratios[:i])) * (np.prod(dt[1:i+1]) / np.prod(dt[:i])) for i in range(nbins)])
    m1 = (10**logmass) / coeffs.sum()
    return m1 * coeffs

def to_dust1(dust1_fraction=None, dust1=None, dust2=None, **extras):
    return(dust1_fraction*dust2)




def build_fiducial_model(**model_kwargs):

    if model_kwargs['fix_redshift']:
        zred= model_kwargs.get('zred') 
        print('REDSHIFT FIXED TO:', zred)


    sfh_template = model_kwargs.get('sfh_template', 'continuity_sfh')
    nbins_sfh = model_kwargs.get('nbins_sfh', 8)
    student_t_width = model_kwargs.get('student_t_width', 0.3)
    # Model Parameters
    add_neb = model_kwargs.get('add_neb', True)
    add_IGM_model = model_kwargs.get('add_IGM_model', True)
    add_frac_obrun = model_kwargs.get('add_frac_obrun', False)
    add_eline_scaling = model_kwargs.get('add_eline_scaling', False)

    # Select SFH template
    if sfh_template == "continuity_sfh":
        model_params = TemplateLibrary["continuity_sfh"]
        # Adjust SFH parameters for continuity model
        model_params['agebins']['N'] = nbins_sfh
        model_params['mass']['N'] = nbins_sfh
        model_params['logsfr_ratios']['N'] = nbins_sfh - 1
        model_params['logsfr_ratios']['init'] = np.full(nbins_sfh - 1, 0.0)
        model_params['logsfr_ratios']['prior'] = priors.StudentT(
            mean=np.full(nbins_sfh - 1, 0.0),
            scale=np.full(nbins_sfh - 1, student_t_width),
            df=np.full(nbins_sfh - 1, 2)
        )
        model_params['agebins']['depends_on'] = zred_to_agebins
        model_params['mass']['depends_on'] = logmass_to_masses
    elif sfh_template == "parametric_sfh":
        model_params = TemplateLibrary["parametric_sfh"]
        # Adjust priors for parametric model
        model_params["tau"]["prior"] = priors.LogUniform(mini=0.1, maxi=10)
        model_params["tage"]["prior"] = priors.TopHat(mini=1e-3, maxi=FlatLambdaCDM(H0=70, Om0=0.3).age(zred).value)
        model_params["mass"]["prior"] = priors.LogUniform(mini=1e6, maxi=1e12)

    # Set initial parameters and priors
    model_params['imf_type']['init'] = 1  # Chabrier (2003) IMF
    model_params["zred"]["init"] = zred
    model_params["zred"]["is_free"] = False
    model_params["logzsol"]["prior"] = priors.ClippedNormal(mean=-1.0, sigma=0.3, mini=-2.0, maxi=0.19)
    
    # Dust parameters
    model_params['dust_type']['init'] = 4
    model_params["dust2"]["prior"] = priors.ClippedNormal(mini=0.0, maxi=4.0, mean=0.3, sigma=1)
    model_params["dust_index"] = {
        "N": 1, "isfree": True, "init": 0.0, "units": "power-law multiplication of Calzetti",
        "prior": priors.TopHat(mini=-1.0, maxi=0.4)
    }
    model_params['dust1'] = {
        "N": 1, "isfree": False, "init": 0.0, "units": "optical depth towards young stars",
        "prior": None, 'depends_on': to_dust1
    }
    model_params['dust1_fraction'] = {
        'N': 1, 'isfree': True, 'init': 1.0,
        'prior': priors.ClippedNormal(mini=0.0, maxi=2.0, mean=1.0, sigma=0.3)
    }

    # IGM absorption
    if add_IGM_model:
        model_params.update(TemplateLibrary["igm"])
        model_params["igm_factor"]['isfree'] = True
        model_params["igm_factor"]["prior"] = priors.ClippedNormal(mean=1.0, sigma=0.3, mini=0.0, maxi=2.0)
    else:
        model_params.update(TemplateLibrary["igm"])
        model_params["igm_factor"]['isfree'] = False

    # Nebular emission
    if add_neb:
        model_params.update(TemplateLibrary["nebular"])
        model_params['gas_logu']['isfree'] = True
        model_params['gas_logz']['isfree'] = True
        model_params["gas_logz"].pop("depends_on", None)

    # Rescaling of emission lines
    if add_eline_scaling:
        model_params["linespec_scaling"] = {"N": 1,
                                            "isfree": True,
                                            "init": 1.0, "units": "multiplative rescaling factor",
                                            "prior": priors.ClippedNormal(mean=1.0, sigma=0.3, mini=0.0, maxi=2.0)}

    # Fraction of H-ionizing photons
    if add_frac_obrun:
        model_params["frac_obrun"] = {
            "N": 1, "isfree": True, "init": 0.0, "units": "Fraction of H-ionizing photons that escapes or is dust absorbed.",
            "prior": priors.LogUniform(mini=10**-2, maxi=10**0)
        }

    # Instantiate the model
    model = SpecModel(model_params)
    return model