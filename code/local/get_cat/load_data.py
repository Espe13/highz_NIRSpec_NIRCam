import numpy as np
import os
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[4]
CACHE_FILE = REPO_ROOT / "data" / "dr5_dr4_merged_catalog.parquet"

def load_catalog():
    if os.path.exists(CACHE_FILE):
        return Table.read(CACHE_FILE, format="parquet")


def get_zspec(**obs_kwargs):

    cat = load_catalog()
    obj_id  = obs_kwargs['NIRCam_DR5_ID']

    ztype = obs_kwargs.get('ztype', 'z_R1000')

    # Select row
    row = cat[cat['NIRCam_DR5_ID'] == obj_id]
    if len(row) == 0:
        raise ValueError(f"ID {obj_id} not found in obs_cat")
    row = row[0]

    print(row.columns)

    if ztype == 'z_PRISM' and 'z_PRISM' in row.colnames:
        zspec = row['z_PRISM']
    elif ztype == 'z_R1000' and 'z_R1000' in row.colnames:
        zspec = row['z_R1000']
    else:
        print(row.columns)
        raise ValueError("No spectroscopic redshift column found in obs_cat")

    return zspec

def get_photometry(**obs_kwargs):
    obs_cat = load_catalog()
    obj_id  = obs_kwargs['NIRCam_DR5_ID']
    filters = obs_kwargs['filters']

    # Select row
    row = obs_cat[obs_cat['NIRCam_DR5_ID'] == obj_id]
    if len(row) == 0:
        raise ValueError(f"ID {obj_id} not found in obs_cat")
    row = row[0]

    phot = {"id": obj_id, "filters": filters}

    modules = {"A": "A", "B": "B", "": ""}       # A, B, no-module
    prefixes = ["KRON"]                 # measurement types "CIRC0",
    suffixes = {"": "flux", "_e": "flux_e", "_ei": "flux_ei"}  # column types


    phot["filternames"] = ["jwst_" + flt.lower() for flt in filters]


    # Loop over all combinations
    for prefix in prefixes:
        for mod_key, mod in modules.items():
            for suffix, outname in suffixes.items():

                # output key in dictionary (e.g. circ0_fluxA)
                key = f"{prefix.lower()}_{outname}{mod_key}".rstrip("_")

                values = []

                for flt in filters:

                    module_col = f"{flt}{mod}_{prefix}{suffix}"
                    no_module_col = f"{flt}_{prefix}{suffix}"

                    if mod != "" and module_col in row.colnames:
                        val = row[module_col]
                    elif no_module_col in row.colnames:
                        val = row[no_module_col]
                    else:
                        val = np.nan
            
                    values.append(val)

                phot[key] = np.array(values)

    # ---- Build masks (only flux & ei required) ----
    for prefix in prefixes:
        for mod_key in modules.keys():
            flux_key = f"{prefix.lower()}_flux{mod_key}".rstrip("_")
            ei_key   = f"{prefix.lower()}_flux_ei{mod_key}".rstrip("_")
            mask_key = f"{prefix.lower()}_mask{mod_key}".rstrip("_")

            phot[mask_key] = (phot[flux_key] > 0) & (phot[ei_key] > 0)

    return phot

def njy2mag(f_njy):
    return np.asarray(f_njy) * 1e-9 / 3631.0

def expand_modules_as_independent_filters(phot, mode="KRON"):
    """
    Expand module A and module B photometry into independent filters.
    
    If a filter has:
        - only module A → keep jwst_moda_filter
        - only module B → keep jwst_modb_filter
        - both          → create two filters: jwst_moda_filter, jwst_modb_filter
        - no module tag → keep the generic jwst_filter

    Parameters
    ----------
    phot : dict
        Output of get_photometry()
    mode : str
        "CIRC0" or "KRON"
    
    Returns
    -------
    phot : dict
        Updated phot dictionary, now containing:
            - filternames_expanded
            - flux_expanded
            - flux_e_expanded
            - flux_ei_expanded
            - mask_expanded
    """

    mode = mode.lower()

    # Keys
    fluxA_key    = f"{mode}_fluxA"
    fluxB_key    = f"{mode}_fluxB"
    fluxA_e_key  = f"{mode}_flux_eA"
    fluxB_e_key  = f"{mode}_flux_eB"
    fluxA_ei_key = f"{mode}_flux_eiA"
    fluxB_ei_key = f"{mode}_flux_eiB"
    maskA_key    = f"{mode}_maskA"
    maskB_key    = f"{mode}_maskB"

    # Arrays
    fA    = np.atleast_1d(phot[fluxA_key])
    fB    = np.atleast_1d(phot[fluxB_key])
    eA    = np.atleast_1d(phot[fluxA_e_key])
    eB    = np.atleast_1d(phot[fluxB_e_key])
    eiA   = np.atleast_1d(phot[fluxA_ei_key])
    eiB   = np.atleast_1d(phot[fluxB_ei_key])
    maskA = np.atleast_1d(phot[maskA_key])
    maskB = np.atleast_1d(phot[maskB_key])

    filters = phot["filters"]
    base = phot["filternames"]

    # New expanded lists
    new_filt = []
    new_flux = []
    new_flux_e = []
    new_flux_ei = []
    new_mask = []

    # Loop over filters
    for i, flt in enumerate(filters):
        flt_lower = flt.lower()

        hasA = not np.isnan(fA[i])
        hasB = not np.isnan(fB[i])

        # Case 1: both module A and B exist → add two filters
        if hasA and hasB:
            new_filt.append(f"jwst_moda_{flt_lower}")
            new_flux.append(fA[i])
            new_flux_e.append(eA[i])
            new_flux_ei.append(eiA[i])
            new_mask.append(maskA[i])

            new_filt.append(f"jwst_modb_{flt_lower}")
            new_flux.append(fB[i])
            new_flux_e.append(eB[i])
            new_flux_ei.append(eiB[i])
            new_mask.append(maskB[i])

        # Case 2: only module A exists
        elif hasA:
            new_filt.append(f"jwst_moda_{flt_lower}")
            new_flux.append(fA[i])
            new_flux_e.append(eA[i])
            new_flux_ei.append(eiA[i])
            new_mask.append(maskA[i])

        # Case 3: only module B exists
        elif hasB:
            new_filt.append(f"jwst_modb_{flt_lower}")
            new_flux.append(fB[i])
            new_flux_e.append(eB[i])
            new_flux_ei.append(eiB[i])
            new_mask.append(maskB[i])

        # Case 4: no module-specific data → keep generic filter
        else:
            new_filt.append(base[i])
            new_flux.append(np.nan)
            new_flux_e.append(np.nan)
            new_flux_ei.append(np.nan)
            new_mask.append(False)

    # Save in the dictionary
    phot["filternames"] = new_filt
    phot[f"{mode}_flux"] = np.array(new_flux)
    phot[f"{mode}_flux_e"] = np.array(new_flux_e)
    phot[f"{mode}_flux_ei"] = np.array(new_flux_ei)
    phot[f"{mode}_mask"] = np.array(new_mask)
    return phot
#--------------------------------------------
# GET EMISSION LINES
#--------------------------------------------

# Load the Prospector/FSPS emission line info table
linfo = np.genfromtxt(
    os.path.join(os.getenv("SPS_HOME"), "data/emlines_info.dat"),
    dtype=[('wave', 'f8'), ('name', '<U50')],
    delimiter=','
)

# Build dictionary: name → wavelength
line_dict = {row['name']: row['wave'] for row in linfo}

def get_line_wavelengths(line_names):
    """
    Accepts a list of emission-line names and returns
    the corresponding array of wavelengths from FSPS.
    """
    waves = []
    for name in line_names:
        try:
            waves.append(line_dict[name])
        except KeyError:
            raise KeyError(f"Line name '{name}' not found in emlines_info.dat")
    return np.array(waves)

def get_fsps_indices_from_wavelengths(wavelengths, fsps_waves):
    """
    wavelengths: array-like (your line wavelengths)
    fsps_waves: array-like (all FSPS wavelengths from emlines_info.dat)

    returns array of indices into fsps_waves
    """
    fsps_waves = np.array(fsps_waves)
    indices = []

    for wl in wavelengths:
        # Find exact match (FSPS wavelengths are exact float values)
        match = np.where(fsps_waves == wl)[0]
        if len(match) == 0:
            raise ValueError(f"Wavelength {wl} Å not found in FSPS emission-line list.")
        indices.append(match[0])

    return np.array(indices)

def get_emission_lines(**obs_kwargs):

    obs_cat = load_catalog()

    obj_id = obs_kwargs['NIRCam_DR5_ID']
    lines  = obs_kwargs['lines']

    # --- select row ---
    sel = obs_cat[obs_cat['NIRCam_DR5_ID'] == obj_id]
    if len(sel) == 0:
        raise ValueError(f"ID {obj_id} not found in obs_cat")
    row = sel[0]

    flux_list = []
    err_list = []
    line_names = []

    # --- extract emission line data ---
    for line in lines:
        if emline_translate[line] is not None:
            line_names.append(emline_translate[line])
            col_f  = f"{line}_flux"
            col_fe = f"{line}_flux_err"

            if col_f in row.colnames:
                f = row[col_f]
            else:
                f = np.nan

            if col_fe in row.colnames:
                fe = row[col_fe]
            else:
                fe = np.nan

            flux_list.append(f)
            err_list.append(fe)

    flux     = np.array(flux_list, dtype=float)
    flux_err = np.array(err_list, dtype=float)

    # --- SNR & mask ---
    snr  = np.where(flux_err > 0, flux / flux_err, np.nan)
    mask = (flux > 0) & (flux_err > 0)

    wavelengths = get_line_wavelengths(line_names)
    line_indices = get_fsps_indices_from_wavelengths(wavelengths, linfo['wave'])

    return {
        'id': obj_id,
        'lines': lines,
        'flux': flux,
        'flux_err': flux_err,
        'snr': snr,
        'mask': mask,
        'line_names': line_names,
        'wavelengths': wavelengths,
        'line_indices': line_indices    
    }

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



# Print Data nicely

from astropy.table import Table

def print_photometry_table(phot):
    """
    Pretty-print a Photometry object's content as a table.

    Parameters
    ----------
    phot : Photometry
        A Photometry instance defined in your code.
    """

    # Extract fields
    names = phot.filternames
    flux  = phot.flux
    unc   = phot.uncertainty
    mask  = phot.mask
    wave  = phot.wavelength  # effective wavelength of each filter


    # Build table
    tab = Table()
    tab["filter"]     = names
    tab["wavelength"] = wave
    tab["flux"]       = flux
    tab["uncertainty"]     = unc
    tab["mask"]       = mask
    tab['snr'] = flux/unc

    # Print header with name if available
    if getattr(phot, "name", None) is not None:
        print(f"Photometry table: {phot.name}")
    else:
        print("Photometry table:")

    # Pretty print
    tab.pprint(max_lines=-1, max_width=160)


def print_lines_table(lines):
    """
    Pretty-print a Lines observation object as a clean table.

    Parameters
    ----------
    lines : Lines
        An instance of the Lines class (your implementation).
    """

    # Extract arrays
    names = lines.line_names
    wave  = lines.wavelength
    flux  = lines.flux
    unc   = lines.uncertainty
    mask  = lines.mask
    lind  = lines.line_ind
    snr = flux / unc

    # Safety check
    n = len(names)
    if not (len(wave) == len(flux) == len(unc) == len(mask) == len(lind) == n):
        raise ValueError("Lines object arrays have inconsistent lengths.")

    # Build table
    tab = Table()
    tab["line_name"] = names
    tab["wavelength"] = wave
    tab["flux"] = flux
    tab["uncertainty"] = unc
    tab["mask"] = mask
    tab["line_ind"] = lind
    tab["snr"] = snr

    # Header
    if getattr(lines, "name", None) is not None:
        print(f"Emission Line Table: {lines.name}")
    else:
        print("Emission Line Table:")

    # Pretty-print
    tab.pprint(max_lines=-1, max_width=160)