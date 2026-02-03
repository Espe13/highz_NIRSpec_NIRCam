# load_catalog.py
import os
from astropy.table import Table, join, vstack

PHOT_N = "/Users/amanda/Desktop/PhD/Papers/highz_escape/data/dr5_nircam/phot_cat.goodsn.v1.0e.1.fits"
PHOT_S = "/Users/amanda/Desktop/PhD/Papers/highz_escape/data/dr5_nircam/phot_cat.goodss.v1.0e.1.fits"
SPEC_FILE = "/Users/amanda/Desktop/PhD/Papers/highz_escape/data/dr4_nirspec/Combined_DR4_external_v1.2.1.fits"

# Save file — use Parquet (HDF5 is unsafe for wide tables)
CACHE_FILE = "/Users/amanda/Desktop/PhD/Papers/highz_escape/data/combined/dr5_dr4_merged_catalog.parquet"


# ----------------------------------------------------------------------
# Utility: strip metadata from table + columns
# ----------------------------------------------------------------------
def strip_metadata(tab):
    tab.meta.clear()
    for col in tab.columns.values():
        col.meta = {}
        col.unit = None
        col.description = None
        col.format = None
    return tab


# ----------------------------------------------------------------------
# Load DR5 photometry (CIRC + FLAG + KRON)
# ----------------------------------------------------------------------
def load_dr5_photometry():
    # GOODS-N
    size_n = Table.read(PHOT_N, hdu="SIZE")
    flag_n = Table.read(PHOT_N, hdu="FLAG")
    kron_n = Table.read(PHOT_N, hdu="KRON_CONV")

    # GOODS-S
    size_s = Table.read(PHOT_S, hdu="SIZE")
    flag_s = Table.read(PHOT_S, hdu="FLAG")
    kron_s = Table.read(PHOT_S, hdu="KRON_CONV")

    # Join each field independently
    phot_n = join(join(size_n, flag_n), kron_n, join_type="outer")
    phot_s = join(join(size_s, flag_s), kron_s, join_type="outer")

    # Combine N and S
    phot_all = vstack([phot_n, phot_s], join_type="outer")

    return strip_metadata(phot_all)


# ----------------------------------------------------------------------
# Load DR4 spectroscopy (R100 only)
# ----------------------------------------------------------------------
def load_dr4_spectroscopy():

    Obs_info = Table.read(SPEC_FILE, hdu=1) 
    PRISM_5pix = Table.read(SPEC_FILE, hdu=2)
    R1000_5pix = Table.read(SPEC_FILE, hdu=4)

    PRISM_prefixed  = prefix_columns(PRISM_5pix,  "PRISM_")
    R1000_prefixed  = prefix_columns(R1000_5pix,  "R1000_")

    semi = join(Obs_info, PRISM_prefixed, keys="NIRCam_DR5_ID", join_type="inner")
    total = join(semi, R1000_prefixed, keys="NIRCam_DR5_ID", join_type="inner")
    
    return strip_metadata(total)


def prefix_columns(tab, prefix, skip_keys=("NIRCam_DR5_ID", "Unique_ID", "z_PRISM", "z_R1000")):

    new_tab = tab.copy()

    for col in tab.colnames:
        if col not in skip_keys:
            new_tab.rename_column(col, prefix + col)

    return new_tab




# ----------------------------------------------------------------------
# Build + save catalog
# ----------------------------------------------------------------------
def build_and_save_catalog(overwrite=False):

    if os.path.exists(CACHE_FILE) and not overwrite:
        print("Cached catalog found → loading.")
        return Table.read(CACHE_FILE, format="parquet")

    print("Building catalog...")

    phot = load_dr5_photometry()
    spec = load_dr4_spectroscopy()

    print(f"Photometry: {len(phot)} rows, {len(phot.colnames)} columns")
    print(f"Spectroscopy: {len(spec)} rows, {len(spec.colnames)} columns")

    # Join DR5 photometry + DR4 spectroscopy
    tab = join(
        phot,
        spec,
        keys_left="ID",
        keys_right="NIRCam_DR5_ID",
        join_type="inner",
        metadata_conflicts="silent"
    )

    print(f"Joined catalog: {len(tab)} rows, {len(tab.colnames)} columns")


    # Strip metadata (optional but good practice)
    tab = strip_metadata(tab)

    # Save as Parquet (safe and fast)
    print("Saving catalog to Parquet…")
    tab.write(CACHE_FILE, format="parquet", overwrite=True)
    print("Done.")

    return tab


# ----------------------------------------------------------------------
# Load cached table
# ----------------------------------------------------------------------
def load_cached_catalog():
    return Table.read(CACHE_FILE, format="parquet")


# ----------------------------------------------------------------------
# User-facing function
# ----------------------------------------------------------------------
def load_catalog():
    if os.path.exists(CACHE_FILE):
        print("Loading cached catalog…")
        return Table.read(CACHE_FILE, format="parquet")
    else:
        return build_and_save_catalog(overwrite=False)