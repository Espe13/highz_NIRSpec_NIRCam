import os
import subprocess
import multiprocessing as mp

NUM_CORES = max(1, (os.cpu_count() or 1) - 2)
NIRCAM_IDS = [1000033, 1132524]   # <-- put your IDs here

POST_SCRIPT = "/Users/amanda/Desktop/PhD/Papers/highz_NIRSpec_NIRCam/code/cluster/post/post_fiducial.py"
PATH_OUTPUT = "/Users/amanda/Desktop/PhD/Papers/highz_NIRSpec_NIRCam/results/naut_longer"
PATH_DATA = "/Users/amanda/Desktop/PhD/Papers/highz_NIRSpec_NIRCam/data/dr5_dr4_merged_catalog.parquet"
PATH_PROSPECTOR = "/Users/amanda/Desktop/PhD/Papers/highz_NIRSpec_NIRCam/code/cluster/prospector/fiducial_model_naut.py"
PATH_MODEL = "/Users/amanda/Desktop/PhD/Papers/highz_NIRSpec_NIRCam/code/cluster/prospector/models/sed_models.py"
MODEL_TYPE = "fiducial_model"

def run_one(nircam_id: int):
    cmd = [
        "python", POST_SCRIPT,
        "--NIRCam_DR5_ID", str(nircam_id),
        "--path_output", PATH_OUTPUT,
        "--path_data", PATH_DATA,
        "--path_prospector", PATH_PROSPECTOR,
        "--path_model", PATH_MODEL,
        "--model_type", MODEL_TYPE,
    ]
    subprocess.run(cmd, check=True)

if __name__ == "__main__":
    with mp.Pool(processes=NUM_CORES) as pool:
        pool.map(run_one, NIRCAM_IDS)