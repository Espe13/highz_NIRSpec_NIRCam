#!/bin/bash
#SBATCH -J PostNautilus
#SBATCH -A DIRAC-DP379-CPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --mail-type=FAIL
#SBATCH --array=0-11
#SBATCH --time=01:00:00
#SBATCH -p icelake
#SBATCH -o logs/%x_%A_%a.out
#SBATCH -e logs/%x_%A_%a.err

source /home/aas208/.bashrc
. /etc/profile.d/modules.sh
module purge
module load rhel7/default-peta4
conda activate prospector

mkdir -p logs

# ---- choose the two IDs you want in the array ----
IDS=(135398 184666 126289 201710 48636 106805 138933 1016130 1037715 44500 1132524 1000033)
NIRCAM_ID=${IDS[$SLURM_ARRAY_TASK_ID]}

echo "ArrayTaskID: $SLURM_ARRAY_TASK_ID  -> NIRCam_DR5_ID: $NIRCAM_ID"
echo "JobID: $SLURM_JOB_ID  Time: $(date)  Host: $(hostname)  PWD: $(pwd)"

# ---- paths on the cluster ----
POST_SCRIPT="/home/aas208/highz_NIRSpec_NIRCam/code/cluster/post/post_fiducial.py"
PATH_OUTPUT="/rds/user/aas208/rds-dirac-dp379-tDirFGnfw5k/aas208/highz_NIRSpec_NIRCam/fiducial10"
PATH_DATA="/home/aas208/highz_NIRSpec_NIRCam/data/dr5_dr4_merged_catalog.parquet"
PATH_PROSPECTOR="/home/aas208/highz_NIRSpec_NIRCam/code/cluster/prospector/fiducial_model_naut.py"
PATH_MODEL="/home/aas208/highz_NIRSpec_NIRCam/code/cluster/prospector/models/sed_models.py"
MODEL_TYPE="fiducial_model"

python3 "$POST_SCRIPT" \
  --NIRCam_DR5_ID "$NIRCAM_ID" \
  --path_output "$PATH_OUTPUT" \
  --path_data "$PATH_DATA" \
  --path_prospector "$PATH_PROSPECTOR" \
  --path_model "$PATH_MODEL" \
  --model_type "$MODEL_TYPE" \
