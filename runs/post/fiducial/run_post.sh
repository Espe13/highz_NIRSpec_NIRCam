#!/bin/bash
#SBATCH -J PostNautilus
#SBATCH -A DIRAC-DP379-CPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --mail-type=FAIL
#SBATCH --array=0-100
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
#IDS=(200679 1078349 1002360 203226 201597 1021793 107799 162416 110015 1008803 112538 207067 198626 1029276 183349 1005320 1032061 117602 1049298 1088330 127981 1072321 1054165 98421 109536 1030851 1026789 114785 1017882 103332 131688 214121 1008299 209665 212628 143433 1061907 1021903 402053 1021030 78274 1033589 213799 189743 200730 204193 379280 48436 1016685 128470 416807 1061712 1004810 181082 201233 203173 1070366 208642 1012260 1014803 192113 181301 1018696 61653 413239 1005591 1030121 72574 139305 83087 1088225 1017004 27503 1033221 1006809 200539 1034351 115808 179485 44991 79644 206916 1087749 199680 156340 1028455 333727 1003154 203542 1021181 195134 176151 1015303 99671 1005572 165174 75071 216745 201433 1031925)
IDS=(2453)
NIRCAM_ID=${IDS[$SLURM_ARRAY_TASK_ID]}

echo "ArrayTaskID: $SLURM_ARRAY_TASK_ID  -> NIRCam_DR5_ID: $NIRCAM_ID"
echo "JobID: $SLURM_JOB_ID  Time: $(date)  Host: $(hostname)  PWD: $(pwd)"

# ---- paths on the cluster ----
POST_SCRIPT="/home/aas208/highz_NIRSpec_NIRCam/code/cluster/post/post_fiducial.py"
PATH_OUTPUT="/rds/user/aas208/rds-dirac-dp379-tDirFGnfw5k/aas208/highz_NIRSpec_NIRCam/fiducial"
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
