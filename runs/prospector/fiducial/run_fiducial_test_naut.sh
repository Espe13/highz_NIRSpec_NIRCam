#!/bin/bash
#!
#! Example SLURM job script for Peta4-Skylake (Skylake CPUs, OPA)
#! Last updated: Mon 13 Nov 12:25:17 GMT 2017
#!

#!#############################################################
#!#### Modify the options in this section as appropriate ######
#!#############################################################

#! sbatch directives begin here ###############################
#SBATCH -J FiducialNautilus
#SBATCH -A DIRAC-DP379-CPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --mail-type=FAIL
#SBATCH --array=0-1
#SBATCH --time=35:00:00
#SBATCH -p icelake
#SBATCH -o logs/%x_%A_%a.out
#SBATCH -e logs/%x_%A_%a.err

source /home/aas208/.bashrc
. /etc/profile.d/modules.sh
module purge
module load rhel7/default-peta4
conda activate prospector

mkdir -p logs

IDS=(1132524 1000033)
NIRCAM_ID=${IDS[$SLURM_ARRAY_TASK_ID]}

echo "ArrayTaskID: $SLURM_ARRAY_TASK_ID  -> NIRCam_DR5_ID: $NIRCAM_ID"
echo "JobID: $SLURM_JOB_ID  Time: $(date)  Host: $(hostname)  PWD: $(pwd)"

python3 /home/aas208/highz_NIRSpec_NIRCam/code/cluster/prospector/fiducial_model_naut.py \
  --path_output=/rds/user/aas208/rds-dirac-dp379-tDirFGnfw5k/aas208/highz_NIRSpec_NIRCam/fiducial/nautilus/h5 \
  --NIRCam_DR5_ID "$NIRCAM_ID" \
  --add_neb \
  --add_frac_obrun \
  --fix_redshift \
  --add_eline_scaling