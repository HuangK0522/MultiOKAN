#!/bin/bash
#SBATCH -J huangkai-ae
#SBATCH -p gpu_4090
#SBATCH --gpus=1
#SBATCH -o main_%j.out
#SBATCH -e main_%j.err

set -e
export PYTHONUNBUFFERED=1
cd "/data/run01/scxk670/huangkai/MultiOKAN-case-ball(1)"

source /etc/profile.d/modules.sh
module load miniforge3/26.1

source /data/apps/miniforge3/26.1/etc/profile.d/conda.sh
conda activate /data/home/scxk670/run/conda-env/pyenv

python3 main_AE.py
