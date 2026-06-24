#!/bin/bash
#SBATCH -J huangkai-ae-plot
#SBATCH -p gpu_4090
#SBATCH --gpus=1
#SBATCH -o plot_%j.out
#SBATCH -e plot_%j.err

set -e
cd "/data/run01/scxk670/huangkai/MultiOKAN-case-ball(1)"

source /etc/profile.d/modules.sh
module load miniforge3/26.1

source /data/apps/miniforge3/26.1/etc/profile.d/conda.sh
conda activate /data/home/scxk670/run/conda-env/pyenv

python3 - <<PY
from inference_AE import inference_AE
inference_AE("ShockHeBubble-ae-kan")
PY
