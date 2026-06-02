#!/bin/bash
#SBATCH --account=coa_ich248_uksr
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=3:30:00
#SBATCH --job-name=clinicalbert_icd10
#SBATCH --output=/home/dkba237/projects/clinical-icd10/slurm_%j.out

set -euo pipefail

cd /home/dkba237/projects/clinical-icd10

if [ -f ~/.bashrc ]; then
  source ~/.bashrc
fi

if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
  conda activate clinicalnlp 2>/dev/null || true
fi

python3 -m pip install --quiet --user pandas numpy scikit-learn transformers torch accelerate
python3 train.py
