#!/bin/bash
#SBATCH --job-name=benchmark
#SBATCH --partition=gpu-normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=256G
#SBATCH --time=24:00:00 
#SBATCH --output=logs/%x_%j.out # Note: Create a log directory

source /opt/apps/anaconda3/bin/activate
conda activate pathagent

cd /shares/sinha/rding/HistoPath

# Run your actual code
python benchmark.py
