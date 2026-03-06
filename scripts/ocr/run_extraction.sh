#!/bin/bash
#SBATCH --job-name=churro
#SBATCH --partition=std
#SBATCH --output=/scratch/roberths/churro/logs/slurm-%j.out
#SBATCH --error=/scratch/roberths/churro/logs/slurm-%j.err
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=72:00:00

# Activate virtual environment
source /home/roberths/dev/ScriptioContinuaSegmenter/venv/bin/activate

# Change to the scripts directory
cd /home/roberths/dev/ScriptioContinuaSegmenter/ocr

# Run the extraction script
python extract_datasets.py
