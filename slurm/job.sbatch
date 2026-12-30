#!/bin/bash -l
#SBATCH --account=plgevalfm-gpu-gh200
#SBATCH --partition=plgrid-gpu-gh200
#SBATCH --job-name=m12-gh
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --mem=90G
#SBATCH --time=01:00:00
#SBATCH --export=NONE
#SBATCH --no-requeue
#SBATCH --signal=B:USR1@300
# Exec lets the pool receive the advance time warning. Never rewrite Slurm visibility.
set -euo pipefail
source slurm/env.sh
case "$1" in
bench)
    case "$2" in
        p[1-9]) export QN_PANEL=pythia ;;
        llama|olmo|gemma270|gemma1b) export QN_PANEL="$2" ;;
        *) echo "Invalid model" >&2; exit 2 ;;
    esac
    exec .venv/bin/python -u -m relay.bench "$2" ;;
worker) exec .venv/bin/python -u -m relay.pool worker "$2" "$3" ;;
verify) exec .venv/bin/python -u -m relay.pool verify "$2" "$3" ;;
*) echo "Unknown operation" >&2; exit 2 ;;
esac
