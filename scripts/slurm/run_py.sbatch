#!/bin/bash
# Run one script of this repository on 1 GPU under Slurm.
#   sbatch --job-name=<name> scripts/slurm/run_py.sbatch <script.py> [args...]
# Submit from the project root on the cluster (it holds data/, models/, outputs/, logs/ and this repository).
# Pass settings as script arguments rather than through `sbatch --export`.
#SBATCH --account=<account>
#SBATCH --partition=<partition>
#SBATCH --gres=gpu:<gpu-type>:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR}"
cd "$ROOT"
export PYTHONPATH="$ROOT"
# project-local caches; models and Hub kernels are downloaded beforehand on a node with internet access
export HF_HOME="$ROOT/cache/huggingface" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_HOME="$ROOT/cache/torch" TRITON_CACHE_DIR="$ROOT/cache/triton" VLLM_CACHE_ROOT="$ROOT/cache/vllm"
export XDG_CACHE_HOME="$ROOT/cache/xdg" MPLCONFIGDIR="$ROOT/cache/xdg/mpl" TMPDIR="$ROOT/cache/tmp/$SLURM_JOB_ID"
# per-job rendezvous port: TRL's colocated vLLM initialises torch.distributed, and two jobs on one node would
# otherwise both use the default port 29500 (EADDRINUSE)
export MASTER_ADDR=127.0.0.1 MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
nvidia-smi
PY="${PYTHON:-$ROOT/.venv/bin/python}"
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0))"
script="$1"; shift
"$PY" "$script" "$@"
