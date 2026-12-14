# Running on a Slurm GPU cluster

The local workstation (12 GB GPU) runs SFT of the 0.8B model and evaluation; GRPO and larger models run on a
Slurm cluster with one 80-140 GB GPU per job.

## One-time setup (on a login node with internet access)

```bash
# code: copy the repository (no data, checkpoints or environments)
rsync -a --exclude-from=<exclude-list> ./ <cluster>:<project-root>/
# environment: same pins as locally (CUDA 13 wheels need driver >= 580)
uv venv .venv --python 3.11.14
UV_HTTP_TIMEOUT=600 uv pip install -r requirements/vlm-sft.lock.txt
# models as plain folders, passed by path
hf download Qwen/Qwen3.5-0.8B --local-dir models/Qwen3.5-0.8B
# Hub kernels used by Qwen3.5 (linear attention); note --repo-type kernel
for k in fla:v3 mamba-ssm:v6 activation:v2 einops:v1; do
  HF_HOME=cache/huggingface hf download kernels-community/${k%%:*} --repo-type kernel --revision ${k##*:}
done
# data: episodes + images only (rendered scenes are not needed for training or evaluation)
rsync -a data/vlm/episodes data/vlm/images <cluster>:<project-root>/data/vlm/
```

Verify each transfer with a checksum dry run (`rsync -ac --dry-run`; expect no changes).

## Jobs

```bash
mkdir -p logs
sbatch --job-name=grpo scripts/slurm/run_py.sbatch scripts/grpo_train.py --model models/Qwen3.5-0.8B \
    --extra data/vlm_extra train_extra --out outputs/grpo_base --use-vllm --max-steps 300
sbatch --dependency=afterok:<jobid> --job-name=eval scripts/slurm/run_py.sbatch scripts/vlm_generate.py \
    --model outputs/grpo_base/merged --tag grpo_base --split val --mode pose --n 4 --thinking --out outputs/completions
squeue --me
sacct -j <jobid> -o JobID,JobName,State,Elapsed,ExitCode
```

Notes from the runs so far:
* The first job on a fresh cache spends ~35 min importing and compiling vLLM on a network filesystem; later
  steps take ~8-20 s each (8 prompts x 8 samples, 0.8B, one GPU).
* Python buffers stdout when it is redirected to a file, so TRL's per-step metrics appear in the log only at the
  end; read `outputs/<run>/checkpoint-*/trainer_state.json` (and `outputs/<run>/completions/*.parquet`) to follow
  a running job.
* Copy compact results back (`outputs/completions/*.jsonl`) and score them locally with `scripts/sft_score.py`.
