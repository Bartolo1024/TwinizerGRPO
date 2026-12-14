#!/bin/bash
# Re-run the answer-only SFT after the token-seam fix, once the main pipeline has finished; then re-score.
set -euo pipefail
cd "$(dirname "$0")/.."
while pgrep -f run_sft_pose.sh >/dev/null; do sleep 30; done
PY=.venv/bin/python
$PY scripts/sft_train.py --model Qwen/Qwen3.5-2B --variant answer --out checkpoints/sft_2b_answer > results/sft/sft_2b_answer.train.log 2>&1
$PY scripts/vlm_generate.py --model checkpoints/sft_2b_answer/merged --tag sft_2b_answer --split val --mode pose --n 8 --thinking --max-tokens 1024 > results/sft/sft_2b_answer.gen.log 2>&1
$PY scripts/vlm_benchmark.py --splits val --modes pose --out results/sft/bench > results/sft/benchmark.log 2>&1
CUDA_VISIBLE_DEVICES= $PY scripts/sft_report.py > results/sft/report.log 2>&1
echo FIX DONE
