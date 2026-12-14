#!/bin/bash
# Pose-mode SFT on ground-truth traces + val evaluation (local GPU). Logs in results/sft/.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
mkdir -p results/sft results/vlm_bench/completions
train() {  # name model variant
  [ -f "checkpoints/$1/merged/config.json" ] || $PY scripts/sft_train.py --model "$2" --variant "$3" --out "checkpoints/$1" > "results/sft/$1.train.log" 2>&1
}
gen() {  # tag model n
  [ -f "results/vlm_bench/completions/$1__val__pose.jsonl" ] || $PY scripts/vlm_generate.py --model "$2" --tag "$1" --split val --mode pose --n "$3" --thinking --max-tokens 1024 > "results/sft/$1.gen.log" 2>&1
}
train sft_2b_trace  Qwen/Qwen3.5-2B   trace
gen   sft_2b_trace  checkpoints/sft_2b_trace/merged 8
train sft_08b_trace Qwen/Qwen3.5-0.8B trace
gen   sft_08b_trace checkpoints/sft_08b_trace/merged 8
train sft_2b_answer Qwen/Qwen3.5-2B   answer
gen   sft_2b_answer checkpoints/sft_2b_answer/merged 8
gen   base_2b       Qwen/Qwen3.5-2B   8
gen   base_08b      Qwen/Qwen3.5-0.8B 8
$PY scripts/vlm_benchmark.py --splits val --modes pose > results/sft/benchmark.log 2>&1
echo ALL DONE
