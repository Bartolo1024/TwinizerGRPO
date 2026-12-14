#!/usr/bin/env bash
# SFT round 2 (pose mode): experiment queue. Usage: scripts/run_sft2.sh <stage>
# Each experiment: train (scripts/sft_train.py) -> val completions (n=4 + greedy) -> score (scripts/sft_score.py).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
R=results/sft2
mkdir -p $R/completions checkpoints

train() {  # tag model args...
  local tag=$1 model=$2; shift 2
  [ -f checkpoints/$tag/merged/config.json ] && { echo "skip train $tag"; return; }
  $PY scripts/sft_train.py --model $model --out checkpoints/$tag "$@" > $R/$tag.train.log 2>&1
}
evaluate() {  # tag
  local tag=$1
  $PY scripts/vlm_generate.py --model checkpoints/$tag/merged --tag $tag --split val --mode pose --n 4 \
      --thinking --max-tokens 1024 --out $R/completions > $R/$tag.gen.log 2>&1
  $PY scripts/sft_score.py --tags $tag --out $R/scores.json | tee -a $R/scores.md
}
wait_render() { while pgrep -f build_vlm_dataset.py > /dev/null; do sleep 30; done; }

case "$1" in
  vision)
    train e1_08b_vlora Qwen/Qwen3.5-0.8B --vision lora
    wait_render
    evaluate e1_08b_vlora
    train e2_08b_vfull Qwen/Qwen3.5-0.8B --vision full
    evaluate e2_08b_vfull
    ;;
  long)
    train e3_08b_vlora_x_aug_2ep Qwen/Qwen3.5-0.8B --vision lora --extra data/vlm_extra train_extra \
        --aug dihedral --epochs 2 --eval-every 250
    evaluate e3_08b_vlora_x_aug_2ep
    ;;
  *) echo "unknown stage $1"; exit 1;;
esac
