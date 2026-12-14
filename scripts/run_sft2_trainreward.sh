#!/usr/bin/env bash
# Reward on the first 360 training episodes (seen scenes) for an SFT run, to compare with val. Usage: <tag>
set -euo pipefail
cd "$(dirname "$0")/.."
tag=$1
.venv/bin/python scripts/vlm_generate.py --model checkpoints/$tag/merged --tag $tag --split train --limit 360 \
    --mode pose --n 4 --thinking --max-tokens 1024 --out results/sft2/completions > results/sft2/$tag.gen_train.log 2>&1
.venv/bin/python scripts/sft_score.py --split train --tags $tag --out results/sft2/scores.json | tee -a results/sft2/scores.md
