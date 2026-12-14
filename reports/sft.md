# SFT of small Qwen3.5 VLMs on ground-truth traces (pose mode) — 2026-12-13

Every number below comes from the commands listed under *Reproduce*. Split: val, 360 floor-points episodes
(120 distinct images, 3 marker layouts each; in pose mode the 3 episodes of an image have the same answer).

## What was trained

* **Task:** single-image floor points, **pose mode** — answer `{"tilt_deg", "roll_deg"}`; graded with the
  benchmark reward `exp(-mean floor error / 0.25 m)` and success = all 4 marked points within 10/25/50 cm.
* **Traces** (`fisheyetwin/vlm/traces.py`), built from the ground-truth pose, no teacher model: locate the
  *nadir point* (pixel directly below the camera, where vertical edges converge), then
  `roll = atan((u-cx)/f)`, `tilt = atan((v-cy)·cos(roll)/f)`. Checks: the nadir formula matches the projection of
  the world down-vector to 8e-14 px on all 3000 train episodes; the overlay `reports/sft/nadir_cue_check.jpg` shows
  box vertical edges converging on it; traces scored with the reward give success@10cm = 1.000 on train and val
  (mean reward 0.94, not 1.0, because the trace rounds the nadir to whole pixels — the ceiling for this format).
* **Variants:** `trace` (reasoning in `<think>`, then JSON) and `answer` (empty think, JSON only).
* **Training** (`scripts/sft_train.py`): LoRA r=16 on all language-model linear layers (16.8M trainable for 2B),
  vision tower frozen, 1 epoch over 3000 train episodes, batch 1 × accumulation 8 (375 optimizer steps),
  lr 2e-4 cosine, loss on target tokens only. Local RTX 3060.

| run | val loss start → end | train time | peak GPU |
|---|---|---|---|
| Qwen3.5-2B, traces | 1.434 → 0.035 | 46 min | 5.7 GB |
| Qwen3.5-0.8B, traces | 1.477 → 0.034 | 25 min | 2.9 GB |
| Qwen3.5-2B, answer-only | 1.821 → 0.424 | 34 min | 4.9 GB |

(Loss is per target token; trace targets are ~300 mostly formulaic tokens, answer targets ~20, so the losses
are not comparable across variants.)

## Results (val, pose mode; vLLM, 8 samples at temperature 1.0 + greedy, thinking on, ≤ 1024 tokens)

| row | samples/ep | format fail | reward = 0 | mean reward | greedy reward | pass@1 / pass@8 @10cm | @25cm | @50cm | median tilt / roll err (deg) | mean tokens |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B base | 8 | 0.986 | 0.996 | 0.000 | 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 14.6 / 9.1 | 1010 |
| Qwen3.5-2B base | 8 | 0.998 | 0.999 | 0.000 | 0.000 | 0.000 / 0.003 | 0.000 / 0.003 | 0.000 / 0.003 | 15.9 / 7.7 | 1023 |
| 0.8B SFT traces | 8 | 0.000 | 0.094 | 0.102 | 0.190 | 0.007 / 0.044 | 0.047 / 0.247 | 0.148 / 0.547 | 4.0 / 3.9 | 297 |
| 2B SFT answer-only | 8 | 0.000 | 0.362 | 0.054 | 0.096 | 0.007 / 0.050 | 0.027 / 0.175 | 0.072 / 0.372 | 6.7 / 6.2 | 23 |
| 2B SFT traces | 8 | 0.000 | 0.091 | 0.100 | 0.176 | 0.008 / 0.056 | 0.039 / 0.231 | 0.146 / 0.567 | 4.1 / 3.9 | 297 |
| classical (markers) | 1 | 0.000 | 0.006 | 0.671 | 0.671 | 0.447 | 0.769 | 0.919 | 0.4 / 0.3 | — |
| dummy: straight down (tilt = roll = 0) | 1 | 0.000 | 0.358 | 0.085 | 0.085 | 0.033 | 0.058 | 0.128 | 6.9 / 7.6 | — |

No row has a degenerate answer (pose answers cannot be mirrored or collinear). Median angle errors are over
parsable answers only. Figures: `reports/sft/reward_hist.png` (per-sample reward distributions),
`reports/sft/pass_at_k.png` (pass@k at 25 cm).

## Findings

1. **SFT fixes the format completely; it does not yet solve the task.** Base models almost never produce an
   answer within 1024 tokens (format fail 98.6–99.8%, they reason at length and get cut off); every SFT model
   has 0% format failures. But accuracy is low: sampled pass@1@25cm is 0.039–0.047, *below* the trivial
   straight-down dummy (0.058); mean reward 0.100–0.102 is only slightly above it (0.085). Greedy decoding is
   better (0.176–0.190) and pass@8@25cm reaches 0.23–0.25 — far from the classical method (0.769 / reward 0.671).
2. **Traces beat answer-only.** Same model and data: traces 0.100 mean reward / pass@8@25cm 0.231 vs
   answer-only 0.054 / 0.175; median angle error 4.1° vs 6.7°.
3. **The bottleneck is perception, not reasoning.** Parsing the 3240 2B-trace completions: the final answer
   matches the exact pose implied by the trace's own nadir pixel to a median 0.04° (none off by more than 1°),
   so the arithmetic is learned. The stated nadir pixel is a median 22.7 px from the truth (image-centre guess:
   43.3 px), correlation with the truth 0.83 (horizontal) / 0.78 (vertical): a real but coarse cue. The
   reward needs roughly ≤ 1° (≈ 3 px), the classical method gets 0.4°.
4. **Model size does not matter here:** 0.8B ≈ 2B on every metric, consistent with a limit in what the frozen
   vision features + LoRA on the language model can localise, not in language-model capacity.

## Problem found and fixed

The first answer-only run was invalid (84% format failures, 0.008 mean reward; completions and logs kept
under `results/sft/seambug/`; checkpoint deleted). Its target started with `"\n</think>"`; appended
to a prompt ending in `"<think>\n"`, the tokenizer merged the two newlines into one `"\n\n"` token, so training
never saw the inference context (prompt ending in a lone `"\n"`) and the model fell back to base behaviour.
Fixed by starting the target with `"</think>"`; `scripts/sft_train.py` now asserts that every training sequence
begins with exactly the inference prompt's tokens. The trace variant was not affected (its target starts with a
letter). The table above uses the fixed run.

## Limitations

* One seed, one epoch, one LoRA setting; val only (test_id / test_ood not run). Pose mode only — points mode
  and the multi-image floor-map task have no traces yet.
* 120 distinct val images; pass@k and means are over 360 episodes that share images in threes.

## Next steps (proposed)

1. **Target the perception bottleneck:** unfreeze / LoRA the vision tower and the merger; train longer (the
   loss was still falling); optionally an auxiliary target that reports the nadir pixel only.
2. **GRPO from the SFT checkpoint** with the existing reward: all answers now parse and pass@8@25cm is 0.23–0.25,
   so there is reward signal to learn from (it was ~0 for the base models).
3. Bigger runs (full fine-tune, more epochs) on a GPU cluster.

## Reproduce

```bash
.venv/bin/python -m pytest -q tests/test_vlm_traces.py      # trace geometry and seam checks
./scripts/run_sft_pose.sh                                    # 2B/0.8B trace + answer-only SFT, val generation
./scripts/run_sft_answer_fix.sh                              # answer-only retrain after the seam fix, benchmark
CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/sft_report.py # results/sft/summary.{md,json}, reports/sft/*.png
```
Logs: `results/sft/*.train.log`, `*.gen.log`; completions: `results/vlm_bench/completions/<tag>__val__pose.jsonl`;
benchmark JSON: `results/sft/bench/results.json`; merged models: `checkpoints/<run>/merged` (≈ 4.3 GB per 2B run).
