"""GRPO (TRL) on pose-mode floor-points episodes, reward = the benchmark reward (comparison with SFT).

    python scripts/grpo_train.py --model Qwen/Qwen3.5-0.8B --out outputs/grpo_base_08b [--extra ROOT SPLIT] \
        [--max-steps 300] [--use-vllm]

Prompt = the benchmark prompt (prompts.build_prompt, pose mode) with enable_thinking=True, as in SFT and
evaluation; the template opens the think block, so "<think>\\n" is prepended to each completion before scoring.
Reward per completion = score_completion(...)["reward"] = exp(-mean floor error / 0.25 m), 0 for unparseable
answers (fisheyetwin/vlm/reward.py). LoRA on the same modules as scripts/sft_train.py --vision lora (language
model + vision tower + merger). Saves <out>/adapter and <out>/merged (vLLM-loadable, scored with
scripts/vlm_generate.py + scripts/sft_score.py like the SFT runs).
"""

import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset, Image
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer

from fisheyetwin.vlm.prompts import build_prompt
from fisheyetwin.vlm.reward import score_completion

LORA_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)"
VISION_LORA_TARGETS = r".*visual\.(blocks\.\d+\.(attn\.qkv|attn\.proj|mlp\.linear_fc1|mlp\.linear_fc2)|merger\.linear_fc1|merger\.linear_fc2)"


def load_split(root: Path, split: str):
    return [(json.loads(l), root) for l in open(root / "episodes" / f"{split}.jsonl")]


def build_dataset(items):
    rows = {"prompt": [], "image": [], "episode": []}
    for ep, root in items:
        rows["prompt"].append([{"role": "user", "content": [{"type": "image"},
                                                            {"type": "text", "text": build_prompt(ep, "pose")}]}])
        rows["image"].append(str((root / ep["image"]).resolve()))
        rows["episode"].append(json.dumps(ep))  # carried to the reward function as a column
    return Dataset.from_dict(rows).cast_column("image", Image())


def completion_text(c):
    if isinstance(c, str):
        return c
    content = c[-1]["content"] if isinstance(c, list) else c["content"]
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content


def pose_reward(prompts, completions, episode, **kw):
    out = []
    for c, e in zip(completions, episode):
        ep = json.loads(e)
        out.append(float(score_completion("<think>\n" + completion_text(c), ep, "pose")["reward"]))
    return out


def format_ok(prompts, completions, episode, **kw):
    """Logged only (weight 0): fraction of parseable answers."""
    return [float(score_completion("<think>\n" + completion_text(c), json.loads(e), "pose")["format_ok"])
            for c, e in zip(completions, episode)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--data", default="data/vlm")
    ap.add_argument("--extra", nargs=2, action="append", default=[], metavar=("ROOT", "SPLIT"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--prompts-per-step", type=int, default=8, help="prompts per optimizer step")
    ap.add_argument("--micro-batch", type=int, default=8, help="completions per forward/backward")
    ap.add_argument("--max-completion-length", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.0, help="KL coefficient (TRL default 0)")
    ap.add_argument("--use-vllm", action="store_true", help="vLLM colocate generation (else transformers generate)")
    ap.add_argument("--vllm-gpu-mem", type=float, default=0.35)
    ap.add_argument("--save-steps", type=int, default=100)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    items = load_split(Path(a.data), "train")
    for root, split in a.extra:
        items += load_split(Path(root), split)
    if a.limit:
        items = items[: a.limit]
    ds = build_dataset(items)
    completions_per_step = a.prompts_per_step * a.num_generations
    assert completions_per_step % a.micro_batch == 0
    cfg = GRPOConfig(
        output_dir=a.out, max_steps=a.max_steps, learning_rate=a.lr, lr_scheduler_type="constant_with_warmup",
        warmup_steps=10, per_device_train_batch_size=a.micro_batch,
        gradient_accumulation_steps=completions_per_step // a.micro_batch,
        num_generations=a.num_generations, max_completion_length=a.max_completion_length,
        temperature=a.temperature, beta=a.beta, loss_type="dapo", mask_truncated_completions=True,
        chat_template_kwargs={"enable_thinking": True}, bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        model_init_kwargs={"dtype": torch.bfloat16}, use_vllm=a.use_vllm, vllm_mode="colocate",
        vllm_gpu_memory_utilization=a.vllm_gpu_mem, vllm_max_model_length=2048 + a.max_completion_length,
        reward_weights=[1.0, 0.0], logging_steps=1, save_steps=a.save_steps, save_only_model=True,
        report_to="none", seed=a.seed, remove_unused_columns=False, log_completions=True,
        num_completions_to_print=0,
    )
    peft = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0,
                      target_modules=f"({LORA_TARGETS}|{VISION_LORA_TARGETS})")
    trainer = GRPOTrainer(model=a.model, reward_funcs=[pose_reward, format_ok], args=cfg, train_dataset=ds,
                          peft_config=peft)
    trainer.train()
    out = Path(a.out)
    trainer.model.save_pretrained(out / "adapter")
    merged = trainer.model.merge_and_unload()
    merged.save_pretrained(out / "merged")
    trainer.processing_class.save_pretrained(out / "merged")
    (out / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1))


if __name__ == "__main__":
    main()
