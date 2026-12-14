"""LoRA SFT of a Qwen3.5 VLM on ground-truth pose traces (fisheyetwin/vlm/traces.py).

    python scripts/sft_train.py --model Qwen/Qwen3.5-2B --variant trace --out checkpoints/sft_2b_trace

Prompt = the benchmark prompt (prompts.build_prompt, pose mode) in the chat template with
enable_thinking=True, so it ends in '<think>\\n'; target = sft_target(...) + '<|im_end|>'.
Loss only on target tokens (logits are computed only for those positions: the 248k vocabulary
does not fit otherwise on 12 GB). Batch 1 with gradient accumulation.
Vision tower: --vision frozen (default) | lora (LoRA on its blocks + merger) | full (all vision weights,
own learning rate --vision-lr). --extra ROOT SPLIT adds episodes from another dataset root (repeatable);
--aug dihedral applies a random flip/transpose about the principal point per example (traces.dihedral).
Writes <out>/adapter (LoRA), <out>/merged (full model + processor, loadable by vLLM), <out>/log.jsonl.
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from fisheyetwin.vlm.prompts import build_prompt
from fisheyetwin.vlm.traces import dihedral, sft_target

LORA_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)"
VISION_LORA_TARGETS = r".*visual\.(blocks\.\d+\.(attn\.qkv|attn\.proj|mlp\.linear_fc1|mlp\.linear_fc2)|merger\.linear_fc1|merger\.linear_fc2)"


def load_example(ep, root, aug, rng):
    img = np.asarray(Image.open(root / ep["image"]).convert("RGB"))
    if aug == "dihedral":
        img, ep = dihedral(img, ep, int(rng.integers(8)))
    elif aug == "hflip" and rng.random() < 0.5:
        img, ep = dihedral(img, ep, 2)
    return Image.fromarray(img), ep


def encode(proc, ep, img, mode, variant, pixels=None):
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": build_prompt(ep, mode)}]}]
    prompt = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=True)
    assert prompt.endswith("<think>\n"), prompt[-40:]
    target = sft_target(ep, mode, variant) + "<|im_end|>"
    kw = {"size": {"shortest_edge": pixels, "longest_edge": pixels}} if pixels else {}
    full = proc(text=[prompt + target], images=[img], return_tensors="pt", **kw)
    pids = proc(text=[prompt], images=[img], return_tensors="pt", **kw)["input_ids"]
    plen = pids.shape[1]
    # the training sequence must start with exactly the inference prompt's tokens (no merge at the seam)
    assert torch.equal(full["input_ids"][0, :plen], pids[0]), "prompt/target token seam merged"
    return full, plen


def loss_on(model, batch, plen):
    T = batch["input_ids"].shape[1] - plen
    out = model(**batch, logits_to_keep=T + 1)
    lg = out.logits[:, :-1].float()
    tgt = batch["input_ids"][:, plen:]
    return torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--data", default="data/vlm")
    ap.add_argument("--mode", default="pose")
    ap.add_argument("--variant", choices=["trace", "trace_rel", "answer"], default="trace")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--val-n", type=int, default=64)
    ap.add_argument("--eval-every", type=int, default=100, help="optimizer steps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extra", nargs=2, action="append", default=[], metavar=("ROOT", "SPLIT"))
    ap.add_argument("--aug", choices=["none", "hflip", "dihedral"], default="none")
    ap.add_argument("--vision", choices=["frozen", "lora", "full"], default="frozen")
    ap.add_argument("--image-pixels", type=int, help="resize every image to this many pixels in the processor "
                    "(e.g. 960*960=921600; default: native 640x640). Generate with the same --min/--max-pixels")
    ap.add_argument("--vision-lr", type=float, default=2e-5, help="--vision full only")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    random.seed(a.seed)
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    train = [(json.loads(l), data) for l in open(data / "episodes" / "train.jsonl")]
    for root, split in a.extra:
        train += [(json.loads(l), Path(root)) for l in open(Path(root) / "episodes" / f"{split}.jsonl")]
    train = train[: a.limit]
    val = [json.loads(l) for l in open(data / "episodes" / "val.jsonl")][: a.val_n]
    rng = np.random.default_rng(a.seed)

    proc = AutoProcessor.from_pretrained(a.model)
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    targets = LORA_TARGETS if a.vision != "lora" else f"({LORA_TARGETS}|{VISION_LORA_TARGETS})"
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0,
                                             target_modules=targets))
    vis_params = []
    if a.vision == "full":
        for n, p in model.named_parameters():
            if ".visual." in n and "lora_" not in n:
                p.requires_grad_(True)
                vis_params.append(p)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_vis = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and ".visual." in n)
    params = [p for p in model.parameters() if p.requires_grad]
    vis_ids = {id(p) for p in vis_params}
    groups = [{"params": [p for p in params if id(p) not in vis_ids], "lr": a.lr}]
    if vis_params:
        groups.append({"params": vis_params, "lr": a.vision_lr})
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    total_micro = int(len(train) * a.epochs)
    total_steps = math.ceil(total_micro / a.accum)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup) *
                                              0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps))))
    log = open(out / "log.jsonl", "w")

    def evaluate():
        model.eval()
        ls = []
        with torch.no_grad():
            for ep in val:
                img = Image.open(data / ep["image"]).convert("RGB")
                full, plen = encode(proc, ep, img, a.mode, a.variant, a.image_pixels)
                ls.append(loss_on(model, {k: v.cuda() for k, v in full.items()}, plen).item())
        model.train()
        return sum(ls) / len(ls)

    model.train()
    rec = {"event": "start", "model": a.model, "variant": a.variant, "mode": a.mode, "train": len(train),
           "micro_steps": total_micro, "opt_steps": total_steps, "trainable_params": n_train,
           "trainable_vision_params": n_vis, **{k: v for k, v in vars(a).items() if k != "extra"},
           "extra": a.extra}
    rec["val_loss"] = evaluate()
    print(json.dumps(rec), flush=True)
    log.write(json.dumps(rec) + "\n")
    order = []
    while len(order) < total_micro:
        perm = list(range(len(train)))
        random.shuffle(perm)
        order += perm
    t0, run, step = time.time(), [], 0
    for i, idx in enumerate(order[:total_micro]):
        img, ep = load_example(*train[idx], a.aug, rng)
        full, plen = encode(proc, ep, img, a.mode, a.variant, a.image_pixels)
        loss = loss_on(model, {k: v.cuda() for k, v in full.items()}, plen)
        (loss / a.accum).backward()
        run.append(loss.item())
        if (i + 1) % a.accum == 0 or i + 1 == total_micro:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or step == total_steps:
                rec = {"step": step, "loss": sum(run) / len(run), "lr": sched.get_last_lr()[0],
                       "elapsed_s": time.time() - t0}
                if step % a.eval_every == 0 or step == total_steps:
                    rec["val_loss"] = evaluate()
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n")
                log.flush()
                run = []
    model.save_pretrained(out / "adapter")
    merged = model.merge_and_unload()
    merged.save_pretrained(out / "merged")
    proc.save_pretrained(out / "merged")
    rec = {"event": "done", "train_s": time.time() - t0, "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9}
    print(json.dumps(rec), flush=True)
    log.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
