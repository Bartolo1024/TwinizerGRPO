"""Zero-shot completions with vLLM for floor-points / floor-map episodes (Phase 2, milestone 7).

    python scripts/vlm_generate.py --model Qwen/Qwen3.5-2B --split val --mode points [--task floor_points]
        [--n 16] [--max-tokens 1024] [--limit N] [--thinking]

Writes results/vlm_bench/completions/<tag>__<split>[_floor_map]__<mode>.jsonl with
{"episode_id", "greedy", "samples": [n texts], "finish": {...}, "tokens": {...}} per episode, plus
a .meta.json with the generation settings and wall-clock. Score with scripts/vlm_benchmark.py.
Sampling: n samples at temperature 1.0 (top_p 1, top_k off) + one greedy (temperature 0).
"""

import argparse
import json
import time
from pathlib import Path

from vllm import LLM, SamplingParams

from fisheyetwin.vlm.prompts import build_multi_prompt, build_prompt


def messages_for(ep, mode, data_root, task):
    if task == "floor_points":
        imgs, text = [ep["image"]], build_prompt(ep, mode)
    else:
        imgs, text = [im["image_path"] for im in ep["images"]], build_multi_prompt(ep, mode)
    content = [{"type": "image_url", "image_url": {"url": f"file://{(data_root / p).resolve()}"}} for p in imgs]
    content.append({"type": "text", "text": text})
    return [{"role": "user", "content": content}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--tag")
    ap.add_argument("--data", default="data/vlm")
    ap.add_argument("--split", default="val")
    ap.add_argument("--task", choices=["floor_points", "floor_map"], default="floor_points")
    ap.add_argument("--mode", choices=["points", "pose"], default="points")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--thinking", action="store_true", help="enable_thinking=True in the chat template")
    ap.add_argument("--gpu-mem", type=float, default=0.6)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--max-num-batched-tokens", type=int, default=2048,
                    help="smaller prefill batches shrink the activation reserve (1.54 GiB at the default on a 12 GB card)")
    ap.add_argument("--max-pixels", type=int, default=640 * 640,
                    help="processor pixel cap; our images are 640x640 (unchanged by this cap). vLLM profiles the "
                         "vision encoder at the cap, and the default (16.7M px) leaves no KV cache on 12 GB")
    ap.add_argument("--min-pixels", type=int, default=65536,
                    help="processor lower pixel bound; set --min-pixels = --max-pixels = 960*960 to upscale like "
                         "sft_train.py --image-pixels")
    ap.add_argument("--max-num-seqs", type=int, default=32,
                    help="Qwen3.5 is hybrid (Mamba-style layers): each running sequence needs a cache block; "
                         "on a ~7 GB budget vLLM's default 256 exceeds the available blocks")
    ap.add_argument("--out", default="results/vlm_bench/completions")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    data = Path(a.data)
    name = a.split if a.task == "floor_points" else f"{a.split}_floor_map"
    eps = [json.loads(l) for l in open(data / "episodes" / f"{name}.jsonl")]
    if a.limit:
        eps = eps[: a.limit]
    tag = a.tag or a.model.split("/")[-1] + ("-think" if a.thinking else "")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fn = out / f"{tag}__{name}__{a.mode}.jsonl"

    t0 = time.time()
    llm = LLM(model=a.model, gpu_memory_utilization=a.gpu_mem, max_model_len=a.max_model_len,
              allowed_local_media_path=str(data.resolve()), seed=a.seed, max_num_seqs=a.max_num_seqs, max_num_batched_tokens=a.max_num_batched_tokens,
              mm_processor_kwargs={"size": {"longest_edge": a.max_pixels, "shortest_edge": a.min_pixels}},
              limit_mm_per_prompt={"image": 4 if a.task == "floor_map" else 1})
    t_load = time.time() - t0
    msgs = [messages_for(e, a.mode, data, a.task) for e in eps]
    kw = {"chat_template_kwargs": {"enable_thinking": bool(a.thinking)}}
    t1 = time.time()
    sampled = llm.chat(msgs, SamplingParams(n=a.n, temperature=1.0, top_p=1.0, top_k=0, max_tokens=a.max_tokens,
                                            seed=a.seed), **kw)
    greedy = llm.chat(msgs, SamplingParams(n=1, temperature=0.0, max_tokens=a.max_tokens), **kw)
    t_gen = time.time() - t1
    pre = "<think>\n" if a.thinking else ""  # the template opens the think block in the prompt
    n_tok = 0
    with open(fn, "w") as f:
        for e, s, g in zip(eps, sampled, greedy):
            n_tok += sum(len(o.token_ids) for o in s.outputs) + len(g.outputs[0].token_ids)
            f.write(json.dumps({
                "episode_id": e["episode_id"],
                "greedy": pre + g.outputs[0].text,
                "samples": [pre + o.text for o in s.outputs],
                "finish": {"greedy": g.outputs[0].finish_reason, "samples": [o.finish_reason for o in s.outputs]},
                "tokens": {"prompt": len(s.prompt_token_ids), "greedy": len(g.outputs[0].token_ids),
                           "samples": [len(o.token_ids) for o in s.outputs]},
            }) + "\n")
    meta = {"model": a.model, "tag": tag, "split": a.split, "task": a.task, "mode": a.mode, "n": a.n,
            "temperature": 1.0, "greedy": True, "max_tokens": a.max_tokens, "thinking": a.thinking,
            "episodes": len(eps), "min_pixels": a.min_pixels, "max_pixels": a.max_pixels, "load_s": t_load, "generate_s": t_gen, "output_tokens": n_tok,
            "vllm": __import__("vllm").__version__}
    Path(str(fn) + ".meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
