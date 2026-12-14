"""Render the scenes of the floor-points VLM dataset and build its episodes (Phase 2, milestone 6).

    python scripts/build_vlm_dataset.py [--config configs/vlm_dataset.yaml] [--out data/vlm] [--splits train val ...]

Layout:
  <out>/scenes/<split>[/<variant>]/scene_<seed>/   rendered scenes (generate(), one frame per camera)
  <out>/images/<split>/<episode_id>.png            rectified image with the 4 numbered markers
  <out>/episodes/<split>.jsonl                     one episode per line (fisheyetwin/vlm/episodes.py)
  <out>/build_log.json                             render / episode wall-clock per scene
Existing scenes are not re-rendered.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml

from fisheyetwin.config import deep_update, load_config
from fisheyetwin.scene.generate import generate
from fisheyetwin.vlm.episodes import SceneEpisodes
from fisheyetwin.vlm.multi import SceneMultiEpisodes


def split_jobs(dcfg: dict):
    common = dcfg.get("common", {})
    for split, sc in dcfg["splits"].items():
        variants = {None: sc} if "seeds" in sc else sc
        for var, vc in variants.items():
            first, count = vc["seeds"]
            ov = deep_update(json.loads(json.dumps(common)), vc.get("overrides", {}))
            for seed in range(first, first + count):
                yield split, var, seed, ov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/vlm_dataset.yaml")
    ap.add_argument("--out", default="data/vlm")
    ap.add_argument("--splits", nargs="*")
    ap.add_argument("--task", choices=["floor_points", "floor_map"], default="floor_points",
                    help="floor_points: one image per episode; floor_map: 2-4 overlapping images -> shared floor frame")
    a = ap.parse_args()
    out = Path(a.out)
    dcfg = yaml.safe_load(open(a.config))
    log_path = out / "build_log.json"
    blog = json.loads(log_path.read_text()) if log_path.exists() else {}
    episodes = {}
    for split, var, seed, ov in split_jobs(dcfg):
        if a.splits and split not in a.splits:
            continue
        cfg = load_config(overrides=ov)
        sdir = out / "scenes" / split / (var or "") / f"scene_{seed}"
        key = str(sdir)
        if not (sdir / "manifest.json").exists():
            t = time.time()
            generate(cfg, seed, sdir, write_debug=False, save_blend=False, reward_refs=False, log=lambda *x: None)
            blog[key] = {"render_s": time.time() - t}
        t = time.time()
        rng = np.random.default_rng(seed)
        eps = []
        if a.task == "floor_points":
            se = SceneEpisodes(sdir, cfg)
            for k in se.image_ids():
                eps += se.build(k, rng, image_dir=out / "images" / split, image_rel=Path("images") / split)
        else:
            sub = f"{split}_floor_map"
            eps = SceneMultiEpisodes(sdir, cfg).build(rng, image_dir=out / "images" / sub, image_rel=Path("images") / sub)
        for ep in eps:
            ep["split"], ep["ood_variant"] = split, var
        tag = "" if a.task == "floor_points" else "_floor_map"
        blog.setdefault(key, {})[f"episodes{tag}_s"] = time.time() - t
        blog[key][f"n_episodes{tag}"] = len(eps)
        episodes.setdefault(split, []).extend(eps)
        print(f"{split:9s} {var or '':12s} seed {seed}: {len(eps)} episodes, render {blog[key].get('render_s', float('nan')):.1f} s",
              flush=True)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(json.dumps(blog, indent=1))
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    for split, eps in episodes.items():
        name = split if a.task == "floor_points" else f"{split}_floor_map"
        with open(out / "episodes" / f"{name}.jsonl", "w") as f:
            for ep in eps:
                f.write(json.dumps(ep) + "\n")
        print(split, len(eps), "episodes")


if __name__ == "__main__":
    main()
