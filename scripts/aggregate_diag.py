"""Aggregate results/diag/*.json into the Milestone 2 and 3 tables (markdown)."""
import json
import sys
from pathlib import Path

import numpy as np

d = Path(sys.argv[1] if len(sys.argv) > 1 else "results/diag")
scenes = sorted({p.name.split("_gt")[0] for p in d.glob("*_gt.json")})
gt = {s: json.loads((d / f"{s}_gt.json").read_text()) for s in scenes}
l0 = {s: json.loads((d / f"{s}_l0.json").read_text()) for s in scenes if (d / f"{s}_l0.json").exists()}
out = []

# ---- M2 decomposition (current method = carving, GT poses)
out.append("### M2: IoU decomposition for the current masks-only method (carving), GT poses\n")
out.append("| scene | unobserved free floor (m^2 / % of free floor) | edge-observed frac (mean / min) | IoU current | IoU (a) removed | IoU flat boxes (a)+(b) removed | loss (a) | loss (b) | remainder |")
out.append("|---|---|---|---|---|---|---|---|---|")
acc = []
for s in scenes:
    r, o = gt[s]["rows"], gt[s]["observability"]
    cur, a_rm, flat = r["carving"]["raster_iou"], r["carving + unobservable->free"]["raster_iou"], r["flat: carving"]["raster_iou"]
    la, lb, rem = a_rm - cur, flat - a_rm, 1 - flat
    acc.append((cur, a_rm, flat, la, lb, rem))
    out.append(f"| {s} | {o['unobserved_free_area_m2']:.2f} / {100 * o['unobserved_fraction_of_free_floor']:.2f}% | "
               f"{o['edge_observed_frac_mean']:.3f} / {o['edge_observed_frac_min']:.3f} | {cur:.4f} | {a_rm:.4f} | {flat:.4f} | "
               f"{la:+.4f} | {lb:+.4f} | {rem:.4f} |")
m = np.mean(acc, 0)
out.append(f"| **mean** | | | {m[0]:.4f} | {m[1]:.4f} | {m[2]:.4f} | {m[3]:+.4f} | {m[4]:+.4f} | {m[5]:.4f} |")

out.append("\n### M2: height parallax for naive mask projection (majority vote), GT poses\n")
out.append("| scene | IoU real boxes | IoU flat boxes | loss from height (b) |")
out.append("|---|---|---|---|")
acc = []
for s in scenes:
    r = gt[s]["rows"]
    a, b = r["majority"]["raster_iou"], r["flat: majority"]["raster_iou"]
    acc.append((a, b, b - a))
    out.append(f"| {s} | {a:.4f} | {b:.4f} | {b - a:+.4f} |")
m = np.mean(acc, 0)
out.append(f"| **mean** | {m[0]:.4f} | {m[1]:.4f} | {m[2]:+.4f} |")

# ---- M3 comparison
cols = [("raster_iou", "IoU", "{:.4f}"), ("iou_known", "IoU observable", "{:.4f}"), ("f1@0.5", "F1@0.5", "{:.3f}"),
        ("center_err_cm", "centre cm", "{:.2f}"), ("size_err_cm", "size cm", "{:.2f}"), ("yaw_err_deg", "yaw deg", "{:.2f}")]
for tag, data in (("GT poses", gt), ("baseline level-0 poses", l0)):
    out.append(f"\n### M3: methods, {tag} (mean over {len(data)} scenes)\n")
    out.append("| method | " + " | ".join(c[1] for c in cols) + " |")
    out.append("|---|" + "---|" * len(cols))
    for meth in ("carving", "majority", "contact", "combined"):
        vals = [[data[s]["rows"][meth][c[0]] for s in data] for c in cols]
        out.append(f"| {meth} | " + " | ".join(c[2].format(np.nanmean(v)) for c, v in zip(cols, vals)) + " |")
    out.append("\nper scene IoU: " + "; ".join(
        f"{s}: " + ", ".join(f"{meth} {data[s]['rows'][meth]['raster_iou']:.3f}" for meth in ("carving", "contact", "combined"))
        for s in data))
txt = "\n".join(out)
print(txt)
(d / "tables.md").write_text(txt + "\n")
