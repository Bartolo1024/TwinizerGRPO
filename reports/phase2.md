# FisheyeTwin — Phase 2 report

Every number below was produced by a command in this repository (named next to each table).
Scenes `data/scene_0000..0004` are the Phase 1 benchmark scenes (default config, 100 images each).

## M1 — OpenCV package

`opencv-python-headless` 5.1.0 provides `cv2.aruco.ArucoDetector`, SIFT, `USAC_MAGSAC`,
`SOLVEPNP_IPPE/IPPE_SQUARE/SQPNP`, `solvePnPRefineLM` and `cv2.fisheye`; the dependency was
switched from `opencv-contrib-python-headless` to `opencv-python-headless>=4.7`. All tests passed
after the switch.

## M2 — Why is the masks-only floor plan capped at ~0.885 IoU?

Experiments (`scripts/diagnose_floorplan.py <scene> --flat <flat scene>`, aggregated by `scripts/aggregate_diag.py`):

1. **Observable-floor map** (`gt/observability.py`): for every 2 cm floor cell, the number of
   cameras that see it, by exact ray casting against the box prisms (segment camera -> cell,
   fisheye FOV respected). A mask-based count is used as a pre-filter; validated against the exact
   count (`scripts/validate_observability.py`): the eroded mask count never claims a cell that is
   geometrically hidden (0 false positives in all strata) but misses some cells within 10 cm of
   footprints, hence exact casting. Saved as `gt/observable_floor.png` + `.json`, visualised in
   `results/diag/<scene>_observability.png`.
   A footprint itself is always hidden under its box, so its "observable fraction" is 0 by
   construction; what matters is whether the free floor *around* it is seen. Reported per box as
   `edge_observed_frac` (fraction of a 6 cm ring around the footprint seen by >= 1 camera).
2. **Flattened-box scenes** `data/diag/scene_000X_flat`: identical specs with every box 1 cm tall
   (labels + depth only, ~6 s each). Removes height parallax and almost all occlusion.
3. **Floor-contact pixels** (`solvers/floorplan_fit.py:contact_points`): box/floor pixel pairs at
   the *base* of a box face, kept when the image direction of "up" at the floor point points
   into the box (cos >= 0.5) and the two rays hit the floor within 4 cm. On scene_0000: 41 182
   points, 0 % farther than 10 cm from a true footprint edge (99th percentile 4 cm).
4. **Attribution.** (a) unobserved floor: rerun with every cell that no camera can see forced to
   free (`unobservable -> free`); (b) height parallax: the flat scene with the same method.

### M2: IoU decomposition for the current masks-only method (carving), GT poses

| scene | unobserved free floor (m^2 / % of free floor) | edge-observed frac (mean / min) | IoU current | IoU (a) removed | IoU flat boxes (a)+(b) removed | loss (a) | loss (b) | remainder |
|---|---|---|---|---|---|---|---|---|
| scene_0000 | 2.70 / 1.04% | 0.916 / 0.652 | 0.8831 | 0.9541 | 0.9482 | +0.0709 | -0.0059 | 0.0518 |
| scene_0001 | 2.57 / 1.23% | 0.905 / 0.648 | 0.8984 | 0.9551 | 0.9516 | +0.0567 | -0.0035 | 0.0484 |
| scene_0002 | 2.35 / 1.05% | 0.923 / 0.677 | 0.9076 | 0.9532 | 0.9555 | +0.0455 | +0.0024 | 0.0445 |
| scene_0003 | 1.26 / 0.58% | 0.938 / 0.724 | 0.9263 | 0.9540 | 0.9601 | +0.0277 | +0.0062 | 0.0399 |
| scene_0004 | 1.26 / 0.52% | 0.942 / 0.650 | 0.9156 | 0.9480 | 0.9535 | +0.0324 | +0.0055 | 0.0465 |
| **mean** | | | 0.9062 | 0.9529 | 0.9538 | +0.0467 | +0.0009 | 0.0462 |

### M2: height parallax for naive mask projection (majority vote), GT poses

| scene | IoU real boxes | IoU flat boxes | loss from height (b) |
|---|---|---|---|
| scene_0000 | 0.2978 | 0.8986 | +0.6008 |
| scene_0001 | 0.2064 | 0.8994 | +0.6930 |
| scene_0002 | 0.2317 | 0.9093 | +0.6776 |
| scene_0003 | 0.1952 | 0.9195 | +0.7243 |
| scene_0004 | 0.2182 | 0.8989 | +0.6807 |
| **mean** | 0.2299 | 0.9051 | +0.6753 |


(`IoU (a) removed` = current method with unobservable cells forced free; `IoU flat` = same method
on the flattened scene; loss (a) = (a)-removed minus current, loss (b) = flat minus (a)-removed,
remainder = 1 - flat.)

**Findings.**
* For the carving method the gap to 1.0 is **about half unobserved floor (a): +0.047 IoU** and **half
  discretisation / mask-boundary effects (remainder 0.046)**; **height parallax (b) contributes
  ~0 (+0.001)**, because carving only uses *floor* pixels, which have no parallax. Unobserved free
  floor is only 0.5-1.2 % of the free floor, but it sits exactly against footprint sides
  (edge-observed fraction min 0.65 per scene), so it inflates footprints.
* Parallax is the dominant error for methods that project *box* pixels through H: naive majority
  projection loses 0.675 IoU to height (0.230 real vs 0.905 flat).
* The remainder (~0.04-0.05) is a resolution effect of carving: a footprint side is placed where
  the last free cell is, i.e. biased outward by up to one cell plus the 1 px floor erosion. The
  contact-edge method does not have this bias (sides = median of edge points).

## M3 — Floor-plan methods

`carving` (Phase 1), `majority` (naive projection, diagnostic), `contact` (contact edges only),
`combined` (carving finds boxes, contact edges place sides). Same 5 scenes; GT poses use pure
carving settings (2 cm), level-0 poses the baseline's tolerant settings (4 cm grid, free if >= max(2, 15 %)).

### M3: methods, GT poses (mean over 5 scenes)

| method | IoU | IoU observable | F1@0.5 | centre cm | size cm | yaw deg |
|---|---|---|---|---|---|---|
| carving | 0.9062 | 0.9395 | 1.000 | 3.09 | 5.96 | 0.77 |
| majority | 0.2299 | 0.2333 | 0.068 | 18.79 | 36.52 | 4.55 |
| contact | 0.8724 | 0.8731 | 0.914 | 2.26 | 2.49 | 0.26 |
| combined | 0.9554 | 0.9592 | 0.993 | 2.16 | 2.33 | 0.26 |

per scene IoU: scene_0000: carving 0.883, contact 0.964, combined 0.959; scene_0001: carving 0.898, contact 0.825, combined 0.954; scene_0002: carving 0.908, contact 0.885, combined 0.928; scene_0003: carving 0.926, contact 0.767, combined 0.967; scene_0004: carving 0.916, contact 0.921, combined 0.969

### M3: methods, baseline level-0 poses (mean over 5 scenes)

| method | IoU | IoU observable | F1@0.5 | centre cm | size cm | yaw deg |
|---|---|---|---|---|---|---|
| carving | 0.7697 | 0.7959 | 0.932 | 10.50 | 13.81 | 1.55 |
| majority | 0.2407 | 0.2437 | 0.096 | 23.16 | 37.52 | 3.02 |
| contact | 0.6518 | 0.6529 | 0.780 | 5.76 | 6.05 | 0.39 |
| combined | 0.8724 | 0.8780 | 0.934 | 5.06 | 5.96 | 0.40 |

per scene IoU: scene_0000: carving 0.789, contact 0.781, combined 0.930; scene_0001: carving 0.744, contact 0.663, combined 0.873; scene_0002: carving 0.756, contact 0.684, combined 0.809; scene_0003: carving 0.784, contact 0.613, combined 0.896; scene_0004: carving 0.775, contact 0.518, combined 0.854

`combined` is best on average with both pose sources (+0.049 IoU over carving with GT poses,
+0.103 with level-0 poses) and has 2-4x smaller centre/size/yaw errors. Contact-only has the best
box geometry but loses boxes (F1 0.91 / 0.78) whose bases are rarely seen. `combined` is now the
baseline default (`baseline.floorplan_method: combined`). Baseline benchmark, 5-scene means
(`scripts/benchmark.py`, `results/benchmark.md` vs `results/benchmark_phase1.md`):

| solver | floor-plan method | combined reward | floor-plan reward | IoU | F1@0.5 | centre err cm | yaw err deg |
|---|---|---|---|---|---|---|---|
| baseline L0 | carving (Phase 1) | 0.776 | 0.835 | 0.774 | 0.925 | 10.21 | 1.60 |
| baseline L0 | combined | 0.804 | 0.897 | 0.872 | 0.934 | 5.06 | 0.40 |
| baseline L1 | carving (Phase 1) | 0.684 | 0.751 | 0.692 | 0.839 | 11.22 | 1.60 |
| baseline L1 | combined | 0.714 | 0.817 | 0.780 | 0.871 | 7.15 | 0.41 |

## M4 — Observability-aware floor-plan reward

`rewards.floorplan_iou_variant: raw | observable | normalized` (default `raw`); all variants are
always in the metrics (`raster_iou`, `observable_iou`, `normalized_iou`,
`normalized_observable_iou`, `reference_masks_oracle_iou`, `unknown_fraction`). Unknown cells =
free floor no camera sees (0.35-0.79 % of the evaluation raster, scenes 0-4). The normalizer is the masks-only
oracle (`combined`, GT poses + GT masks); its raw IoU on scenes 0-4: 0.959, 0.955, 0.928, 0.967, 0.969
(cached in `gt/floorplan_reference.json`).

Degenerate answers, reward = 0.6 IoU_variant + 0.4 F1, mean over the 5 scenes
(`python scripts/degenerate_floorplans.py data/scene_000{0..4}`):

| answer | boxes (mean) | reward, raw IoU | reward, observable IoU | reward, normalized IoU |
|---|---|---|---|---|
| masks-only oracle (reference) | 26.2 | 0.970 | 0.973 | 0.997 |
| empty plan | 0.0 | 0.000 | 0.000 | 0.000 |
| one giant box = room | 1.0 | 0.100 | 0.101 | 0.105 |
| grid of 1 m boxes | 70.6 | 0.068 | 0.069 | 0.071 |
| boxes filling unobservable area only | 10.4 | 0.018 | 0.018 | 0.018 |
| oracle + boxes filling unobservable area | 36.6 | 0.871 | 0.894 | 0.896 |
No variant can be gamed by the tested degenerate answers (all < 0.11). Hiding boxes in the
unobservable area alone scores 0.018. Adding them to a good answer costs 0.08-0.10 under every
variant: the unknown-only boxes are axis-aligned bounding rectangles of unknown regions that also
cover observed free floor, and each is an unmatched prediction for F1. The `observable` variant
removes the penalty only for the part of a prediction that lies in truly unknown cells.
Tests: `tests/test_floorplan_phase2.py::test_reward_variants_and_degenerates`.

## M5 — Single-image "floor points" task

* **Frame.** The spec's frame (+X = optical axis projected on the floor) is ill-conditioned near
  nadir: for a camera 0.5 deg from nadir the axis flips by 180 deg when the tilt direction changes
  (`tests/test_vlm.py::test_image_up_frame_continuous_at_nadir`), and 5 % of the cameras in
  scenes 0-4 are within 2 deg of nadir (median 12.8 deg, max 25.5 deg). **Default frame is therefore
  `image_up`**: +X = floor projection of the image's up direction, +Y left, origin below the
  camera; pose = signed `tilt_deg` (towards image top) and `roll_deg` (towards image left). The
  spec's frame is available as `vlm.frame: forward` (cameras closer than 5 deg to nadir are then
  skipped). Both frames are tested (round trips, frame axes, H equality with the world H to 1e-8 m).
* **Episodes** (`vlm/episodes.py`): rectified 640x640, 120 deg image; 4 points on visible floor, each
  >= 19 px from any non-floor pixel (disc radius 11 px + 2 px rim + 6 px clearance), within 10 m of
  the camera foot point, pairwise >= 110 px, no point within 35 px of a line through two others,
  one per image quadrant when possible (95 % of episodes on scene_0000), random id order. Yellow
  discs with black rim and black digit. Evaluation pixels: 20 px grid on visible floor within 10 m.
* **Modes.** `points` -> exact normalised 4-point DLT; `pose` -> H from tilt, roll, the given height
  and K_rect.
* **Parser** (`vlm/parser.py`): optional single leading `<think>...</think>`; the last top-level JSON
  object in the rest is graded; exact keys, finite numbers, ids 1-4 once each, angle ranges.
* **Reward** (`vlm/reward.py`): `exp(-mean floor error / 0.25 m)` over the evaluation pixels (per
  pixel capped at 10 m; pixels mapped beyond the predicted horizon get the cap); 0 for format
  failures and degenerate answers (repeated points within 1 cm, 3 collinear within 1 cm, singular
  H, mirrored/folded H). Also per-point errors and success@10/25/50 cm (= all four points within).
* **Checks on scene_0000** (60 episodes, 20 cameras x 3): GT answers reward 1.000 in both modes;
  nadir answer (tilt = roll = 0) reward 0.044, mean error 1.61 m, success@25 cm 0.000,
  success@50 cm 0.100.
* Tests: `tests/test_vlm.py` (frames, point selection, H recovery in both modes and their
  equivalence, parser, degenerate answers incl. nadir and repeated points, rendered-scene episodes).

## M6 — Dataset (partial: verl export pending)

Built with `python scripts/build_vlm_dataset.py` (`configs/vlm_dataset.yaml`); schema in the README.

| split | scenes | episodes | notes |
|---|---|---|---|
| train | 50 (seeds 10000-10049) | 3000 | default scene distribution |
| val | 6 (20000-20005) | 360 | same distribution |
| test_id | 6 (30000-30005) | 360 | same distribution |
| test_ood | 10 (40000-40401) | 600 | 2 scenes each: fov200, high_camera, new_floor, lighting, layout |

Render budget: 72 scenes x 20 images (one frame per camera, labels + beauty, no depth),
20.5 s mean per scene, 24.6 min of render time; the train+val+test_id run took 22.0 min wall
(`results/vlm_build_main.log`, `data/vlm/build_log.json`). Disk: 664 MB scenes, 1.8 GB images.
Each OOD variant was checked visually (contact sheet of one episode per variant).

**Not done:** the verl-format export (Parquet) and the verl reward entry point. The spec asks to
match the format and reward signature of the *installed* verl version; verl (and pyarrow) are not
installed, and installing them needs the user's approval (heavy dependencies).

## M7 — Zero-shot benchmark (reference rows only)

**Not done:** the Qwen2.5-VL runs (vLLM, torch and model weights are not installed; pending
approval). Reference rows, `python scripts/vlm_benchmark.py --splits val test_id test_ood`
(`results/vlm_bench/results.json`). Deterministic answers, so pass@k = success rate for every k:

| split | row | mean reward (pose / points) | success@10cm | success@25cm | success@50cm |
|---|---|---|---|---|---|
| val | nadir | 0.085 / 0.084 | 0.033 | 0.058 | 0.128 |
| val | mean_pose | 0.084 / 0.084 | 0.031 | 0.072 | 0.119 |
| val | classical | 0.671 / 0.665 | 0.447 | 0.769 | 0.919 |
| val | classical marker detection rate | 0.967 | | | |
| test_id | nadir | 0.098 / 0.098 | 0.031 | 0.058 | 0.139 |
| test_id | mean_pose | 0.092 / 0.091 | 0.028 | 0.061 | 0.144 |
| test_id | classical | 0.517 / 0.511 | 0.258 | 0.572 | 0.803 |
| test_id | classical marker detection rate | 0.881 | | | |
| test_ood | nadir | 0.075 / 0.075 | 0.020 | 0.058 | 0.122 |
| test_ood | mean_pose | 0.076 / 0.075 | 0.020 | 0.063 | 0.123 |
| test_ood | classical | 0.522 / 0.517 | 0.305 | 0.572 | 0.777 |
| test_ood | classical marker detection rate | 0.930 | | | |

Breakdown, test_ood / pose:

| bin | value | n | nadir success@25cm | classical success@25cm |
|---|---|---|---|---|
| tilt | 0-5 | 114 | 0.307 | 0.605 |
| tilt | 15+ | 219 | 0.000 | 0.575 |
| tilt | 5-15 | 267 | 0.000 | 0.554 |
| height | 3.5-5 | 210 | 0.071 | 0.790 |
| height | <3.5 | 138 | 0.087 | 0.754 |
| height | >=5 | 252 | 0.032 | 0.290 |
| texture | checker | 60 | 0.100 | 0.517 |
| texture | patterned | 180 | 0.067 | 0.711 |
| texture | plain | 300 | 0.047 | 0.567 |
| texture | tiled | 60 | 0.050 | 0.233 |
| structure | markers | 480 | 0.054 | 0.621 |
| structure | markers+grid | 120 | 0.075 | 0.375 |
| clutter | high | 213 | 0.070 | 0.695 |
| clutter | low | 111 | 0.054 | 0.495 |
| clutter | mid | 276 | 0.051 | 0.507 |

* The mean-pose prior from train (tilt -0.51 deg, roll -0.02 deg) is the nadir answer in the
  `image_up` frame (signed tilts are symmetric), so both rows score ~0.08 reward and succeed
  only for near-nadir cameras (success@25cm 0.31 in the 0-5 deg bin, 0 above 5 deg).
* The classical marker method is a strong single-image reference (success@25cm 0.57-0.77) but
  degrades with camera height (0.29 at >= 5 m: markers are small) and on tiled floors (0.23).
  The identical nadir success rates on the three splits (21/360, 21/360, 35/600) were checked:
  the splits contain different cameras (16, 18, 26 cameras within 3 deg of nadir); it is a coincidence.

Example episodes with GT overlay: `reports/vlm_examples/*.jpg`.

## M5b — Multi-image "floor map" (stitching) task (added on request)

The user redefined the goal as *stitched images*: several overlapping images mapped into one
shared floor map. Implemented as described in the README section "Multi-image VLM task"
(`vlm/multi.py`, prompts in `vlm/prompts.py:build_multi_prompt`, tests `tests/test_vlm_floor_map.py`).

Checks: GT answers reward 1.000 and seam error 0 in both modes; a stack of nadir answers at the
origin: reward 0.067, seam error 5.57 m (scene_20001, 20 episodes); translating+rotating a perfect
map as a whole keeps the seam error < 5 cm but drops the reward below 0.2 (tested); copying one
image's answer to all images and a degenerate image are tested.

Reference rows (`python scripts/vlm_benchmark.py --task floor_map --splits val test_id test_ood`,
`results/vlm_bench/results_floor_map.json`; deterministic, so pass@k = success for every k):

| split | row | episodes | mean reward (pose / points) | median seam err m | success@10 / 25 / 50 cm | images placed |
|---|---|---|---|---|---|---|
| val | nadir_stack | 120 | 0.027 / 0.027 | 6.245 | 0.000 / 0.000 / 0.000 | - |
| val | classical | 120 | 0.547 / 0.546 | 0.099 | 0.067 / 0.358 / 0.617 | 0.868 |
| test_id | nadir_stack | 120 | 0.042 / 0.042 | 6.086 | 0.000 / 0.000 / 0.000 | - |
| test_id | classical | 120 | 0.430 / 0.426 | 0.159 | 0.058 / 0.283 / 0.492 | 0.795 |
| test_ood | nadir_stack | 195 | 0.027 / 0.027 | 6.295 | 0.000 / 0.000 / 0.000 | - |
| test_ood | classical | 195 | 0.448 / 0.445 | 0.133 | 0.077 / 0.323 / 0.513 | 0.888 |

Classical row by OOD variant (pose mode):

| OOD variant | episodes | classical reward | success@25cm | median seam err m |
|---|---|---|---|---|
| fov200 | 40 | 0.540 | 0.375 | 0.127 |
| high_camera | 35 | 0.247 | 0.114 | 0.178 |
| layout | 40 | 0.419 | 0.300 | 0.185 |
| lighting | 40 | 0.606 | 0.625 | 0.068 |
| new_floor | 40 | 0.400 | 0.175 | 0.678 |

* The classical placement's minimum-inlier count (8) was chosen on 60 val episodes (scenes
  20001-20003): 12 -> reward 0.477 / 68 % placed, 8 -> 0.571 / 84 %, 6 -> 0.587 / 86 %.
* Classical failures: unplaced images (no SIFT links across large viewpoint changes; they are put
  at the origin), high cameras (small markers -> poor tilt) and the new floors (seam error 0.68 m:
  probably because the checkerboard repeats and dark asphalt has little texture, so feature matches alias or are missing; not verified per variant).
* 5 of 200 test_ood groups could not be formed (no overlapping image set) and were skipped.
