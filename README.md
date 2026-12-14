# TwinizerGRPO

Can a small vision-language model learn **metric floor geometry from ceiling cameras**? This project builds a
synthetic "digital twin" of a warehouse (Blender, multi-camera **fisheye** rigs, exact ground truth) and uses it
to train and evaluate VLMs (Qwen3.5-0.8B / 2B) with **supervised fine-tuning** on ground-truth reasoning traces
and **reinforcement learning (GRPO)** on a verifiable geometric reward.

## Aim

1. **Environment.** Procedurally generated warehouses rendered by many overlapping ceiling fisheye cameras, with
   exact ground truth for every camera (pose, image-to-floor homography, floor plan, visibility) and reward
   functions for two tasks: floor homography (Task A) and floor plan (Task B).
2. **VLM tasks with a verifiable reward.** From a single rectified camera image, estimate where four marked points
   lie on the floor in metres, or the camera orientation (tilt/roll), which fixes that mapping. The reward is
   `exp(-mean floor error / 0.25 m)`, computed exactly from ground truth. A multi-image variant stitches several
   cameras into one floor map.
3. **Learning.** Compare SFT on traces generated from ground truth against GRPO with the same reward, starting
   from the base model and from the SFT model, against a classical marker-based baseline.

| rendering pipeline: fisheye render, rectified pinhole view, model input with numbered floor points |
|:--:|
| ![pipeline](reports/vlm_examples/pipeline_scene_20001_cam_012.jpg) |

| multi-image task: three overlapping cameras stitched into one floor map (ground truth vs classical) |
|:--:|
| ![floor map](reports/vlm_floor_map_examples/scene_20003_g00.jpg) |

| the visual cue the model has to learn: vertical edges (magenta) converge on the nadir point (red cross) |
|:--:|
| ![nadir cue](reports/sft/nadir_cue_check.jpg) |

## Results so far (pose mode, Qwen3.5-0.8B, validation split)

![SFT progress](reports/sft2/progress.png)

Each run fine-tunes LoRA adapters on traces that state the nadir pixel and convert it to tilt/roll
(`fisheyetwin/vlm/traces.py`, `scripts/sft_train.py`); scores use 4 samples + 1 greedy answer per episode
(`scripts/sft_score.py`).

| run | mean reward | greedy reward | pass@1 within 25 cm | median nadir error (greedy) | median tilt / roll error |
|---|---|---|---|---|---|
| base model | 0.000 | 0.000 | 0.000 | n/a | n/a |
| SFT, vision tower frozen | 0.102 | 0.190 | 0.047 | 16.5 px | 2.7 deg / 2.7 deg |
| SFT + vision LoRA | 0.247 | 0.326 | 0.168 | 8.9 px | 1.5 deg / 1.5 deg |
| SFT + full vision fine-tune | 0.191 | 0.250 | 0.119 | 11.9 px | 2.3 deg / 1.9 deg |
| **SFT + vision LoRA, 2x data, flip augmentation, 2 epochs** | **0.522** | **0.582** | **0.549** | **3.5 px** | **0.64 deg / 0.53 deg** |
| classical (markers), reference | 0.671 | n/a | 0.769 | n/a | 0.4 deg / 0.3 deg |

Findings: the reasoning arithmetic is learned almost exactly from the first run; the bottleneck is *perception*
(locating the nadir point), which improves when the vision tower is trained and when there are more distinct
images. The best run generalises: on training images it reaches mean reward 0.560 (nadir error 2.6 px)
against 0.522 (3.5 px) on unseen scenes.

**GRPO (in progress).** `scripts/grpo_train.py` (TRL `GRPOTrainer`, vLLM colocated generation, same prompt,
reward and LoRA modules as SFT). Training reward over the first ~200 of 300 steps:
from the base model it learns the answer format (3% to ~90% parseable answers) but accuracy stays low
(reward ~0.07); from the best SFT model it rises from 0.53 to 0.58 by step 100 and then declines (0.43 at step
~200) with a constant learning rate of 2e-5 and no KL term. Validation results will be added here.

## Repository layout

```
fisheyetwin/
  geometry/   conventions.py (frames + Blender<->OpenCV), cameras.py (equidistant fisheye, pinhole),
              rectify.py, homography.py, shapes.py
  scene/      sampler.py (procedural scene spec), generate.py (sample -> render -> GT -> manifest)
  render/     blender.py (subprocess wrapper), calibration.py (sphere projection check)
  gt/         compute.py (cameras / homographies / floor plan / debug overlays), floorplan.py (rasters)
  tasks/      schema.py (solver output JSON schema), inputs.py (what a solver may read, per level)
  rewards/    context.py (pre-processed GT), rewards.py (format / homography / floor plan / combined)
  solvers/    oracle.py, baseline.py, base.py, floorplan_fit.py (carving, contact edges, rectangle fitting),
              floorplan_methods.py (carving | majority | contact | combined, shared by baseline/oracle/diagnostics)
  gt/observability.py  observable-floor map (exact ray casting against the box prisms)
  vlm/        single-image "floor points" task: episodes.py, prompts.py, parser.py, reward.py, classical.py,
              traces.py (ground-truth reasoning traces + augmentation for SFT)
  geometry/ccf.py      camera-centric floor frame
  export/     blend.py (review .blend), floorplan_image.py
  exr.py      minimal numpy EXR reader/writer (depth maps)
  cli.py
blender_scripts/  build_scene.py, calib_spheres.py, export_review.py, inspect_review.py (Blender-side only)
configs/default.yaml, configs/vlm_dataset.yaml
scripts/  benchmark.py (multi-image tasks), diagnose_floorplan.py + aggregate_diag.py (floor-plan diagnosis),
          degenerate_floorplans.py, build_vlm_dataset.py, vlm_benchmark.py, vlm_examples.py, validate_observability.py,
          vlm_generate.py, sft_train.py, sft_score.py, grpo_train.py, slurm/run_py.sbatch
tests/
```

## Setup

```bash
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -e ".[dev]"
source .venv/bin/activate
# Blender must be on PATH as `blender` (or set FISHEYETWIN_BLENDER=/path/to/blender)
pytest                    # full suite (renders small scenes; ~2 min with a GPU)
pytest -m "not blender"   # pure-Python tests only
```

Dependencies: numpy, scipy, opencv-python-headless >= 4.7 (ArUco is in the main build since 4.7; verified with 5.1.0: `cv2.aruco.ArucoDetector`, SIFT, USAC_MAGSAC, IPPE/SQPNP), shapely, pyyaml,
jsonschema, pytest. `bpy` is never imported in the main environment; all Blender code is in
`blender_scripts/` and runs via `blender -b --factory-startup -P script.py -- args`.
Developed with Python 3.11.14 and **Blender 5.2.1** (the spec asked for 4.x; the camera API used,
`PANO` + `FISHEYE_EQUIDISTANT` + `fisheye_fov`, is the same and the projection is verified
empirically, see below).

## Commands

```bash
fisheyetwin generate --config configs/default.yaml --seed 0 --out data/scene_0000
fisheyetwin generate --seed 1 --out data/scene_0001 --n-cameras 100 --frames-per-camera 1
fisheyetwin solve --solver oracle   --scene data/scene_0000 --out solutions/s0_oracle.json
fisheyetwin solve --solver baseline --scene data/scene_0000 --out solutions/s0_l0.json --level 0
fisheyetwin solve --solver baseline --scene data/scene_0000 --out solutions/s0_l1.json --level 1
fisheyetwin evaluate --scene data/scene_0000 --solution solutions/s0_l0.json [--json full.json]
fisheyetwin export-blend --scene data/scene_0000 --solution solutions/s0_l0.json --out reviews/s0_l0.blend
fisheyetwin calibrate-check --out calib/ [--fov 200]
python scripts/benchmark.py data/scene_000{0..4} --out results/benchmark.json
```
Every command accepts `--set dotted.key=value` config overrides (YAML values), e.g.
`--set render.samples=64 --set scene.n_boxes=[10,20]`. `solve`, `evaluate` and `export-blend`
use the config stored in the scene's `manifest.json` unless `--config` is given.

## Concepts and conventions

All conventions live in `fisheyetwin/geometry/conventions.py`; everything else goes through it.

* **World**: right-handed, metres, **+Z up**, floor = plane **Z = 0**. A room spans
  `[0, width] x [0, length]` (origin at a corner).
* **Camera frame (OpenCV)**: +X right, +Y down, +Z forward. Extrinsics
  `X_cam = R_world_to_cam @ X_world + t`; camera centre `C = -R^T t`.
* **Blender camera**: +X right, +Y up, looks along -Z. `X_cv = diag(1,-1,-1) X_blender_cam`.
  `blender_matrix_to_cv_extrinsics` / `cv_extrinsics_to_blender_matrix` are the only converters.
* **Pixels**: (u right, v down), centre of the top-left pixel = (0, 0).
* **Fisheye model**: equidistant, `r = f * theta`:
  `u = cx + fx * theta * cos(phi)`, `v = cy + fy * theta * sin(phi)` with theta the angle to the
  optical axis and `phi = atan2(y, x)` (identical to `cv2.fisheye` with zero distortion, but valid
  beyond 90 deg). For Blender's FISHEYE_EQUIDISTANT camera with field of view `fov` on a square
  `W x W` image: **`fx = fy = W / fov`, `cx = cy = W/2 - 0.5`**.
* **Projection check** (`fisheyetwin calibrate-check`, `tests/test_scene_render.py`): 57 small
  emissive spheres at known 3D points (theta up to 85 deg; for fov 200 deg up to 97 deg) are
  rendered by Blender and their intensity centroids compared with the Python projection.
  Acceptance: mean < 0.5 px and max < 1.5 px at 640 x 640 (results below).
* **Labels** (`masks/*.png`, uint16): floor = 0 (ArUco markers count as floor), walls + ceiling = 1,
  box *i* = 2 + i, 65535 = outside the fisheye image circle. Labels and depth come from a separate
  1-sample-per-pixel pass with a 0.01 px box filter whose emission encodes
  (object pass index, ray distance), so every label/depth pixel corresponds to exactly the ray
  through the pixel centre (no anti-aliasing mixtures).
* **Depth** (`depth/*.exr`, float32 channel `Y`): distance along the ray (metres), 0 where invalid.

### Homography definition (Task A)

A fisheye image is **rectified** to a virtual pinhole camera with intrinsics `K_rect`
(default 120 deg horizontal FOV, 640 x 640, square pixels, principal point at the image centre),
having the **same pose** as the fisheye camera (`geometry/rectify.py: rectify_image`).
The floor homography `H` maps homogeneous pixels of the *rectified* image to homogeneous floor
coordinates in world metres:

```
[X, Y, 1]^T ~ H [u, v, 1]^T,      H = (K_rect [r1 r2 t])^-1,   floor = {Z = 0}
```
with r1, r2 the first two columns of `R_world_to_cam`. H is defined up to scale; GT stores it with
unit Frobenius norm and the sign that gives the principal point w > 0. Rewards are invariant to
scale and sign. `K_rect` is stored in `gt/floor_homographies.json` and is part of the task
definition (a solver may use it).

## Outputs of `generate`

```
scene_XXXX/
  scene_spec.json            room, floor texture id, boxes (center xy, size w/l/h, yaw, material),
                             markers (id, size, world corners), lights, cameras/frames with poses
  images/cam_XXX_fYY.png     beauty render (Cycles, 8-bit sRGB/AgX)
  masks/cam_XXX_fYY.png      uint16 instance labels (see above)
  depth/cam_XXX_fYY.exr      ray distance (render.depth: true; needed by the oracle)
  gt/cameras.json            per image: model, fx, fy, cx, cy, fov, distortion, width, height,
                             R_world_to_cam, t, center, blender_matrix_world, convention text
  gt/floor_homographies.json per image H (rectified px -> floor m), K_rect, definition text
  gt/floorplan.json          boxes as oriented rectangles (center, size [w, l], yaw, height, corners),
                             room, raster frame
  gt/floorplan.png           top-down raster, 2 cm/px, north-up (row 0 = max Y), 255 = box
  debug/*_rect_grid.png      rectified image + GT 1 m floor grid (yellow, on floor pixels) + box
                             footprints (red)
  textures/marker_*.png      generated ArUco textures
  scene.blend                the GT scene (packed)
  manifest.json              config, seed, versions, render settings, timings, texture provenance
  logs/                      Blender stdout, camera matrices as set inside Blender
```

Scenes are fully determined by `(config, seed)` (independent RNG streams per component). The
images themselves are deterministic per device (Cycles seed fixed); GPU and CPU renders differ
by sampling noise only.

## Tasks, solver output and rewards

Solver output (validated by `tasks/schema.py`; partial outputs allowed, at least one part required):
```json
{"homographies": {"cam_000_f00": [[...],[...],[...]], "...": "..."},
 "floorplan": {"boxes": [{"center": [x, y], "size": [w, l], "yaw": 0.3, "height": 1.2}]},
 "meta": {}}
```
`height` and `meta` are optional. Unknown top-level keys, non-finite numbers, wrong shapes,
non-positive sizes or malformed image ids make the whole output invalid.

| reward | definition |
|---|---|
| `format_reward` | 1 if the output validates, else 0 (and then every other reward is 0) |
| `homography_reward` | per GT image: rectified grid pixels (every 8 px) that see the floor according to the GT mask are mapped with predicted and GT H; error = mean floor distance (each point capped at 10 m). Image reward `exp(-err/tau)`, `tau = 0.10 m`. Task reward = mean over **all** GT images (missing/singular H -> 0). Also reports mean/median error, success@5/10/25 cm (fraction of images under the threshold, for pass@k), coverage |
| `floorplan_reward` | `0.6 * IoU_variant + 0.4 * F1@IoU0.5` (Hungarian matching on polygon IoU). `rewards.floorplan_iou_variant` picks the IoU (see below); all variants are always reported, plus precision/recall, centre / size / yaw errors of matched boxes (yaw compared mod 90 deg, sizes after axis pairing) |
| `combined_reward` | `(0.1 format + 0.45 homography + 0.45 floorplan)`, weights configurable |

**Floor-plan IoU variants** (metrics keys in brackets):

| variant | definition |
|---|---|
| `raw` (default) [`raster_iou`] | raster IoU (2 cm) over the room + 1 m margin |
| `observable` [`observable_iou`] | IoU restricted to cells whose state is observable: GT footprints, floor seen by >= 1 camera (exact ray casting), everything outside the room. *Unknown* = free floor inside the room that no camera can see; a prediction there is neither right nor wrong |
| `normalized` [`normalized_iou`] | `min(1, raw IoU / raw IoU of the masks-only oracle)`; the masks-only oracle is the `combined` method with GT poses + GT masks (`solvers/oracle.py:masks_only_boxes`), i.e. what is achievable without depth. Also reported: `normalized_observable_iou`, `reference_masks_oracle_iou`, `unknown_fraction` |

The observable-floor map (`gt/observable_floor.{png,json}`) and the masks-only oracle result
(`gt/floorplan_reference.json`) are computed by `generate` and cached; for older scenes they are
computed on first `GTContext.load` (~5 s each).

`rewards.context.GTContext.load(scene, cfg)` pre-processes the GT once (rectified evaluation
pixels, rasters) so that scoring many samples (GRPO groups) is cheap.

**Degenerate answers** (tested in `tests/test_rewards_oracle.py`): identity H, zero H, the same H
for every image, an empty floor plan, one giant box covering the room, a regular grid of boxes —
see the results section.

## Solvers

`solve(scene_dir) -> dict` (`solvers/base.py`); a VLM solver only has to implement that.
Non-oracle solvers read inputs through `tasks/inputs.py:TaskInputs`, which exposes per level only
what is allowed.

* **Oracle** — reads GT cameras, masks and depth (not the GT H or GT floor plan), recomputes
  H = (K_rect [r1 r2 t])^-1 and fits a minimum-area rectangle to the XY of every box's
  depth-unprojected surface points. `--oracle-method carving|contact|combined` instead runs a
  masks-only floor-plan method with GT poses (no depth) — an upper bound for the baseline's
  floor-plan stage; `combined` is the reference for the normalized floor-plan reward.
* **Baseline level 0 (calibrated + markers)** — rectify at 2x, detect ArUco (rectified image and
  raw fisheye, fisheye corners mapped exactly), planar PnP (per-marker IPPE hypotheses scored by
  inliers over all corners, LM refinement), pose -> H. Frames without markers borrow a sibling
  frame's pose.
* **Baseline level 1 (calibrated, no markers, anchor `cam_000_f00` pose known)** — SIFT on
  rectified images (floor pixels only), all-pairs FLANN + MAGSAC homographies, maximum-inlier
  spanning tree from the anchor, chained homographies upgraded to metric poses with the known K,
  then a global sparse least-squares refinement of all poses (symmetric reprojection error, Huber).
* **Floor plan (both levels)** — segmentation **from GT masks (flagged in `meta.uses_gt_masks`)**,
  method `baseline.floorplan_method` (default `combined`, see Phase 2 / M3):
  * `carving`: floor carving through the fisheye masks with the estimated poses (a cell is free if
    >= max(2, 15 %) of its observations see floor; a view seeing a wall there marks it outside the
    room), robust oriented-rectangle fit (dominant edge orientation + cross-section profile cut);
  * `contact`: box/floor *contact edges* only — 4-neighbour box/floor pixel pairs whose image
    "up" direction at the floor point points into the box (the base of a box face, not an
    occlusion edge), both rays hit the floor within 4 cm of each other; their floor points are
    clustered and fitted with rectangles (sides = medians of the points near each side);
  * `combined`: carving finds the boxes, contact points place each side; a side without contact
    support (e.g. never seen at its base) keeps the carved position;
  * `majority`: naive per-view projection of box masks through H + majority vote (diagnostic only).

## Blender review files

`export-blend` opens the GT `scene.blend` and adds collections:
`GT` (original scene; the ceiling is hidden in the viewport), `Reconstruction` (`Pred_Boxes`:
semi-transparent orange extrusions at the predicted or default 1 m height; `Pred_Cameras`: pinhole
frustums from pose(H, K_rect)), `Errors` (tubes GT centre -> matched prediction, green -> red by
centre error up to 0.5 m; red pins = missed GT boxes, magenta = spurious predictions),
`FloorplanOverlays` (GT / prediction / combined floor-plan PNGs as planes on the floor), plus a
`WalkCam` at 1.7 m. A `README_review` text block inside the file and a `<name>_README.md` next to
it explain how to toggle collections and use **View > Navigation > Walk Navigation**
(WASD, mouse look, Tab toggles gravity/fly, E/Q up/down, Shift faster).

## Results

All numbers below come from commands in this repository (RTX 3060, OptiX, Blender 5.2.1,
640 x 640, 48 samples + OptiX denoising). Raw outputs: `results/`.

**M1 — geometry** (`tests/test_geometry.py`, 10 tests): fisheye ray -> pixel -> ray max error
8.9e-16; pixel -> ray -> pixel 1.1e-13 px; floor homography round trip 2.3e-13 m; pose from H
1.3e-13; Blender <-> OpenCV extrinsics 3.6e-15 (1000 random poses).

**M2 — projection check vs Blender** (`fisheyetwin calibrate-check`, 57 spheres, 640 x 640):

| fisheye FOV | theta max | matched | mean err | max err |
|---|---|---|---|---|
| 180 deg | 85 deg | 57/57 | 0.024 px | 0.056 px |
| 200 deg | 85 deg | 57/57 | 0.023 px | 0.064 px |
(the pytest variant for 200 deg goes to theta = 97 deg and also passes).

**M3 — GT consistency** (`gt.compute.check_depth_consistency`, 4-camera dev scene): floor pixels
unprojected with GT depth lie at mean |Z| = 0.12 mm (p99 1.0 mm = marker thickness); GT
homography vs depth: mean 0.09 mm, p99 1.5 mm.

**M4 — oracle and degenerate answers** (10-camera x 2-frame test scene, `tests/test_rewards_oracle.py`):
oracle homography error 0.0 m, raster IoU 0.9999, F1 1.0, combined 1.000.

| degenerate answer | homography reward | floor-plan reward | combined |
|---|---|---|---|
| identity H for every image | 0.000 | 0 | 0.100 |
| zero H | 0.000 | 0 | 0.100 |
| oracle H of image 0 copied to all images | 0.069 | 0 | 0.131 |
| empty floor plan | 0 | 0.000 | 0.100 |
| one giant box = room | 0 | 0.081 | 0.137 |
| regular grid of 1 m boxes | 0 | 0.050 | 0.122 |
(combined includes the 0.1 format weight; a malformed answer gets 0.)

Oracle *carving* (GT poses + GT masks, no depth; diagnostic upper bound for the baseline floor-plan
stage) on scene_0000: raster IoU 0.885, F1 1.0, centre error 4.1 cm, yaw error 0.87 deg — limited by
floor that no camera sees (behind boxes near walls).

**M5 — 5 scenes** (`python scripts/benchmark.py data/scene_000{0..4}`; default config: 20 cameras x
5 frames = 100 images per scene; "H med/mean cm" are over all images, missing images count 10 m;
"sec" = solve time). **Phase 1 numbers, floor plan by `carving`**; the current default (`combined`)
gives baseline L0 combined 0.804, floor-plan IoU 0.872, F1 0.934 and L1 combined 0.714, IoU 0.780
(5-scene means, `results/benchmark.md`; homography numbers unchanged). Phase 1 table
(`results/benchmark_phase1.md`):

| scene | solver | combined | R_hom | H med cm | H mean cm | @5cm | @10cm | @25cm | cover | R_fp | IoU | F1@.5 | ctr cm | yaw deg | sec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scene_0000 | oracle | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.009 | 0.001 | 0.951 |
| scene_0000 | baseline_L0 | 0.816 | 0.720 | 2.093 | 4.530 | 0.780 | 0.870 | 0.990 | 1.000 | 0.871 | 0.801 | 0.977 | 9.836 | 1.487 | 10.270 |
| scene_0000 | baseline_L1 | 0.780 | 0.687 | 2.464 | 55.762 | 0.800 | 0.830 | 0.900 | 0.950 | 0.823 | 0.783 | 0.884 | 7.764 | 1.262 | 52.414 |
| scene_0001 | oracle | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.009 | 0.000 | 1.232 |
| scene_0001 | baseline_L0 | 0.793 | 0.722 | 1.886 | 4.183 | 0.740 | 0.880 | 0.990 | 1.000 | 0.819 | 0.757 | 0.912 | 8.844 | 2.274 | 10.093 |
| scene_0001 | baseline_L1 | 0.724 | 0.623 | 4.825 | 54.428 | 0.500 | 0.910 | 0.950 | 0.950 | 0.763 | 0.687 | 0.877 | 8.905 | 2.108 | 48.145 |
| scene_0002 | oracle | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.007 | 0.000 | 1.163 |
| scene_0002 | baseline_L0 | 0.740 | 0.629 | 2.655 | 7.469 | 0.600 | 0.800 | 0.940 | 1.000 | 0.793 | 0.751 | 0.857 | 12.201 | 1.666 | 10.156 |
| scene_0002 | baseline_L1 | 0.687 | 0.526 | 6.191 | 104.989 | 0.300 | 0.900 | 0.900 | 0.900 | 0.778 | 0.715 | 0.873 | 14.809 | 1.358 | 73.238 |
| scene_0003 | oracle | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.006 | 0.000 | 1.191 |
| scene_0003 | baseline_L0 | 0.792 | 0.693 | 2.020 | 5.066 | 0.690 | 0.830 | 0.970 | 1.000 | 0.846 | 0.788 | 0.933 | 12.095 | 1.426 | 10.039 |
| scene_0003 | baseline_L1 | 0.767 | 0.650 | 4.468 | 4.619 | 0.600 | 0.950 | 1.000 | 1.000 | 0.832 | 0.765 | 0.933 | 13.886 | 1.659 | 62.090 |
| scene_0004 | oracle | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.006 | 0.000 | 1.028 |
| scene_0004 | baseline_L0 | 0.737 | 0.572 | 4.194 | 8.065 | 0.560 | 0.740 | 0.950 | 1.000 | 0.844 | 0.776 | 0.947 | 8.091 | 1.125 | 10.136 |
| scene_0004 | baseline_L1 | 0.464 | 0.250 | 19.742 | 455.026 | 0.100 | 0.400 | 0.550 | 0.550 | 0.558 | 0.510 | 0.630 | 10.758 | 1.626 | 17.440 |
| **mean** | **baseline_L0** | 0.776 | 0.667 | 2.570 | 5.862 | 0.674 | 0.824 | 0.968 | 1.000 | 0.835 | 0.774 | 0.925 | 10.213 | 1.596 | 10.139 |
| **mean** | **baseline_L1** | 0.684 | 0.547 | 7.538 | 134.965 | 0.460 | 0.798 | 0.860 | 0.870 | 0.751 | 0.692 | 0.839 | 11.224 | 1.603 | 50.665 |
| **mean** | **oracle** | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.007 | 0.000 | 1.113 |

Level 1 per-scene coverage: 95, 95, 90, 100, 55 %. Unreached images are cameras whose views share
too few SIFT inliers (>= 30) with the rest of the graph — typically low (2.5-3 m), strongly tilted
cameras. The anchor (cam_000_f00) pose is given, so errors grow with graph distance from it.

**M7 — full run** (`data/scene_0100`, seed 100, 100 images, 15.5 x 17.6 m room, 5 boxes, 24 markers):
render 97.8 s in Blender (beauty 94.6 s, labels+depth 2.4 s), GT 6.5 s, `generate` total 107 s wall.

| solver | combined | homography reward | median err | success@5/10/25 cm | coverage | floor-plan reward | IoU | F1 | solve time |
|---|---|---|---|---|---|---|---|---|---|
| oracle | 1.000 | 1.000 | 0.0 cm | 1.00 / 1.00 / 1.00 | 1.00 | 0.9999 | 0.9999 | 1.00 | 0.6 s |
| baseline L0 | 0.904 | 0.842 | 0.97 cm | 0.91 / 0.96 / 1.00 | 1.00 | 0.945 | 0.908 | 1.00 | 10.5 s |
| baseline L1 | 0.860 | 0.749 | 2.29 cm | 0.90 / 0.95 / 0.95 | 0.95 | 0.940 | 0.901 | 1.00 | 104 s |

(seed 100 happened to sample only 5 boxes, so this scene is easier than the 5-scene benchmark.)
Outputs: `data/scene_0100/`, `solutions/scene_0100_{oracle,baseline_L0,baseline_L1}.json`,
`results/full_run/eval_*.{txt,json}`, `reviews/scene_0100_{oracle,baseline_L0,baseline_L1}.blend`
(+ `_README.md`, `_assets/`).


## Single-image VLM task: "floor points" (Phase 2)

One episode = one rectified 640x640, 120 deg image (the Task A virtual pinhole, same pose as the
fisheye camera) with 4 numbered yellow discs on visible floor. The prompt (`vlm/prompts.py`) gives
the camera height, the horizontal FOV and the frame definition.

**Camera-centric floor frame (CCF, `geometry/ccf.py`)**, metres, Z up, origin = floor point below
the camera centre. `vlm.frame`:
* `image_up` (default): +X = floor projection of the image's up direction, +Y = left of +X
  (towards the image's left edge). Pose: `tilt_deg` = optical-axis tilt from straight down towards
  +X (image top), `roll_deg` = tilt towards +Y (image left); `R_cam_to_ccf = M0 Rx(tilt) Ry(-roll)`.
  Continuous through nadir.
* `forward` (the original spec): +X = optical axis projected on the floor; `tilt_deg` >= 0 from
  straight down, `roll_deg` = rotation about the optical axis. Undefined at nadir, so cameras
  closer than `vlm.min_tilt_forward_deg` (5 deg) are skipped.

In both, H (rectified pixel -> CCF floor) = `(K_rect [r1 r2 t])^-1` with t = -R (0, 0, h).

**Answer formats** (`vlm.parser`): an optional leading `<think>...</think>`, then text; the last
top-level JSON object is graded and must match exactly:
```json
{"points": [{"id": 1, "x": 1.2, "y": -0.4}, {"id": 2, "x": ..., "y": ...}, {"id": 3, ...}, {"id": 4, ...}]}
{"tilt_deg": 12.5, "roll_deg": -3.0}
```
`points` -> H by exact 4-point DLT; `pose` -> H from (tilt, roll, given height, K_rect).

**Reward** (`vlm/reward.py`): `exp(-mean floor error / vlm.tau)` (tau 0.25 m) over evaluation pixels
(20 px grid on visible floor within 10 m of the foot point, per-pixel cap 10 m, pixels beyond the
predicted horizon get the cap). 0 for a format failure or a degenerate answer (points within 1 cm,
3 collinear within 1 cm, singular H, mirrored/folded H). Also: per-point errors and
`success@{10,25,50}cm` (all four points within the threshold).

**Episode JSONL** (`data/vlm/episodes/<split>.jsonl`, one object per line):

| key | content |
|---|---|
| `episode_id`, `scene`, `scene_seed`, `image_id`, `split`, `ood_variant` | identifiers (`ood_variant` null outside test_ood) |
| `image` | path relative to the dataset root, `images/<split>/<episode_id>.png` (markers drawn) |
| `frame`, `camera_height`, `hfov_deg`, `image_size`, `K_rect` | given in the prompt / needed for H |
| `points_px` | 4 x [u, v] marker centres, in id order 1..4 |
| `gt.points_ccf`, `gt.tilt_deg`, `gt.roll_deg`, `gt.H`, `gt.eval_px` | ground truth (eval_px = integer pixel grid used by the reward) |
| `difficulty` | bins: `tilt` (0-5 / 5-15 / 15+ deg from nadir), `height` (<3.5 / 3.5-5 / >=5 m), `texture` (plain / tiled / patterned / checker), `structure` (markers / grid / markers+grid / none), `clutter` (box pixel fraction <0.10 / <0.25 / more), `one_per_quadrant` |
| `difficulty_values` | the raw values behind the bins (`tilt_total_deg`, `height_m`, `floor_texture`, `markers_visible`, `box_pixel_frac`, ...) |

**Dataset** (`python scripts/build_vlm_dataset.py`, splits in `configs/vlm_dataset.yaml`, disjoint by
scene seed; one frame per camera, 20 cameras, 3 episodes per image): train 50 scenes / 3000
episodes, val 6 / 360, test_id 6 / 360, test_ood 10 / 600 (2 scenes each of `fov200` (200 deg
fisheye), `high_camera` (6.5-8.5 m), `new_floor` (checkerboard / dark asphalt, unseen in train),
`lighting` (warm, dim, sparse lights), `layout` (long narrow rooms, 35-50 taller boxes)).
Render budget: 72 scenes, 20.5 s mean per scene, 24.6 min total on the RTX 3060; episode build
0.77 s mean per scene; 664 MB scenes + 1.8 GB episode images.

**Benchmark** (`python scripts/vlm_benchmark.py --splits val test_id test_ood`): reference rows
`nadir`, `mean_pose` (mean train tilt/roll: -0.51 / -0.02 deg, i.e. ~nadir in this frame) and
`classical` (`vlm/classical.py`: ArUco markers of known size, per-marker IPPE, flip resolved by
consensus, floor normal -> tilt/roll; nadir if no marker), plus every completions file
`results/vlm_bench/completions/<model>__<split>__<mode>.jsonl`
(`{"episode_id", "greedy", "samples": [...]}`) with unbiased pass@k, format-failure rate, mean
reward and per-bin breakdowns -> `results/vlm_bench/results.json`.
`scripts/vlm_examples.py` draws episode / GT-overlay (CCF 1 m grid, red +X, green +Y) / completion
panels (`reports/vlm_examples/`).

Reference rows (pose mode; points mode gives the same successes):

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

## Multi-image VLM task: "floor map" (stitching)

The stitching version of Task A for a VLM (`vlm/multi.py`): one episode = 2-4 overlapping rectified
images of one scene (each overlaps another one by 15-85 % of its visible floor, measured on a
0.25 m grid), each with 4 numbered floor points. All answers live in ONE shared floor frame = the
camera-centric frame of image 1 (`image_up` definition); all camera heights are given. The
predicted per-image homographies stitch the images into a floor mosaic (`multi.stitch`).

```json
points: {"images": [{"image": 1, "points": [{"id": 1, "x": .., "y": ..}, ... x4]}, {"image": 2, "points": [...]}, ...]}
pose:   {"images": [{"image": 1, "tilt_deg": .., "roll_deg": ..},
                    {"image": 2, "x": .., "y": .., "yaw_deg": .., "tilt_deg": .., "roll_deg": ..}, ...]}
```
`x, y` = floor point below camera k, `yaw_deg` = heading of camera k's own +X (image-up on the
floor), counter-clockwise from shared +X; `H_k = G(x, y, yaw) @ H_own(tilt, roll, h_k)`.

Reward = mean over images of `exp(-e_k / 0.25 m)` (e_k = image k's mean floor error in the shared
frame); a degenerate image scores 0 without voiding the others; format failure -> 0. Metrics also
include `seam_err_m`: mean distance between the floor positions two predicted homographies give
the same physical floor point (stored GT correspondences between overlapping images, up to 60 per
pair) — stitching quality independent of where the mosaic sits in the frame.

Episodes: `python scripts/build_vlm_dataset.py --task floor_map` (same rendered scenes, 20 groups per
scene): train 1000, val 120, test_id 120, test_ood 195 (`data/vlm/episodes/<split>_floor_map.jsonl`,
episode keys: `images[]` with `image`, `image_id`, `image_path`, `camera_height`, `points_px`,
`gt.{points, H, x, y, yaw_deg, tilt_deg, roll_deg, eval_px}`; `seams`; `difficulty.{n_images, min_pair_overlap}`).
Benchmark: `python scripts/vlm_benchmark.py --task floor_map --splits val test_id test_ood`; figures:
`scripts/vlm_map_examples.py` -> `reports/vlm_floor_map_examples/` (inputs, mosaic with GT H, mosaic
with the classical / model answer).

Reference rows: `nadir_stack` (every image straight down at the origin) and `classical`
(`vlm/classical.py:classical_multi_answer`: per-image tilt/roll from ArUco markers, relative
placement from SIFT matches mapped to each image's own floor frame + 2D rigid RANSAC (>= 8 inliers),
maximum-inlier spanning tree from image 1; unplaced images at the origin):

| split | row | episodes | mean reward (pose / points) | median seam err m | success@10 / 25 / 50 cm | images placed |
|---|---|---|---|---|---|---|
| val | nadir_stack | 120 | 0.027 / 0.027 | 6.245 | 0.000 / 0.000 / 0.000 | - |
| val | classical | 120 | 0.547 / 0.546 | 0.099 | 0.067 / 0.358 / 0.617 | 0.868 |
| test_id | nadir_stack | 120 | 0.042 / 0.042 | 6.086 | 0.000 / 0.000 / 0.000 | - |
| test_id | classical | 120 | 0.430 / 0.426 | 0.159 | 0.058 / 0.283 / 0.492 | 0.795 |
| test_ood | nadir_stack | 195 | 0.027 / 0.027 | 6.295 | 0.000 / 0.000 / 0.000 | - |
| test_ood | classical | 195 | 0.448 / 0.445 | 0.133 | 0.077 / 0.323 / 0.513 | 0.888 |

## SFT on ground-truth traces (pose mode), first round

`fisheyetwin/vlm/traces.py` builds reasoning traces from the ground-truth pose (find the nadir point, convert
its pixel offset to tilt/roll); `scripts/sft_train.py` LoRA-fine-tunes Qwen3.5-0.8B/2B on them;
`scripts/run_sft_pose.sh` trains and generates val completions; `scripts/sft_report.py` scores them and draws
the reward distributions. Results and analysis: [reports/sft.md](reports/sft.md). In short (val, pose mode):
SFT takes format failures from ~99% to 0%, but mean reward is 0.10 (straight-down dummy 0.085, classical 0.671);
the arithmetic is learned exactly, while locating the nadir point (median 22.7 px off) is the bottleneck.
Environment: `pip install -e .[vlm,sft,dev]`, pins in `requirements/vlm-sft.lock.txt`.

## Running on a Slurm cluster

Larger runs (GRPO, 2B models) use a Slurm GPU cluster. The template `scripts/slurm/run_py.sbatch` runs one
script of this repository with project-local caches and offline Hugging Face access; models and data are copied
to the cluster beforehand. Replace the placeholders (`<account>`, `<partition>`, `<gpu-type>`, paths) with your
cluster's values. See [docs/slurm.md](docs/slurm.md).

```bash
# GRPO from the SFT checkpoint, 1 GPU
sbatch --job-name=grpo-sft scripts/slurm/run_py.sbatch scripts/grpo_train.py \
    --model models/sft_e3 --extra data/vlm_extra train_extra --out outputs/grpo_sft --use-vllm --max-steps 300
# evaluate after training succeeds
sbatch --dependency=afterok:<jobid> --job-name=eval scripts/slurm/run_py.sbatch scripts/vlm_generate.py \
    --model outputs/grpo_sft/merged --tag grpo_sft --split val --mode pose --n 4 --thinking --out outputs/completions
squeue --me; sacct -j <jobid> -o JobID,State,Elapsed,ExitCode
```

## Known limitations

* **Blender 5.2.1** was used (4.x was requested). In Cycles 5.2 a Principled BSDF with
  `Alpha` < 1 rendered black here, so review materials use Transparent/Mix shaders.
* Only **square** fisheye images are supported and verified (`EquidistantFisheye.from_blender`
  raises otherwise); non-square sensor-fit behaviour of Blender was not measured.
* The baseline floor plan uses **GT masks as segmentation** at both levels (flagged in
  `meta.uses_gt_masks`). Without masks the baseline returns no boxes.
* Floor carving cannot observe floor hidden behind boxes from every camera (often next to walls);
  such pockets inflate footprints (the `combined` method corrects sides seen at their base; the
  `observable`/`normalized` reward variants stop penalising the rest). Boxes closer than ~0.1 m
  would merge (the sampler keeps 0.4 m gaps).
* Baseline box heights are not estimated (review files use 1 m); the oracle reports heights.
* Level 1: weak for cameras with large viewpoint changes (no common SIFT features), no loop-closure
  beyond the global refinement, refinement capped at 60 function evaluations. Floor markers remain
  visible in level-1 images as texture (their poses are not used).
* The oracle's near-perfect floor plan needs depth (`render.depth: true`); without it it falls back
  to the masks-only `combined` method (IoU 0.928-0.969 on scenes 0-4).
* Homography error is evaluated only on GT-floor pixels inside the 120 deg rectified view; a camera
  that sees no floor there is not scored.
* Scenes: rectangular rooms, box-shaped obstacles with yaw only, procedural textures, static
  ceiling area lights. Depth EXRs are written uncompressed (~1.6 MB each) by a minimal built-in
  writer because the OpenCV wheels lack EXR support.
* Images are deterministic for a given device; GPU vs CPU renders differ by sampling noise.

