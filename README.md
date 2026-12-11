# dawn_datasets: window-camera human pose from synthetic Blender data

A research project by Vaibhav Koyadala, part of the Lossfunk cohort 9.

**Question.** Imagine standing at a window that looks into a room where people walk around. From that
viewpoint, can a network recover, for every visible person and every frame, where they are in 3D (in the
camera frame, in the gravity-aligned world frame, and as an image position with depth), their 3D pose and
body shape, and their pose over the next ten frames?

**Status: work in progress.** The pipeline runs end to end. Results so far show that the model does not
generalise to unseen clips yet. The details and plan are below.

## What is in the repository

| Path | What it is |
|---|---|
| `generator/generate_sample.py` | Blender (headless, Cycles) generator. Places Anny human bodies in a room, animates them from motion-capture clips, sets a wall-level camera looking into the room, and writes frames plus ground-truth labels (3D joints, bounding boxes, camera, gravity, phenotypes, 163-bone pose). |
| `generator/run_loop.sh` | Renders a range of seeds, one clip per seed. |
| `hmr/prep_features.py` | Freezes DINOv2-S, caches full-frame and crop tokens per clip, and checks the camera extrinsics. |
| `hmr/hmr.py` | The model, training loop, losses, metrics, and the benchmark report. |
| `hmr/cv.py`, `hmr/final.py` | Cross-validation and the fixed-split final experiment (rollout vs. beam search). |
| `hmr/BENCHMARK.md`, `hmr/CV_REPORT.md`, `hmr/FINAL_REPORT.md` | Generated result tables. |
| `hmr/results*/` | Per-run metrics as JSON. |

Rendered clips, feature caches, and checkpoints are not in the repository. They are large and can be
regenerated. Third-party assets (`sources/`) are not redistributed here.

## The model

- **Input:** the past frames of a clip (window n = 10, rotary time encoding). Every temporal layer attends only
  to the last 10 frames, so a per-layer KV cache gives the same output as full-sequence processing
  (checked: max difference about 1e-6).
- **Per frame:** a detector with K = 3 person slots gives boxes, presence, and the hip (image point plus depth,
  back-projected with the camera intrinsics). Each slot's box is cropped and encoded by DINOv2-S, and the crop
  features are pooled into the slot.
- **Latest frame:** 163 Anny bones in 6D rotation form. This includes fingers, toes, and face bones, so hands
  are covered through the finger bones. There is no separate hand crop branch yet. Six phenotype values are
  predicted as well.
- **Future:** a GRU rolls the pose and hip forward for t+1 .. t+10. The optional beam search keeps the
  best cumulative-score paths across candidate deltas per step, and inference returns the best path.
- **Size:** 1.3M (tiny) to 15.5M (base) trainable parameters, plus a frozen 22M-parameter DINOv2-S.
  The whole system is far below 1B parameters.

## Data

Each clip is 72 frames of a 640 x 480 wall-camera view, with 1 to 3 people, random body shapes and clothing,
animated from 12 motion-capture clips (CMU BVH). Lighting is one point light plus a sun with probability 0.5.
Shadows are visible but faint, because bounce light from the walls is strong. The target is 100 clips
(seeds 101 to 200). Rendering takes roughly 2.5 to 3 minutes per clip on the author's Mac.

## Results so far

Hip error is the distance between predicted and true hip in the camera frame. The world frame is a rigid
transform of the camera frame, so the world error equals the camera error by construction.

| Stage | Training clips | Held-out hip error (oracle crops) | Notes |
|---|---|---|---|
| Pilot, tiny / small / base | 6 | 73 to 79 cm | In-sample error on training clips is about 1 cm. Strong memorisation. |
| Interim, tiny | 22 | 51 cm (rollout), 50 cm (beam width 5) | Held-out split of 10 clips. |

Other findings:

- **Depth does not generalise.** Held-out hip depth is biased, and the sign and size of the bias change between
  runs (from about -8 cm to +80 cm). A simple geometric prior (person height times focal length over box height)
  gives about 28 to 30 cm mean depth error on ground-truth boxes. The network does not yet match that.
- **Boxes do not generalise yet.** Streaming end to end, the predicted boxes match no held-out person at IoU
  above 0.5 (recall 0.00 in the pilot and interim runs). The end-to-end hip and pose numbers are therefore poor.
- **Beam search** (up to width 5) changes future predictions only slightly at this scale. Horizon errors move by
  well under one degree of pose and under one centimetre of hip. Latest-frame metrics do not depend on the beam.

The final run (all cached clips, a fixed validation split of 10 clips, tiny and small, rollout and beam 5, with
horizon tables from t+1 to t+10) is in progress. Its numbers will replace this table when they are ready.

## Reproducing

Requirements: macOS or Linux with Blender 5.x (headless), Python 3.13, PyTorch, transformers, and the `anny`
human-body package. Set up a virtual environment in the project folder.

```bash
# 1. Render clips (seeds 101..200), wall camera, CMU motion clips
CAMERA=wall MOTION_DIR=derivatives/motion_clips/clips_cmu SAMPLES=16 \
  generator/run_loop.sh 101 200 derivatives/out_wall

# 2. Cache frozen DINOv2-S features for every finished clip
.venv/bin/python hmr/prep_features.py

# 3. Benchmarks
.venv/bin/python hmr/hmr.py --variants tiny,small,base --epochs 400                     # 2-clip held-out split
.venv/bin/python hmr/cv.py --variants tiny,small --configs rollout,beam5 --epochs 400   # 4-fold CV
.venv/bin/python hmr/final.py --variants tiny,small --configs rollout,beam5 --epochs 90  # fixed split of 10
```

`prep_features.py` loads DINOv2-S from a local path set in the file. Point it at your own copy of
`facebook/dinov2-small`. Rendered data and weights are not included.

## Limitations

- Small dataset. The target is 100 clips, and not all of them are rendered yet. Results will change as more
  clips are added.
- One motion library (12 clips), one room layout family, and one camera height. Generalisation to other rooms,
  cameras, or motion is untested.
- One training seed per configuration, with no confidence intervals yet.
- The 3D hip error equals the camera-frame error by construction, so it is not an independent check.
- Hands are represented only through the finger bones of the 163-bone rig. There is no dedicated hand model
  or hand crop branch.

## Next steps

1. Finish rendering to 100 clips and retrain on the fixed split.
2. Give the network the box-height depth prior as an input or residual, and test whether it fixes depth.
3. Train box detection with stronger augmentation (horizontal flips, crops) to close the end-to-end recall gap.
4. Add a second camera height and a second room layout to test generalisation.

## License and credits

Motion capture: CMU Graphics Lab Motion Capture Database. Body model: Anny (`anny` package). Image features:
DINOv2 (Meta). Check each source's license before reuse.
