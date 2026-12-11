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

## Network architecture, layer by layer

The model has three parts: a frozen image encoder, a per-frame stage that finds people and encodes them, and a
temporal stage that tracks each person through the window and predicts the future. Each person slot is processed
as its own sequence. Slots are indexed by position, not by identity, so the model does not track people across
slots.

```
frame (252 x 336) ──► DINOv2-S (frozen) ──► 433 tokens x 384 ──┐
                                                                ▼
                                          Detector: proj + pos, 3 learned slot queries,
                                          cross-attention over frame tokens, MLP ──► slot s (3 x d)
                                                                │  heads: box, presence, hip (uv + depth), gravity
crop per slot (224 x 224) ──► DINOv2-S ──► 65 tokens x 384 ──►  CropPose: proj + pos, cross-attention
                                          (query = slot s) ──► crop c (3 x d)
                                                                │
                                      z = s + c  ──►  Temporal: L causal sliding-window blocks (window 10, RoPE, KV cache)
                                                                │  per slot, over time
                                    ┌───────────────────────────┴───────────────────────────┐
                              latest-frame heads                                   recurrent future (GRU)
                        pose (163 bones x 6D), pheno (6)              fin ► GRUCell ► fout (deltas), fscore
                                                                       10 steps: t+1 .. t+10, beam search
```

### Per-frame stage

1. **Frozen image encoder (DINOv2-S, 22.1M parameters, not trained).** The full frame is resized to 252 x 336,
   giving 18 x 24 patches plus a CLS token, so 433 tokens of width 384. Each crop is 224 x 224, giving 16 x 16
   patches, average-pooled to 8 x 8 plus CLS, so 65 tokens.
2. **Detector.** Input: the 433 frame tokens. A linear projection (384 to d) plus a learned positional embedding
   (433 x d). Three learned slot queries (3 x d) cross-attend to these tokens through multi-head attention, with a
   LayerNorm on the queries and a residual connection, then a feed-forward block (d to 4d, GELU, 4d to d, residual).
   Output: slot embeddings s (3 x d).
3. **Detector heads (on s).**
   - Box: linear, then sigmoid, giving centre x, centre y, width and height in normalised image coordinates.
   - Presence: linear, one logit per slot.
   - Hip: an image point (linear, then sigmoid) and a depth (linear, then softplus plus 0.3 m). The point is
     back-projected with the camera intrinsics, so X = (u - cx) z / fx and Y = (v - cy) z / fy.
   - Gravity: linear on the mean over slots, normalised to unit length, giving the gravity direction in the camera frame.
4. **Crop encoder (CropPose).** Input: 65 crop tokens per slot. A linear projection (384 to d), a learned positional
   embedding (65 x d), and a LayerNorm. One multi-head cross-attention layer, with the slot embedding s as the
   query and the crop tokens as keys and values, gives the crop embedding c (3 x d).
5. **Fusion.** z = s + c, one d-dimensional vector per slot per frame.

### Temporal stage

6. **Causal sliding-window transformer (Temporal).** L blocks, each with pre-LayerNorm.
   - Attention: multi-head self-attention, where each frame attends only to the last 10 frames (including itself).
     Rotary position encoding is applied to queries and keys using the absolute frame index, so scores depend only
     on relative time. An output projection follows.
   - Feed-forward: linear (d to 4d), GELU, linear (4d to d).
   - Each sub-layer has a residual connection. A final LayerNorm follows the last block.
   - Streaming: each layer caches the keys and values of the last 9 frames plus the current frame, so a new frame
     costs one attention step. Training uses the same sliding mask over whole clips, so the two give identical outputs
     (checked: maximum difference about 1e-6 to 2e-5).
7. **Latest-frame heads.**
   - Pose: LayerNorm, then linear (d to 978 = 163 bones x 6). Each bone's 6 values are two columns of a rotation
     matrix, orthonormalised with Gram-Schmidt.
   - Phenotypes: LayerNorm, then linear (d to 6), then sigmoid.

### Recurrent future (GRU rollout)

8. **Input encoding.** The current pose (978) and hip (3) are concatenated and passed through a linear layer
   (981 to d) to give the GRU input.
9. **GRUCell (d to d).** Updates the hidden state for the next frame. The first step's input and hidden state are the
   temporal output for the latest frame.
10. **Candidate heads.** fout (linear, d to M x 981) gives M candidate pose and hip deltas per hypothesis.
    fscore (linear, d to M) gives M logits, converted to log-probabilities with log-softmax.
11. **Beam search.** Each step, every live hypothesis proposes its M candidates. The top B children by cumulative
    log-probability survive, and each child's GRU state follows its parent. Ten steps give t+1 .. t+10.
    Inference returns the path with the highest cumulative score. The deterministic baseline is B = 1, M = 1.
    Training with beam 5 uses a min-over-hypotheses loss plus a ranking loss on the beam scores.

### Sizes

Trainable parameters, measured from the code (no dropout is used; the activation is GELU throughout):

| Component | tiny (d 128, 2 layers, 4 heads) | small (d 256, 4 layers, 8 heads) | base (d 384, 6 layers, 6 heads) |
|---|---|---|---|
| Detector | 0.30M | 1.00M | 2.09M |
| Crop encoder | 0.12M | 0.38M | 0.77M |
| Temporal transformer | 0.40M | 3.16M | 10.65M |
| Latest-frame heads (pose, phenotypes) | 0.13M | 0.25M | 0.38M |
| Per-frame heads (box, presence, hip, gravity) | under 0.01M | under 0.01M | under 0.01M |
| Future (encoder, GRU, candidate heads) | 0.35M | 0.90M | 1.64M |
| **Total trainable** | **1.30M** | **5.69M** | **15.53M** |
| Beam 5 (5 candidates) | 1.81M | not measured | not measured |

The frozen DINOv2-S adds 22.1M parameters that are not trained. The whole system stays far below 1B parameters.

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

## Model card

### Model details

- **Name:** window-camera human pose and location network (`hmr/hmr.py`, research prototype).
- **Type:** video model. A frozen DINOv2-S encoder, a slot detector, crop pooling, a causal sliding-window
  transformer with rotary time encoding and a per-layer KV cache, and a GRU future rollout with optional beam search.
- **Outputs, per person slot and frame:** box, presence, hip position in the camera frame and world frame,
  gravity direction, 163-bone 6D pose, six phenotypes, and pose and hip for t+1 .. t+10.
- **Variants:** tiny (d=128, 2 layers, 4 heads, 1.30M trainable), small (d=256, 4 layers, 8 heads, 5.69M),
  base (d=384, 6 layers, 6 heads, 15.53M). Beam variants add a few hundred thousand parameters for candidate heads.
  Each variant uses a frozen DINOv2-S (22.1M) in addition.
- **Version and date:** research snapshot, December 2026. Code history is in this repository.
- **Weights:** not published. Checkpoints are kept locally and excluded from the repository.
- **License:** code under the repository's license; see the credits section for third-party terms.

### Intended use

- Research on recovering 3D human location and pose from a wall-level camera looking into a room, using
  synthetic data.
- Benchmarking rollout versus beam search for future pose prediction.

Out of scope: tracking or identifying real people, surveillance, or any deployment on real footage without
new validation. The model was trained only on rendered data.

### Training data

- **Source:** procedurally rendered Blender clips from the generator in `generator/`. Each clip is 72 frames at
  640 x 480, with 1 to 3 people.
- **People:** random body phenotypes, blend shapes, and clothing from the Anny body model.
- **Motion:** 12 motion-capture clips (CMU BVH), one per person and clip.
- **Camera and light:** a wall-level camera about 2.4 m from the world origin, tilted 15 degrees up, with a
  point light and a sun with probability 0.5. Intrinsics and extrinsics are saved per clip.
- **Labels:** 3D joints (camera and world), root (hip) positions, 2D boxes, gravity, phenotypes, and 163-bone pose.
- **Sizes:** 8 clips in the pilot, 22 clips for the interim run, and 100 clips targeted in total (rendering was in
  progress when this was written, so the final count may be lower).

### Splits

- **Pilot (2-clip held-out):** train 101–106, validate 107–108.
- **4-fold cross-validation over the first 8 clips:** each fold holds out two clips. Only the tiny rollout baseline
  completed all four folds; tiny beam 5 finished one fold before the run was stopped.
- **Final (fixed):** validate on 101, 104, ..., 128 (10 clips); all other cached clips train. The split is fixed
  across runs so that numbers are comparable.

### Training procedure

- **Frozen encoder:** DINOv2-S, not fine-tuned. Frames are resized to 252 x 336 (18 x 24 patches). Crops are
  224 x 224 (16 x 16 patches, average-pooled to 8 x 8). Features are cached once per clip (`hmr/prep_features.py`).
- **Crops during training:** ground-truth boxes ("oracle" crops). At streaming inference, the network's own boxes
  are used ("E2E").
- **Batch:** 4 whole clips (all 72 frames, from frame 0), shuffled each epoch with a fixed seed.
- **Optimiser:** AdamW, learning rate 1e-3, weight decay 0.05, OneCycle schedule (10% warm-up), gradient clipping
  at norm 1.0. No data augmentation.
- **Epochs:** 400 for the pilot and the cross-validation, 90 for the final run (about 2,000 optimiser steps on
  the larger set).
- **Loss (sum):** box L1 (x5), presence BCE, hip L1 in camera and world frames (x5), pose L1 (x5), phenotypes L1,
  future pose L1 for t+1..t+10 (x5), future hip L1 (x5), gravity 1 - cos (x5).
- **Beam variants only:** a min-over-hypotheses L1 on pose and hip for the closest of the beam paths, plus a
  cross-entropy ranking loss on the cumulative beam scores.
- **Seed:** 0 for PyTorch initialisation and data order. One seed per configuration.
- **Hardware and time:** Apple Silicon Mac, PyTorch MPS backend. The 400-epoch pilot on six clips took about
  77 s (small) and 117 s (base) of training; the final run is longer.

### Evaluation

- **Oracle:** latest frame and future predictions with ground-truth crops, averaged over validation frames
  (frames WIN-1 onward, and future frames for which the labels exist).
- **E2E:** streaming, with DINO run on every frame, crops from predicted boxes, and the KV cache carried across frames.
- **Metrics:** hip distance in cm (camera frame), bounding-box IoU and recall at IoU > 0.5, presence accuracy,
  pose geodesic angle in degrees (mean over bones), phenotype MAE, gravity angle, signed hip-depth bias, and
  latency in ms per frame.
- **Horizons:** pose and hip at t+0 and each of t+1 .. t+10 (see the horizon tables in `FINAL_REPORT.md`).
- **Consistency check:** streaming with the KV cache must match the full-sequence forward (max difference
  about 1e-6 to 2e-5 in the runs so far).

### Results

| Run | Training clips | Held-out hip (oracle, cm) | Held-out pose (E2E, deg, t) | E2E box recall (IoU > 0.5) |
|---|---|---|---|---|
| Pilot, tiny | 6 | 78.9 | 37.9 | 0.00 |
| Pilot, small | 6 | 78.3 | 34.9 | 0.00 |
| Pilot, base | 6 | 73.5 | 35.1 | 0.00 |
| Interim, tiny rollout | 22 | 51.2 | 37.9 | 0.00 |
| Interim, tiny beam 5 (inference width 5) | 22 | 50.1 | 36.7 | 0.00 |

The pilot numbers come from `hmr/BENCHMARK.md`. The interim numbers come from `hmr/FINAL_REPORT.md`.
Both are single runs, so differences of a few percent are within noise.

### Error summary (percent)

Percentages use fixed denominators: position as a share of a 2.5 m subject distance (the training clips'
mean hip depth is about 2.3 to 2.8 m); pose as a share of 180°, the largest geodesic rotation; phenotypes
are already on a 0 to 1 scale.

| Quantity | Setting | Error | % |
|---|---|---|---|
| 3D position | Held-out, oracle crops, 6 clips (pilot) | 73–79 cm | 29–32% |
| 3D position | Held-out, oracle crops, 22 clips (interim, tiny) | 50–51 cm | 20% |
| 3D position | Held-out, end to end, pilot | 129–151 cm | 51–60% |
| 3D position | Held-out, end to end, interim | 121 cm | 48% |
| 3D position | Training clips | about 1 cm | about 0.4% |
| Pose | Held-out, oracle, tiny / small / base | 28 / 35 / 69° | 16% / 19% / 38% |
| Pose | Held-out, end to end, pilot and interim | 35–38° | 19–21% |
| Pose | Training clip | 18° | 10% |
| Pose | Reference: identity pose | 119° | 66% |
| Pose | Reference: mean pose | 128° | 71% |
| Phenotypes (shape) | Held-out, end to end, pilot | MAE 0.26–0.29 | 26–29% |

### Bias, risks, and limitations

- **Synthetic data only.** Real rooms, lighting, cameras, clothing, and motion are not represented. Performance
  on real footage is unknown.
- **Small and narrow training set.** One room layout family, one camera height, and 12 motion clips. Memorisation
  is the main failure mode observed: training error is about 1 cm and held-out error is 50 to 80 cm.
- **Depth and boxes do not generalise yet.** Held-out hip depth is biased, and the predicted boxes do not match
  held-out people at IoU above 0.5. Downstream numbers that depend on E2E boxes are therefore unreliable.
- **Beam search gives small gains.** At the current scale, horizon errors change by well under one degree and
  one centimetre.
- **World error equals camera error by construction**, because the world frame is a rigid transform.
- **Body shape and skin tone diversity** come from the Anny parametric model and the generator's sampling. Their
  coverage has not been audited.
- **Privacy:** the model locates and describes people. Even as a research prototype, it should not be used to
  monitor people without consent and an independent evaluation.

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
