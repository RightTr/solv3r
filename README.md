# Terra3R Ortho

Terra3R reconstructs UAV geometry and aligns it to a georeferenced satellite
crop. The original Solv3R model, solver, model-specific demos and benchmark
entry points have been removed. Its browser viewer remains in `terra3r/viewer`.

Satellite tokens first read UAV features, then write back to UAV tokens through
a zero-initialized linear projection of the cross-attention update. This keeps
the UAV solver unchanged at initialization while learning map feedback.
The projection trains with the cross-attention modules; older Terra3R
checkpoints lack these new parameters and cannot be resumed directly.

## Code

- `terra3r/network`: frozen DINO encoders, recurrent UAV/satellite solver,
  bidirectional cross attention, geometry heads, SAH and satellite height head.
- `terra3r/loss`: relative geometry, satellite alignment and relative height.
- `terra3r/satellite`: rotated metric crops, noisy first-frame initialization,
  GeoTIFF window reading.
- `terra3r/images.py`: image/video loading and resizing.
- `terra3r/export.py`: NPZ, PLY and simple HTML exports.
- `terra3r/viewer`: packed HTML viewer, point/camera controls and animation assets.
- `train`: Terra3R training and validation.
- `eval`: offline, incremental and chunk-based streaming inference.

## Install

```bash
pip install -e '.[train]'
```

The existing distribution name remains `solv3r`. Python reconstruction imports
use `terra3r`; the retained viewer uses `terra3r.viewer`.

## Training

```bash
torchrun --standalone --nproc_per_node=1 -m train.train_terra3r \
  --config train/config/tiles.json
```

To compare a single SAH pass with four shared-weight passes, run each
experiment separately. Both use the two-stage schedule below and write to
separate directories under `experiments/terra3r_sim3_sah_*`.

```bash
TERRA_CONFIG=train/config/sah_single.json bash train/run.sh
TERRA_CONFIG=train/config/sah_refine4.json bash train/run.sh
```

Set the data split and released base checkpoint paths in the configuration.
Base-weight name remapping lives in `train/terra3r_utils.py`; loading those
weights does not require the original Solv3R Python implementation.

The default run uses 80,000 optimizer steps with one cosine learning rate
schedule. `train/config/pose_graph.json` points to the same two-stage config.

| Optimizer steps | Training input per GPU | Updates |
| --- | --- | --- |
| 1–20,000 | One 8-frame window with a noisy pose prior | Geometry, alignment, height, matching and confidence |
| 20,001–80,000 | Five overlapping windows from 32 frames | Joint streaming and Sim(3) graph losses |

Stage one calibrates XY and log-scale precision from the final SAH estimate
using Gaussian NLL with `train.confidence_weight` (default 0.01). Detached
features and residuals isolate this loss to the confidence head. Stage two
uses the same calibration once per window with joint feature gradients.

Both stages backpropagate through all 16 solver calls per window. The
transition preserves model weights, optimizer moments and scheduler state.
The streaming sampler counts clips from zero after `train.noise_steps`.
Resume with `--resume experiments/terra3r_sim3/latest.pt`. The completed
step selects the stage. Validation switches to streaming at the boundary
and starts a fresh best-score comparison.

The default run writes to `experiments/terra3r_sim3`. The matching
head adds a learned residual with L2 norm bounded by 0.5 to each normalized
frozen DINO descriptor, then normalizes the result. Both branches start with zero residuals.
The GT projection at the exact UAV patch centre selects one satellite cell.
At least half the pixels must be valid, all four centre pixels must be valid,
and the depth standard deviation must be at most 25% of the mean.
Each frame contributes up to 128 evenly spaced eligible queries. The forward
loss classifies the target cell. The reverse loss credits all selected UAV
patches projecting to that cell. The two directions have equal weight, with
temperature 0.1 and total matching weight 0.1. Validation reports exact-cell
`match_recall1`, `match_loss` and `match_queries`. The model checkpoint includes
the head. Normal streaming inference skips it.

### Streaming training

Each clip starts with one noisy prior. Subsequent windows reuse both
overlapping UAV residuals, satellite memory and the optimized camera pose.
All five windows share one backward pass and one optimizer step. Activation
checkpointing recomputes solver states during backward. Gradients cross
window boundaries through the UAV residuals, satellite features, continuous
pose prior and graph. Tile selection and crop bounds are discrete.
Each new clip starts with empty memory.

Set `validation.stream_val_windows` to a mapping such as
`{"default": 10, "industrial9": 50}`. Each scene uses the first validation
sequence and a fixed initial prior. The files in `stream_val/` record global
XY without post-alignment, overlap revisions and displacement RMSE at window
boundaries. The best streaming checkpoint minimizes the mean of per-scene
XY errors across complete runs. `train.lr_factor` scales the cosine schedule.
For a timed single-GPU run, `train.stop_at` accepts an ISO 8601 timestamp
with a UTC offset. Remove the deadline before resuming on a later day.

### Confidence-weighted Sim(3) pose graph

The default config trains the graph jointly in stage two. To start directly
from an existing compatible single-window model, use

```bash
GPUS=1 bash train/run.sh --noise-steps 0 --checkpoint /path/to/model.pt
```

Use `--resume` only with matching model and optimizer groups. Loading an
old XY graph with `--checkpoint` replaces its confidence heads.

Each node maps canonical geometry to metric coordinates. SAH predicts XY
and yaw corrections. Gravity and yaw determine the initial rotation.
The canonical scale in metres is the predicted pixel scale times GSD.
Learned inverse variances weight XY (shared per axis) and log scale, with
initial standard deviations of 0.8 m and 0.05. Rotation uses a fixed
standard deviation of 0.05 rad.

The graph fixes the first camera at Z = 0. Each subsequent window starts
at the preceding window's predicted height for the shared camera. Overlap
constraints refine relative heights. No absolute elevation enters the graph
or the alignment head. Vertical drift can accumulate over long sequences.

Four damped Gauss–Newton iterations jointly refine two consecutive nodes.
Each shared frame constrains camera position, camera orientation and the
log median distance to the observed surface. This compares physical ranges
across windows with different canonical scales. The preceding finalized
overlap anchors the active pair. Each update finalizes six cameras and
revises the last eight. The revised pose and footprint drive the next crop.

Training supervises optimized XY, relative XYZ displacement, rotation and
log scale. Gaussian negative log likelihood calibrates XY and scale.
For graph runs, `windows.jsonl` includes `graph_xyz_m` with Z relative to
the first camera, `graph_rotations` (camera to world), `graph_frame_ids`,
window scales in chronological order and both precisions. The CSV and
point clouds use the same final transforms.

For multi-GPU tile training, each rank groups four prefetched batches and
sorts them by total active tile count. All ranks apply the same random
permutation so small windows tend to run together, as do large ones. This
keeps each rank's samples and batch sizes intact. Set `--tile-balance-window 1`
to disable reordering.

Tiled training targets about 20 GiB per GPU on 24 GiB cards (`train.gpu_target_gib`).
Each rank computes a budget per window from available device memory and
reusable allocator blocks. The solver reserves space for decoding, backward
recomputation and recurrent states. It estimates the first call from the state
size, then uses measured allocation growth. Each call can retain its full
activations, selectively save fused attention outputs, or recompute everything.
The budget adapts to each rank's peak allocations at logging intervals.
The target is soft and particularly large windows can still exceed it.

Use `--solver-cache-gib` to cap the solver budget or zero to force full
recomputation. Rank 0 logs the effective budget in `solver_cache_gib`,
full calls in `cached_calls`, and all other calls in `checkpointed_calls`.
`attention_cache_calls` counts the subset using selective attention caching.
`depth_cached` reports depth activation retention. `gpu_peak_gib_by_rank`
reports the interval peak for each GPU.

DINO encodes each active tile with its eight neighbours in one 3×3 positional grid.
Only the centre features enter the cache and solver. A single
shared view token and 324 spatial tokens per tile participate in bidirectional
cross attention and satellite global attention. The height decoder attends
jointly to valid patches, upsamples overlapping tile batches without crop-relative UV
channels and blends the heights along tile boundaries.

Training and validation share one satellite crop per UAV window. Each
window independently samples an XY offset uniformly over a disk centred on
the first camera. The radius limit is `satellite_crop.xy_noise_max_m`
(default 20 m). Heading, roll, pitch and relative height errors are sampled
independently from symmetric uniform distributions. The default limits are
±20° for heading, ±10° each for roll and pitch, and ±20% for height above
ground. Set any limit to zero to disable that error. The same noisy orientation drives
tile selection and initial SAH readout. Training resamples each epoch.
Validation keeps it fixed. In tiled training, `train.tile_expand_prob` (0.5)
extends the crop by one tile on a random side before coverage filtering. Validation and inference
skip this augmentation. Labels use the resulting crop transform.

For each frame, the ray decoder supplies the camera token and mean spatial
token at the midpoint and final layer. Both heads also receive the predicted
normalized focal lengths (`fx/W`, `fy/H`) with gradients detached. The chunk
uses the mean log pixel scale across all frames. Each camera predicts a unit
up vector, which its predicted camera-to-world rotation maps into the common
reconstruction frame before averaging and normalization. GSD converts pixels
to metres outside the decoder.

Direct supervision for the two shared heads uses `gravity_weight` and
`scale_weight` in `loss.geometry_weights`. The four-pass tile config and
the streaming fine-tune use 0.5 for each. Omitted weights default to zero.
All four SAH passes share a single gravity and scale estimate. The gravity target
is map +Z expressed in camera 0 and rotated into the reconstruction frame
with the detached predicted camera rotation. The scale target is the log
of the GT canonical first-camera radius in metres divided by map GSD.
Smooth L1 penalizes the unit-vector distance and log-scale residual once
per window, with beta 0.02 and 0.05 respectively. Logs report
`gravity_error_deg` and `scale_rel_error` (a fraction).

The frozen DINO encoder interpolates its pretrained position table over
each 3×3 neighbourhood. Each tile always uses the centre of that grid.
Satellite global attention uses sparse 2D RoPE between patches only.
The shared view pools all valid tokens without position rotation.
The height decoder adds the frozen DINO centre features to the solver patches
and uses no additional RoPE.

SAH uses continuous patch offsets in the prior heading frame. It rotates
normalized keys with RoPE in patch units and adds a linear projection of
the offsets divided by 256 pixels to the values. Only spatial patches supply keys and values.
One unrotated view query feeds an MLP for local XY (256-pixel units)
and yaw (radians). The decoder rotates the translation back to map axes
before adding it to the prior. All three residuals start at zero. Without a
prior, the reference is the mosaic centre with yaw zero.

The tile experiment sets `model.sah_iterations` to 4.
Each pass feeds the updated view into the shared head against fixed spatial
tokens. The decoder recomputes both position encodings from the updated XY and yaw.
The tile config adds direct first-camera XY (Smooth L1 in 512-pixel units)
and yaw (1 − cos of the angular error) losses with weights 0.5 each.
Yaw uses the GT map orientation in the detached first-camera reconstruction frame.
Training averages these and the camera XY and point XYZ projection losses
across all four passes with normalized weights proportional to
`[gamma³, gamma², gamma, 1]`, where `loss.sah_loss_gamma` is 0.8. Omitting
the setting keeps final-pass supervision. Geometry, height and matching are
computed once. Validation scores the final estimate and logs mean camera XY
error after each pass in `sah_camera_xy_error_m_by_iteration`. Checkpoints
without an iteration count retain one pass.

The absolute-position model from commit `9e03c3c` uses different matching
and alignment heads. Use that revision to evaluate its checkpoints.

## Satellite ablation

```bash
python eval/ablation.py --experiment experiments/terra3r_ortho_height \
  --mode offline incremental streaming --indices 0 1 --frames 20
```

All three modes run by default. Each sample produces one PNG per mode in
`satellite_ablation_step<step>/window_<index>/`. Each column compares a different
satellite input (correct, another scene, or shuffled patches) on the same UAV
frames. The bottom row shows the initial inputs. Later crops apply the same
condition independently. The plots share a map, zoom level and sampled UAV pixels.

`summary.json` reports camera XY RMSE in metres and mean point error in the
initial crop's pixels. Samples longer than eight frames use the full DOP for
GT coverage. The default length comes from the experiment. Use 14 or 20 frames
to exercise one or two crop updates. With a sliding mode selected, all modes
use the longest complete sequence of chunks that fits the requested length.
Window indices refer to the dataset built with that length.

## Satellite map inference

```bash
python eval/terra3r_inference.py --mode offline \
  --images /data/frames --satellite /data/crop.png --gsd 0.2 \
  --checkpoint /data/best.pt --out outputs/offline --html
```

This exports trajectory diagnostics and, with `--html`, a point-cloud HTML
viewer and PLY. Incremental mode takes the supplied map as its first crop, then
re-crops from the two overlapping views. It uses 16 solver calls initially and
8 on subsequent chunks by default. Streaming has its own entry point below. The separate
packed viewer remains available through `terra3r.viewer.page.write_html` and
`terra3r.viewer.pack`.

## Chunk-based streaming

```bash
python eval/streaming.py \
  --images /data/frames --dop /data/map.tif \
  --prior /data/first_prior.json --checkpoint /data/best.pt \
  --out outputs/recursive
```

The prior JSON contains the first frame's `xy`, `heading_rad`, `agl`, `K` and
source `image_hw`. Supply `roll_rad` and `pitch_rad` for a tilted camera.
Both default to zero for older files. The camera-to-world rotation is
`Rz(heading) Ry(pitch) Rx(roll) diag(1,-1,-1)`. XY uses the projected CRS.
Heading is the camera right-axis angle from projected +X. AGL is in metres. The DOP must contain three
uint8 RGB bands. Intrinsics are scaled with the image resize.

The tile grid uses fixed GSD. With `satellite_crop.tile_min_coverage` set to
zero, every valid tile with positive intersection area is included, even
along the edges of a rotated footprint. Raising the threshold filters edge
tiles and retains the most covered valid tile if none meet the threshold.
The mosaic bounds follow the retained tiles, keeping their geographic IDs.
Incremental inference without a camera prior starts with the supplied raster.

Every chunk contains exactly 8 frames, overlaps the previous chunk by 2 frames,
and extracts a fresh DOP crop. Frame ranges are 0–7, 6–13, 12–19, etc. Solver
calls default to 16. A trailing incomplete chunk is skipped. The first window
uses the input prior without adding noise. Streaming and incremental inference both
use the last two predicted point clouds to size and position the next crop.
The first overlapping camera supplies the predicted orientation and XY prior in the new crop.
Each overlapping view starts from its new input tokens plus its previous
`z - x0` residual. All eight views are solved together. Tiled models reuse
cached DINO features and add projected history for previously seen tile IDs.
The latest estimates replace earlier results for overlapping frames.
Streaming and incremental inference add no synthetic prior noise.

Outputs are `trajectory.csv`, `windows.jsonl` and per-frame geometry archives.
Graph runs store `z_from_start_m` relative to the first camera of the sequence
in both the CSV and point clouds. Geometry also includes `z_relative_m`
relative to the first camera of each window.
A wholly off-map crop stops the run; old crops are not reused. Fixed/adaptive
crop policies, anchor/memory caches and refresh logic have been removed. Real trained-weight
localization accuracy has not yet been validated in this workspace.

## Attribution

Terra3R builds on [Solv3R](https://github.com/ubc-vision/solv3r) and
[DVLT](https://github.com/nv-tlabs/dvlt). Source files retain their upstream
copyright and license notices, including the retained viewer and adapted
DINOv2, MoGe and camera-conversion components. See `LICENSE` and file headers.
