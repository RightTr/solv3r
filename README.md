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
pip install -e '.[train,eval]'
```

The existing distribution name remains `solv3r`. Python reconstruction imports
use `terra3r`; the retained viewer uses `terra3r.viewer`.

## Training

```bash
GPUS=1 bash train/run.sh --checkpoint /path/to/solv3r.safetensors
```

Set the split and checkpoint paths in `train/config/common.json`. Each
preset overrides keys within its shared sections. Select one with
`TERRA_CONFIG=train/config/<preset>.json`.

| Preset | New frames per update | Learned graph weights |
| --- | --- | --- |
| `frame_alignment` (default) | 1 | Off |
| `frame_pose_graph` | 1 | Per camera |
| `tiles` | 6 | One XY, yaw, gravity and scale observation per chunk |

The default frame recipe uses one window per GPU. Outputs go to
`experiments/terra3r_frame_alignment`. Both stages use 16 solver calls per
window and one continuous optimizer schedule.

| Steps | Input | Alignment supervision |
| --- | --- | --- |
| 1–20,000 | A uniformly sampled length of 2–8 consecutive frames | Correct noisy localization for every camera |
| 20,001–80,000 | Eight frames initially, then seven retained frames and one new frame | Direct losses for all eight cameras on every update |

Stage 1 applies one noisy reference pose to the relative camera trajectory
for tile selection. The crop covers the camera centers and their ground
footprints. The decoder obtains its priors from the noisy reference and
predicted UAV geometry. Stage 2 starts each clip with a single noisy camera
prior and uses predicted poses and footprints for subsequent crops.

Each camera has a view token and shares the alignment head. The tensor
`geo_state.frame_phi` contains camera up, raster heading, log scale and
pixel XY for each frame. The two stages supervise camera XY, heading,
gravity, scale and projected points alongside geometry, height and matching.
The default frame configuration omits pose confidence and graph losses.

Resume with `--resume experiments/terra3r_frame_alignment/latest.pt`.
To train only Stage 2 from a Stage 1 model, pass
`--noise-steps 0 --checkpoint /path/to/stage1.pt --output experiments/frame_stage2`.
The legacy graph training recipe remains available with
`TERRA_CONFIG=train/config/tiles.json bash train/run.sh`.

The matching head adds a learned residual with L2 norm bounded by 0.5 to each normalized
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

Each 12-frame training clip produces five updates over windows 0–7, 1–8,
2–9, 3–10 and 4–11. The seven shared cameras retain their UAV residuals
and view tokens. The new camera copies the previous camera's last view
token. Its pose prior uses the last predicted camera and the relative
motion estimated in the current reconstruction. History is detached between
optimizer steps. Streaming inference uses the same rolling window.
Graph inference requires a checkpoint with learned confidence heads.
Use `--no-pose-graph` to evaluate the same checkpoint without optimization.

Set `validation.stream_val_windows` to a mapping such as
`{"default": 10, "industrial9": 50}`. Each scene uses the first validation
sequence and a fixed initial prior. The files in `stream_val/` record global
XY without post-alignment, overlap revisions and displacement RMSE at window
boundaries. The best streaming checkpoint minimizes the mean of per-scene
XY errors across complete runs. `train.lr_factor` scales the cosine schedule.
For a timed single-GPU run, `train.stop_at` accepts an ISO 8601 timestamp
with a UTC offset. Remove the deadline before resuming on a later day.

### Confidence-weighted Sim(3) pose graph

Train frame streaming with learned graph weights using

```bash
TERRA_CONFIG=train/config/frame_pose_graph.json GPUS=1 bash train/run.sh
```

Stage 1 calibrates XY, yaw, gravity and scale for each camera with Gaussian
NLL on detached errors and features. Stage 2 retains the direct losses and
NLL and differentiates through the graph. Each XY residual uses the camera
center in metres. There is no absolute Z observation. With seven overlapping
frames, the next window inherits optimized poses and detached view tokens.

Use `--resume` for the same architecture, optimizer groups and canonical
settings. Use `--checkpoint` to initialize a new run or change graph modes.
Weight initialization replaces incompatible confidence heads. Resume
restores the saved optimizer directly without migrating parameter groups.

In chunk mode one satellite view token reads the entire eight-camera window.
One Sim(3) node maps its canonical reconstruction to metric coordinates.
The model rotates each predicted up vector into the reconstruction basis,
then normalizes their mean. It averages log scales, giving a geometric
mean in linear units. The graph anchors this shared transform once, using
the window XY, yaw, gravity and scale precisions. Both training stages
use this same transform for projection and retain per-camera gravity and
scale supervision. The confidence loss uses the first camera as the
orientation reference. The trajectory loss supervises all cameras.

Frame mode keeps one view token and one Sim(3) node per camera.
The canonical scale in metres is the predicted pixel scale times GSD.
The RoPE view query predicts `xy_conf` and `yaw_conf`. A separate head
predicts tilt and log-scale variances for every frame. The window variance
is the mean predicted variance plus the mean squared deviation from the
window prediction. Tilt uses half the squared up-vector distance in the
shared reconstruction frame, accounting for two tilt axes. The deviations
are detached. Chunk anchors use the reciprocals of the pooled variances.
Individual gravity and scale confidences remain available for diagnostics.
In frame mode all four confidence outputs are vectors with one entry per camera.
Initial standard deviations are 0.8 m per horizontal axis, 0.05 rad for
yaw and tilt, and 0.05 for log scale. Loading an older joint confidence
head initializes both new heads from scratch.

The graph fixes the first camera at Z = 0. Each subsequent window starts
at the preceding window's predicted height for the shared camera. Overlap
constraints refine relative heights. No absolute elevation enters the graph
or the alignment head. Vertical drift can accumulate over long sequences.

Four damped Gauss–Newton iterations refine one chunk node initially and
two nodes across consecutive chunks. Frame mode refines eight nodes
initially and sixteen across consecutive windows. Each iteration
solves a strictly convex quadratic in the local increments. Stage 2
backpropagates through all four linear solves to the current observations
and their confidence weights. The full Sim(3) problem remains nonlinear.
Only frame mode uses soft constraints between neighboring transforms
within a window. Chunk mode preserves the reconstruction's shape exactly.
Each shared frame constrains camera position, camera orientation and the
log median distance to the observed surface. This compares physical ranges
across windows with different canonical scales. The preceding finalized
overlap anchors the active pair. Each update finalizes one camera in frame
mode or six cameras in chunk mode and
revises the last eight. The revised pose and footprint drive the next crop.

Training supervises optimized XYZ translation, frame-to-frame XYZ
displacement, full rotation and log scale. Ground-truth Z is relative to
the first frame of the clip. The graph receives no ground-truth heights.
Gaussian negative log likelihood calibrates all four confidence outputs.
For graph runs, `windows.jsonl` includes `graph_xyz_m` with Z relative to
the first camera, `graph_rotations` (camera to world), `graph_frame_ids`,
and `graph_scales_m` in the same frame order. Each chunk's scale is
repeated for its cameras at export. Raw frame confidences follow
the current window's `frame_ids`. The CSV and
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

For S frames the decoder returns `frame_gravity_camera` and `frame_gravity`
as S × 3 up vectors in camera and shared reconstruction coordinates.
`frame_scale` is S × 1 in pixels per canonical unit and `frame_log_scale`
is its natural logarithm. Streaming projections and graph observations use each frame’s values.
Frame training automatically enables camera-local scales. For camera i,
let rᵢ be the median Euclidean distance from its predicted center Cᵢ to
its own reconstructed surface, sampled on a grid of up to 64 × 64 points.
Alignment uses (Pᵢ − Cᵢ) / rᵢ with the camera's own XY and heading.
The shared reconstruction still uses (P − C₀) / r₀. A degenerate predicted
range falls back to the window unit. Missing GT ranges are masked.

A learned scale sᵢ represents pixels per local unit. The graph converts it
to metres per window unit as sᵢ × GSD × r₀ / rᵢ. Within-window constraints
and confidence dispersion use the common unit. Overlap constraints and
`graph_scales_m` use physical camera ranges for camera-canonical models.
No absolute camera height is inferred from the range. Checkpoints that
predate this option keep the window unit during inference. Use
`--checkpoint` for initialization when changing scale targets.

Direct supervision for the two shared heads uses `gravity_weight` and
`scale_weight` in `loss.geometry_weights`. The tile config and
the streaming fine-tune use 0.5 for each. Omitted weights default to zero.
Each frame receives independent supervision before window aggregation.
Its camera-space up target is the third row of its ground-truth camera-to-world
rotation. In camera-canonical mode, each log-scale target is the log of
that camera's median GT range in metres divided by map GSD. Chunk models
use the first camera's range for every frame.
The loss averages per-frame Smooth L1 penalties over valid targets, using beta
0.02 for up-vector distance and 0.05 for log scale. Logs report the frame
means of `gravity_error_deg` and `scale_rel_error` (a fraction).

The frozen DINO encoder interpolates its pretrained position table over
each 3×3 neighbourhood. Each tile always uses the centre of that grid.
Satellite global attention uses sparse 2D RoPE between patches only.
Chunk mode uses one shared view. Frame mode prepends S view tokens to
one set of satellite patches. Each solver call adds UAV camera token i
after frame attention to satellite view i before global cross-attention.
The queries can attend to all cameras. They pool valid tokens without
position rotation.
The height decoder adds the frozen DINO centre features to the solver patches
and uses no additional RoPE.

SAH uses continuous patch offsets in the prior heading frame. It rotates
normalized keys with RoPE in patch units and adds a linear projection of
the offsets divided by 256 pixels to the values. Only spatial patches supply keys and values.
Each unrotated view query feeds a shared MLP for local XY (256-pixel units)
and yaw (radians). The decoder rotates the translation back to map axes
before adding it to the prior. All three residuals start at zero. Without a
prior, the reference is the mosaic centre with yaw zero.

The tile config adds direct first-camera XY (Smooth L1 in 512-pixel units)
and yaw (1 − cos of the angular error) losses with weights 0.5 each.
Yaw uses the GT map orientation in the detached first-camera reconstruction frame.
The single SAH prediction also receives camera XY and point XYZ projection losses.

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

In chunk mode each window contains 8 frames, overlaps the previous window by 2 frames,
and extracts a fresh DOP crop. Frame ranges are 0–7, 6–13, 12–19, etc. Solver
calls default to 16. A trailing incomplete chunk is skipped. The first window
uses the input prior without adding noise. Streaming and incremental inference both
use the overlapping point clouds to size and position the next crop. Frame mode
retains seven views and advances by one frame.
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
