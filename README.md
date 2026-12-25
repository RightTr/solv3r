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
- `eval`: chunk-based streaming inference and satellite ablation.

## Install

```bash
pip install -e '.[train,eval]'
```

The existing distribution name remains `solv3r`. Python reconstruction imports
use `terra3r`; the retained viewer uses `terra3r.viewer`.

## Training

```bash
GPUS=1 bash train/run.sh --output experiments/terra3r_from0
```

The default run starts at step zero from `checkpoints/solv3r.safetensors`.
Edit the split, model, training and validation settings in `train/config/tiles.json`.
Select a custom file with `TERRA_CONFIG=/path/to/config.json`.

Each eight-frame chunk has one satellite view token and one Sim(3) transform.
Set `model.overlap` to any integer from 2 to 7 for validation and inference.
Training samples from `train.stream_overlaps`. The step is `8 - overlap`.
The dataset stride controls sampling between clips independently.

| Shared frames | New frames per update | First three windows |
| --- | --- | --- |
| 7 (default) | 1 | 0–7, 1–8, 2–9 |
| 5 | 3 | 0–7, 3–10, 6–13 |
| 2 | 6 | 0–7, 6–13, 12–19 |

Training saves the overlap in the checkpoint. Streaming inference and
ablation accept `--overlap 5` to override it at evaluation time.
The default overlap is 7 when the model configuration omits it.

Both stages use 16 solver calls per window, frozen DINO encoders and a
frozen base solver. The optimizer and learning rate schedule continue across
the transition. Matching supervision stays active in both stages with weight
0.1. Neither confidence head receives matching descriptors, scores or labels.

- Stage 1 (steps 1–20,000) trains geometry, alignment, height and matching
  on independent eight-frame windows with noisy priors. It skips the graph
  and confidence heads. Validation uses up to 36 windows and ranks checkpoints
  by total loss.
- Stage 2 (steps 20,001–80,000) retains the same losses and learns confidence
  on streaming clips using the selected objective. Predicted poses and footprints
  drive later crops. Checkpoint ranking restarts with streaming XY error.

Set `--noise-steps` to change the transition or use `--noise-steps 0` to
start directly in Stage 2. The boundary checkpoint is saved separately as
`stage1_step_020000.pt` with the default schedule.

The matching head adds a learned residual with L2 norm bounded by 0.5 to each normalized
frozen DINO descriptor, then normalizes the result. Both branches start with zero residuals.
The GT projection at the exact UAV patch centre selects one satellite cell.
At least half the pixels must be valid, all four centre pixels must be valid,
and the depth standard deviation must be at most 25% of the mean.
Each frame contributes up to 128 evenly spaced eligible queries. The forward
loss classifies the target cell. The reverse loss credits all selected UAV
patches projecting to that cell. The two directions have equal weight, with
temperature 0.1 and total matching weight 0.1. Training reports exact-cell
`match_recall1`, `match_loss` and `match_queries`. Run `eval/ablation.py` separately to compare satellite inputs. The model checkpoint includes
the head. Ordinary streaming inference skips descriptor computation.

### Stage 2 streaming training

Each clip draws one overlap uniformly from
`train.stream_overlaps` (default `[2, 3, 4, 5, 6, 7]`). The same overlap
applies to every window and pose graph edge in the clip. Set the list to
`[5]` for fixed overlap 5.
`train.log` reports the sampled value as `stream_overlap`.

A clip with N windows contains `8 + (N - 1) * (8 - overlap)` frames.
Each optimizer step consumes one clip of five windows (12–32 frames by default). The sampler indexes starts
with enough consecutive frames for the longest configured clip and decodes
only the sampled length. Shared frames retain
frozen UAV features and solver residuals. The history projection learns from the second window
onward. Cached network states are detached between windows. Each window
contributes differentiable measurements and weights to the joint graph.
A crop that leaves the map ends the clip early. Step counts, scheduling
and validation intervals count optimizer updates.

Set `validation.stream_val_windows` to a mapping such as
`{"default": 10, "industrial9": 50}`. Each scene uses the first validation
sequence and a fixed initial prior. The files in `stream_val/` record global
XY without post-alignment, overlap revisions and displacement RMSE at window
boundaries. The best streaming checkpoint minimizes the mean of per-scene
XY errors across complete runs.

### Confidence-weighted Sim(3) pose graph

Each window has one shared Sim(3) transform. Direct supervision includes
geometry, gravity, scale, alignment, height and matching. With `--stage2 graph` (default),
the clip loss adds the trajectory objective to the average window loss. Translation carries weight 0.1.
Displacement, rotation and log scale each carry weight 1.

With `--stage2 r3`, raw window predictions drive the next crop. Training
collects constraints and skips the graph solve. An adaptation of the
[R³ camera objective](https://arxiv.org/html/2605.26519v2) applies
`c * abs(error) - 0.2 * log(c)` to valid residual components. Here `c`
is the graph residual multiplier, the square root of anchor precision or
the edge inverse sigma. The loss averages anchor and edge components
separately and adds 0.01 times the sum of both means to the window loss.
Anchors cover XY, yaw, tilt and log scale. Edges cover canonical translation
and rotation. Both modes run the same graph at validation and inference.

To compare modes from one Stage 1 checkpoint with the same optimizer state,
use separate output directories and the original GPU count.

```bash
base=experiments/terra3r_from0/stage1_step_020000.pt
GPUS=1 bash train/run.sh --resume "$base" --stage2 graph --output experiments/terra3r_graph
GPUS=1 bash train/run.sh --resume "$base" --stage2 r3 --output experiments/terra3r_r3
```

Use `--resume` to continue either stage with the saved transition step
and objective unless explicitly overridden.
Use `--checkpoint` to initialize from compatible older weights. Missing
confidence heads start at their initial uncertainties and need training.

The absolute confidence MLP projects each camera token to 128 features
and averages across frames. A second projection maps the final SAH view
token to 128 features. Concatenation, LayerNorm and a shared MLP produce
four log variances. No matching descriptors enter the confidence head.
XY and tilt each use two degrees of freedom. The tilt residual is the
difference of unit up vectors. Yaw and log scale each use one degree of
freedom. The predicted pixel scale times GSD is compared in log space
with the first camera's median GT surface distance. Initial standard
deviations are 10 m per horizontal axis, 1 in log scale, 0.2 rad for yaw
and 0.2 for tilt. In graph mode both confidence heads learn solely through
the differentiable graph solve and its trajectory loss. Gradients also reach
the shared features. The learned weights balance competing constraints.
Their implied sigmas require independent calibration before probabilistic use.

Validation reports `xy_coverage95`, the fraction of raw first-camera anchor
errors within 2.448 times the effective per-axis sigma. This diagnostic
does not guarantee 95% coverage. Streaming JSON
records [error, sigma] in metres for each window under `anchor_error_sigma_m`.

Adjacent chunks share one rigid camera measurement. The graph maps the
new chunk j into chunk i with a unit scale ratio, averages rotations in
tangent space and computes the mean offset between shared camera centers.
A soft prior penalizes `(log(s_j) - log(s_i)) / 0.02`. Both absolute scales
remain free to change. There is no per-edge prediction of relative scale.

Following [R³](https://arxiv.org/abs/2605.26519), a pairwise MLP reads the
two camera tokens for each shared frame and separates translation and
rotation reliability. It also sees overlap length and geometric disagreement.
After mean pooling, the head predicts two log variances. We use a grouped
diagonal approximation to the pose information matrix in
[VGGT-μ](https://arxiv.org/abs/2611.36151). Each group shares one precision
across its three axes. Initial standard deviations are 0.001 in canonical
translation units and 0.01 rad for rotation. The camera tokens include
satellite cross-attention updates. The solver treats the anchor and edge
factors separately and ignores their cross-covariance.

Training logs compare per-axis RMS errors at GT chunk transforms with
the effective sigmas of both edge groups. These diagnostics run without
gradients and do not contribute to the loss.
Streaming writes `edge_translation_canonical_sigma` and
`edge_rotation_rad_sigma` starting with the second chunk.

The graph fixes the first camera at Z = 0.
The first chunk already satisfies its anchor. Each following chunk starts
at the height predicted by the relative transform. Two differentiable
damped Gauss–Newton iterations refine all active nodes jointly.
Online inference uses up to `train.stream_windows` nodes (default five).
Once full, the oldest node finalizes its first `8 - overlap` cameras and
provides a fixed boundary for the next solve. The newest window owns shared
frames. At end of stream all remaining poses and clouds are finalized.
The revised pose and footprint drive the next crop. With no absolute
elevation observation, vertical drift can accumulate over long sequences.

Training supervises optimized XYZ translation, frame-to-frame XYZ
displacement, full rotation and log scale. Ground-truth Z is relative to
the first frame of the clip. The graph receives no ground-truth heights.
`windows.jsonl` includes `graph_xyz_m` with Z relative to
the first camera, `graph_rotations` (camera to world), `graph_frame_ids`,
and `graph_scales_m` in the same frame order. Each chunk's scale is
repeated for its cameras at export. Each window records four shared confidence values. The CSV and
point clouds use the same final transforms.

Tiled training targets about 20 GiB per GPU on 24 GiB cards (`train.gpu_target_gib`).
Each rank shares the available activation budget among the remaining windows.
The decoder and dense losses are recomputed during backpropagation. The solver reserves space for decoding, backward
recomputation and recurrent states. It estimates the first call from the state
size, then uses measured allocation growth. Each call can retain its full
activations, selectively save fused attention outputs, or recompute everything.
The budget adapts to each rank's peak allocations at logging intervals.
The target is soft and particularly large windows can still exceed it.

Rank 0 logs the last window’s effective budget in `solver_cache_gib`,
full calls in `cached_calls`, and all other calls in `checkpointed_calls`.
`attention_cache_calls` counts the subset using selective attention caching.
`gpu_peak_gib_by_rank`
reports the interval peak for each GPU.

DINO encodes each active tile with its eight neighbours in one 3×3 positional grid.
Only the centre features enter the cache and solver. A single
shared view token and 324 spatial tokens per tile participate in bidirectional
cross attention and satellite global attention. The height decoder attends
jointly to valid patches, upsamples overlapping tile batches without crop-relative UV
channels and blends the heights along tile boundaries.

Training samples only the first prior in each clip and propagates the graph solution. Each new prior samples an XY offset uniformly over a disk centred on
the first camera. The radius limit is `satellite_crop.xy_noise_max_m`
(default 20 m). Heading, roll, pitch and relative height errors are sampled
independently from symmetric uniform distributions. The default limits are
±20° for heading, ±10° each for roll and pitch, and ±20% for height above
ground. Set any limit to zero to disable that error. The same noisy orientation drives
tile selection and initial SAH readout. Training resamples each epoch.
Validation keeps it fixed. Labels use each predicted crop transform.

For each frame, the ray decoder supplies the camera token and mean spatial
token at the midpoint and final layer. Both heads also receive the predicted
normalized focal lengths (`fx/W`, `fy/H`) with gradients detached. The chunk
uses the mean log pixel scale across all frames. Each camera predicts a unit
up vector, which its predicted camera-to-world rotation maps into the common
reconstruction frame before averaging and normalization. GSD converts pixels
to metres outside the decoder.

For S frames the decoder returns `frame_gravity_camera` and `frame_gravity`
as S × 3 up vectors in camera and shared reconstruction coordinates.
`frame_log_scale` is S × 1 and stores the log of pixels per canonical unit. The shared transform uses the
aggregated gravity and scale for all projections and graph observations.

Direct supervision for the two shared heads uses `gravity_weight` and
`scale_weight` in `loss.geometry_weights`. Both weights default to 0.5 in the tile config. Omitted weights default to zero.
Each frame receives independent supervision before window aggregation.
Its camera-space up target is the third row of its ground-truth camera-to-world
rotation. Each frame uses the first camera’s GT range divided by map GSD as its scale target.
The loss averages per-frame Smooth L1 penalties over valid targets, using beta
0.02 for up-vector distance and 0.05 for log scale. Logs report the frame
means of `gravity_error_deg` and `scale_rel_error` (a fraction).

The frozen DINO encoder interpolates its pretrained position table over
each 3×3 neighbourhood. Each tile always uses the centre of that grid.
Satellite global attention uses sparse 2D RoPE between patches only.
One shared view pools valid tokens without position rotation.
The height decoder adds the frozen DINO centre features to the solver patches
and uses no additional RoPE.

SAH uses continuous patch offsets in the prior heading frame. It rotates
normalized keys with RoPE in patch units and adds a linear projection of
the offsets divided by 256 pixels to the values. Only spatial patches supply keys and values.
The unrotated view query feeds a shared MLP for local XY (256-pixel units)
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
  --indices 0 1 --frames 20
```

Each sample produces `streaming.png` in
`satellite_ablation_step<step>/window_<index>/`. Each column compares a different
satellite input (correct, another scene, or shuffled patches) on the same UAV
frames. The bottom row shows the initial inputs. Later crops apply the same
condition independently. The plots share a map, zoom level and sampled UAV pixels.

`summary.json` reports camera XY RMSE in metres and mean point error in the
initial crop's pixels. Samples longer than eight frames use the full DOP for
GT coverage. The default length comes from the experiment. Use `8 + n * (8 - overlap)`
frames for n crop updates. Sliding inference uses complete windows.
Window indices refer to the dataset built with that length.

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

Each eight-frame window advances by `8 - overlap` frames and extracts a
fresh DOP crop. Solver calls default to 16. A trailing incomplete chunk
is skipped. The first window uses the input prior without adding noise.
Streaming uses the overlapping point clouds
to size and position the next crop.
The first overlapping camera supplies the predicted orientation and XY prior in the new crop.
Each overlapping view starts from its new input tokens plus its previous
`z - x0` residual. All eight views are solved together. Tiled models reuse
cached DINO features and add projected history for previously seen tile IDs.
The latest estimates replace earlier results for overlapping frames.

Outputs are `trajectory.csv`, `windows.jsonl` and per-frame geometry archives.
Use `--animate` to also export `trajectory.gif`.
Streaming stores `z_from_start_m` relative to the first camera of the sequence
in both the CSV and point clouds. Geometry also includes `z_relative_m`
relative to the first camera of each window.
A wholly off-map crop stops the run; old crops are not reused. Fixed/adaptive
crop policies, anchor/memory caches and refresh logic have been removed. Real trained-weight
localization accuracy has not yet been validated in this workspace.

### Streaming point clouds

Add `--visualize` to `eval/streaming.py` to write point clouds, an interactive
HTML page and a 2D projection after the flight. Rebuild the visualization
from existing metric archives without loading a checkpoint with

```bash
python -m eval.visualize_stream --out path/to/stream --dop path/to/original.tif --voxel 0.2
```

The input directory must contain `trajectory.csv` and `geometry/<frame_id>.npz`
with `xy_m`, `z_from_start_m` and `rgb`. Use the original map in the same CRS.
The newest window owns shared frames. Each window contributes its leading
`8 - overlap` frames, and the last contributes all eight. Each frame is written
once, using its owner's final graph transform for both points and camera.
No ground truth or additional registration is used.

- `cloud_raw.ply` retains finite observations with the original colours.
- `cloud_fused.ply` skips depth edges and keeps the measured point closest
  to each 3D voxel centre. Both PLY files store double-precision map XY
  and height relative to the starting camera. Temporary disk partitions
  allow revisits to the same location to share voxels across the flight.
- `predicted_cloud_and_cameras.html` shows the fused scene with the camera
  path. The existing viewer loads Three.js from a CDN.
- `trajectory_pointcloud_on_dop.png` projects the path and sampled points
  through the GeoTIFF affine. Both previews sample up to 300,000 points.

Older metric archives without a depth edge mask use camera-to-point distance
to estimate discontinuities. Regenerating previews replaces these four
outputs and leaves the per-frame archives and trajectory unchanged.

## Attribution

Terra3R builds on [Solv3R](https://github.com/ubc-vision/solv3r) and
[DVLT](https://github.com/nv-tlabs/dvlt). Source files retain their upstream
copyright and license notices, including the retained viewer and adapted
DINOv2, MoGe and camera-conversion components. See `LICENSE` and file headers.
