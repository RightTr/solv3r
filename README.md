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

Set the data split and released base checkpoint paths in the configuration.
Base-weight name remapping lives in `train/terra3r_utils.py`; loading those
weights does not require the original Solv3R Python implementation.

The default training configuration uses 55,000 optimizer steps, 8 frames
per chunk and 16 solver calls. Training supervises relative geometry,
camera and point XY, relative satellite height and overlapping cameras.
Tile training uses full backpropagation
through the supervised calls. Non-tiled models also support RDD.
The finetune configuration retains its variable frame counts and additional
camera XY / point-3D alignment supervision.

Each tiled solver call runs satellite-to-UAV and UAV-to-satellite cross attention
followed by global attention across the active tiles. DINO encodes each tile
independently. The mosaic has one shared view token followed by 324 spatial
tokens per 252-pixel tile. SAH reads the shared view after the final call.
Streaming carries the latest view once per flight and saves spatial states
by tile ID. Both use the same history projection.
The height decoder attends jointly to valid patches using mosaic coordinates.
It scatters their features into a single grid before convolutional upsampling
and zeros missing patches in the final relative height map.

With `--config train/config/tiles.json`, each sample uses one 8-frame chunk
and one crop. The default `--joint-mask-prob 0.5` selects half the samples
on average for joint UAV and tile masking. For these samples, calls 1–8 run
without gradients on frames 0–3 and the active tiles intersecting their
estimated ground footprints. Training uses relative camera motion anchored
to the noisy first pose to select these tiles. If all tiles are visible and
there is more than one, a random outer row or column is hidden. The prefix
gets its own local tile coordinates. DINO encodes each image and tile once.

Calls 9–16 see frames 2–7 and the full crop. Frame 2 becomes the reference.
The prefix prediction supplies the new gravity and heading priors. The
overlapping frames carry their UAV residuals. The shared view and returning
tiles start from `S0 + history_proj(H)` via the streaming cache. New tiles
start at `S0`. History is detached and discarded after each sample. Geometry
and alignment use the six current frames. The height target retains all eight
frames to supervise previously observed terrain. For overlapping cameras,
`lambda_overlap` (0.25) weights a smooth L1 loss on XY error in metres plus
any increase over the detached prefix error. This includes off-crop cameras.
The transition simulates a crop change within one mosaic. It does not sample
a second window or crop the map from predicted points.

Ordinary training samples and the main validation run use all eight frames
for 16 calls. With masking enabled, validation also compares the same
transition with and without latent history at a fixed predicted pose prior.
`stream_history_gain_m` is the decrease in mean XY error on the four new
frames. Positive values favor history. `stream_overlap_before_m` and
`stream_overlap_after_m` track the two returning cameras. These metrics
do not affect checkpoint selection. Use `--joint-mask-prob 0` to disable both
masked training and the extra comparison.

Training and validation share one satellite crop per UAV window. Following
[MoM Appendix B.2](https://arxiv.org/html/2612.28885v1#A2.SS2), each sequence
gets a uniform XY shift plus Ornstein–Uhlenbeck drift. Each window reads the
offset at its first frame using the original video FPS. The defaults here are
20 m per-axis standard deviation for the uniform shift, 5 m for the drift and
a 5 s correlation time. Each window starts from its first ground-truth camera
rotation. Independent Gaussian errors have standard deviations of 20° for
heading and 10° each for roll and pitch. The same noisy orientation drives
the crop, prefix tile mask and initial SAH readout. Training resamples each epoch.
Validation keeps it fixed. In tiled training, `train.tile_expand_prob` (0.5)
extends the crop by one tile on a random side before coverage filtering. Validation and inference
skip this augmentation. Labels use the resulting crop transform.

The tiled SAH reads the shared view token and predicts eight values. Gravity,
yaw and log scale refine the pose prior. The last two values directly predict
the first camera's XY in normalized mosaic coordinates, which are converted
to pixels without clipping. The XY prior selects tiles and provides the
evaluation baseline. The map decoder predicts relative height only.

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
All three inference noise arguments default to zero; nonzero values are only
needed for explicit noise robustness experiments. Training retains crop noise.

Outputs are `trajectory.csv`, `windows.jsonl` and per-frame geometry archives.
Geometry Z is relative to the window's first camera, not absolute altitude.
A wholly off-map crop stops the run; old crops are not reused. Fixed/adaptive
crop policies, anchor/memory caches and refresh logic have been removed. Real trained-weight
localization accuracy has not yet been validated in this workspace.

## Attribution

Terra3R builds on [Solv3R](https://github.com/ubc-vision/solv3r) and
[DVLT](https://github.com/nv-tlabs/dvlt). Source files retain their upstream
copyright and license notices, including the retained viewer and adapted
DINOv2, MoGe and camera-conversion components. See `LICENSE` and file headers.
