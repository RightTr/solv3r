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
  --config train/config/default.json
```

Set the data split and released base checkpoint paths in the configuration.
Base-weight name remapping lives in `train/terra3r_utils.py`; loading those
weights does not require the original Solv3R Python implementation.

The default configuration uses 8 frames and 16 solver calls. The loss combines
relative geometry, satellite alignment and relative satellite height; there is
no explicit matching head/loss. Full backpropagation and RDD are supported.
The finetune configuration retains its variable frame counts and additional
camera XY / point-3D alignment supervision.

Training and validation share one satellite crop per UAV window. Following
[MoM Appendix B.2](https://arxiv.org/html/2612.28885v1#A2.SS2), each sequence
gets a uniform XY shift plus Ornstein–Uhlenbeck drift. Each window reads the
offset at its first frame using the original video FPS. The defaults here are
20 m per-axis standard deviation for the uniform shift, 5 m for the drift and
a 5 s correlation time. Training resamples the trajectory each epoch.
Validation keeps it fixed. The same noisy position drives cropping and SAH
initialization. Labels use the resulting crop transform. Validation and
ablation report first-camera errors for the crop center, prior and prediction.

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
source `image_hw`. XY uses the DOP's projected metric CRS; heading is the camera
right-axis angle from projected +X; AGL is in metres. The DOP must contain three
uint8 RGB bands. Intrinsics are scaled with the image resize.

Every chunk contains exactly 8 frames, overlaps the previous chunk by 2 frames,
and extracts a fresh DOP crop. Frame ranges are 0–7, 6–13, 12–19, etc. Solver
calls default to 16. A trailing incomplete chunk is skipped. The first window
uses the input prior without adding noise. Streaming and incremental inference both
use the last two predicted point clouds to size and position the next crop.
The first overlapping camera supplies heading and an XY prior in the new crop.
Each overlapping view starts from its new input tokens plus its previous
`z - x0` residual. All eight views are solved together with fresh satellite tokens.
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
