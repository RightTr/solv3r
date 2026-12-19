# Terra3R Ortho

Terra3R reconstructs UAV geometry and aligns it to a georeferenced satellite
crop. The original Solv3R model, solver, model-specific demos and benchmark
entry points have been removed. Its browser viewer remains in `terra3r/viewer`.

## Code

- `terra3r/network`: frozen DINO encoders, recurrent UAV/satellite solver,
  bidirectional cross attention, geometry heads, SAH and satellite height head.
- `terra3r/loss`: relative geometry, satellite alignment and relative height.
- `terra3r/satellite`: rotated metric crops, noisy first-frame initialization,
  GeoTIFF window reading and crop update policies.
- `terra3r/images.py`: image/video loading and resizing.
- `terra3r/export.py`: NPZ, PLY and simple HTML exports.
- `terra3r/viewer`: packed HTML viewer, point/camera controls and animation assets.
- `train`: Terra3R training and validation.
- `eval`: offline, incremental, streaming and recursive satellite-crop inference.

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

## Fixed satellite crop inference

```bash
python eval/terra3r_inference.py --mode offline \
  --images /data/frames --satellite /data/crop.png --gsd 0.2 \
  --checkpoint /data/best.pt --out outputs/offline --html
```

This exports trajectory diagnostics and, with `--html`, a point-cloud HTML
viewer and PLY. Incremental and streaming modes are also supported. The separate
packed viewer remains available through `terra3r.viewer.page.write_html` and
`terra3r.viewer.pack`.

## Recursive satellite crops

```bash
python eval/recursive_crop.py \
  --images /data/frames --dop /data/map.tif \
  --prior /data/first_prior.json --checkpoint /data/best.pt \
  --out outputs/recursive
```

The prior JSON contains the first frame's `xy`, `heading_rad`, `agl`, `K` and
source `image_hw`. XY uses the DOP's projected metric CRS; heading is the camera
right-axis angle from projected +X; AGL is in metres. The DOP must contain three
uint8 RGB bands. Intrinsics are scaled with the image resize.

Defaults are 8 frames per window, 2 overlapping frames and 16 calls. Only the
first window adds prior noise. Later windows use predicted XY, camera heading
and camera-to-surface height. UAV/satellite solver states restart per window.
For an already noisy deployment prior, set all three noise arguments to zero:
`--xy-noise-std-m 0 --heading-noise-std-deg 0 --agl-relative-noise-std 0`.

Outputs are `trajectory.csv`, `windows.jsonl` and per-frame geometry archives.
Geometry Z is relative to the window's first camera, not absolute altitude.
Wholly off-map subsequent crops reuse the previous crop. Real trained-weight
localization accuracy has not yet been validated in this workspace.

## Attribution

Terra3R builds on [Solv3R](https://github.com/ubc-vision/solv3r) and
[DVLT](https://github.com/nv-tlabs/dvlt). Source files retain their upstream
copyright and license notices, including the retained viewer and adapted
DINOv2, MoGe and camera-conversion components. See `LICENSE` and file headers.
