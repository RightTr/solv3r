"""Visualize offline or incremental Terra3R reconstruction on one UAV sequence.

Example:
  python eval/terra_ablation.py --device cuda:0
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from dataloader import TerraDataset
from terra3r.network import Terra3RNetwork
from terra3r.network.sah import satellite_uv_to_xy
from roma import GRMInitializer
from train.train import move, predict


def subset_frames(sample, count):
    per_frame = ("rgb", "depth", "K", "poses", "absolute_poses", "frame_ids", "timestamps")
    return {key: value[:count] if key in per_frame else value for key, value in sample.items()}


def evaluate_prefixes(model, matching, sample, calls, mode, step):
    """Incremental re-solves growing prefixes; no hidden state is carried between prefixes."""
    frames = len(sample["rgb"])
    per_frame_tokens = matching.shape[0] // frames
    counts = [frames] if mode == "offline" else list(range(step, frames, step)) + [frames]
    results = []
    for count in counts:
        window = subset_frames(sample, count)
        prediction, _ = predict(model, window, steps=calls,
                                match_initial=matching[:count * per_frame_tokens])
        results.append((count, prediction))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("offline", "incremental", "streaming"), default="offline")
    parser.add_argument("--config", default="train/config/long_16.json")
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--incremental-step", type=int, default=1)
    parser.add_argument("--split", default="train/config/movingdrone_tiles_split.json")
    parser.add_argument("--sequence", default="/mnt/Data/RIght/MovingDrone_Tiles/rural1/tile01")
    parser.add_argument("--start-frame", type=int, default=120)
    parser.add_argument("--frame-step", type=int, default=1)
    parser.add_argument("--checkpoint", default="experiments/terra3r_stage3/latest.pt")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--calls", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--out", default="experiments/terra3r_stage3/val_visualization/rural1_tile01")
    args = parser.parse_args()
    if args.mode == "streaming":
        raise SystemExit("Streaming mode is reserved and has not been implemented.")
    if args.frames < 1 or args.incremental_step < 1:
        parser.error("--frames and --incremental-step must be positive")
    config = json.loads(Path(args.config).read_text())
    split = json.loads(Path(args.split).read_text())
    if args.sequence not in split["val"]:
        raise ValueError(f"Sequence must be in the validation split: {args.sequence}")
    # stride=1 selects the requested start frame exactly; this window mirrors the LoGeR rural1 example.
    dataset = TerraDataset([args.sequence], frames=args.frames, stride=1, frame_step=args.frame_step,
                           image_size=config["train"]["image_size"],
                           crop_max_side=config["train"]["crop_max_side"])
    start = next((i for i, (_, ids) in enumerate(dataset.dataset.index)
                  if ids[0] == args.start_frame), None)
    if start is None:
        raise ValueError(f"No 8-frame window starts at frame {args.start_frame}")
    sample_cpu = dataset[start]
    device = torch.device(args.device)
    sample = move(sample_cpu, device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model_config = config["model"]
    grm = {**model_config["grm"], **config["stages"]["2"].get("grm", {})}
    model = Terra3RNetwork(enable_grm=True, grm=grm)
    weights = {key.replace("block.geom.", "block.grm.", 1): value
               for key, value in checkpoint["model"].items()}
    weights.pop("sah.pool_query", None)
    obsolete = ('sah.history_slots', 'sah.history_read.', 'sah.history_modulation.',
                'sah.memory_write.', 'sah.memory_gate')
    weights = {key: value for key, value in weights.items() if not key.startswith(obsolete)}
    if 'sah.recurrent_delta_head.weight' in weights:
        weights.pop('sah.recurrent_delta_head.weight')
        weights.pop('sah.recurrent_delta_head.bias')
    info = model.load_state_dict(weights, strict=False)
    history = ("sah.history_slots", "sah.history_read.", "sah.history_modulation.",
               "sah.memory_write.", "sah.memory_gate", "sah.recurrent_delta_head.")
    missing = [key for key in info.missing_keys if not key.startswith(history)]
    if missing or info.unexpected_keys:
        raise RuntimeError(f"Checkpoint mismatch: missing={missing}, unexpected={info.unexpected_keys}")
    model = model.to(device).eval()
    initializer = GRMInitializer(**config["roma_teacher"], device=device)
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)

    satellite = sample_cpu["satellite"].permute(1, 2, 0).numpy()
    height, width = satellite.shape[:2]
    bounds = sample["satellite_bounds"]
    gt_xy = sample["absolute_poses"][:, :2, 3].float()
    gt_pixel = (torch.stack(((gt_xy[:, 0] - bounds[0]) / (bounds[2] - bounds[0]) * (width - 1),
                             (bounds[3] - gt_xy[:, 1]) / (bounds[3] - bounds[1]) * (height - 1)), -1)
                .cpu().numpy())

    colors = plt.cm.turbo(np.linspace(0.05, 0.95, len(args.calls)))
    records = {}
    restored_clouds = {}
    figure, axes = plt.subplots(1, len(args.calls), figsize=(7 * len(args.calls), 7), squeeze=False,
                                constrained_layout=True)
    autocast = torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    with torch.no_grad(), autocast:
        matching = initializer(sample, device)
        for axis, calls, color in zip(axes[0], args.calls, colors):
            prefix_results = evaluate_prefixes(model, matching, sample, calls, args.mode, args.incremental_step)
            prediction = prefix_results[-1][1]
            prefix_metrics = []
            for count, result in prefix_results:
                prefix_xy = satellite_uv_to_xy(result["camera_sat_uv"].float(), bounds)
                prefix_error = (prefix_xy - gt_xy[:count]).norm(dim=-1)
                prefix_metrics.append({"frames": count, "camera_error_mean_m": float(prefix_error.mean())})
            camera_xy = satellite_uv_to_xy(prediction["camera_sat_uv"].float(), bounds).cpu().numpy()
            error = np.linalg.norm(camera_xy - gt_xy.cpu().numpy(), axis=-1)
            point_xy = satellite_uv_to_xy(prediction["pointmap_sat_uv"].float(), bounds).cpu().numpy()
            point_rgb = sample_cpu["rgb"].permute(0, 2, 3, 1).numpy()
            # Subsample dense point projections so the map stays readable.
            point_xy = point_xy[:, ::8, ::8].reshape(-1, 2)
            point_rgb = point_rgb[:, ::8, ::8].reshape(-1, 3)
            point_xy = np.column_stack(((point_xy[:, 0] - bounds[0].item()) /
                                        (bounds[2] - bounds[0]).item() * (width - 1),
                                        (bounds[3].item() - point_xy[:, 1]) /
                                        (bounds[3] - bounds[1]).item() * (height - 1)))
            phi = prediction["geo_state"]["phi"].float()
            sah_scale = float(phi[5].exp().cpu())
            # phi maps model-plane coordinates to square-normalized satellite UV.
            # One model unit therefore spans sah_scale * satellite_extent metres.
            metric_per_model_unit = float((bounds[2:] - bounds[:2]).max().cpu()) * sah_scale
            cloud = prediction["world_points"][:, ::8, ::8].float().cpu().numpy().reshape(-1, 3)
            cloud_rgb = sample_cpu["rgb"].permute(0, 2, 3, 1).numpy()[:, ::8, ::8].reshape(-1, 3)
            restored_clouds[str(calls)] = (cloud * metric_per_model_unit, cloud_rgb)

            axis.imshow(satellite, alpha=0.62)
            axis.scatter(*point_xy.T, c=np.clip(point_rgb, 0, 1), s=2, alpha=0.65,
                         linewidths=0, rasterized=True, zorder=1)
            axis.plot(*gt_pixel.T, "o-", color="#111827", linewidth=2.5, markersize=5,
                      label="GT camera", zorder=3)
            pred_pixel = np.column_stack(((camera_xy[:, 0] - bounds[0].item()) /
                                          (bounds[2] - bounds[0]).item() * (width - 1),
                                          (bounds[3].item() - camera_xy[:, 1]) /
                                          (bounds[3] - bounds[1]).item() * (height - 1)))
            axis.plot(*pred_pixel.T, "o-", color=color, linewidth=2.5, markersize=5,
                      label=f"Terra3R · {calls} calls · {error.mean():.1f} m", zorder=4)
            x0 = min(0.0, float(gt_pixel[:, 0].min()), float(pred_pixel[:, 0].min()))
            x1 = max(float(width), float(gt_pixel[:, 0].max()), float(pred_pixel[:, 0].max()))
            y0 = min(0.0, float(gt_pixel[:, 1].min()), float(pred_pixel[:, 1].min()))
            y1 = max(float(height), float(gt_pixel[:, 1].max()), float(pred_pixel[:, 1].max()))
            pad = max(x1 - x0, y1 - y0) * 0.04
            axis.set(xlim=(x0 - pad, x1 + pad), ylim=(y1 + pad, y0 - pad),
                     title=f"{calls} solver calls",
                     xlabel="satellite crop x (px)", ylabel="satellite crop y (px)")
            axis.legend(loc="upper right", fontsize=9, framealpha=0.92)
            records[str(calls)] = {
                "prefixes": prefix_metrics,
                "camera_xy_m": camera_xy.tolist(),
                "camera_error_m": error.tolist(),
                "camera_error_mean_m": float(error.mean()),
                "sah_scale_normalized_uv_per_model_unit": sah_scale,
                "sah_metric_scale_m_per_model_unit": metric_per_model_unit,
            }
            del prediction

    sequence_name = f"{Path(args.sequence).parent.name}/{Path(args.sequence).name}"
    figure.suptitle(f"{sequence_name} · frames {sample_cpu['frame_ids'].tolist()} · "
                    "RGB projected points and camera trajectory", fontsize=13)
    figure.savefig(output / "ablation_solver_calls.png", dpi=170, bbox_inches="tight")
    plt.close(figure)

    cloud_fig = plt.figure(figsize=(7 * len(args.calls), 6), constrained_layout=True)
    for index, (calls, color) in enumerate(zip(args.calls, colors), start=1):
        cloud_ax = cloud_fig.add_subplot(1, len(args.calls), index, projection="3d")
        cloud, rgb = restored_clouds[str(calls)]
        # Robust limits prevent a few uncertain depth points from flattening the cloud.
        limits = np.percentile(cloud, [2, 98], axis=0)
        center = limits.mean(axis=0)
        cloud = cloud - center
        radius = max(float((limits[1] - limits[0]).max()) / 2, 1e-3)
        keep = np.all(np.abs(cloud) <= radius * 1.25, axis=1)
        cloud_ax.scatter(*cloud[keep].T, c=np.clip(rgb[keep], 0, 1), s=2.0,
                         alpha=0.82, linewidths=0, rasterized=True)
        cloud_ax.set(xlim=(-radius, radius), ylim=(-radius, radius),
                     zlim=(-radius, radius), xlabel="X rel. (m)", ylabel="Y rel. (m)", zlabel="Z rel. (m)",
                     title=f"{calls} calls · SAH scale {records[str(calls)]['sah_scale_normalized_uv_per_model_unit']:.3g}")
        cloud_ax.set_box_aspect((1, 1, 1))
    cloud_fig.suptitle("RGB point clouds with metric scale recovered from predicted SAH", fontsize=13)
    cloud_fig.savefig(output / "pointcloud_sah_scale.png", dpi=160, bbox_inches="tight")
    plt.close(cloud_fig)

    summary = {
        "mode": args.mode,
        "incremental_method": "independent growing-prefix solves" if args.mode == "incremental" else None,
        "sequence": args.sequence,
        "checkpoint": args.checkpoint,
        "checkpoint_step": checkpoint["step"],
        "frame_ids": sample_cpu["frame_ids"].tolist(),
        "satellite_crop_box_xyxy": sample_cpu["satellite_crop_box"].tolist(),
        "satellite_bounds_xyxy_m": bounds.cpu().tolist(),
        "camera_gt_xy_m": gt_xy.cpu().tolist(),
        "solver_calls": records,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"output": str(output), "checkpoint_step": checkpoint["step"],
                      "mean_camera_error_m": {key: value["camera_error_mean_m"]
                                               for key, value in records.items()}}, indent=2))


if __name__ == "__main__":
    main()
