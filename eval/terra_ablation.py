"""One-shot Terra3R satellite ablation: direct SAH 2D cloud and trajectory."""
import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from solv3r.model import Solv3R, cameras_from_pose_enc
from terra3r.network import Terra3RNetwork
from terra3r.network.sah import satellite_uv_to_xy
from terra3r.loss.spatial import matching_recall
from train.train import geographic_errors, move, predict, refinement_errors, scale_metrics


def pixels(xy, bounds, shape):
    height, width = shape
    xmin, ymin, xmax, ymax = bounds
    return np.column_stack(((xy[:, 0] - xmin) / (xmax - xmin) * (width - 1),
                            (ymax - xy[:, 1]) / (ymax - ymin) * (height - 1)))


def fit_sim3(src, dst):
    """Fit one 3D similarity to all camera centres, then reuse it for the cloud."""
    src, dst = np.asarray(src, dtype=np.float64), np.asarray(dst, dtype=np.float64)
    src_mean, dst_mean = src.mean(0), dst.mean(0)
    src_zero, dst_zero = src - src_mean, dst - dst_mean
    u, singular, vt = np.linalg.svd(dst_zero.T @ src_zero / len(src))
    reflection = np.diag((1., 1., np.sign(np.linalg.det(u @ vt))))
    rotation = u @ reflection @ vt
    variance = np.mean(np.sum(src_zero ** 2, axis=1))
    if variance <= 1e-12:
        raise ValueError("Solv3R camera centres have zero variance; cannot fit Sim(3)")
    scale = float(np.sum(singular * np.diag(reflection)) / variance)
    translation = dst_mean - scale * rotation @ src_mean
    return scale, rotation, translation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="experiments/terra3r_joint_stage1/best.pt")
    parser.add_argument("--config", default="train/config/default.json")
    parser.add_argument("--sequence", default="/mnt/Data/RIght/MovingDrone_Tiles/rural1/tile01")
    parser.add_argument("--start-frame", type=int, default=120)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--frame-step", type=int, default=1,
                        help="Sample one UAV frame every N video frames")
    parser.add_argument("--conditions", choices=("correct", "all"), default="all")
    parser.add_argument("--point-stride", type=int, default=4)
    parser.add_argument("--include-joint-ablations", action="store_true",
                        help="Compare zero UAV feedback and zero joint gates on the correct DOP")
    parser.add_argument("--wrong-dop", default="/mnt/Data/RIght/MovingDrone_Tiles/airport10/tile04/dop.jpg")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--calls", type=int, default=16)
    parser.add_argument("--include-solv3r", action="store_true",
                        help="Add original Solv3R with one GT-fitted Sim(3) over all input frames")
    parser.add_argument("--solv3r-checkpoint", default=None)
    parser.add_argument("--solv3r-calls", type=int, default=16)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    from dataloader import TerraDataset

    config = json.loads(Path(args.config).read_text())
    split = json.loads(Path(config["paths"]["split"]).read_text())
    if args.sequence not in split["val"]:
        raise ValueError("Sequence must be in the validation split")
    dataset = TerraDataset([args.sequence], frames=args.frames, stride=1,
                           frame_step=args.frame_step,
                           image_size=config["train"]["image_size"],
                           crop_max_side=config["train"]["crop_max_side"])
    index = next(i for i, (_, ids) in enumerate(dataset.dataset.index) if ids[0] == args.start_frame)
    source = dataset[index]
    correct = source["satellite"].permute(1, 2, 0).numpy()
    height, width = correct.shape[:2]
    inputs = {"correct": correct}
    if args.conditions == "all":
        with Image.open(args.wrong_dop) as image:
            if image.width < width or image.height < height:
                raise ValueError("Wrong DOP is smaller than the correct satellite crop")
            left, top = (image.width - width) // 2, (image.height - height) // 2
            wrong = np.asarray(image.crop((left, top, left + width, top + height)).convert("RGB")) / 255.
        if height % 14 or width % 14:
            raise ValueError("The satellite crop must be divisible into 14-pixel patches")
        rows, cols = height // 14, width // 14
        patches = correct.reshape(rows, 14, cols, 14, 3).transpose(0, 2, 1, 3, 4).reshape(-1, 14, 14, 3)
        permutation = np.random.default_rng(42).permutation(len(patches))
        shuffled = patches[permutation].reshape(rows, cols, 14, 14, 3).transpose(0, 2, 1, 3, 4).reshape(height, width, 3)
        inputs.update(wrong=wrong, shuffled=shuffled)

    if args.include_joint_ablations:
        inputs.update(no_z_feedback=correct, no_joint=correct)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = Terra3RNetwork(joint={"interval": checkpoint.get("joint_interval", 4)})
    model.load_state_dict(checkpoint["model"], strict=True)
    device = torch.device(args.device)
    model = model.to(device).eval()
    output = Path(args.out or f"experiments/terra3r_ablation/step{checkpoint['step']:06d}_"
                           f"{Path(args.sequence).parent.name}_{Path(args.sequence).name}")
    output.mkdir(parents=True, exist_ok=True)
    bounds = source["satellite_bounds"].numpy()
    gt_xy = source["absolute_poses"][:, :2, 3].numpy()
    gt_px = pixels(gt_xy, bounds, (height, width))
    rgb = (source["rgb"].permute(0, 2, 3, 1).numpy()
           [:, ::args.point_stride, ::args.point_stride].reshape(-1, 3))
    records = {}
    pointmaps = {}
    panels = len(inputs) + int(args.include_solv3r)
    figure, axes = plt.subplots(1, panels, figsize=(7 * panels, 7), constrained_layout=True)
    axes = np.atleast_1d(axes)
    terra_axes = axes[1:] if args.include_solv3r else axes
    gate_z = model.block.joint_adapter.gate_z.detach().clone()
    gate_s = model.block.joint_adapter.gate_s.detach().clone()
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for axis, (name, image) in zip(terra_axes, inputs.items()):
            model.block.joint_adapter.gate_z.copy_(torch.zeros_like(gate_z) if name in ("no_z_feedback", "no_joint") else gate_z)
            model.block.joint_adapter.gate_s.copy_(torch.zeros_like(gate_s) if name == "no_joint" else gate_s)
            sample_cpu = {**source, "satellite": torch.from_numpy(np.ascontiguousarray(image))
                          .permute(2, 0, 1).float()}
            sample = move(sample_cpu, device)
            prediction, sat = predict(model, sample, steps=args.calls)
            camera = satellite_uv_to_xy(prediction["camera_sat_uv"].float(), sample["satellite_bounds"]).cpu().numpy()
            pointmap = satellite_uv_to_xy(prediction["pointmap_sat_uv"].float(),
                                          sample["satellite_bounds"]).cpu().numpy()
            pointmap = pointmap[:, ::args.point_stride, ::args.point_stride].reshape(-1, 2)
            pointmaps[name] = pointmap
            point_px = pixels(pointmap, bounds, (height, width))
            camera_px = pixels(camera, bounds, (height, width))
            metrics = {**geographic_errors(prediction, sample), **scale_metrics(prediction, sample),
                       **refinement_errors(prediction, sample)}
            if name not in ("wrong", "shuffled"):
                metrics.update(matching_recall(model.correspondence, sat["uav_patches"], sat["state"],
                                               sat["xy"], sample, patch_size=model.patch_size))
            metrics["camera_xy_mean_m"] = float(np.linalg.norm(camera - gt_xy, axis=1).mean())
            records[name] = {"metrics": metrics, "camera_xy_m": camera.tolist(),
                             "sah_scale": float(prediction["geo_state"]["scale"].float().cpu())}
            # All panels use the same correct DOP underlay, as in the LoGeR evaluation.
            axis.imshow(correct, alpha=.55)
            axis.scatter(*point_px.T, c=np.clip(rgb, 0, 1), s=2, alpha=.7,
                         linewidths=0, rasterized=True)
            axis.plot(*gt_px.T, "o-", color="#111827", linewidth=2, markersize=4, label="GT")
            axis.plot(*camera_px.T, "o-", color="#ec008c", linewidth=2, markersize=4,
                      label=f"Prediction · {metrics['camera_xy_mean_m']:.1f} m")
            pad = max(height, width) * .04
            axis.set(xlim=(min(0, gt_px[:, 0].min(), camera_px[:, 0].min()) - pad,
                           max(width, gt_px[:, 0].max(), camera_px[:, 0].max()) + pad),
                     ylim=(max(height, gt_px[:, 1].max(), camera_px[:, 1].max()) + pad,
                           min(0, gt_px[:, 1].min(), camera_px[:, 1].min()) - pad),
                     title=name.capitalize(), xlabel="DOP crop x (px)", ylabel="DOP crop y (px)")
            axis.legend(fontsize=9)
            print(f"{name}: {metrics}", flush=True)
    if args.include_solv3r:
        # Release Terra before loading the optional Solv3R baseline.
        del model, prediction, sample, sat
        if device.type == "cuda":
            torch.cuda.empty_cache()
        baseline = Solv3R.from_pretrained(args.solv3r_checkpoint or config["paths"]["checkpoint"],
                                          device=device)
        with torch.no_grad():
            context = baseline.encode(source["rgb"].to(device))
            solved = baseline.solve(context, calls=args.solv3r_calls)
            decoded = baseline.decode(solved, context)
            cameras, _ = cameras_from_pose_enc(decoded["pose_enc"], source["rgb"].shape[-2:])
            local_camera = cameras[:, :3, 3].float().cpu().numpy()
            local_points = decoded["world_points"][:, ::args.point_stride, ::args.point_stride]
            local_points = local_points.float().cpu().numpy().reshape(-1, 3)
        gt_camera = source["absolute_poses"][:, :3, 3].numpy()
        sim_scale, sim_rotation, sim_translation = fit_sim3(local_camera, gt_camera)
        aligned_camera = sim_scale * local_camera @ sim_rotation.T + sim_translation
        aligned_points = sim_scale * local_points @ sim_rotation.T + sim_translation
        camera = aligned_camera[:, :2]
        pointmap = aligned_points[:, :2]
        point_px = pixels(pointmap, bounds, (height, width))
        camera_px = pixels(camera, bounds, (height, width))
        camera_error = np.linalg.norm(camera - gt_xy, axis=1)
        records["solv3r"] = {"metrics": {"camera_xy_mean_m": float(camera_error.mean()),
                                         "camera_xy_rmse_m": float(np.sqrt(np.mean(camera_error ** 2)))},
                              "camera_xy_m": camera.tolist(),
                              "alignment": "single_3d_sim3_fit_to_all_camera_centres",
                              "sim3_scale": sim_scale,
                              "sim3_rotation": sim_rotation.tolist(),
                              "sim3_translation_m": sim_translation.tolist(),
                              "calls": args.solv3r_calls,
                              "checkpoint": baseline.source}
        axis = axes[0]
        axis.imshow(correct, alpha=.55)
        axis.scatter(*point_px.T, c=np.clip(rgb, 0, 1), s=2, alpha=.7,
                     linewidths=0, rasterized=True)
        axis.plot(*gt_px.T, "o-", color="#111827", linewidth=2, markersize=4, label="GT")
        axis.plot(*camera_px.T, "o-", color="#ec008c", linewidth=2, markersize=4,
                  label=f"Solv3R · {camera_error.mean():.1f} m")
        axis.set(title="Solv3R · one GT Sim(3)", xlabel="DOP crop x (px)", ylabel="DOP crop y (px)")
        axis.legend(fontsize=9)
        print(f"solv3r: camera_xy_mean_m={camera_error.mean():.3f}, sim3_scale={sim_scale:.4f}", flush=True)
        pad = max(height, width) * .04
        for axis in axes:
            axis.set(xlim=(-pad, width + pad), ylim=(height + pad, -pad))
    figure.suptitle(f"{Path(args.sequence).parent.name}/{Path(args.sequence).name} · "
                    f"{args.frames} frames from {source['frame_ids'][0]} to {source['frame_ids'][-1]} "
                    f"· Terra step {checkpoint['step']} · {args.calls} calls")
    figure.savefig(output / ("sah_solv3r_2d.png" if args.include_solv3r else "sah_2d.png"),
                   dpi=160, bbox_inches="tight")
    plt.close(figure)
    correct_camera = np.asarray(records["correct"]["camera_xy_m"])
    for name in inputs:
        if name == "correct":
            continue
        camera = np.asarray(records[name]["camera_xy_m"])
        records[name]["mean_camera_change_from_correct_m"] = float(
            np.linalg.norm(camera - correct_camera, axis=1).mean())
        records[name]["mean_point_change_from_correct_m"] = float(
            np.linalg.norm(pointmaps[name] - pointmaps["correct"], axis=1).mean())
    (output / ("metrics_4panel.json" if args.include_solv3r else "metrics.json")).write_text(json.dumps({"checkpoint": args.checkpoint,
        "checkpoint_step": checkpoint["step"], "sequence": args.sequence,
        "frame_ids": source["frame_ids"].tolist(), "frame_step": args.frame_step,
        "wrong_dop": args.wrong_dop if args.conditions == "all" else None,
        "point_stride": args.point_stride,
        "joint_ablation": {"no_z_feedback": "gate_z=0", "no_joint": "gate_z=gate_s=0"}
                          if args.include_joint_ablations else None,
        "alignment": ("solv3r_single_3d_sim3_gt_fit;_terra_direct_sah_no_gt_fit"
                      if args.include_solv3r else "direct_sah_no_gt_fit"),
        "conditions": records}, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
