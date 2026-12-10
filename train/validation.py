"""Select a deterministic satellite crop from another DOP for validation."""
from torch.utils.data import Subset


class WrongSatellite:
    def __init__(self, dataset):
        base = dataset.dataset if isinstance(dataset, Subset) else dataset
        self.dataset = base
        windows = base.dataset
        self.candidates = []
        seen = set()
        for index in range(len(base)):
            sequence = windows.index[index][0]
            path = windows.load_dop(sequence)['dop_path']
            if path not in seen:
                seen.add(path)
                self.candidates.append((path, index))
                if len(self.candidates) == 2:
                    break
        self.images = {}

    def image(self, dop_path):
        for path, index in self.candidates:
            if path != dop_path:
                if path not in self.images:
                    self.images[path] = self.dataset[index]['satellite']
                return self.images[path]
        return None


"""Camera trajectory metrics in per-window canonical units."""
import math
import torch

from terra3r.network.cameras import pose_enc_to_extri_intri
from terra3r.network.cameras import canonicalize_geometry


def _poses_and_scales(outputs, targets, canonical_options=None):
    encoding = outputs['pose_enc'].float()
    gt = targets['poses'].float()
    n = encoding.shape[0]
    mask = torch.isfinite(encoding[:, :7]).all(-1) & (torch.nan_to_num(encoding[:, 3:7]).norm(dim=-1) > 1e-8)
    mask = mask & torch.isfinite(gt[:, :3, :4]).all(dim=(-1, -2))
    if 'camera_mask' in targets:
        mask = mask & targets['camera_mask'].bool()
    safe_encoding = torch.nan_to_num(encoding)
    safe_encoding = torch.where(mask[:, None], safe_encoding,
                                safe_encoding.new_tensor([0., 0., 0., 0., 0., 0., 1.] + [0.] * (encoding.shape[-1] - 7)))
    pred = pose_enc_to_extri_intri(safe_encoding)[0]
    eye = torch.eye(4, device=gt.device, dtype=gt.dtype)
    gt = torch.where(mask[:, None, None], torch.nan_to_num(gt), eye)
    if n < 2 or not mask[0] or mask.sum() < 2:
        return None
    depth = targets['depth'][0].float()
    intr = targets['K'][0].float()
    valid = torch.isfinite(depth) & (depth > 0)
    if 'depth_mask' in targets:
        valid = valid & targets['depth_mask'][0].bool()
    if not torch.isfinite(intr).all():
        return None
    inverse, info = torch.linalg.inv_ex(intr)
    if info != 0:
        return None
    h, w = depth.shape
    yy, xx = torch.meshgrid(torch.arange(h, device=depth.device, dtype=torch.float32),
                            torch.arange(w, device=depth.device, dtype=torch.float32), indexing='ij')
    pixels = torch.stack((xx, yy, torch.ones_like(xx)), -1)
    rays = torch.einsum('ij,hwj->hwi', inverse, pixels)
    points = (rays * torch.where(valid, depth, 0.)[..., None]) @ gt[0, :3, :3].T + gt[0, :3, 3]
    points = torch.where(valid[..., None], points, torch.full_like(points, float('nan')))
    gt_encoding = torch.zeros_like(safe_encoding[:1])
    gt_encoding[:, :3] = gt[:1, :3, 3]
    gt_encoding[:, 6] = 1.
    try:
        with torch.no_grad():
            pred_scale = canonicalize_geometry(outputs['world_points'].detach(), safe_encoding.detach(), **(canonical_options or {}))['scale']
            gt_scale = canonicalize_geometry(points[None], gt_encoding, **(canonical_options or {}))['scale']
    except ValueError:
        return None
    return pred, gt, mask, pred_scale, gt_scale


def _pairs(pred, gt, mask, pred_scale, gt_scale):
    rotation = pred[:, :3, :3]
    centers = pred[:, :3, 3]
    gt_rotation = gt[:, :3, :3]
    gt_centers = gt[:, :3, 3]
    relative = rotation[:, None].transpose(-1, -2) @ rotation[None, :]
    gt_relative = gt_rotation[:, None].transpose(-1, -2) @ gt_rotation[None, :]
    delta = centers[None, :] - centers[:, None]
    gt_delta = gt_centers[None, :] - gt_centers[:, None]
    trans = (rotation[:, None].transpose(-1, -2) @ delta[..., None]).squeeze(-1) / pred_scale
    gt_trans = (gt_rotation[:, None].transpose(-1, -2) @ gt_delta[..., None]).squeeze(-1) / gt_scale
    error_rotation = relative.transpose(-1, -2) @ gt_relative
    skew = torch.stack((error_rotation[..., 2, 1] - error_rotation[..., 1, 2],
                        error_rotation[..., 0, 2] - error_rotation[..., 2, 0],
                        error_rotation[..., 1, 0] - error_rotation[..., 0, 1]), -1)
    sine = skew.norm(dim=-1) * .5
    cosine = ((error_rotation.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.) * .5).clamp(-1., 1.)
    angle = torch.atan2(sine, cosine)
    n = mask.shape[0]
    pairs = mask[:, None] & mask[None, :] & ~torch.eye(n, device=mask.device, dtype=torch.bool)
    return angle, trans - gt_trans, pairs


@torch.no_grad()
@torch.autocast(device_type='cuda', enabled=False)
@torch.autocast(device_type='cpu', enabled=False)
def se3_xy_trajectory_error(outputs, targets):
    """Rigidly align camera centers in 3D, then report horizontal RMSE in meters."""
    predicted = pose_enc_to_extri_intri(outputs['pose_enc'].detach().float())[0][:, :3, 3]
    truth = targets['absolute_poses'].float()[:, :3, 3]
    valid = torch.isfinite(predicted).all(-1) & torch.isfinite(truth).all(-1)
    p, q = predicted[valid], truth[valid]
    if len(p) < 3:
        return {}
    p0, q0 = p - p.mean(0), q - q.mean(0)
    u, _, vh = torch.linalg.svd(p0.T @ q0)
    sign = torch.ones(3, device=p.device)
    sign[-1] = torch.det(u @ vh).sign()
    aligned = p0 @ (u @ torch.diag(sign) @ vh) + q.mean(0)
    error = (aligned[:, :2] - q[:, :2]).square().sum(-1).mean().sqrt()
    return {'camera_trajectory_se3_xy_rmse_m': float(error)}


@torch.no_grad()
@torch.autocast(device_type='cuda', enabled=False)
@torch.autocast(device_type='cpu', enabled=False)
def trajectory_metrics(outputs, targets, canonical_options=None):
    """Independent RPE and similarity-aligned camera-center ATE for evaluation."""
    se3_error = se3_xy_trajectory_error(outputs, targets)
    prepared = _poses_and_scales(outputs, targets, canonical_options)
    if prepared is None:
        return se3_error
    pred, gt, valid, _, _ = prepared
    angle, delta, pairs = _pairs(*prepared)
    index = torch.arange(len(valid), device=valid.device)
    adjacent = pairs & ((index[:, None] - index[None, :]).abs() == 1)
    metrics = {**se3_error, 'rpe_rot_deg': float(angle[pairs].mean() * (180. / math.pi)),
               'rpe_trans_normalized': float(delta[pairs].norm(dim=-1).mean())}
    if adjacent.any():
        metrics.update(rpe_rot_adjacent_deg=float(angle[adjacent].mean() * (180. / math.pi)),
                       rpe_trans_adjacent=float(delta[adjacent].norm(dim=-1).mean()))
    # Similarity alignment is evaluation-only; degenerate or too-short tracks
    # have no uniquely defined Sim(3) and do not report ATE.
    p, q = pred[valid, :3, 3], gt[valid, :3, 3]
    if len(p) >= 3:
        p0, q0 = p - p.mean(0), q - q.mean(0)
        variance = p0.square().sum()
        if variance > 1e-12:
            u, singular, vh = torch.linalg.svd(p0.T @ q0)
            sign = torch.ones(3, device=p.device)
            sign[-1] = torch.det(u @ vh).sign()
            rotation = u @ torch.diag(sign) @ vh
            scale = (singular * sign).sum() / variance
            aligned = scale * p0 @ rotation + q.mean(0)
            metrics['camera_trajectory_sim3_ate'] = float((aligned - q).square().sum(-1).mean().sqrt())
    return metrics
