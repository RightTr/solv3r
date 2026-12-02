"""Relative, scale-aware distillation from a detached teacher."""
import torch
import torch.nn.functional as F

from ..network.cameras import pose_enc_to_extri_intri
from .geometry import masked_mean, zero


def scale_fit(pred, target, mask, dims):
    valid = mask & torch.isfinite(pred) & torch.isfinite(target)
    p = torch.where(valid, pred.float(), torch.zeros_like(pred, dtype=torch.float32))
    t = torch.where(valid, target.float(), torch.zeros_like(target, dtype=torch.float32))
    num, den = (p * t).sum(dim=dims), p.square().sum(dim=dims)
    return torch.where(den > 1e-12, num / den.clamp_min(1e-12), torch.ones_like(den)).clamp_min(1e-8).detach()


def distill_loss(student, teacher):
    if teacher is None:
        return zero(student)
    teacher = {k: v.detach() if torch.is_tensor(v) else v for k, v in teacher.items()}
    loss = zero(student)
    pred = student['depth'].float().squeeze(-1)
    target = teacher['depth'].float().squeeze(-1)
    mask = torch.isfinite(pred) & torch.isfinite(target) & (pred > 0) & (target > 0)
    scale = scale_fit(pred, target, mask, (1, 2))
    p = torch.where(mask, pred, torch.ones_like(pred)).clamp_min(1e-8).log()
    t = torch.where(mask, target, torch.ones_like(target)).clamp_min(1e-8).log()
    loss = loss + .5 * masked_mean((p + scale[:, None, None].log() - t).abs(), mask)
    pred, target = student['rays'].float(), teacher['rays'].float()
    mask = torch.isfinite(pred).all(-1) & torch.isfinite(target).all(-1)
    pred, target = torch.nan_to_num(pred), torch.nan_to_num(target)
    direction = (F.normalize(pred[..., :3], dim=-1) - F.normalize(target[..., :3], dim=-1)).abs().mean(-1)
    pred_origin, target_origin = pred[..., 3:], target[..., 3:]
    scale = scale_fit(pred_origin, target_origin, mask[..., None].expand_as(pred_origin), (1, 2, 3))
    origin = (pred_origin * scale[:, None, None, None] - target_origin).abs().mean(-1)
    loss = loss + masked_mean(direction, mask) + masked_mean(origin, mask)
    pred_pose = pose_enc_to_extri_intri(student['pose_enc'].float())[0]
    target_pose = pose_enc_to_extri_intri(teacher['pose_enc'].float())[0]
    valid = torch.isfinite(pred_pose).all((-1, -2)) & torch.isfinite(target_pose).all((-1, -2))
    rp, rt = pred_pose[..., :3, :3], target_pose[..., :3, :3]
    relp = rp[:, None].transpose(-1, -2) @ rp[None, :]
    relt = rt[:, None].transpose(-1, -2) @ rt[None, :]
    rel = relp.transpose(-1, -2) @ relt
    cos = ((rel.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1 + 1e-7, 1 - 1e-7)
    pairs = valid[:, None] & valid[None, :]
    rotation_pairs = pairs & ~torch.eye(len(valid), dtype=torch.bool, device=valid.device)
    loss = loss + masked_mean(torch.acos(cos), rotation_pairs)
    pc, tc = pred_pose[..., :3, 3], target_pose[..., :3, 3]
    dp, dt = pc[None, :] - pc[:, None], tc[None, :] - tc[:, None]
    pairs = pairs & (dp.norm(dim=-1) > 1e-6) & (dt.norm(dim=-1) > 1e-6)
    cos = (F.normalize(dp, dim=-1) * F.normalize(dt, dim=-1)).sum(-1).clamp(-1 + 1e-7, 1 - 1e-7)
    loss = loss + masked_mean(torch.acos(cos), pairs)
    return loss
