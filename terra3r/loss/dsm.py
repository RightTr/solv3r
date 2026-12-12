"""Masked DSM height and finite-difference supervision."""
import torch
import torch.nn.functional as F


def dsm_loss(height, target, mask):
    """Inputs have matching (B, 1, H, W) shapes, in the same height datum."""
    if height.shape != target.shape or height.shape != mask.shape:
        raise ValueError('DSM prediction, target and mask must have matching shapes')
    target = target.float()
    height = height.float()
    valid = mask.bool() & torch.isfinite(target) & torch.isfinite(height)
    # Replacing invalid values before arithmetic prevents NaNs from contaminating gradients.
    pred = torch.where(valid, height, torch.zeros_like(height))
    gt = torch.where(valid, target, torch.zeros_like(target))
    zero = pred.sum() * 0
    height_loss = F.smooth_l1_loss(pred[valid], gt[valid]) if valid.any() else zero
    grad_sum, count = zero, 0
    for dim in (-2, -1):
        pair = valid.narrow(dim, 1, valid.shape[dim] - 1) & valid.narrow(dim, 0, valid.shape[dim] - 1)
        diff = torch.diff(pred, dim=dim) - torch.diff(gt, dim=dim)
        grad_sum = grad_sum + diff.abs()[pair].sum()
        count = count + pair.sum()
    gradient_loss = grad_sum / count.clamp_min(1)
    return {'dsm_height': height_loss, 'dsm_gradient': gradient_loss}


def centered_dsm_loss(pred_height, sample_uv, sample_z, sample_mask=None, beta=2.):
    """Supervise metric height differences at GT-projected edge-based UVs."""
    if pred_height.ndim != 4 or pred_height.shape[:2] != (1, 1):
        raise ValueError('pred_height must have shape (1, 1, H, W)')
    h, w = pred_height.shape[-2:]
    valid = (torch.isfinite(sample_uv).all(-1) & torch.isfinite(sample_z)
             & (sample_uv[:, 0] >= 0) & (sample_uv[:, 0] < w)
             & (sample_uv[:, 1] >= 0) & (sample_uv[:, 1] < h))
    if sample_mask is not None:
        valid &= sample_mask.bool()
    count = valid.sum()
    zero = pred_height.float().sum() * 0
    if count < 2:
        return {'dsm_centered': zero, 'dsm_relative_mae_m': zero.detach(),
                'dsm_relative_rmse_m': zero.detach(), 'dsm_height_span_ratio': zero.detach(),
                'dsm_valid_cells': count.detach().float()}
    uv, z = sample_uv[valid].float(), sample_z[valid].float()
    # UV is edge-based: the center of pixel 0 is 0.5, not 0.
    grid = (2 * uv / uv.new_tensor((w, h)) - 1).reshape(1, -1, 1, 2)
    pred = F.grid_sample(pred_height.float(), grid, mode='bilinear',
                         padding_mode='border', align_corners=False).reshape(-1)
    pred, z = pred - pred.mean(), z - z.mean()
    error = pred - z
    return {'dsm_centered': F.smooth_l1_loss(pred, z, beta=beta),
            'dsm_relative_mae_m': error.abs().mean().detach(),
            'dsm_relative_rmse_m': error.square().mean().sqrt().detach(),
            'dsm_height_span_ratio': ((pred.max() - pred.min()) / (z.max() - z.min()).clamp_min(1e-6)).detach(),
            'dsm_valid_cells': count.detach().float()}
