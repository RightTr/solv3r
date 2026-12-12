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
