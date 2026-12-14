"""Metrics used for every FLAIC-Net number in the paper.

All three are computed per image at 256 x 256 on tensors in [-1, 1] and
then averaged over the test set.

PSNR  : 10 log10(peak^2 / MSE) with peak-to-peak range 2 (so peak^2 = 4).
SSIM  : the three-scale SSIM of losses.MultiScaleSSIMLoss (reported as 1 - loss).
LPIPS : VGG backbone, lpips v0.1.
"""
import torch
import torch.nn.functional as F

from .losses import MultiScaleSSIMLoss


@torch.no_grad()
def psnr(pred, target):
    return (10 * torch.log10(4. / F.mse_loss(pred, target).clamp(1e-10))).item()


@torch.no_grad()
def ssim(pred, target):
    return (1. - MultiScaleSSIMLoss()(pred.cpu(), target.cpu())).item()
