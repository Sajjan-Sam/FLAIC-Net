import lpips
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiScaleSSIMLoss(nn.Module):
    """1 - SSIM, averaged over the RGB channels and over three scales
    (full, 1/2, 1/4 resolution) with weights 0.25, 0.5 and 1.0.
    Gaussian window 11x11, sigma 1.5, C1 = 0.01^2, C2 = 0.03^2."""

    def __init__(self, ws=11, sigma=1.5, sw=(0.25, 0.5, 1.0)):
        super().__init__()
        self.ws, self.sigma, self.sw = ws, sigma, sw

    def _kernel(self, dev):
        c = torch.arange(self.ws, dtype=torch.float32, device=dev) - self.ws // 2
        g = torch.exp(-(c ** 2) / (2 * self.sigma ** 2))
        g /= g.sum()
        return g.outer(g).view(1, 1, self.ws, self.ws)

    def _ssim(self, x, y, k):
        C1, C2, pad = 0.01 ** 2, 0.03 ** 2, self.ws // 2
        mx, my = F.conv2d(x, k, padding=pad), F.conv2d(y, k, padding=pad)
        sx = F.conv2d(x * x, k, padding=pad) - mx ** 2
        sy = F.conv2d(y * y, k, padding=pad) - my ** 2
        sxy = F.conv2d(x * y, k, padding=pad) - mx * my
        return ((2 * mx * my + C1) * (2 * sxy + C2) / ((mx ** 2 + my ** 2 + C1) * (sx + sy + C2))).mean()

    def forward(self, pred, target):
        k = self._kernel(pred.device)
        loss = 0.
        p, t = pred, target
        for w in self.sw:
            if p.shape[2] < self.ws:
                break
            loss += w * (1. - sum(self._ssim(p[:, c:c + 1], t[:, c:c + 1], k) for c in range(3)) / 3.)
            p, t = F.avg_pool2d(p, 2, 2), F.avg_pool2d(t, 2, 2)
        return loss / sum(self.sw)


class LPIPSLoss(nn.Module):
    """LPIPS with the VGG backbone (lpips package, v0.1). Inputs in [-1, 1]."""

    def __init__(self, device):
        super().__init__()
        self.fn = lpips.LPIPS(net='vgg', verbose=False).to(device)

    def forward(self, p, t):
        return self.fn(p, t).mean()
