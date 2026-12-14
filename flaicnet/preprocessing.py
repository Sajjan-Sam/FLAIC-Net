import cv2
import numpy as np
import torch
import torch.nn.functional as F


def lime_enhance(img_f, alpha=0.6, gamma=2.2, iters=30):
    """Iterative LIME-style illumination correction on a float image in [0, 1]."""
    T = img_f.copy()
    for _ in range(iters):
        T = np.clip(img_f / (T + 1e-8), 0, 1)
        T = (T + img_f) * alpha
    return np.clip(np.clip(img_f / (T + 1e-8), 0, 1) ** (1.0 / gamma), 0, 1).astype(np.float32)


def enhance_nir(nir_t):
    """LIME followed by CLAHE (clip 2.5, 8x8 tiles), applied per image.

    Input and output are (B, 1, H, W) tensors in [-1, 1]. The image is
    quantised to uint8 (truncation) before LIME and again before CLAHE.
    """
    out = []
    for i in range(nir_t.shape[0]):
        img = ((nir_t[i, 0].cpu().numpy() + 1.0) * 127.5).astype(np.uint8)
        e = lime_enhance(img.astype(np.float32) / 255.0)
        e = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply((e * 255).astype(np.uint8))
        out.append(torch.from_numpy(e.astype(np.float32) / 127.5 - 1.0).unsqueeze(0))
    return torch.stack(out).to(nir_t.device)


def _scale(b):
    """Min-max scale each image of a (B, C, H, W) tensor to [-1, 1]."""
    mn = b.flatten(1).min(1).values.view(-1, 1, 1, 1)
    mx = b.flatten(1).max(1).values.view(-1, 1, 1, 1)
    return 2.0 * (b - mn) / ((mx - mn).clamp(1e-8)) - 1.0


def _haar(x, with_ll=False):
    C = x.shape[1]
    dev = x.device
    kernels = [[[-1, -1], [1, 1]], [[-1, 1], [-1, 1]], [[1, -1], [-1, 1]]]
    if with_ll:
        kernels = [[[1, 1], [1, 1]]] + kernels
    H, W = x.shape[2], x.shape[3]
    bands = []
    for k in kernels:
        k = torch.tensor(k, dtype=x.dtype, device=dev).view(1, 1, 2, 2).expand(C, 1, 2, 2) / 4.0
        b = F.conv2d(x, k, stride=2, groups=C)
        bands.append(_scale(F.interpolate(b, (H, W), mode='bilinear', align_corners=False)))
    return bands


def haar_subbands(x):
    """One-level Haar detail bands (LH, HL, HH) of a (B, C, H, W) tensor.

    Each band is computed at half resolution, upsampled back to H x W
    (bilinear) and min-max scaled to [-1, 1] per image.
    """
    return tuple(_haar(x))


def sobel_magnitude(x):
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
    ky = kx.transpose(-1, -2)
    sx = F.conv2d(x, kx, padding=1)
    sy = F.conv2d(x, ky, padding=1)
    return _scale((sx ** 2 + sy ** 2 + 1e-8).sqrt())


def laplacian_abs(x):
    kl = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
    return _scale(F.conv2d(x, kl, padding=1).abs())


def haar_two_level(x):
    """Level-1 and level-2 detail bands. Level 2 is taken from the 2x2
    average of x, and its bands are upsampled to H x W without rescaling."""
    H, W = x.shape[2], x.shape[3]
    level2 = [F.interpolate(b, (H, W), mode='bilinear', align_corners=False)
              for b in _haar(F.avg_pool2d(x, 2))]
    return _haar(x), level2


# Network input for each option of --input, and its number of channels.
#   haar      NIR, enhanced NIR, LH/HL/HH of both (the FLAIC-Net input)
#   none      NIR, enhanced NIR
#   nir       NIR only (no enhancement)
#   sobel     NIR, enhanced NIR, Sobel magnitude of NIR
#   laplacian NIR, enhanced NIR, |Laplacian| of NIR
#   haar_ll   NIR, enhanced NIR, LL/LH/HL/HH of both
#   haar2     NIR, enhanced NIR, level-1 and level-2 LH/HL/HH of both
INPUT_CHANNELS = {'haar': 8, 'none': 2, 'nir': 1, 'sobel': 3, 'laplacian': 3, 'haar_ll': 10, 'haar2': 14}


def build_input(nir, nir_enh, mode='haar'):
    if mode == 'haar':
        return torch.cat([nir, nir_enh] + _haar(nir) + _haar(nir_enh), dim=1)
    if mode == 'none':
        return torch.cat([nir, nir_enh], dim=1)
    if mode == 'nir':
        return nir
    if mode == 'sobel':
        return torch.cat([nir, nir_enh, sobel_magnitude(nir)], dim=1)
    if mode == 'laplacian':
        return torch.cat([nir, nir_enh, laplacian_abs(nir)], dim=1)
    if mode == 'haar_ll':
        return torch.cat([nir, nir_enh] + _haar(nir, True) + _haar(nir_enh, True), dim=1)
    if mode == 'haar2':
        r1, r2 = haar_two_level(nir)
        e1, e2 = haar_two_level(nir_enh)
        return torch.cat([nir, nir_enh] + r1 + e1 + r2 + e2, dim=1)
    raise ValueError(f'unknown input mode {mode!r}')


def prepare_input(nir, mode='haar', use_enhancement=True):
    """Enhance (unless disabled) and stack the network input."""
    if mode == 'nir':
        return nir
    nir_enh = enhance_nir(nir) if use_enhancement else nir
    return build_input(nir, nir_enh, mode)
