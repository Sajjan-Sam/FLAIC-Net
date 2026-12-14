import csv
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

EXTS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}


def _strip_suffix(stem):
    s = stem.lower()
    for suf in ('_rgb', '_nir', 'rgb', 'nir'):
        if s.endswith(suf):
            s = s[:-len(suf)]
            break
    return s.rstrip('_')


def folder_pairs(root, split):
    """Pairs from <root>/<split>A (NIR) and <root>/<split>B (RGB), matched by
    file name, e.g. FOG_105_00000000_nir.png <-> FOG_105_00000000_rgb.png."""
    nir_dir, rgb_dir = Path(root) / f'{split}A', Path(root) / f'{split}B'
    if not nir_dir.exists() or not rgb_dir.exists():
        raise FileNotFoundError(f'expected {nir_dir} and {rgb_dir}')
    nir_files = sorted(f for f in nir_dir.iterdir() if f.suffix.lower() in EXTS)
    rgb_lookup = {_strip_suffix(f.stem): f for f in rgb_dir.iterdir() if f.suffix.lower() in EXTS}
    pairs = []
    for nf in nir_files:
        key = _strip_suffix(nf.stem)
        if key in rgb_lookup:
            pairs.append((nf, rgb_lookup[key], nf.stem))
    return pairs


def manifest_pairs(root, manifest, split):
    """Pairs listed in a CSV manifest (columns split, sequence_id, nir_path,
    rgb_path; paths relative to root). Used for RANUS, where frame names
    repeat across sequences, so the sequence id is added to the name."""
    pairs = []
    with open(manifest, newline='') as f:
        for row in csv.DictReader(f):
            if row['split'] == split:
                nir = Path(root) / row['nir_path']
                rgb = Path(root) / row['rgb_path']
                pairs.append((nir, rgb, f"{row['sequence_id']}_{nir.stem}"))
    return pairs


def load_pairs(root, split, manifest=None):
    return manifest_pairs(root, manifest, split) if manifest else folder_pairs(root, split)


class NIRAugment:
    """Random horizontal flip, small rotation and crop-and-resize, applied
    identically to the NIR and RGB image (uint8, already at sz x sz)."""

    def __init__(self, sz=256):
        self.sz = sz

    def __call__(self, nir_u8, rgb_u8):
        if np.random.rand() > 0.5:
            nir_u8, rgb_u8 = np.fliplr(nir_u8).copy(), np.fliplr(rgb_u8).copy()
        if np.random.rand() > 0.5:
            M = cv2.getRotationMatrix2D((self.sz // 2, self.sz // 2), np.random.uniform(-5, 5), 1.0)
            nir_u8 = cv2.warpAffine(nir_u8, M, (self.sz, self.sz), flags=cv2.INTER_LANCZOS4,
                                    borderMode=cv2.BORDER_REFLECT_101)
            rgb_u8 = cv2.warpAffine(rgb_u8, M, (self.sz, self.sz), flags=cv2.INTER_LANCZOS4,
                                    borderMode=cv2.BORDER_REFLECT_101)
        if np.random.rand() > 0.4:
            sc = np.random.uniform(0.85, 1.0)
            cr = int(self.sz * sc)
            x0 = np.random.randint(0, self.sz - cr + 1)
            y0 = np.random.randint(0, self.sz - cr + 1)
            nir_u8 = cv2.resize(nir_u8[y0:y0 + cr, x0:x0 + cr], (self.sz, self.sz), interpolation=cv2.INTER_LANCZOS4)
            rgb_u8 = cv2.resize(rgb_u8[y0:y0 + cr, x0:x0 + cr], (self.sz, self.sz), interpolation=cv2.INTER_LANCZOS4)
        return nir_u8, rgb_u8


class NIRRGBDataset(Dataset):
    """Both images are resized to sz x sz (Lanczos) and scaled to [-1, 1]."""

    def __init__(self, pairs, sz=256, augment=True):
        self.pairs = list(pairs)
        self.sz = sz
        self.aug = NIRAugment(sz) if augment else None

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        nf, rf, name = self.pairs[idx]
        nir = cv2.imread(str(nf), cv2.IMREAD_GRAYSCALE)
        rgb = cv2.imread(str(rf), cv2.IMREAD_COLOR)
        if nir is None or rgb is None:
            return None
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        nir = cv2.resize(nir, (self.sz, self.sz), interpolation=cv2.INTER_LANCZOS4)
        rgb = cv2.resize(rgb, (self.sz, self.sz), interpolation=cv2.INTER_LANCZOS4)
        if self.aug:
            nir, rgb = self.aug(nir, rgb)
        return {
            'nir': torch.from_numpy(nir).float().unsqueeze(0) / 127.5 - 1.0,
            'rgb': torch.from_numpy(rgb).float().permute(2, 0, 1) / 127.5 - 1.0,
            'name': name,
        }


def skip_none_collate(batch):
    batch = [b for b in batch if b is not None]
    return torch.utils.data.dataloader.default_collate(batch) if batch else None
