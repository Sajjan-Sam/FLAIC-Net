"""Evaluate a trained FLAIC-Net checkpoint on a validation or test split.

Writes per_image.csv and summary.csv to --out_dir and, with --save_images,
the predicted RGB images as PNG.

    python evaluate.py --data_root /path/to/idd_aw_paired --ckpt weights/flaicnet_iddaw.pth
    python evaluate.py --data_root /path/to/RANUS --manifest splits/ranus_manifest.csv \
                       --ckpt weights/flaicnet_ranus.pth
"""
import argparse
import csv
import os

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from flaicnet.data import NIRRGBDataset, load_pairs, skip_none_collate
from flaicnet.losses import LPIPSLoss
from flaicnet.metrics import psnr, ssim
from flaicnet.model import load_flaicnet
from flaicnet.preprocessing import INPUT_CHANNELS, prepare_input
from flaicnet.utils import to_uint8_rgb


def make_eval_loader(data_root, manifest=None, img_size=256, num_workers=8, split=None):
    split = split or 'test'
    pairs = load_pairs(data_root, split, manifest)
    if not pairs:
        raise ValueError(f'No paired images found for split {split!r}')
    ds = NIRRGBDataset(pairs, img_size, augment=False)
    return DataLoader(ds, batch_size=4, shuffle=False, num_workers=num_workers,
                      pin_memory=True, collate_fn=skip_none_collate)


@torch.no_grad()
def evaluate_model(model, loader, device, lpips_fn, input_mode='haar', use_enhancement=True, image_dir=None):
    model.eval()
    if image_dir:
        os.makedirs(image_dir, exist_ok=True)
    rows = []
    for batch in loader:
        if batch is None:
            continue
        nir = batch['nir'].to(device)
        rgb = batch['rgb'].to(device)
        pred = model(prepare_input(nir, input_mode, use_enhancement))
        for i, name in enumerate(batch['name']):
            p, t = pred[i:i + 1], rgb[i:i + 1]
            rows.append({'name': name, 'psnr': psnr(p, t), 'ssim': ssim(p, t),
                         'lpips': lpips_fn(p, t).item()})
            if image_dir:
                out = cv2.cvtColor(to_uint8_rgb(pred[i]), cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join(image_dir, f'{name}.png'), out)
    return rows


def summarize(rows):
    return {m: (float(np.mean([r[m] for r in rows])), float(np.std([r[m] for r in rows])))
            for m in ('psnr', 'ssim', 'lpips')}


def write_results(rows, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'per_image.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['name', 'psnr', 'ssim', 'lpips'])
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows)
    with open(os.path.join(out_dir, 'summary.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['metric', 'mean', 'std', 'n'])
        for m, (mean, std) in summary.items():
            w.writerow([m.upper(), f'{mean:.4f}', f'{std:.4f}', len(rows)])
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', required=True)
    ap.add_argument('--manifest', default=None, help='CSV split file (RANUS)')
    ap.add_argument('--split', choices=['val', 'test'], default=None,
                    help='default: test for both datasets')
    ap.add_argument('--expected_pairs', type=int, default=None,
                    help='fail if the number of available or evaluated pairs differs')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--weights', default='auto', choices=['auto', 'ema', 'G'],
                    help="'auto' uses the EMA weights when the checkpoint has them")
    ap.add_argument('--input', default=None, choices=list(INPUT_CHANNELS),
                    help='input representation (read from the checkpoint when stored there)')
    ap.add_argument('--out_dir', default='eval_results')
    ap.add_argument('--no_enhancement', action='store_true', help='raw NIR in place of the enhanced channel ("w/o LIME/CLAHE" model)')
    ap.add_argument('--save_images', action='store_true')
    ap.add_argument('--disable_cudnn', action='store_true')
    ap.add_argument('--num_workers', type=int, default=8)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if args.disable_cudnn:
        torch.backends.cudnn.enabled = False

    device = torch.device(args.device)
    model, ckpt = load_flaicnet(args.ckpt, device, args.weights)
    input_mode = args.input or ckpt.get('input', 'haar')
    use_enhancement = not (args.no_enhancement or ckpt.get('no_enhancement', False))
    if model.stem[1].in_channels != INPUT_CHANNELS[input_mode]:
        raise ValueError(f'checkpoint expects {model.stem[1].in_channels} input channels, '
                         f'--input {input_mode} gives {INPUT_CHANNELS[input_mode]}')
    split = args.split or 'test'
    loader = make_eval_loader(args.data_root, args.manifest, num_workers=args.num_workers, split=split)
    if args.expected_pairs is not None and len(loader.dataset) != args.expected_pairs:
        raise ValueError(f'Expected {args.expected_pairs} pairs; found {len(loader.dataset)}')
    lpips_fn = LPIPSLoss(device)

    image_dir = os.path.join(args.out_dir, 'images') if args.save_images else None
    rows = evaluate_model(model, loader, device, lpips_fn, input_mode, use_enhancement, image_dir)
    if args.expected_pairs is not None and len(rows) != args.expected_pairs:
        raise ValueError(f'Expected {args.expected_pairs} evaluated pairs; scored {len(rows)}')
    summary = write_results(rows, args.out_dir)

    print(f'{len(rows)} {split} images')
    for m, (mean, std) in summary.items():
        print(f'{m.upper():6s} {mean:.4f} +- {std:.4f}')


if __name__ == '__main__':
    main()
