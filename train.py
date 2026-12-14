"""Train FLAIC-Net.

The defaults are the settings used for the paper. Example (IDD-AW):

    python train.py --data_root /path/to/idd_aw_paired --out_dir runs/iddaw

The ablation models are trained with the same script, changing one of
--input, --loss, --no_enhancement or --no_ema (see scripts/).
"""
import argparse
import csv
import json
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from evaluate import evaluate_model, make_eval_loader, summarize, write_results
from flaicnet.data import NIRRGBDataset, load_pairs, skip_none_collate
from flaicnet.losses import LPIPSLoss, MultiScaleSSIMLoss
from flaicnet.metrics import psnr, ssim
from flaicnet.model import EMA, FLAICNet
from flaicnet.preprocessing import INPUT_CHANNELS, prepare_input
from flaicnet.utils import set_seed, to_uint8_gray, to_uint8_rgb, warmup_cosine

LOSS_TERMS = ('l1', 'ms_ssim', 'lpips')


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--data_root', required=True)
    p.add_argument('--manifest', default=None, help='CSV split file (RANUS)')
    p.add_argument('--eval_split', choices=['val', 'test'], default=None,
                   help='default: val for IDD-AW folders, test for RANUS manifest')
    p.add_argument('--out_dir', default='runs/flaicnet')
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--img_size', type=int, default=256)
    p.add_argument('--ema_decay', type=float, default=0.993)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--num_workers', type=int, default=8)
    p.add_argument('--eval_every', type=int, default=None,
                   help='epochs between evaluation passes (default: epochs // 30). '
                        'Logging only; the final-epoch EMA model is the one reported.')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--disable_cudnn', action='store_true', help='used for the RANUS run')
    p.add_argument('--input', default='haar', choices=list(INPUT_CHANNELS),
                   help='input representation, see flaicnet/preprocessing.py (default: haar)')
    p.add_argument('--loss', default='ms_ssim+lpips',
                   help="loss terms joined by '+', from l1, ms_ssim, lpips (default: ms_ssim+lpips)")
    p.add_argument('--no_enhancement', action='store_true',
                   help='raw NIR in place of the LIME/CLAHE channel')
    p.add_argument('--no_ema', action='store_true')
    args = p.parse_args(argv)
    args.eval_split = args.eval_split or ('test' if args.manifest else 'val')
    terms = args.loss.split('+')
    if not terms or any(t not in LOSS_TERMS for t in terms):
        p.error(f'--loss must combine {LOSS_TERMS} with "+"')
    if args.eval_every is None:
        args.eval_every = max(1, args.epochs // 30)
    return args


def save_preview(model, batch, device, input_mode, use_enh, path):
    with torch.no_grad():
        nir = batch['nir'][:2].to(device)
        pred = model(prepare_input(nir, input_mode, use_enh))
    rows = []
    for i in range(nir.shape[0]):
        gray = cv2.cvtColor(to_uint8_gray(nir[i].cpu()), cv2.COLOR_GRAY2RGB)
        rows.append(np.hstack([gray, to_uint8_rgb(pred[i]), to_uint8_rgb(batch['rgb'][i])]))
    cv2.imwrite(path, cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))


def train(args, train_dl, eval_dl, device, lpips_eval):
    use_enh = not args.no_enhancement
    terms = args.loss.split('+')
    ckpt_dir = os.path.join(args.out_dir, 'checkpoints')
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, 'samples'), exist_ok=True)

    # Keep this order. Model and LPIPS initialisation and every DataLoader
    # iterator (preview batch, evaluation passes) draw from the global RNG; the
    # released IDD-AW model was trained with exactly this sequence.
    set_seed(args.seed)
    G = FLAICNet(in_ch=INPUT_CHANNELS[args.input]).to(device)
    ema = EMA(G, args.ema_decay)
    opt = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))
    sch = warmup_cosine(opt, args.epochs)
    ms_ssim_loss = MultiScaleSSIMLoss().to(device) if 'ms_ssim' in terms else None
    lpips_loss = LPIPSLoss(device) if 'lpips' in terms else None

    def criterion(fake, rgb):
        loss = torch.tensor(0.0, device=device)
        if 'l1' in terms:
            loss = loss + F.l1_loss(fake, rgb)
        if ms_ssim_loss is not None:
            loss = loss + ms_ssim_loss(fake, rgb)
        if lpips_loss is not None:
            loss = loss + lpips_loss(fake, rgb)
        return loss

    preview = next(b for b in train_dl if b is not None)

    def eval_model():
        return G if args.no_ema else ema.shadow

    def checkpoint(ep):
        ck = {'epoch': ep, 'G': G.state_dict(), 'input': args.input,
              'no_enhancement': args.no_enhancement}
        if not args.no_ema:
            ck['ema'] = ema.shadow.state_dict()
        return ck

    log = []
    print(f'training for {args.epochs} epochs on {device}, seed {args.seed}, '
          f'input {args.input}, loss {args.loss}')
    for ep in range(1, args.epochs + 1):
        G.train()
        tot = {'loss': 0., 'psnr': 0., 'ssim': 0., 'lpips': 0.}
        n = 0
        for batch in train_dl:
            if batch is None:
                continue
            nir, rgb = batch['nir'].to(device), batch['rgb'].to(device)
            fake = G(prepare_input(nir, args.input, use_enh))
            loss = criterion(fake, rgb)
            if not torch.isfinite(loss):
                continue

            opt.zero_grad()
            loss.backward()
            opt.step()
            if not args.no_ema:
                ema.update(G)

            with torch.no_grad():
                tot['loss'] += loss.item()
                tot['psnr'] += psnr(fake, rgb)
                tot['ssim'] += ssim(fake, rgb)
                tot['lpips'] += lpips_eval(fake, rgb).item()
            n += 1
        sch.step()

        entry = {'epoch': ep, **{f'train_{k}': v / max(n, 1) for k, v in tot.items()}}
        msg = f'epoch {ep:3d}/{args.epochs}  loss {entry["train_loss"]:.4f}'
        if ep % args.eval_every == 0 or ep == args.epochs:
            s = summarize(evaluate_model(eval_model(), eval_dl, device, lpips_eval, args.input, use_enh))
            entry.update({f'{args.eval_split}_{m}': v[0] for m, v in s.items()})
            msg += f'  {args.eval_split} PSNR {s["psnr"][0]:.4f} SSIM {s["ssim"][0]:.4f} LPIPS {s["lpips"][0]:.4f}'
        log.append(entry)
        print(msg, flush=True)

        if ep % 10 == 0 or ep == args.epochs:
            save_preview(eval_model(), preview, device, args.input, use_enh,
                         os.path.join(args.out_dir, 'samples', f'epoch_{ep:04d}.png'))
        if ep % 50 == 0 or ep == args.epochs:
            torch.save(checkpoint(ep), os.path.join(ckpt_dir, f'epoch_{ep:04d}.pth'))

    torch.save(checkpoint(args.epochs), os.path.join(ckpt_dir, 'final.pth'))

    fields = sorted({k for e in log for k in e}, key=lambda k: (k != 'epoch', k))
    with open(os.path.join(args.out_dir, 'train_log.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(log)
    return eval_model()


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device)
    if args.disable_cudnn:
        torch.backends.cudnn.enabled = False
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    train_pairs = load_pairs(args.data_root, 'train', args.manifest)
    print(f'{len(train_pairs)} training pairs')
    train_dl = DataLoader(NIRRGBDataset(train_pairs, args.img_size, augment=True),
                          batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                          pin_memory=True, drop_last=True, collate_fn=skip_none_collate)
    eval_dl = make_eval_loader(args.data_root, args.manifest, args.img_size, args.num_workers, split=args.eval_split)
    print(f'{len(eval_dl.dataset)} {args.eval_split} pairs')

    # Keep validation monitoring separate from final IDD-AW test evaluation.
    final_split = args.eval_split if args.manifest else 'test'
    final_dl = eval_dl if final_split == args.eval_split else make_eval_loader(
        args.data_root, args.manifest, args.img_size, args.num_workers, split=final_split)
    if not args.manifest and len(final_dl.dataset) != 1095:
        raise ValueError(f'Expected 1095 official IDD-AW test pairs; found {len(final_dl.dataset)}')
    lpips_eval = LPIPSLoss(device)
    model = train(args, train_dl, eval_dl, device, lpips_eval)

    rows = evaluate_model(model, final_dl, device, lpips_eval, args.input, not args.no_enhancement)
    if not args.manifest and len(rows) != 1095:
        raise ValueError(f'Expected 1095 evaluated IDD-AW test pairs; scored {len(rows)}')
    summary = write_results(rows, os.path.join(args.out_dir, final_split))
    print(f'final model, {len(rows)} {final_split} images')
    for m, (mean, std) in summary.items():
        print(f'{m.upper():6s} {mean:.4f} +- {std:.4f}')


if __name__ == '__main__':
    main()
