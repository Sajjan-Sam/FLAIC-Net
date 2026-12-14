"""Prepare IDD-AW train, validation and test folders.

The supplied CSV lists train and validation pairs. The official test pairs
are discovered from test/<CONDITION>/{nir,rgb}/<sequence>/ in the dataset.
A complete custom CSV may be supplied using --pairs.
"""
import argparse
import csv
from collections import Counter
from pathlib import Path
import shutil

EXPECTED = {'train': 3430, 'val': 475, 'test': 1095}


def discover_test_pairs(root):
    rows = []
    test = root / 'test'
    nir = {}
    rgb = {}
    for modality, index in (('nir', nir), ('rgb', rgb)):
        for path in sorted(test.glob(f'*/{modality}/*/*_{modality}.png')):
            condition, _, sequence, filename = path.relative_to(test).parts
            frame = filename[:-len(f'_{modality}.png')]
            key = (condition, sequence, frame)
            if key in index:
                raise ValueError(f'Duplicate {modality} test pair: {key}')
            index[key] = path
    if nir.keys() != rgb.keys():
        raise ValueError(f'Unmatched official test images: {len(nir.keys() - rgb.keys())} NIR, '
                         f'{len(rgb.keys() - nir.keys())} RGB')
    for key in sorted(nir):
        rows.append({'name': '_'.join(key), 'split': 'test',
                     'nir_path': nir[key].relative_to(root).as_posix(),
                     'rgb_path': rgb[key].relative_to(root).as_posix()})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--iddaw_root', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--pairs', default=str(Path(__file__).resolve().parent / 'splits' / 'iddaw_pairs.csv'))
    args = ap.parse_args()
    root, out = Path(args.iddaw_root), Path(args.out)
    with open(args.pairs, newline='') as f:
        rows = list(csv.DictReader(f))
    if not any(r['split'] == 'test' for r in rows):
        rows.extend(discover_test_pairs(root))
    counts = Counter(r['split'] for r in rows)
    if counts != EXPECTED:
        raise ValueError(f'Expected official split counts {EXPECTED}; found {dict(counts)}. '
                         'The official test NIR and RGB images must be available.')
    keys = set()
    copies = []
    for row in rows:
        key = (row['split'], row['name'])
        if key in keys:
            raise ValueError(f'Duplicate pair: {key}')
        keys.add(key)
        for field, sub, suffix in (('nir_path', 'A', 'nir'), ('rgb_path', 'B', 'rgb')):
            relative = Path(row[field])
            if relative.is_absolute() or '..' in relative.parts or relative.parts[0] != row['split']:
                raise ValueError(f'Invalid split path: {relative}')
            src = root / relative
            if not src.is_file():
                raise FileNotFoundError(src)
            dst = out / f"{row['split']}{sub}" / f"{row['name']}_{suffix}.png"
            copies.append((src, dst))
    expected_paths = {dst for _, dst in copies}
    for split in EXPECTED:
        for sub in ('A', 'B'):
            folder = out / f'{split}{sub}'
            if folder.exists() and any(p not in expected_paths for p in folder.iterdir()):
                raise ValueError(f'Unexpected existing files in {folder}; use a new output path.')
    for src, dst in copies:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    for split, n in EXPECTED.items():
        print(f'{split}: {n} pairs copied')
    print(f'Output directory: {out}')


if __name__ == '__main__':
    main()
