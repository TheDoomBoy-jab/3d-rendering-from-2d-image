"""Check an external image against the recorded split and local image collection."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from train_local import load_image


def check(image, data, manifest):
    image, data, manifest = Path(image), Path(data), Path(manifest)
    splits = json.loads(manifest.read_text())
    files = sorted(p for p in (data / 'images').iterdir() if p.suffix.lower() in {'.png', '.jpg', '.jpeg'})
    if not files:
        raise ValueError('No dataset images found')
    by_id = {p.stem: p for p in files}
    if len(by_id) != len(files):
        raise ValueError('Dataset has duplicate sample IDs')
    hashes = {p.stem: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    recorded = {}
    for split, rows in splits.items():
        for row in rows:
            if hashes.get(row['id']) != row['image_sha256']:
                raise ValueError(f"Dataset does not match recorded {split} sample {row['id']}")
            if row['id'] in recorded:
                raise ValueError(f"Sample appears in more than one split: {row['id']}")
            recorded[row['id']] = split
    candidate_hash = hashlib.sha256(image.read_bytes()).hexdigest()
    candidate_pixels = load_image(image)
    byte_matches, pixel_matches = [], []
    for sid, path in by_id.items():
        entry = {'id': sid, 'split': recorded.get(sid, 'outside_selected_subset')}
        if hashes[sid] == candidate_hash:
            byte_matches.append(entry)
        if np.array_equal(load_image(path), candidate_pixels):
            pixel_matches.append(entry)
    return {
        'input_sha256': candidate_hash,
        'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
        'dataset_images_checked': len(files),
        'verified_manifest_images': len(recorded),
        'split_sizes': {name: len(rows) for name, rows in splits.items()},
        'byte_matches': byte_matches,
        'model_input_pixel_matches': pixel_matches,
        'no_exact_overlap_found': not byte_matches and not pixel_matches,
        'comparison': 'File SHA-256 and exact RGB pixels after the training pipeline resize to 64x64 and normalization.',
        'limitation': 'Does not exclude visually similar images or every possible transformed near-duplicate.',
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, default=Path(__file__).resolve().parent / 'results/cnn_content_holdout/split.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = check(args.image, args.data, args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['no_exact_overlap_found'] else 1)
