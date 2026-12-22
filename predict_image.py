"""Predict a 32-cubed voxel reconstruction from one image and trained weights."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from export_voxel_mesh import export
from train_local import build_model, load_image


ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = ROOT / 'results/cnn_content_holdout/best.weights.h5'


def predict(image, weights, architecture='cnn'):
    image, weights = Path(image), Path(weights)
    if not image.is_file():
        raise FileNotFoundError(f'Image not found: {image}')
    if not weights.is_file():
        raise FileNotFoundError(
            f'Trained weights not found: {weights}. Supply --weights or train using train_local.py; '
            'there is no untrained-model fallback.'
        )
    model = build_model(architecture)
    model.load_weights(weights)
    normalized = load_image(image)
    started = time.perf_counter()
    field = model(normalized[None], training=False).numpy()[0]
    elapsed = time.perf_counter() - started
    if field.shape != (32, 32, 32) or not np.isfinite(field).all():
        raise ValueError('Model returned an invalid voxel field')
    return normalized, field, elapsed


def save_preview(image, field, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(10, 5))
    source = fig.add_subplot(1, 2, 1)
    source.imshow(np.clip((image + 1) / 2, 0, 1))
    source.set_title('Model input (64 × 64)')
    source.axis('off')
    reconstruction = fig.add_subplot(1, 2, 2, projection='3d')
    reconstruction.voxels(field < 0, facecolors='#499ae9', edgecolor='#25486a', linewidth=0.2)
    reconstruction.set(xlim=(0, 32), ylim=(0, 32), zlim=(0, 32), xlabel='X', ylabel='Y', zlabel='Z')
    reconstruction.set_box_aspect((1, 1, 1))
    reconstruction.set_title('Predicted occupancy (32³)')
    fig.tight_layout()
    fig.savefig(output, dpi=160, bbox_inches='tight', pad_inches=0.2)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--weights', type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument('--architecture', choices=['cnn', 'cross-attention'], default='cnn')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/inference')
    args = parser.parse_args()
    image, field, elapsed = predict(args.image, args.weights, args.architecture)
    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / 'prediction.npy', field, allow_pickle=False)
    occupied = int(np.count_nonzero(field < 0))
    mesh = None
    # A valid field can contain no object. Do not invent a mesh in that case.
    if occupied:
        vertices, faces = export(field, args.output / 'prediction.obj')
        mesh = {'path': 'prediction.obj', 'vertices': vertices, 'exposed_quads': faces}
    else:
        (args.output / 'prediction.obj').unlink(missing_ok=True)
    save_preview(image, field, args.output / 'preview.png')
    result = {
        'input_image': str(args.image.resolve()),
        'input_sha256': hashlib.sha256(args.image.read_bytes()).hexdigest(),
        'weights': str(args.weights.resolve()),
        'weights_sha256': hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        'architecture': args.architecture,
        'grid_shape': list(field.shape),
        'occupied_voxels': occupied,
        'inference_seconds': elapsed,
        'mesh': mesh,
        'note': 'Exploratory reconstruction trained on car renders. No accuracy metric is available without paired 3D ground truth.',
    }
    (args.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    print(f'Outputs saved in {args.output.resolve()}')


if __name__ == '__main__':
    main()
