"""Reproducible CPU-sized transformer reconstruction experiment on real image/voxel pairs.

This compact encoder is trained from scratch; it is not the notebook's pretrained ViT.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
import tensorflow as tf


def paired_files(root):
    images = {p.stem: p for p in (root / 'images').iterdir() if p.suffix.lower() in ('.jpg', '.png', '.jpeg')}
    voxels = {p.stem: p for p in (root / 'voxels').glob('*.npy')}
    missing = set(images) ^ set(voxels)
    if missing:
        raise ValueError(f'Unmatched sample IDs: {sorted(missing)[:10]}')
    if len(images) < 10:
        raise ValueError('At least 10 paired samples required')
    return [(key, images[key], voxels[key]) for key in sorted(images)]


def signed_distance(occupancy):
    if occupancy.shape != (32, 32, 32) or not np.isfinite(occupancy).all():
        raise ValueError('Expected finite 32x32x32 voxel array')
    if not np.isin(occupancy, (0, 1)).all():
        raise ValueError('Expected binary occupancy labels, not an arbitrary scalar field')
    inside = occupancy.astype(bool)
    # Coordinates span [-1, 1]. Positive outside; negative inside.
    spacing = 2.0 / 31
    return np.clip((distance_transform_edt(~inside) - distance_transform_edt(inside)) * spacing, -1, 1).astype('float32')


def load_image(path):
    """Use the same RGB resize and normalization for training and inference."""
    with Image.open(path) as image:
        return np.asarray(image.convert('RGB').resize((64, 64)), dtype='float32') / 127.5 - 1


def load_samples(pairs):
    images, targets = [], []
    for _, image, voxel in pairs:
        images.append(load_image(image))
        targets.append(signed_distance(np.load(voxel, allow_pickle=False)))
    return np.stack(images), np.stack(targets)


@tf.keras.utils.register_keras_serializable()
class VoxelDecoder(tf.keras.layers.Layer):
    def __init__(self, width=32, **kwargs):
        super().__init__(**kwargs)
        self.width = width
        self.project = tf.keras.layers.Dense(width)
        self.attention = tf.keras.layers.MultiHeadAttention(num_heads=2, key_dim=width // 2)
        self.norm = tf.keras.layers.LayerNormalization()
        self.output_layer = tf.keras.layers.Dense(1, activation='tanh')

    def call(self, features):
        coords = tf.stack(tf.meshgrid(*([tf.linspace(-1., 1., 32)] * 3), indexing='ij'), axis=-1)
        queries = self.project(tf.reshape(coords, (1, 32**3, 3)))
        queries = tf.tile(queries, [tf.shape(features)[0], 1, 1])
        attended = self.attention(queries, features)
        return tf.reshape(self.output_layer(self.norm(queries + attended)), (-1, 32, 32, 32))

    def get_config(self):
        return {**super().get_config(), 'width': self.width}


def build_model(architecture='cross-attention'):
    image = tf.keras.Input((64, 64, 3))
    if architecture == 'cnn':
        x = tf.keras.layers.Conv2D(16, 5, strides=2, activation='gelu')(image)
        x = tf.keras.layers.Conv2D(32, 3, strides=2, activation='gelu')(x)
        x = tf.keras.layers.Flatten()(x)
        x = tf.keras.layers.Dense(64, activation='gelu')(x)
        x = tf.keras.layers.Dense(32**3, activation='tanh')(x)
        return tf.keras.Model(image, tf.keras.layers.Reshape((32,32,32))(x))
    # Image patches produce 8x8 tokens. The decoder has explicit spatial queries.
    features = tf.keras.layers.Conv2D(32, 8, strides=8, activation='gelu')(image)
    features = tf.keras.layers.Reshape((64, 32))(features)
    features = tf.keras.layers.LayerNormalization()(features)
    return tf.keras.Model(image, VoxelDecoder()(features))


def geometry_loss(target, prediction):
    near = tf.abs(target) < .15
    weight = tf.where(near, 1., .1)
    shape = tf.reduce_mean(tf.abs(target - prediction) * weight)
    h = 2. / 31
    dx = (prediction[:, 1:, :-1, :-1] - prediction[:, :-1, :-1, :-1]) / h
    dy = (prediction[:, :-1, 1:, :-1] - prediction[:, :-1, :-1, :-1]) / h
    dz = (prediction[:, :-1, :-1, 1:] - prediction[:, :-1, :-1, :-1]) / h
    penalty = tf.square(tf.sqrt(dx*dx + dy*dy + dz*dz + 1e-8) - 1)
    mask = tf.cast(near[:, :-1, :-1, :-1], tf.float32)
    eikonal = tf.reduce_sum(penalty * mask) / tf.maximum(tf.reduce_sum(mask), 1.)
    return shape + .01 * eikonal


def evaluate(model, X, y, batch_size):
    preds = np.concatenate([model(X[i:i+batch_size], training=False).numpy() for i in range(0, len(X), batch_size)])
    truth, predicted = y < 0, preds < 0
    intersection = np.sum(truth & predicted, axis=(1,2,3))
    union = np.sum(truth | predicted, axis=(1,2,3))
    iou = np.divide(intersection, union, out=np.ones_like(union, dtype=float), where=union != 0)
    return {'samples': len(X), 'tsdf_mae': float(np.mean(np.abs(preds-y))), 'mean_voxel_iou': float(np.mean(iou))}, preds


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--output', type=Path, default=Path('results/local'))
    ap.add_argument('--limit', type=int, default=384)
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--architecture', choices=['cross-attention', 'cnn'], default='cross-attention')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    if min(args.limit, args.epochs, args.batch_size) <= 0:
        ap.error('Limit, epochs and batch size must be positive')
    tf.keras.utils.set_random_seed(args.seed)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    pairs = paired_files(args.data)
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(pairs))[:args.limit]
    selected = [pairs[i] for i in order]
    n = len(selected)
    # Keep identical images OR voxel geometries together across splits.
    parent = list(range(n))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    seen = {}
    for i, (_, image, voxel) in enumerate(selected):
        for kind, path in [('image', image), ('voxel', voxel)]:
            key = (kind, hashlib.sha256(path.read_bytes()).hexdigest())
            if key in seen:
                parent[find(i)] = find(seen[key])
            seen[key] = i
    roots = sorted({find(i) for i in range(n)})
    rng.shuffle(roots)
    a, b = int(len(roots)*.7), int(len(roots)*.85)
    assignments = {root: ('train' if j<a else 'validation' if j<b else 'test') for j,root in enumerate(roots)}
    groups = {name: [pair for i,pair in enumerate(selected) if assignments[find(i)] == name] for name in ('train','validation','test')}
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {name: [{'id': sid, 'image_sha256': hashlib.sha256(image.read_bytes()).hexdigest(), 'voxel_sha256': hashlib.sha256(voxel.read_bytes()).hexdigest()} for sid,image,voxel in group] for name,group in groups.items()}
    (args.output / 'split.json').write_text(json.dumps(manifest, indent=2))
    arrays = {name: load_samples(group) for name,group in groups.items()}
    model = build_model(args.architecture)
    optimizer = tf.keras.optimizers.Adam(1e-3)
    @tf.function
    def step(X, y):
        with tf.GradientTape() as tape:
            loss = geometry_loss(y, model(X, training=True))
        grads = tape.gradient(loss, model.trainable_variables)
        tf.debugging.assert_all_finite(loss, 'Non-finite loss')
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss
    history = []; best = float('inf'); start = time.monotonic()
    X, y = arrays['train']
    for epoch in range(args.epochs):
        losses = []
        for indices in np.array_split(rng.permutation(len(X)), int(np.ceil(len(X)/args.batch_size))):
            losses.append(float(step(X[indices], y[indices])))
        val, _ = evaluate(model, *arrays['validation'], args.batch_size)
        record = {'epoch': epoch+1, 'train_loss': float(np.mean(losses)), 'validation': val}
        history.append(record); print(json.dumps(record), flush=True)
        if val['tsdf_mae'] < best:
            best = val['tsdf_mae']; model.save_weights(args.output / 'best.weights.h5')
    model.load_weights(args.output / 'best.weights.h5')
    test, preds = evaluate(model, *arrays['test'], args.batch_size)
    # Reload the checkpoint into a new model and require identical inference.
    reloaded = build_model(args.architecture); reloaded.load_weights(args.output / 'best.weights.h5')
    np.testing.assert_allclose(model(arrays['test'][0][:1]).numpy(), reloaded(arrays['test'][0][:1]).numpy(), atol=1e-6)
    np.savez_compressed(args.output / 'test_predictions.npz', prediction=preds[:3], target=arrays['test'][1][:3], image=arrays['test'][0][:3])
    mean_shape = arrays['train'][1].mean(axis=0)
    baseline = np.broadcast_to(mean_shape, arrays['test'][1].shape)
    true_inside, base_inside = arrays['test'][1] < 0, baseline < 0
    intersection = (true_inside & base_inside).sum(axis=(1,2,3))
    union = (true_inside | base_inside).sum(axis=(1,2,3))
    baseline_metrics = {'tsdf_mae': float(np.abs(baseline-arrays['test'][1]).mean()), 'mean_voxel_iou': float(np.divide(intersection, union, out=np.ones_like(union, dtype=float), where=union!=0).mean())}
    result = {'mean_training_shape_baseline': baseline_metrics, 'architecture': args.architecture + ', trained from scratch', 'note': 'Subset experiment; not the pretrained ViT notebook and not proof of generalization to other datasets', 'seed': args.seed, 'available_pairs': len(pairs), 'selected_pairs': n, 'epochs': args.epochs, 'batch_size': args.batch_size, 'tensorflow': tf.__version__, 'seconds': time.monotonic()-start, 'history': history, 'test': test, 'checkpoint_reload_verified': True}
    (args.output / 'metrics.json').write_text(json.dumps(result, indent=2));print(json.dumps(result['test']), flush=True)

if __name__ == '__main__':
    main()
