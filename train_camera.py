"""Camera-aware voxel reconstruction, trained on every pair that is safe to use.

Validation and test are the 58 + 58 examples recorded in results/cnn_content_holdout/split.json.
All other pairs may be used for training, except those whose image is identical to a held-out
image or whose voxel grid overlaps a held-out grid by more than 0.9 IoU. The dataset holds many
near-copies of the same shape, so hashing files alone is not enough.

Two networks predict surface occupancy:
  direct  encodes the image to a vector and decodes a voxel grid from it
  camera  projects each voxel into the image with the renderer's fixed camera, reads image
          features there (and at the left-right mirrored voxel), then refines them in 3D

    python train_camera.py train --model direct --data /path/to/ShapeNet_dataset
    python train_camera.py train --model camera --data /path/to/ShapeNet_dataset
    python train_camera.py evaluate --data /path/to/ShapeNet_dataset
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
import tensorflow as tf

from train_local import paired_files

L = tf.keras.layers
ROOT = Path(__file__).resolve().parent
SPLIT = ROOT / 'results/cnn_content_holdout/split.json'
IMAGE = 224
GRID = (32, 20, 24)  # every shape in the dataset fits inside this corner of the 32-cubed grid
VOXELS = np.stack(np.meshgrid(*[np.arange(n) for n in GRID], indexing='ij'), -1).reshape(-1, 3).astype('float32')
THRESHOLDS = np.round(np.arange(.2, .61, .05), 2)
DEFAULTS = {'direct': {'epochs': 20, 'learning_rate': 1e-3}, 'camera': {'epochs': 14, 'learning_rate': 2e-3}}


# ---------------------------------------------------------------- data

def load_dataset(root):
    pairs = paired_files(root)
    images = np.stack([np.asarray(Image.open(image).convert('L')) for _, image, _ in pairs])
    voxels = np.stack([np.load(voxel, allow_pickle=False).astype(bool) for _, _, voxel in pairs])
    if images.shape[1:] != (IMAGE, IMAGE) or voxels.shape[1:] != (32, 32, 32):
        raise ValueError(f'Unexpected image or voxel size: {images.shape}, {voxels.shape}')
    if voxels[:, GRID[0]:].any() or voxels[:, :, GRID[1]:].any() or voxels[:, :, :, GRID[2]:].any():
        raise ValueError(f'A shape does not fit the {GRID} working grid')
    return pairs, images, voxels[:, :GRID[0], :GRID[1], :GRID[2]]


def make_split(pairs, images, voxels):
    """Recorded validation and test rows, plus every training row that does not duplicate them."""
    recorded = json.loads(SPLIT.read_text())
    row = {key: i for i, (key, _, _) in enumerate(pairs)}
    for name in ('validation', 'test'):
        for entry in recorded[name]:
            _, image, voxel = pairs[row[entry['id']]]
            if (hashlib.sha256(image.read_bytes()).hexdigest() != entry['image_sha256']
                    or hashlib.sha256(voxel.read_bytes()).hexdigest() != entry['voxel_sha256']):
                raise ValueError(f"Dataset does not match the recorded split at {entry['id']}")
    validation, test = (np.array([row[e['id']] for e in recorded[name]]) for name in ('validation', 'test'))
    held = np.r_[validation, test]
    flat = voxels.reshape(len(voxels), -1).astype('float32')
    size = flat.sum(axis=1)
    shared = flat @ flat[held].T
    overlap = shared / (size[:, None] + size[held][None] - shared)
    held_images = {images[i].tobytes() for i in held}
    train = np.array([i for i in range(len(pairs)) if overlap[i].max() <= .9 and images[i].tobytes() not in held_images])
    return {'train': train, 'validation': validation, 'test': test}


# ---------------------------------------------------------------- camera

def silhouette_features(images):
    mask = images < 235
    columns, rows = mask.any(axis=1), mask.any(axis=2)
    return np.c_[columns.argmax(1), IMAGE - 1 - columns[:, ::-1].argmax(1), rows.argmax(1), IMAGE - 1 - rows[:, ::-1].argmax(1),
                 mask.sum(1)[:, ::4], mask.sum(2)[:, ::4], mask.argmax(1)[:, ::8], mask.argmax(2)[:, ::8]].astype(float)


def shape_extents(voxels):
    """Largest occupied index per axis; the smallest is always zero in this dataset."""
    return np.stack([[np.flatnonzero(v.any(axis=tuple(b for b in range(3) if b != a)))[-1] for a in range(3)]
                     for v in voxels]).astype(float)


def predict_extents(images, voxels, train, others, strength=30.):
    """Ridge regression from the silhouette. Training rows get out-of-fold predictions."""
    x = silhouette_features(images)
    x = np.c_[(x - x[train].mean(0)) / (x[train].std(0) + 1), np.ones(len(x))]
    y = np.zeros((len(x), 3))
    y[train] = shape_extents(voxels[train])

    def ridge(fit, rows):
        return x[rows] @ np.linalg.solve(x[fit].T @ x[fit] + strength * np.eye(x.shape[1]), x[fit].T @ y[fit])

    result = np.zeros((len(x), 3))
    fold = np.random.default_rng(0).integers(0, 5, len(train))
    for k in range(5):
        result[train[fold == k]] = ridge(train[fold != k], train[fold == k])
    result[others] = ridge(train, others)
    result[:, 0] = GRID[0] - 1  # the longest axis always fills the grid
    return result


def project(extents, points):
    """Isometric perspective camera, 30 degree view, fitted to the bounding sphere (PyVista default)."""
    centre = extents / 2
    distance = np.linalg.norm(extents + 1, axis=1) / 2 / np.sin(np.radians(15))
    direction = np.ones(3) / 3 ** .5
    right = np.array([-1, 1, 0]) / 2 ** .5
    up = np.cross(right, -direction)
    relative = points - (centre + distance[:, None] * direction)[:, None]
    depth = relative @ -direction
    scale = IMAGE / 2 / np.tan(np.radians(15))
    pixels = np.stack([IMAGE / 2 - scale * (relative @ up) / depth, IMAGE / 2 + scale * (relative @ right) / depth], -1)
    return pixels.astype('float32'), ((depth - distance[:, None]) / 16).astype('float32')


def geometry_inputs(extents):
    points = np.broadcast_to(VOXELS, (len(extents),) + VOXELS.shape)
    mirrored = points.copy()
    mirrored[..., 1] = extents[:, None, 1] - mirrored[..., 1]
    pixels, depth = project(extents, points)
    mirrored_pixels, mirrored_depth = project(extents, mirrored)
    normalised = points / (extents[:, None] + 1) * 2 - 1
    position = np.concatenate([normalised, np.abs(normalised[..., 1:2]), depth[..., None], mirrored_depth[..., None],
                               (extents[:, None] - points) / 8], -1).astype('float32')
    return pixels, mirrored_pixels, position


# ---------------------------------------------------------------- networks

def conv2d_block(x, width):
    x = L.Conv2D(width, 3, strides=2, padding='same', use_bias=False)(x)
    x = L.Activation('swish')(L.BatchNormalization()(x))
    y = L.BatchNormalization()(L.Conv2D(width, 3, padding='same', use_bias=False)(x))
    return L.Activation('swish')(L.Add()([x, y]))


def conv3d_block(x, width):
    x = L.Conv3D(width, 3, padding='same', use_bias=False)(x)
    return L.Activation('swish')(L.BatchNormalization()(x))


class SampleImage(L.Layer):
    """Bilinear lookup of a feature map at projected pixel positions."""

    def __init__(self, stride, **kwargs):
        super().__init__(**kwargs)
        self.stride = stride

    def call(self, inputs):
        features, pixels = inputs
        side = features.shape[1]
        position = tf.clip_by_value((pixels + .5) / self.stride - .5, 0., side - 1.001)
        corner = tf.floor(position)
        weight = position - corner
        corner = tf.cast(corner, tf.int32)
        row, column = corner[..., 0], corner[..., 1]
        flat = tf.reshape(features, (tf.shape(features)[0], side * side, features.shape[3]))

        def at(r, c):
            return tf.gather(flat, r * side + c, batch_dims=1)

        wr, wc = weight[..., :1], weight[..., 1:]
        return ((at(row, column) * (1 - wc) + at(row, column + 1) * wc) * (1 - wr)
                + (at(row + 1, column) * (1 - wc) + at(row + 1, column + 1) * wc) * wr)


def build_direct():
    image = tf.keras.Input((IMAGE, IMAGE, 1))
    x = L.Rescaling(1 / 64, -3)(L.Resizing(128, 128)(image))
    for width in (24, 48, 96, 160, 224):
        x = conv2d_block(x, width)
    x = L.Dropout(.2)(L.Flatten()(L.Conv2D(64, 1, activation='swish')(x)))
    x = L.Dropout(.2)(L.Dense(512, activation='swish')(x))
    grid = L.Reshape((4, 4, 4, 96))(L.Dense(4 * 4 * 4 * 96, activation='swish')(x))
    for width in (64, 32, 16):
        grid = L.Conv3DTranspose(width, 4, strides=2, padding='same', use_bias=False)(grid)
        grid = L.Activation('swish')(L.BatchNormalization()(grid))
    grid = L.Conv3D(1, 1)(L.Conv3D(16, 3, padding='same', activation='swish')(grid))
    grid = L.Reshape(GRID)(grid[:, :GRID[0], :GRID[1], :GRID[2]])
    coarse = L.Reshape(GRID)(L.Dense(int(np.prod(GRID)))(L.Dense(128, activation='swish')(x)))
    return tf.keras.Model(image, L.Add()([grid, coarse]))


def build_camera(width=24):
    count = len(VOXELS)
    image = tf.keras.Input((IMAGE, IMAGE, 1))
    pixels, mirrored = tf.keras.Input((count, 2)), tf.keras.Input((count, 2))
    position = tf.keras.Input((count, 9))
    levels, x = [], L.Rescaling(1 / 64, -3)(image)
    for channels in (16, 32, 64, 96, 128):
        x = conv2d_block(x, channels)
        levels.append(x)
    top = L.Add()([L.Conv2D(48, 1)(levels[2]),
                   L.UpSampling2D(2, interpolation='bilinear')(L.Conv2D(48, 1)(levels[3])),
                   L.UpSampling2D(4, interpolation='bilinear')(L.Conv2D(48, 1)(levels[4]))])
    maps = [(2, L.Conv2D(16, 1)(levels[0])), (4, L.Conv2D(24, 1)(levels[1])), (8, L.Activation('swish')(top))]
    sampled = [SampleImage(stride)([features, where]) for where in (pixels, mirrored) for stride, features in maps]
    x = L.Dropout(.2)(L.Dense(2 * width, activation='swish')(L.Concatenate()(sampled + [position])))
    fine = conv3d_block(conv3d_block(L.Reshape(GRID + (2 * width,))(x), width), width)
    summary = L.Dense(32, activation='swish')(L.GlobalAveragePooling2D()(levels[4]))
    middle = L.Add()([L.Conv3D(2 * width, 2, strides=2)(fine), L.Reshape((1, 1, 1, 2 * width))(L.Dense(2 * width)(summary))])
    middle = conv3d_block(middle, 2 * width)
    middle = L.Add()([middle, conv3d_block(middle, 2 * width)])
    low = conv3d_block(L.Conv3D(3 * width, 2, strides=2)(middle), 3 * width)
    low = L.SpatialDropout3D(.2)(L.Add()([low, conv3d_block(low, 3 * width)]))
    middle = conv3d_block(L.Add()([middle, L.Conv3DTranspose(2 * width, 2, strides=2)(low)]), 2 * width)
    x = conv3d_block(L.Add()([fine, L.Conv3DTranspose(width, 2, strides=2)(middle)]), width)
    return tf.keras.Model([image, pixels, mirrored, position], L.Reshape(GRID)(L.Conv3D(1, 3, padding='same')(x)))


BUILDERS = {'direct': build_direct, 'camera': build_camera}


def move_images(x, pixels, mirrored, rng):
    """Shift, scale and rotate each image, and move the projected voxels with it."""
    count = len(x)
    angle, scale = rng.uniform(-.2, .2, count), rng.uniform(.85, 1.15, count)
    matrix = np.stack([np.stack([np.cos(angle), -np.sin(angle)], -1), np.stack([np.sin(angle), np.cos(angle)], -1)], 1) * scale[:, None, None]
    centre, shift = (IMAGE - 1) / 2, rng.uniform(-14, 14, (count, 2))
    inverse = np.linalg.inv(matrix)  # output pixel to input pixel, (row, column) order
    offset = centre - np.einsum('nij,nj->ni', inverse, centre + shift)
    transforms = np.stack([inverse[:, 1, 1], inverse[:, 1, 0], offset[:, 1], inverse[:, 0, 1], inverse[:, 0, 0], offset[:, 0],
                           np.zeros(count), np.zeros(count)], 1).astype('float32')
    moved = tf.raw_ops.ImageProjectiveTransformV3(images=x, transforms=transforms, output_shape=[IMAGE, IMAGE], fill_value=255.,
                                                  interpolation='BILINEAR', fill_mode='CONSTANT')

    def move(points):
        return (np.einsum('nij,npj->npi', matrix, points - centre) + (centre + shift)[:, None]).astype('float32')

    return moved, move(pixels), move(mirrored)


def model_inputs(name, images, extents, rng=None):
    x = images[..., None].astype('float32')
    if rng is not None:
        shape = (len(x), 1, 1, 1)
        x = np.clip((x - 200) * rng.uniform(.85, 1.15, shape) + 200 + rng.uniform(-10, 10, shape), 0, 255).astype('float32')
    if name == 'direct':
        return x
    pixels, mirrored, position = geometry_inputs(extents)
    if rng is not None:
        x, pixels, mirrored = move_images(x, pixels, mirrored, rng)
    return x, pixels, mirrored, position


def occupancy_loss(target, logits):
    target = tf.cast(target, tf.float32)
    probability = tf.sigmoid(logits)
    overlap = tf.reduce_sum(probability * target, (1, 2, 3))
    union = tf.reduce_sum(probability + target - probability * target, (1, 2, 3))
    cross_entropy = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=target, logits=logits))
    return 2 * cross_entropy + tf.reduce_mean(1 - overlap / union)


# ---------------------------------------------------------------- scoring

def per_example_iou(predicted, truth):
    return (predicted & truth).sum((1, 2, 3)) / (predicted | truth).sum((1, 2, 3))


def probabilities(name, model, images, extents, batch=16):
    run = tf.function(lambda x: tf.sigmoid(model(x, training=False)))
    return np.concatenate([run(model_inputs(name, images[i:i + batch], extents[i:i + batch])).numpy()
                           for i in range(0, len(images), batch)])


def best_threshold(probability, truth):
    values = [float(per_example_iou(probability > t, truth).mean()) for t in THRESHOLDS]
    return float(THRESHOLDS[int(np.argmax(values))]), max(values)


def train(args, images, voxels, split, extents):
    settings = DEFAULTS[args.model]
    epochs = args.epochs or settings['epochs']
    tf.keras.utils.set_random_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = BUILDERS[args.model]()
    rows, validation = split['train'], split['validation']
    steps = int(np.ceil(len(rows) / 16))
    peak = settings['learning_rate']
    schedule = tf.keras.optimizers.schedules.CosineDecay(peak / 20, epochs * steps - steps // 2, warmup_target=peak, warmup_steps=steps // 2)
    optimizer = tf.keras.optimizers.AdamW(schedule, weight_decay=1e-3, clipnorm=1.)

    @tf.function
    def step(x, y):
        with tf.GradientTape() as tape:
            loss = occupancy_loss(y, model(x, training=True))
        optimizer.apply_gradients(zip(tape.gradient(loss, model.trainable_variables), model.trainable_variables))
        return loss

    history, best, start = [], 0., time.monotonic()
    for epoch in range(epochs):
        losses = [float(step(model_inputs(args.model, images[i], extents[i], rng), voxels[i]))
                  for i in np.array_split(rng.permutation(rows), steps)]
        threshold, iou = best_threshold(probabilities(args.model, model, images[validation], extents[validation]), voxels[validation])
        history.append({'epoch': epoch + 1, 'train_loss': float(np.mean(losses)), 'validation_iou': iou, 'threshold': threshold})
        print(json.dumps(history[-1]), flush=True)
        if iou > best:
            best = iou
            model.save_weights(args.output / f'{args.model}.weights.h5')
    log = {'model': args.model, 'parameters': model.count_params(), 'epochs': epochs, 'seed': args.seed,
           'training_pairs': len(rows), 'best_validation_iou': best, 'seconds': round(time.monotonic() - start),
           'tensorflow': tf.__version__, 'history': history}
    (args.output / f'{args.model}_training.json').write_text(json.dumps(log, indent=2) + '\n')


def evaluate(args, pairs, images, voxels, split, extents):
    """Pick the model combination and threshold on validation, then score the test set."""
    models = {}
    for name in BUILDERS:
        models[name] = BUILDERS[name]()
        models[name].load_weights(args.output / f'{name}.weights.h5')

    def candidates(rows):
        single = {name: probabilities(name, model, images[rows], extents[rows]) for name, model in models.items()}
        return {**single, 'average': np.mean(list(single.values()), axis=0)}

    truth = voxels[split['validation']]
    chosen = {name: best_threshold(p, truth) for name, p in candidates(split['validation']).items()}
    final = max(chosen, key=lambda name: chosen[name][1])
    print('validation', chosen, 'selected', final)
    truth = voxels[split['test']]
    mean_shape = voxels[split['train']].mean(axis=0)
    base_threshold, _ = best_threshold(np.broadcast_to(mean_shape, voxels[split['validation']].shape), voxels[split['validation']])
    predicted = candidates(split['test'])
    test = {name: per_example_iou(p > chosen[name][0], truth) for name, p in predicted.items()}
    score = test[final]
    resampled = np.random.default_rng(0).choice(score, (10000, len(score))).mean(axis=1)
    result = {
        'split': 'validation and test rows of results/cnn_content_holdout/split.json',
        'samples': {name: len(rows) for name, rows in split.items()},
        'selected_on_validation': final,
        'validation': {name: {'mean_voxel_iou': v, 'threshold': t} for name, (t, v) in chosen.items()},
        'test_mean_voxel_iou': float(score.mean()),
        'test_95_percent_interval': [float(v) for v in np.percentile(resampled, [2.5, 97.5])],
        'test_all_models': {name: float(v.mean()) for name, v in test.items()},
        'mean_training_shape_baseline': {
            'threshold': base_threshold,
            'test_mean_voxel_iou': float(per_example_iou(np.broadcast_to(mean_shape > base_threshold, truth.shape), truth).mean())},
        'test_iou_by_id': {pairs[i][0]: float(v) for i, v in zip(split['test'], score)},
    }
    (args.output / 'metrics.json').write_text(json.dumps(result, indent=2) + '\n')
    np.savez_compressed(args.output / 'test_predictions.npz', prediction=predicted[final] > chosen[final][0], target=truth, image=images[split['test']])
    print(json.dumps({k: v for k, v in result.items() if k != 'test_iou_by_id'}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=['train', 'evaluate'])
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/camera_full_data')
    parser.add_argument('--model', choices=list(BUILDERS))
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if args.command == 'train' and not args.model:
        parser.error('train needs --model')
    args.output.mkdir(parents=True, exist_ok=True)
    pairs, images, voxels = load_dataset(args.data)
    split = make_split(pairs, images, voxels)
    extents = predict_extents(images, voxels, split['train'], np.r_[split['validation'], split['test']])
    print({name: len(rows) for name, rows in split.items()}, flush=True)
    if args.command == 'train':
        train(args, images, voxels, split, extents)
    else:
        evaluate(args, pairs, images, voxels, split, extents)


if __name__ == '__main__':
    main()
