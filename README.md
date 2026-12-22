# Single-image voxel reconstruction experiments

Reconstructs a 32³ voxel surface of a car from a single rendered image. The dataset contains 3,300 image and voxel pairs of cars, all rendered from one fixed camera. (An earlier version of this README called the objects shoe-like; the images are cars.)

## Current result

| Model | Training pairs | Test mean voxel IoU |
|---|---:|---:|
| Previous CNN | 268 | 0.4360 |
| Mean training shape, threshold tuned on validation | 2,976 | 0.4465 |
| Direct image-to-voxel CNN | 2,976 | 0.5887 |
| Camera-aware CNN | 2,976 | 0.6273 |
| **Average of the two, selected on validation** | 2,976 | **0.6193** (95% interval 0.600 to 0.639) |

All rows use the same 58 test shapes. The averaged model is the headline because it had the best validation IoU (0.6034, against 0.5987 for the camera-aware CNN alone). The camera-aware CNN happened to score higher on the test set, but choosing it for that reason would be choosing on test data.

![First four test images with predicted and true voxels](results/camera_full_data/predictions.png)

What changed:

- **More data, same test set.** The previous run used 384 of the 3,300 pairs. This one trains on every pair that is safe to use. Many shapes in the dataset are near-copies of each other, so pairs are dropped if their voxels overlap a validation or test shape by more than 0.9 IoU, or if their image is identical to a held-out one.
- **Camera-aware features.** The renderer's camera is known, so each voxel is projected into the image and reads the features at that point, and at its left-right mirror image. Training images are shifted, scaled and rotated together with the projection.
- **Surface loss.** The targets are surface shells about one voxel thick, so the loss optimises overlap directly. A shell that is off by one voxel scores close to zero IoU, which makes this metric strict.

```sh
python train_camera.py train --model direct --data /path/to/ShapeNet_dataset
python train_camera.py train --model camera --data /path/to/ShapeNet_dataset
python train_camera.py evaluate --data /path/to/ShapeNet_dataset
python -m unittest test_camera test_geometry
```

Training both models took a little over an hour on a 4-core CPU. Weights are excluded from Git. Metrics, per-shape IoU and training history are in `results/camera_full_data/`. The camera-aware model relies on the dataset's fixed camera, so it does not apply to ordinary photos.

The sections below describe the earlier 384-pair experiments.

## Verified training path

```sh
python train_local.py --data /path/to/ShapeNet_dataset --output results/cnn_content_holdout --limit 384 --epochs 25 --architecture cnn
python test_geometry.py
```

Dependencies: Python, TensorFlow (tested with 2.21.0), NumPy, SciPy, Pillow. Matplotlib is optional for plots.

The pipeline matches image/voxel IDs, rejects unmatched pairs, checks binary occupancy, converts occupancy to signed distance with the correct coordinate spacing, and normalizes images once. Identical image or voxel files are grouped within a split. It saves split IDs and content hashes, selects a checkpoint using validation MAE, evaluates separate test data and verifies checkpoint reload predictions.

## Measured results

This is an exploratory 384-pair subset of 3,300 available pairs, seed 42, with 58 test examples. Voxel IoU is averaged per example. These are subset results, not an official benchmark or proof of performance on unseen object categories.

| Model | Test TSDF MAE | Test mean voxel IoU |
|---|---:|---:|
| Mean training shape | 0.04227 | 0.3497 |
| Compact cross-attention, 8 epochs | 0.11610 | 0.1496 |
| CNN decoder, 25 epochs | 0.02371 | 0.4360 |

The cross-attention model underperformed the mean-shape baseline. The CNN baseline improved on it. Both models are trained from scratch; neither is the historical notebook's pretrained ViT. Model choices were explored during this review, so a new external dataset is needed for a confirmatory evaluation.

See `results/cnn_content_holdout/metrics.json` for epoch history, `split.json` for content hashes, and `best.weights.h5` for the locally saved checkpoint. `results/local` is a preliminary run whose ID-only split shared voxel content; do not use it as an unseen-geometry benchmark. The historical notebook remains an exploratory reference, not the verified entry point.

## Mesh export

`python export_voxel_mesh.py results/cnn_content_holdout/test_predictions.npz results/cnn_content_holdout/prediction.obj` exports exposed occupied-voxel faces without extra dependencies. This yields a blocky OBJ mesh, not a Marching Cubes surface.

## Try your own image

With trained weights available, run:

```sh
python predict_image.py --image /path/to/car.jpg
```

The default checkpoint is `results/cnn_content_holdout/best.weights.h5`. It is available in the local training checkout but excluded from Git; on a fresh clone, run the CNN training command above or supply your own compatible checkpoint with `--weights`. Cross-attention checkpoints also require `--architecture cross-attention`. Install Matplotlib for the preview.

The command writes `preview.png`, `prediction.npy`, `prediction.obj`, and `result.json` into `results/inference/`; use `--output /path/to/folder` to change the destination. The OBJ can be opened in a mesh viewer such as Blender. If no voxels are occupied, it reports that result and omits the mesh. Repeated runs replace the files in the output folder.

Use one centered car, preferably with a plain background and a view similar to the training images. The input is resized to 64×64 and uses the same preprocessing as training. Other object categories, clutter and unusual views may produce poor or generic shapes. This is an exploratory 32³ occupancy model; an arbitrary photo has no measured reconstruction accuracy without a paired 3D target.

## External image the model was not trained on

![External web photo and the model's actual voxel prediction](examples/external_converse/preview.png)

This is a natural photo of shoes being worn, selected outside the local dataset before inference. It is [Converse Shoes.jpg by Wilfredor](https://commons.wikimedia.org/wiki/File:Converse_Shoes.jpg), released under [CC0](https://creativecommons.org/publicdomain/zero/1.0/). The published thumbnail is included as [input.jpg](examples/external_converse/input.jpg); source URLs, license and hashes are recorded in [source.json](examples/external_converse/source.json).

The overlap check verified all 384 manifest entries, including 268 training images, against the local dataset. It found no identical file or identical preprocessed 64×64 RGB input among all 3,300 local images. The original full-resolution download also had no file-hash match. This checks exact overlap; it does not rule out every visually similar or transformed near-duplicate. See [overlap-check.json](examples/external_converse/overlap-check.json).

**This example fails visually.** The unchanged CNN predicts a mostly filled cube rather than a recognizable shoe. That is expected: the training images are isolated renders of cars, not shoes or cluttered photos. The successful inference run does not establish successful reconstruction or generalization. There is no paired 3D ground truth for a geometric accuracy score, and the model was not retrained on this photo.

The actual [OBJ mesh](examples/external_converse/prediction.obj), [voxel field](examples/external_converse/prediction.npy) and [run metadata](examples/external_converse/result.json) are included. With the local trained checkpoint, reproduce the run and duplicate check using:

```sh
python predict_image.py --image examples/external_converse/input.jpg --output results/inference/external_converse
python check_image_overlap.py --image examples/external_converse/input.jpg --data /path/to/ShapeNet_dataset --output results/inference/external_converse/overlap-check.json
```
