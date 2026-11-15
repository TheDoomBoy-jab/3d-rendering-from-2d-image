# Single-image voxel reconstruction experiments

A reproducible local experiment that maps an RGB object image to a 32³ signed-distance field. The locally available dataset contains shoe-like objects; the old cars description was incorrect for this dataset.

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
