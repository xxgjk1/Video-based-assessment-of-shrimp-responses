# Shrimp Interest Prediction from Coordinate Sequences

This repository contains code for predicting shrimp interest/intensity labels from coordinate sequences extracted from five feeding-region polygons. The main model uses coordinate tensors, temporal modeling, missing-box robustness, and five-fold cross-validation.

## Repository Layout

```text
src/
  preprocess_dataset.py        # Convert raw polygon coordinate txt files to .pt samples
  5.py                         # Main five-fold CV training script: 3D CNN + BiLSTM + multitask heads
  train_from_dataset*.py       # Historical/ablation training scripts
  interest_detection_best.py   # Earlier single-split training script
scripts/
  run_preprocess.sh            # Preprocess raw coordinate folders
  run_ours_cv.sh               # Run the main five-fold model
  run_all_available.sh         # Run all currently wired experiments
third_party/
  tcn/                         # TCN reference implementation
  set_transformer/             # Set Transformer reference implementation
  iTransformer/                # Minimal iTransformer reference implementation
results/
  crossval_aggregate_metrics.csv
  crossval_fold_metrics.csv
  config.json
```

Large local files are deliberately excluded from the upload package:

- `dataset/*.pt`
- `*.pth` model weights
- generated result figures and fold checkpoints

## Data Format

Raw data should be organized by video folder. Each video folder must contain five coordinate files:

```text
raw_data/
  video_001/
    polygon_1_coordinates.txt
    polygon_2_coordinates.txt
    polygon_3_coordinates.txt
    polygon_4_coordinates.txt
    polygon_5_coordinates.txt
```

Each coordinate file is read with these columns:

```text
frame_id, rel_x, rel_y, abs_x, abs_y
```

`src/preprocess_dataset.py` converts raw coordinate folders into PyTorch `.pt` samples with tensors shaped as:

```text
(5, points_per_frame, 2, total_frames)
```

The default label vector is:

```text
[10, 20, 30, 40, 50]
```

## Environment

Create an environment with the dependencies in `requirements.txt`.

```bash
pip install -r requirements.txt
```

On the original workstation, the verified interpreter was:

```bash
/home/xxgjk/anaconda3/envs/MCNN/bin/python
```

## Preprocess Data

Edit `ROOT_DIR` in `src/preprocess_dataset.py` so it points to your raw coordinate folder, then run:

```bash
bash scripts/run_preprocess.sh
```

The generated dataset is written to:

```text
dataset/
```

## Train and Evaluate

Run the main five-fold cross-validation experiment:

```bash
bash scripts/run_ours_cv.sh
```

Or run all currently wired experiments:

```bash
bash scripts/run_all_available.sh
```

The main script evaluates both clean and random-missing-box settings and writes outputs to `cv5_results/`.

## Baseline Notes

The upload package includes compact upstream code for TCN, Set Transformer, and iTransformer under `third_party/`. These are included as baseline building blocks. The current runnable experiment is the main model in `src/5.py`; baseline adapters can be added on top of the shared dataset and cross-validation protocol.

Recommended comparison set:

- XGBoost on hand-crafted behavioral features
- TCN as a modern temporal baseline
- Set Transformer or PointNet-style encoder for unordered point-set modeling
- iTransformer as a newer time-series Transformer baseline
- Ours: 3D CNN + BiLSTM + permutation-invariant box fusion

## Existing Result Snapshot

The compact result tables copied into `results/` summarize the previous five-fold run. Full figures, checkpoints, and `.pt` data files are excluded to keep the GitHub repository lightweight.
