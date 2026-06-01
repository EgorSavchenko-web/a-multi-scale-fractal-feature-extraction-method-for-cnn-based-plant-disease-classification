# Plant Disease Classifier

> **Research context.** This repository is part of an ongoing research project and scientific article about plant disease classification with convolutional neural networks and WTMM-based fractal maps. The code mechanics are intentionally not described line by line here, because the full methodological explanation belongs to the paper: [Plant Disease Classifier research article](https://example.com/plant-disease-classifier-article).

> **GitHub-size mock data notice.** The original image datasets, generated WTMM map files, and trained PyTorch checkpoints are too large for a normal GitHub repository. They were replaced with lightweight mock placeholders: dataset folders contain `summary.txt` files instead of images, and model folders contain `best_model.txt` placeholders instead of `best_model.pth` checkpoints. The repository therefore preserves the expected directory layout, scripts, historical metrics, and reproducible commands, but training and evaluation require restoring the real datasets and model files locally.

## What this repository does

The project trains and evaluates plant disease image classifiers for five labels:

- `bacteria`
- `fungi`
- `healthy`
- `parasites`
- `viruses`

The main experiment compares standard ResNet-50 image classification with a fractal-map variant that augments the visual model with WTMM-derived multiscale fractal descriptors. Auxiliary scripts prepare datasets, create reduced subsets, generate image perturbation datasets, benchmark loader settings, evaluate trained models, gather metrics, and run reverse-testing experiments.

## Repository structure

```text
.
├── 1_dataset_prepocessing.py          # Dataset normalization, split, renaming, deduplication
├── 2_tree_leaf_file_counts.py         # Folder tree and extension-count inspection
├── 3_n_dataset_selection.py           # Creates small N-image-per-class dataset copies
├── 4_num_workers_batch_size_benchmark.py
├── 5_delete_maps.py                   # Removes generated map/cache files from leaf folders
├── 6_plant_disease_classifier.py      # Main training script
├── 7_evaluate_cnn_test.py             # Standalone model evaluation script
├── 8_gathering_statistics.py          # Batch evaluation across saved models and test variants
├── 9_reverse_testing.py               # Train/evaluate models across perturbed datasets
├── dataset_creation_codes/            # Scripts that create perturbed test datasets
├── CNN_dataset_root_main/             # Mock of the full training dataset tree
├── CNN_dataset_root_5/                # Mock of 5-image-per-class dataset subsets
├── CNN_dataset_root_50/               # Mock of 50-image-per-class dataset subsets
├── CNN_test*/                         # Mock final and perturbed test-set trees
├── MODELS/                            # Evaluation logs plus checkpoint placeholders
└── evaluation_results/                # CSV outputs from saved evaluation runs
```

## Important mock-data details

The dataset directories currently contain only `summary.txt` files with image-count summaries. Example expected real layout:

```text
CNN_dataset_root_main/
└── dataset1_PlantVillage/
    ├── bacteria/
    │   ├── image_1.jpg
    │   └── ...
    ├── fungi/
    ├── healthy/
    ├── parasites/
    └── viruses/
```

The model directories currently contain `best_model.txt` files that state the original `best_model.pth` files were removed because of GitHub size restrictions. To reproduce evaluation, place real checkpoint files back into the corresponding model folders or pass their paths with `--model_path`.

## Code file responsibilities

| Path | Responsibility |
| --- | --- |
| `1_dataset_prepocessing.py` | Converts images to `.jpg`, samples a test set, normalizes class folders, renames images sequentially, deduplicates images by content, and removes empty directories. |
| `2_tree_leaf_file_counts.py` | Prints a folder tree focused on leaf folders and reports image/file extension counts for each leaf. |
| `3_n_dataset_selection.py` | Creates `_5`, `_10`, `_20`, and `_50` copies of a dataset root by randomly copying up to N images from each class folder. |
| `4_num_workers_batch_size_benchmark.py` | Builds or reuses a benchmark subset, runs the training script for combinations of `num_workers` and `batch_size`, and writes timing results. |
| `5_delete_maps.py` | Deletes generated `.npy` and `.wtmm.npy` map/cache files from leaf directories while keeping source images. |
| `6_plant_disease_classifier.py` | Trains either standard ResNet-50 or the WTMM/fractal-map model, handles dataset loading, augmentation, weighted sampling, focal loss, optional mixup, optional Optuna tuning, checkpointing, and final test reporting. |
| `7_evaluate_cnn_test.py` | Loads a trained checkpoint, infers whether it is a standard or fractal model, evaluates it on a class-structured test directory, and can save predictions and confusion matrices. |
| `8_gathering_statistics.py` | Finds saved models and test variants, runs the evaluator for each combination, stores reports, and supports checkpointing/resume for long evaluation batches. |
| `9_reverse_testing.py` | Automates reverse-testing: trains models on each `CNN_test_*` perturbed dataset, evaluates them on the final `CNN_test`, stores models, metrics, logs, and a summary CSV. |
| `dataset_creation_codes/black_white.py` | Converts all images in a folder tree to grayscale in place. |
| `dataset_creation_codes/half_transparent.py` | Converts images to PNG with a lower alpha channel in place. |
| `dataset_creation_codes/random_lines.py` | Draws random black lines over images in place. |
| `dataset_creation_codes/random_squares.py` | Draws random black squares over images in place. |
| `dataset_creation_codes/without_blue.py` | Removes the blue channel from images in place. |
| `dataset_creation_codes/without_green.py` | Removes the green channel from images in place. |
| `dataset_creation_codes/without_red.py` | Removes the red channel from images in place. |

## Environment setup

Use Python 3.10+ in a virtual environment. The project has no pinned dependency file in the repository, so install the packages used by the scripts directly:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision numpy pillow scikit-learn tqdm optuna
```

If CUDA is available, install the PyTorch build that matches your CUDA version from the official PyTorch installation selector. If CUDA is not available, add `--no_cuda` to training, evaluation, and reverse-testing commands.

## Restoring real data before running experiments

1. Replace mock dataset folders with real image folders that use the five class names listed above.
2. Restore any generated WTMM map files only if you want to reuse them; otherwise the scripts can regenerate maps.
3. Restore real `best_model.pth` files if you want to re-run the saved evaluations.
4. Keep the same directory names when reproducing the included experiment commands, or pass explicit paths through CLI arguments.

## How to run

### 1. Inspect dataset folder counts

```bash
python 2_tree_leaf_file_counts.py CNN_dataset_root_main
```

Use this before training to verify that class folders contain real images instead of only mock `summary.txt` files.

### 2. Prepare and normalize a dataset

```bash
python 1_dataset_prepocessing.py
```

By default this script expects `CNN_dataset_root` and `CNN_test` next to the script. It converts images to `.jpg`, samples a test set if needed, normalizes class folders, renames files, removes duplicates, and deletes empty directories.

### 3. Create reduced dataset copies

```bash
python 3_n_dataset_selection.py CNN_dataset_root_main
```

This creates sibling folders such as `CNN_dataset_root_main_5`, `CNN_dataset_root_main_10`, `CNN_dataset_root_main_20`, and `CNN_dataset_root_main_50` with a limited number of images per class folder.

### 4. Train the standard model

```bash
python 6_plant_disease_classifier.py \
  --data_dir CNN_dataset_root_50 \
  --test_dir CNN_test \
  --out_dir outputs/standard_50 \
  --epochs 60 \
  --batch_size 48
```

Add `--no_cuda` for CPU-only runs.

### 5. Train the WTMM/fractal-map model

```bash
python 6_plant_disease_classifier.py \
  --data_dir CNN_dataset_root_50 \
  --test_dir CNN_test \
  --out_dir outputs/fractal_50 \
  --epochs 60 \
  --batch_size 48 \
  --use_fractal \
  --precompute_fractal \
  --fract_scales 67,89,91 \
  --fractal_gray_mode LAB_L
```

The `--precompute_fractal` flag writes WTMM map files next to images so later runs can reuse them.

### 6. Run Optuna tuning for WTMM settings

```bash
python 6_plant_disease_classifier.py \
  --data_dir CNN_dataset_root_50 \
  --test_dir CNN_test \
  --out_dir outputs/optuna_wtmm \
  --use_fractal \
  --optimize \
  --n-trials 20 \
  --storage sqlite:///fractal_optuna.db
```

Each trial launches a training run, so start with a small number of trials on a small restored dataset if you only need a smoke test.

### 7. Evaluate a checkpoint

```bash
python 7_evaluate_cnn_test.py \
  --test_dir CNN_test \
  --model_path outputs/fractal_50/best_model.pth \
  --output_dir test_outputs/fractal_50 \
  --batch_size 32 \
  --save_csv
```

The evaluator reads the checkpoint and automatically selects the standard or fractal model path when possible.

### 8. Evaluate saved models across test variants

```bash
python 8_gathering_statistics.py \
  --models_root MODELS \
  --test_root . \
  --output_root evaluation_results \
  --evaluate_script 7_evaluate_cnn_test.py
```

Use this after restoring real checkpoint files in `MODELS/` and real images in the `CNN_test*` directories.

### 9. Create perturbed test datasets

Run each perturbation script on a copied dataset folder, because the scripts edit images in place:

```bash
cp -r CNN_test CNN_test_without_green
python dataset_creation_codes/without_green.py CNN_test_without_green

cp -r CNN_test CNN_test_without_red
python dataset_creation_codes/without_red.py CNN_test_without_red

cp -r CNN_test CNN_test_without_blue
python dataset_creation_codes/without_blue.py CNN_test_without_blue

cp -r CNN_test CNN_test_black_white
python dataset_creation_codes/black_white.py CNN_test_black_white

cp -r CNN_test CNN_test_random_lines
python dataset_creation_codes/random_lines.py CNN_test_random_lines

cp -r CNN_test CNN_test_random_squares
python dataset_creation_codes/random_squares.py CNN_test_random_squares

cp -r CNN_test CNN_test_half_transparent
python dataset_creation_codes/half_transparent.py CNN_test_half_transparent
```

### 10. Benchmark `num_workers` and `batch_size`

```bash
python 4_num_workers_batch_size_benchmark.py \
  --plant_script 6_plant_disease_classifier.py \
  --dataset CNN_dataset_root_50 \
  --out_dir benchmark_outputs \
  --num_workers 2 4 8 \
  --batch_sizes 32 48 64 \
  --extra_args --no_cuda
```

Remove `--no_cuda` from `--extra_args` when benchmarking GPU training.

### 11. Delete generated map files

```bash
python 5_delete_maps.py CNN_dataset_root_50
```

Use this when you need to remove generated `.npy` or `.wtmm.npy` files and force map regeneration.

### 12. Run reverse testing

```bash
python 9_reverse_testing.py \
  --datasets_root . \
  --test_dir CNN_test \
  --train_script 6_plant_disease_classifier.py \
  --eval_script 7_evaluate_cnn_test.py \
  --output_root MODELS_reverse_testing \
  --epochs 60 \
  --batch_size 64 \
  --eval_batch_size 32
```

The reverse-testing script discovers `CNN_test_*` folders, trains both standard and fractal variants for each discovered dataset, evaluates them on `CNN_test`, and writes a summary under `MODELS_reverse_testing`.

## Expected outputs

Training writes checkpoints and logs to the selected `--out_dir`, including a best model checkpoint when real data is available. Evaluation can write:

- `predictions.csv`
- `confusion_matrix.csv`
- terminal classification reports
- per-run report text files in batch workflows

The included `evaluation_results/` directory contains saved CSV metrics from previous runs. The included `MODELS/*/evaluation_log.txt` files preserve historical evaluation logs, while checkpoint binaries are represented by lightweight placeholders.

## Notes for reproducibility

- Default random seed is `42` in the training and evaluation workflows.
- Class names should stay consistent across training and test folders.
- The perturbation scripts modify files in place; always run them on copies.
- WTMM map generation can be slow, especially on CPU-only systems.
- The mock repository layout is suitable for documentation review and code inspection, but full experiment reproduction requires local restoration of the original data and checkpoints.
