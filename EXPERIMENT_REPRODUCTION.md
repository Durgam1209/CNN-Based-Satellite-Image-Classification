# Reproducing the EuroSAT experiments

## Environment

The versions in `requirements.txt` are the versions detected in the development environment. The experiment runner also records the actual Python, PyTorch, torchvision, CUDA, and package versions in its JSON output. For a CUDA run, install a PyTorch/torchvision build compatible with the selected GPU if your package index does not provide the matching CUDA wheel.

From the project root, install the dependencies:

```powershell
python -m pip install -r requirements.txt
```

For GPU training, verify `torch.cuda.is_available()` before starting. The runner uses three fixed training seeds (42, 43, 44), seeds Python, NumPy, and PyTorch, and enables deterministic cuDNN behavior. Results can still vary across different GPU models or library builds.

## Dataset and split

The experiments use `tanganke/eurosat` and the committed indices in `data/splits.json`. That split has seed 42 and 70/15/15 train/validation/test proportions. Keep the existing split file to reproduce the recorded comparisons.

To regenerate it, run:

```powershell
python prepare_data.py
```

The split seed, fractions, and dataset identifier are read from `configs/finetuning_experiments.json`.

## Run the comparison

The configuration file defines the three training seeds, 20 epochs, batch size, learning rates, three training strategies, and four augmentation settings. This produces 36 runs (12 configurations × 3 seeds). Augmentation is applied to training images only. Each run selects its checkpoint by lowest validation loss, then evaluates that checkpoint on the fixed test set.

Based on the earlier single-run GPU timings, budget roughly 10.5 GPU-hours for all 36 runs, plus setup and reporting time. This is only an estimate; check the selected accelerator's session limit.

Run all 36 strategy/augmentation/seed runs from the project root:

```powershell
python -m src.compare_training_strategies
```

The runner saves one best checkpoint per seed/configuration under `models/finetuning_experiments/`. It writes per-seed metrics to `reports/finetuning_experiments.csv` and aggregated means and sample standard deviations to `reports/finetuning_experiment_summary.csv`. The comparison rationale and efficiency metrics are in `reports/finetuning_comparison_analysis.json`; the accuracy/time/parameter plot is `reports/finetuning_efficiency.png`. Per-seed and aggregated per-class results, augmentation deltas, loss curves, confusion counts, example predictions, epoch losses, and timestamped logs are also saved under `reports/`. The main JSON report embeds all per-seed results, summary statistics, configuration, and runtime versions.

The reported standard deviations describe variation across the three training seeds on the same fixed data split. They are not confidence intervals over independently sampled test data.

## Grad-CAM examples

To reproduce the saved attribution examples using the existing project checkpoint:

```powershell
python -m src.visualize_gradcam
```

This saves `reports/gradcam_examples.png` and `reports/gradcam_examples.csv`. Grad-CAM visualizes model attribution; it is not proof that the model understands the scene.

## Kaggle

Enable a GPU accelerator and Internet in the Kaggle notebook settings. Attach a Kaggle Dataset containing `src/compare_training_strategies.py`, the updated `src/dataset.py`, and `configs/finetuning_experiments.json`, then run all cells in `kaggle_finetuning_experiments.ipynb`. The notebook copies the files into the cloned project before launching the comparison. Download the files under the notebook's `/kaggle/working/CNN-Based-Satellite-Image-Classification/` output folder when it completes.
