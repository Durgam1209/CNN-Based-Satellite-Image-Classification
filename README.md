# EuroSAT Satellite Image Classification

This project classifies EuroSAT RGB satellite images into 10 land-use classes using an ImageNet-pretrained MobileNetV3-Small model. It includes a reproducible comparison of feature-extractor training strategies and image augmentations, per-class evaluation, error analysis, and Grad-CAM visualizations.

## Experiment workflow

### 1. Set up the environment

Install the pinned dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
```

For GPU training, use a PyTorch build compatible with the available CUDA runtime. The [reproduction guide](EXPERIMENT_REPRODUCTION.md) has environment and Kaggle details.

### 2. Use the fixed dataset split

The experiments use `tanganke/eurosat` with a stratified 70/15/15 train, validation, and test split. The committed indices are in [`data/splits.json`](data/splits.json); keep this file unchanged to compare runs against the same examples.

To regenerate the split from the settings in [`configs/finetuning_experiments.json`](configs/finetuning_experiments.json), run:

```bash
python prepare_data.py
```

### 3. Run the 36 experiments

The configuration crosses three training strategies with four augmentation policies:

| Strategy | Feature extractor |
|---|---|
| E1 | Frozen |
| E2 | Fine-tune the final 3 feature blocks |
| E3 | Fine-tune the full network |

| Augmentation | Training-image transformations |
|---|---|
| None | No augmentation |
| Flips | Random horizontal and vertical flips |
| Rotations | Random rotation from -30° to +30° |
| Combined | Flips and rotations |

Augmentation is applied to training images only. Validation and test images are not augmented. Each configuration runs with training seeds 42, 43, and 44 (12 configurations × 3 seeds = 36 runs), 20 epochs, batch size 16, and Adam. Each run selects its checkpoint by lowest validation loss. The head learning rate is 0.001 and the feature learning rate is 0.0001.

Using the earlier single-run GPU timings as a rough guide, the full matrix may require about 10.5 GPU-hours before setup and reporting overhead. Actual time varies by GPU and augmentation; check the accelerator's session limit before starting.

Run the full matrix locally with:

```bash
python -m src.compare_training_strategies
```

Or, to use a Kaggle GPU, attach a Kaggle Dataset containing `src/compare_training_strategies.py`, `src/dataset.py`, and `configs/finetuning_experiments.json`, enable GPU and Internet in the notebook settings, and run [`kaggle_finetuning_experiments.ipynb`](kaggle_finetuning_experiments.ipynb).

### 4. Review the outputs

The runner saves one best-validation checkpoint per seed/configuration under `models/finetuning_experiments/`. It writes results and diagnostics under `reports/`:

| Output | Contents |
|---|---|
| `finetuning_experiments.csv` | Per-seed accuracy, macro F1, best validation loss and epoch, training time, parameter counts, and checkpoint path |
| `finetuning_experiment_summary.csv` | Mean and sample standard deviation across seeds for accuracy, macro F1, validation loss, and training time, plus parameter counts and efficiency ratios |
| `finetuning_comparison_analysis.json` | Best observed mean macro-F1 and accuracy configurations, fastest and smallest configurations, Pareto-efficient set, and comparison rationale |
| `finetuning_experiments.json` | Full configuration, runtime versions, per-seed results, and aggregated results |
| `finetuning_loss_history.csv` | Training and validation loss for every epoch and run |
| `finetuning_per_class_metrics.csv` / `finetuning_per_class_summary.csv` | Per-seed per-class metrics and mean ± standard deviation for precision, recall, and F1 |
| `finetuning_error_analysis.csv` | Per-seed class-wise error rates and most frequent confusion |
| `finetuning_confusion_counts.csv` | Per-seed confusion-matrix counts |
| `finetuning_augmentation_effects.csv` / `_summary.csv` | Per-seed and aggregated deltas against the matching no-augmentation run |
| `finetuning_loss_curves.png` | Mean training-versus-validation loss curves with ±1 SD bands |
| `finetuning_confusion_matrices.png` | Mean confusion counts across seeds for each configuration |
| `finetuning_efficiency.png` | Test accuracy versus training time and trainable parameters, with seed-level error bars |
| `finetuning_examples_best_validation.png` / `.csv` | Representative correct and incorrect test predictions from the run with the lowest validation loss |
| `finetuning_training.log` | Timestamped run and epoch logs |

## Metrics and interpretation

- **Accuracy** is the fraction of test images classified correctly.
- **Macro F1** is the unweighted mean of per-class F1 scores, so every class contributes equally.
- **Precision** measures how many predictions for a class were correct; **recall** measures how many true examples of that class were found; **F1** is their harmonic mean.
- **Best validation loss** is the lowest cross-entropy loss observed on the validation set and determines which epoch is saved.
- **Training time** is measured for each run. Trainable and total parameter counts indicate how much of the model was updated.
- **Augmentation deltas** compare each augmentation policy with no augmentation for the same training strategy. Positive accuracy or macro-F1 deltas indicate improvement on the fixed test set; they do not prove improvement on every future dataset.
- **Mean ± standard deviation** summarizes the three training seeds. Standard deviation measures run-to-run variation on the same split; it is not a confidence interval over a newly sampled test set.
- **Efficiency comparisons** report accuracy against mean training time and trainable parameters. The Pareto-efficient set contains configurations that are not simultaneously outperformed in mean macro-F1, time, and parameter count. Accuracy/time ratios are descriptive, not a substitute for application-specific cost constraints.

The comparison analysis ranks the observed configurations by mean test macro-F1 and reports the associated time and parameter trade-offs. Treat this as a descriptive comparison of the fixed test split, not as permission to tune repeatedly against test results. Use validation loss for checkpoint selection and validation metrics for model selection.

## Previously reported baseline results

The following 20-epoch E1–E3 results were supplied from an earlier single-seed (42) Kaggle run, before the augmentation matrix and repeated-seed analysis were added. They are baseline reference values and are not results from the current 36-run comparison.

| Run | Test accuracy | Macro F1 | Best validation loss | Training time | Trainable parameters |
|---|---:|---:|---:|---:|---:|
| E1 — frozen features | 94.23% | 94.02% | 0.1864 | 15.24 min | 601,098 |
| E2 — fine-tune final 3 blocks | 94.75% | 94.63% | 0.1425 | 16.79 min | 1,245,738 |
| E3 — fine-tune full network | 96.91% | 96.80% | 0.1031 | 20.54 min | 1,528,106 |

Each run evaluated 3,240 test images and used 1,528,106 total parameters. Re-run the notebook to generate comparable metrics for all strategy/augmentation combinations.

## Screenshots and visual diagnostics

The confusion matrix below is from an earlier two-epoch baseline run. It is included as an example of the class-level diagnostic; it is not one of the 20-epoch baseline results in the table above.

![Earlier baseline test confusion matrix](reports/confusion_matrix.png)

The Grad-CAM panel shows original images, class-attribution heatmaps, overlays, and predicted/actual labels:

![Grad-CAM examples with predictions and actual labels](reports/gradcam_examples.png)

Grad-CAM is a visualization of model attribution, not proof that the model understands the scene. The full augmentation comparison generates new loss-curve, confusion-matrix, and prediction-example figures in `reports/` after a successful run.
