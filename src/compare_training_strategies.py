import csv
import json
import logging
import platform
import random
import time
from importlib.metadata import version
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.optim import Adam
from torchvision import transforms

from src.dataset import EuroSATDataset, create_dataloaders
from src.model import create_model


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "finetuning_experiments.json"
with CONFIG_PATH.open("r", encoding="utf-8") as file:
    CONFIG = json.load(file)

DATASET_ID = CONFIG["dataset"]["id"]
SPLIT_SEED = CONFIG["dataset"]["split_seed"]
EPOCHS = CONFIG["training"]["epochs"]
BATCH_SIZE = CONFIG["training"]["batch_size"]
HEAD_LEARNING_RATE = CONFIG["training"]["head_learning_rate"]
FEATURES_LEARNING_RATE = CONFIG["training"]["features_learning_rate"]
SEEDS = tuple(CONFIG["seeds"])
if (
    len(SEEDS) < 2
    or len(set(SEEDS)) != len(SEEDS)
    or any(type(seed) is not int for seed in SEEDS)
):
    raise ValueError("Configure at least two unique integer training seeds.")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

REPORT_DIR = PROJECT_ROOT / "reports"
CHECKPOINT_DIR = PROJECT_ROOT / "models" / "finetuning_experiments"
RESULTS_PATH = REPORT_DIR / "finetuning_experiments.csv"
SUMMARY_RESULTS_PATH = REPORT_DIR / "finetuning_experiment_summary.csv"
METADATA_PATH = REPORT_DIR / "finetuning_experiments.json"
ANALYSIS_PATH = REPORT_DIR / "finetuning_comparison_analysis.json"
LOG_PATH = REPORT_DIR / "finetuning_training.log"
LOSS_HISTORY_PATH = REPORT_DIR / "finetuning_loss_history.csv"
PER_CLASS_METRICS_PATH = REPORT_DIR / "finetuning_per_class_metrics.csv"
PER_CLASS_SUMMARY_PATH = REPORT_DIR / "finetuning_per_class_summary.csv"
ERROR_ANALYSIS_PATH = REPORT_DIR / "finetuning_error_analysis.csv"
CONFUSION_COUNTS_PATH = REPORT_DIR / "finetuning_confusion_counts.csv"
AUGMENTATION_EFFECTS_PATH = REPORT_DIR / "finetuning_augmentation_effects.csv"
AUGMENTATION_EFFECTS_SUMMARY_PATH = (
    REPORT_DIR / "finetuning_augmentation_effects_summary.csv"
)
LOSS_CURVES_PATH = REPORT_DIR / "finetuning_loss_curves.png"
CONFUSION_PLOT_PATH = REPORT_DIR / "finetuning_confusion_matrices.png"
EFFICIENCY_PLOT_PATH = REPORT_DIR / "finetuning_efficiency.png"
EXAMPLES_CSV_PATH = REPORT_DIR / "finetuning_examples_best_validation.csv"
EXAMPLES_PLOT_PATH = REPORT_DIR / "finetuning_examples_best_validation.png"

STRATEGIES = tuple(
    (
        strategy["id"],
        strategy["name"],
        strategy["unfreeze_last_blocks"],
    )
    for strategy in CONFIG["strategies"]
)

AUGMENTATION_CONFIGS = {
    augmentation["id"]: augmentation
    for augmentation in CONFIG["augmentations"]
}
AUGMENTATIONS = tuple(
    (augmentation["id"], augmentation["name"])
    for augmentation in CONFIG["augmentations"]
)

RUNS = tuple(
    (strategy, augmentation)
    for strategy in STRATEGIES
    for augmentation in AUGMENTATIONS
)

LOGGER = logging.getLogger("finetuning_experiments")


def configure_logging():
    REPORT_DIR.mkdir(exist_ok=True)
    for handler in LOGGER.handlers[:]:
        LOGGER.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
    )
    file_handler = logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    LOGGER.setLevel(logging.INFO)
    LOGGER.addHandler(file_handler)
    LOGGER.addHandler(stream_handler)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_runtime_versions():
    package_names = (
        "datasets",
        "ipython",
        "matplotlib",
        "numpy",
        "pandas",
        "pillow",
        "scikit-learn",
        "streamlit",
        "torch",
        "torchvision",
    )
    return {
        "python": platform.python_version(),
        "torch_build": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "packages": {name: version(name) for name in package_names},
    }


def set_trainable_layers(model, unfreeze_last_blocks):
    for parameter in model.features.parameters():
        parameter.requires_grad = False

    if unfreeze_last_blocks is None:
        for parameter in model.features.parameters():
            parameter.requires_grad = True
    elif unfreeze_last_blocks:
        for block in model.features[-unfreeze_last_blocks:]:
            for parameter in block.parameters():
                parameter.requires_grad = True

    for parameter in model.classifier.parameters():
        parameter.requires_grad = True


def make_optimizer(model):
    feature_parameters = [
        parameter
        for parameter in model.features.parameters()
        if parameter.requires_grad
    ]
    parameter_groups = []
    if feature_parameters:
        parameter_groups.append(
            {"params": feature_parameters, "lr": FEATURES_LEARNING_RATE}
        )
    parameter_groups.append(
        {
            "params": model.classifier.parameters(),
            "lr": HEAD_LEARNING_RATE,
        }
    )
    if CONFIG["training"]["optimizer"] != "Adam":
        raise ValueError(
            "The experiment runner currently supports the Adam optimizer only."
        )
    return Adam(parameter_groups)


def make_train_loader(base_train_loader, augmentation_id):
    augmentation_transforms = []
    augmentation = AUGMENTATION_CONFIGS[augmentation_id]
    horizontal_probability = augmentation["horizontal_flip_probability"]
    vertical_probability = augmentation["vertical_flip_probability"]
    if horizontal_probability:
        augmentation_transforms.append(
            transforms.RandomHorizontalFlip(p=horizontal_probability)
        )
    if vertical_probability:
        augmentation_transforms.append(
            transforms.RandomVerticalFlip(p=vertical_probability)
        )
    if augmentation["rotation_degrees"] is not None:
        augmentation_transforms.append(
            transforms.RandomRotation(
                degrees=tuple(augmentation["rotation_degrees"])
            )
        )

    base_dataset = base_train_loader.dataset
    train_transform = transforms.Compose(
        augmentation_transforms + [base_dataset.transform]
    )
    train_dataset = EuroSATDataset(
        base_dataset.dataset,
        base_dataset.indices,
        train_transform,
    )
    return DataLoader(
        train_dataset,
        batch_size=base_train_loader.batch_size,
        shuffle=CONFIG["data_loader"]["shuffle"],
        num_workers=CONFIG["data_loader"]["num_workers"],
    )


def evaluate_loss(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            logits = model(images)
            total_loss += criterion(logits, labels).item() * labels.size(0)
            total += labels.size(0)

    return total_loss / total


def evaluate_metrics(model, loader, class_count):
    model.eval()
    all_labels = []
    all_predictions = []
    all_confidences = []

    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(DEVICE))
            confidence, predictions = torch.softmax(logits, dim=1).max(dim=1)
            all_labels.extend(labels.tolist())
            all_predictions.extend(predictions.cpu().tolist())
            all_confidences.extend(confidence.cpu().tolist())

    return (
        {
            "accuracy": accuracy_score(all_labels, all_predictions),
            "macro_f1": f1_score(
                all_labels,
                all_predictions,
                labels=list(range(class_count)),
                average="macro",
                zero_division=0,
            ),
            "test_images": len(all_labels),
        },
        {
            "labels": all_labels,
            "predictions": all_predictions,
            "confidences": all_confidences,
        },
    )


def configuration_id(strategy_id, augmentation_id):
    return f"{strategy_id}_{augmentation_id}"


def experiment_id(strategy_id, augmentation_id, seed):
    return f"{configuration_id(strategy_id, augmentation_id)}_seed{seed}"


def analyze_classes(run_id, strategy_name, augmentation_name, seed,
                    predictions, class_names):
    labels = predictions["labels"]
    predicted = predictions["predictions"]
    matrix = confusion_matrix(
        labels, predicted, labels=list(range(len(class_names)))
    )
    metric_rows = []
    error_rows = []
    matrix_rows = []

    for class_index, class_name in enumerate(class_names):
        true_positive = int(matrix[class_index, class_index])
        support = int(matrix[class_index].sum())
        predicted_count = int(matrix[:, class_index].sum())
        precision = (
            true_positive / predicted_count if predicted_count else 0.0
        )
        recall = true_positive / support if support else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        misclassifications = matrix[class_index].copy()
        misclassifications[class_index] = 0
        confused_index = int(misclassifications.argmax())
        confused_count = int(misclassifications[confused_index])

        metric_rows.append({
            "experiment": run_id,
            "seed": seed,
            "training_strategy": strategy_name,
            "augmentation": augmentation_name,
            "class": class_name,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        })
        error_rows.append({
            "experiment": run_id,
            "seed": seed,
            "training_strategy": strategy_name,
            "augmentation": augmentation_name,
            "true_class": class_name,
            "support": support,
            "correct": true_positive,
            "misclassified": support - true_positive,
            "error_rate": (support - true_positive) / support if support else 0.0,
            "most_confused_as": (
                class_names[confused_index] if confused_count else ""
            ),
            "most_confused_count": confused_count,
        })
        for predicted_index, predicted_name in enumerate(class_names):
            matrix_rows.append({
                "experiment": run_id,
                "seed": seed,
                "training_strategy": strategy_name,
                "augmentation": augmentation_name,
                "true_class": class_name,
                "predicted_class": predicted_name,
                "count": int(matrix[class_index, predicted_index]),
            })

    return metric_rows, error_rows, matrix_rows, matrix


def select_examples(predictions, limit=5):
    records = []
    for position, (label, predicted, confidence) in enumerate(zip(
        predictions["labels"],
        predictions["predictions"],
        predictions["confidences"],
    )):
        records.append({
            "test_position": position,
            "true_label": label,
            "predicted_label": predicted,
            "confidence": confidence,
            "correct": label == predicted,
        })

    selected = {}
    for kind in (True, False):
        candidates = sorted(
            (record for record in records if record["correct"] is kind),
            key=lambda record: record["confidence"],
            reverse=True,
        )
        chosen = []
        seen_classes = set()
        for record in candidates:
            if record["true_label"] not in seen_classes:
                chosen.append(record)
                seen_classes.add(record["true_label"])
                if len(chosen) == limit:
                    break
        for record in candidates:
            if len(chosen) == limit:
                break
            if record not in chosen:
                chosen.append(record)
        selected[kind] = chosen
    return selected


def write_rows(path, fieldnames, rows, mode="w"):
    with path.open(mode, newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        if mode == "w":
            writer.writeheader()
        writer.writerows(rows)


def summarize_results(results):
    summaries = []
    for strategy, augmentation in RUNS:
        configuration = configuration_id(strategy[0], augmentation[0])
        run_results = [
            result for result in results
            if result["experiment"].startswith(f"{configuration}_seed")
        ]
        observed_seeds = {result["seed"] for result in run_results}
        if observed_seeds != set(SEEDS) or len(run_results) != len(SEEDS):
            raise ValueError(
                f"{configuration} has results for seeds {sorted(observed_seeds)}, "
                f"expected {list(SEEDS)}."
            )

        def summarize_metric(metric):
            values = [result[metric] for result in run_results]
            return float(np.mean(values)), float(np.std(values, ddof=1))

        accuracy_mean, accuracy_std = summarize_metric("test_accuracy")
        macro_f1_mean, macro_f1_std = summarize_metric("test_macro_f1")
        validation_loss_mean, validation_loss_std = summarize_metric(
            "best_validation_loss"
        )
        training_time_mean, training_time_std = summarize_metric(
            "training_time_seconds"
        )
        trainable_parameters = {
            result["trainable_parameters"] for result in run_results
        }
        total_parameters = {result["total_parameters"] for result in run_results}
        if len(trainable_parameters) != 1 or len(total_parameters) != 1:
            raise ValueError(
                f"Parameter counts changed between seeds for {configuration}."
            )
        parameter_count = trainable_parameters.pop()
        total_parameter_count = total_parameters.pop()
        mean_training_minutes = training_time_mean / 60

        summaries.append({
            "configuration": configuration,
            "training_strategy": strategy[1],
            "augmentation": augmentation[1],
            "seed_count": len(run_results),
            "seeds": ",".join(str(seed) for seed in SEEDS),
            "test_accuracy_mean_percent": accuracy_mean * 100,
            "test_accuracy_std_percentage_points": accuracy_std * 100,
            "test_macro_f1_mean_percent": macro_f1_mean * 100,
            "test_macro_f1_std_percentage_points": macro_f1_std * 100,
            "best_validation_loss_mean": validation_loss_mean,
            "best_validation_loss_std": validation_loss_std,
            "training_time_mean_minutes": mean_training_minutes,
            "training_time_std_minutes": training_time_std / 60,
            "trainable_parameters": parameter_count,
            "total_parameters": total_parameter_count,
            "accuracy_percentage_points_per_minute": (
                accuracy_mean * 100 / mean_training_minutes
            ),
            "macro_f1_percentage_points_per_million_parameters": (
                macro_f1_mean * 100 / (parameter_count / 1_000_000)
            ),
        })

    for candidate in summaries:
        candidate["pareto_efficient"] = not any(
            other["test_macro_f1_mean_percent"]
            >= candidate["test_macro_f1_mean_percent"]
            and other["training_time_mean_minutes"]
            <= candidate["training_time_mean_minutes"]
            and other["trainable_parameters"]
            <= candidate["trainable_parameters"]
            and (
                other["test_macro_f1_mean_percent"]
                > candidate["test_macro_f1_mean_percent"]
                or other["training_time_mean_minutes"]
                < candidate["training_time_mean_minutes"]
                or other["trainable_parameters"]
                < candidate["trainable_parameters"]
            )
            for other in summaries
            if other["configuration"] != candidate["configuration"]
        )
    return summaries


def build_comparison_analysis(summaries):
    by_configuration = {
        summary["configuration"]: summary for summary in summaries
    }
    best_macro_f1 = max(
        summaries, key=lambda row: row["test_macro_f1_mean_percent"]
    )
    best_accuracy = max(
        summaries, key=lambda row: row["test_accuracy_mean_percent"]
    )
    fastest = min(summaries, key=lambda row: row["training_time_mean_minutes"])
    smallest = min(summaries, key=lambda row: row["trainable_parameters"])
    baseline = by_configuration["E1_none"]
    f1_delta = (
        best_macro_f1["test_macro_f1_mean_percent"]
        - baseline["test_macro_f1_mean_percent"]
    )
    time_delta = (
        best_macro_f1["training_time_mean_minutes"]
        - baseline["training_time_mean_minutes"]
    )
    parameter_delta = (
        best_macro_f1["trainable_parameters"]
        - baseline["trainable_parameters"]
    )
    rationale = (
        f"{best_macro_f1['configuration']} had the highest mean test macro-F1 "
        f"({best_macro_f1['test_macro_f1_mean_percent']:.2f} ± "
        f"{best_macro_f1['test_macro_f1_std_percentage_points']:.2f} "
        f"percentage points across {len(SEEDS)} seeds). Compared with E1_none, "
        f"its mean macro-F1 changed by {f1_delta:+.2f} percentage points, "
        f"training time by {time_delta:+.2f} minutes, and trainable parameters "
        f"by {parameter_delta:+,}."
    )
    return {
        "seed_values": list(SEEDS),
        "repetitions_per_configuration": len(SEEDS),
        "configuration_count": len(summaries),
        "primary_ranking_metric": "mean test macro-F1",
        "best_macro_f1_configuration": best_macro_f1,
        "best_accuracy_configuration": best_accuracy,
        "fastest_configuration": fastest,
        "fewest_trainable_parameters_configuration": smallest,
        "pareto_efficient_configurations": [
            summary["configuration"]
            for summary in summaries
            if summary["pareto_efficient"]
        ],
        "comparison_rationale": rationale,
        "interpretation_note": (
            "The ranking is descriptive for this fixed test split. Use "
            "validation results for model selection; do not tune repeatedly "
            "against the test set. Standard deviations describe variation "
            "across training seeds, not confidence intervals over new test data."
        ),
    }


def summarize_per_class(metric_rows):
    grouped = {}
    for row in metric_rows:
        key = (
            row["training_strategy"],
            row["augmentation"],
            row["class"],
        )
        grouped.setdefault(key, []).append(row)

    summary_rows = []
    for (strategy_name, augmentation_name, class_name), rows in grouped.items():
        summary = {
            "training_strategy": strategy_name,
            "augmentation": augmentation_name,
            "class": class_name,
            "seed_count": len(rows),
            "support": rows[0]["support"],
        }
        for metric in ("precision", "recall", "f1"):
            values = [row[metric] for row in rows]
            summary[f"{metric}_mean"] = float(np.mean(values))
            summary[f"{metric}_std"] = float(np.std(values, ddof=1))
        summary_rows.append(summary)
    return summary_rows


def plot_efficiency(summaries):
    strategy_colors = {
        strategy[0]: color
        for strategy, color in zip(STRATEGIES, ("tab:blue", "tab:orange", "tab:green"))
    }
    figure, axes = plt.subplots(1, 2, figsize=(17, 7))
    labeled_strategies = set()
    for summary in summaries:
        strategy_id = summary["configuration"].split("_", 1)[0]
        color = strategy_colors[strategy_id]
        label = summary["configuration"]
        legend_label = (
            strategy_id if strategy_id not in labeled_strategies else "_nolegend_"
        )
        labeled_strategies.add(strategy_id)
        accuracy = summary["test_accuracy_mean_percent"]
        accuracy_std = summary["test_accuracy_std_percentage_points"]
        axes[0].errorbar(
            summary["training_time_mean_minutes"],
            accuracy,
            xerr=summary["training_time_std_minutes"],
            yerr=accuracy_std,
            fmt="o",
            capsize=3,
            color=color,
            label=legend_label,
        )
        axes[0].annotate(label, (
            summary["training_time_mean_minutes"], accuracy
        ), xytext=(4, 4), textcoords="offset points", fontsize=7)
        axes[1].errorbar(
            summary["trainable_parameters"] / 1_000_000,
            accuracy,
            yerr=accuracy_std,
            fmt="o",
            capsize=3,
            color=color,
            label=legend_label,
        )
        axes[1].annotate(label, (
            summary["trainable_parameters"] / 1_000_000, accuracy
        ), xytext=(4, 4), textcoords="offset points", fontsize=7)

    for axis in axes:
        axis.set_ylabel("Mean test accuracy (%)")
        axis.grid(alpha=0.25)
    axes[0].set_xlabel("Mean training time per run (minutes)")
    axes[0].set_title("Accuracy versus training time")
    axes[1].set_xlabel("Trainable parameters (millions)")
    axes[1].set_title("Accuracy versus trainable parameters")
    axes[0].legend(title="Strategy")
    axes[1].legend(title="Strategy")
    figure.suptitle(
        f"Efficiency comparison (error bars: ±1 SD across {len(SEEDS)} seeds)"
    )
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    figure.savefig(EFFICIENCY_PLOT_PATH, dpi=160, bbox_inches="tight")
    plt.close(figure)


def plot_loss_curves(histories):
    figure, axes = plt.subplots(
        len(STRATEGIES),
        len(AUGMENTATIONS),
        figsize=(20, 12),
        squeeze=False,
        sharex=True,
    )
    for row_index, strategy in enumerate(STRATEGIES):
        for column_index, augmentation in enumerate(AUGMENTATIONS):
            run_histories = [
                histories[experiment_id(strategy[0], augmentation[0], seed)]
                for seed in SEEDS
            ]
            train_losses = np.asarray([
                history["train_loss"] for history in run_histories
            ])
            validation_losses = np.asarray([
                history["validation_loss"] for history in run_histories
            ])
            epochs = np.arange(1, train_losses.shape[1] + 1)
            train_mean = train_losses.mean(axis=0)
            train_std = train_losses.std(axis=0, ddof=1)
            validation_mean = validation_losses.mean(axis=0)
            validation_std = validation_losses.std(axis=0, ddof=1)
            axis = axes[row_index, column_index]
            axis.plot(epochs, train_mean, label="Training mean")
            axis.fill_between(
                epochs,
                train_mean - train_std,
                train_mean + train_std,
                alpha=0.18,
            )
            axis.plot(epochs, validation_mean, label="Validation mean")
            axis.fill_between(
                epochs,
                validation_mean - validation_std,
                validation_mean + validation_std,
                alpha=0.18,
            )
            axis.set(
                title=f"{strategy[0]} — {augmentation[1]}",
                xlabel="Epoch",
                ylabel="Cross-entropy loss",
            )
            axis.grid(alpha=0.25)
            axis.legend(fontsize=8)
    figure.suptitle(
        f"Mean training and validation loss ± SD across {len(SEEDS)} seeds"
    )
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    figure.savefig(LOSS_CURVES_PATH, dpi=160, bbox_inches="tight")
    plt.close(figure)


def plot_confusion_matrices(matrices, class_names):
    figure, axes = plt.subplots(
        len(STRATEGIES),
        len(AUGMENTATIONS),
        figsize=(24, 21),
        squeeze=False,
    )
    image = None
    for row_index, strategy in enumerate(STRATEGIES):
        for column_index, augmentation in enumerate(AUGMENTATIONS):
            run_id = configuration_id(strategy[0], augmentation[0])
            axis = axes[row_index, column_index]
            image = axis.imshow(matrices[run_id], cmap="Blues")
            axis.set(
                title=f"{strategy[0]} — {augmentation[1]}",
                xlabel="Predicted class",
                ylabel="True class",
                xticks=range(len(class_names)),
                yticks=range(len(class_names)),
                xticklabels=class_names,
                yticklabels=class_names,
            )
            axis.tick_params(axis="x", labelrotation=90, labelsize=6)
            axis.tick_params(axis="y", labelsize=6)
    if image is not None:
        figure.colorbar(image, ax=axes.ravel().tolist(), fraction=0.02, pad=0.02)
    figure.suptitle(
        f"Mean confusion counts across {len(SEEDS)} seeds"
    )
    figure.savefig(CONFUSION_PLOT_PATH, dpi=160, bbox_inches="tight")
    plt.close(figure)


def plot_classification_examples(predictions, test_dataset, class_names,
                                 run_id):
    examples = select_examples(predictions)
    figure, axes = plt.subplots(2, 5, figsize=(16, 7))
    csv_rows = []

    for row_index, (correct, heading) in enumerate(
        ((True, "Correct"), (False, "Incorrect"))
    ):
        for column_index, axis in enumerate(axes[row_index]):
            selected = examples[correct]
            if column_index >= len(selected):
                axis.axis("off")
                continue

            example = selected[column_index]
            dataset_index = test_dataset.indices[example["test_position"]]
            sample = test_dataset.dataset[dataset_index]
            image = sample["image"].convert("RGB")
            true_name = class_names[example["true_label"]]
            predicted_name = class_names[example["predicted_label"]]
            axis.imshow(image)
            axis.set_title(
                f"True: {true_name}\nPred: {predicted_name} "
                f"({example['confidence']:.2f})",
                color="darkgreen" if correct else "darkred",
                fontsize=8,
            )
            axis.axis("off")
            csv_rows.append({
                "experiment": run_id,
                "example_type": heading.lower(),
                "test_position": example["test_position"],
                "dataset_index": dataset_index,
                "true_class": true_name,
                "predicted_class": predicted_name,
                "confidence": example["confidence"],
            })

    figure.suptitle(
        f"{run_id}: representative correct and incorrect test predictions"
    )
    figure.tight_layout()
    figure.savefig(EXAMPLES_PLOT_PATH, dpi=160, bbox_inches="tight")
    plt.close(figure)
    write_rows(
        EXAMPLES_CSV_PATH,
        [
            "experiment",
            "example_type",
            "test_position",
            "dataset_index",
            "true_class",
            "predicted_class",
            "confidence",
        ],
        csv_rows,
    )


def save_augmentation_effects(results):
    baselines = {
        (result["training_strategy"], result["seed"]): result
        for result in results
        if result["augmentation"] == "No augmentation"
    }
    rows = []
    for result in results:
        baseline = baselines[
            (result["training_strategy"], result["seed"])
        ]
        rows.append({
            "experiment": result["experiment"],
            "seed": result["seed"],
            "training_strategy": result["training_strategy"],
            "augmentation": result["augmentation"],
            "test_accuracy_delta_pp": (
                result["test_accuracy"] - baseline["test_accuracy"]
            ) * 100,
            "macro_f1_delta_pp": (
                result["test_macro_f1"] - baseline["test_macro_f1"]
            ) * 100,
            "validation_loss_delta": (
                result["best_validation_loss"]
                - baseline["best_validation_loss"]
            ),
            "training_time_delta_seconds": (
                result["training_time_seconds"]
                - baseline["training_time_seconds"]
            ),
        })
    write_rows(
        AUGMENTATION_EFFECTS_PATH,
        [
            "experiment",
            "seed",
            "training_strategy",
            "augmentation",
            "test_accuracy_delta_pp",
            "macro_f1_delta_pp",
            "validation_loss_delta",
            "training_time_delta_seconds",
        ],
        rows,
    )
    grouped = {}
    delta_metrics = (
        "test_accuracy_delta_pp",
        "macro_f1_delta_pp",
        "validation_loss_delta",
        "training_time_delta_seconds",
    )
    for row in rows:
        key = (row["training_strategy"], row["augmentation"])
        grouped.setdefault(key, []).append(row)
    summary_rows = []
    for (strategy_name, augmentation_name), group in grouped.items():
        summary = {
            "training_strategy": strategy_name,
            "augmentation": augmentation_name,
            "seed_count": len(group),
        }
        for metric in delta_metrics:
            values = [row[metric] for row in group]
            summary[f"{metric}_mean"] = float(np.mean(values))
            summary[f"{metric}_std"] = float(np.std(values, ddof=1))
        summary_rows.append(summary)
    write_rows(
        AUGMENTATION_EFFECTS_SUMMARY_PATH,
        [
            "training_strategy",
            "augmentation",
            "seed_count",
            *[
                field
                for metric in delta_metrics
                for field in (f"{metric}_mean", f"{metric}_std")
            ],
        ],
        summary_rows,
    )


def save_diagnostics(histories, prediction_data, test_dataset, class_names,
                     results):
    per_class_rows = []
    error_rows = []
    confusion_rows = []
    matrices_by_configuration = {}
    for strategy, augmentation in RUNS:
        configuration = configuration_id(strategy[0], augmentation[0])
        matrices_by_configuration[configuration] = []
        for seed in SEEDS:
            run_id = experiment_id(strategy[0], augmentation[0], seed)
            metrics, errors, counts, matrix = analyze_classes(
                run_id,
                strategy[1],
                augmentation[1],
                seed,
                prediction_data[run_id],
                class_names,
            )
            per_class_rows.extend(metrics)
            error_rows.extend(errors)
            confusion_rows.extend(counts)
            matrices_by_configuration[configuration].append(matrix)
    mean_matrices = {
        configuration: np.mean(matrices, axis=0)
        for configuration, matrices in matrices_by_configuration.items()
    }

    save_augmentation_effects(results)
    write_rows(
        PER_CLASS_METRICS_PATH,
        [
            "experiment",
            "seed",
            "training_strategy",
            "augmentation",
            "class",
            "precision",
            "recall",
            "f1",
            "support",
        ],
        per_class_rows,
    )
    per_class_summary_rows = summarize_per_class(per_class_rows)
    write_rows(
        PER_CLASS_SUMMARY_PATH,
        [
            "training_strategy",
            "augmentation",
            "class",
            "seed_count",
            "support",
            "precision_mean",
            "precision_std",
            "recall_mean",
            "recall_std",
            "f1_mean",
            "f1_std",
        ],
        per_class_summary_rows,
    )
    write_rows(
        ERROR_ANALYSIS_PATH,
        [
            "experiment",
            "seed",
            "training_strategy",
            "augmentation",
            "true_class",
            "support",
            "correct",
            "misclassified",
            "error_rate",
            "most_confused_as",
            "most_confused_count",
        ],
        error_rows,
    )
    write_rows(
        CONFUSION_COUNTS_PATH,
        [
            "experiment",
            "seed",
            "training_strategy",
            "augmentation",
            "true_class",
            "predicted_class",
            "count",
        ],
        confusion_rows,
    )
    plot_loss_curves(histories)
    plot_confusion_matrices(mean_matrices, class_names)
    summaries = summarize_results(results)
    best_run_id = min(
        results, key=lambda result: result["best_validation_loss"]
    )["experiment"]
    plot_classification_examples(
        prediction_data[best_run_id],
        test_dataset,
        class_names,
        best_run_id,
    )
    plot_efficiency(summaries)
    return best_run_id


def train_experiment(strategy, augmentation, base_train_loader, val_loader,
                     test_loader, class_names, seed):
    strategy_id, strategy_name, unfreeze_last_blocks = strategy
    augmentation_id, augmentation_name = augmentation
    run_id = experiment_id(strategy_id, augmentation_id, seed)
    seed_everything(seed)

    train_loader = make_train_loader(base_train_loader, augmentation_id)
    model = create_model(num_classes=len(class_names)).to(DEVICE)
    set_trainable_layers(model, unfreeze_last_blocks)
    optimizer = make_optimizer(model)
    criterion = nn.CrossEntropyLoss()
    seed_everything(seed)
    train_loader.sampler.generator = torch.Generator().manual_seed(seed)
    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    total_parameters = sum(parameter.numel() for parameter in model.parameters())

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    history = {"train_loss": [], "validation_loss": []}
    training_started = time.perf_counter()
    LOGGER.info("Starting %s (%s; %s)", run_id, strategy_name, augmentation_name)

    for epoch in range(EPOCHS):
        model.train()
        for block in model.features:
            if not any(parameter.requires_grad for parameter in block.parameters()):
                block.eval()

        total_loss = 0.0
        total = 0
        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            total += labels.size(0)

        val_loss = evaluate_loss(model, val_loader, criterion)
        train_loss = total_loss / total
        history["train_loss"].append(train_loss)
        history["validation_loss"].append(val_loss)
        write_rows(
            LOSS_HISTORY_PATH,
            [
                "experiment",
                "seed",
                "training_strategy",
                "augmentation",
                "epoch",
                "train_loss",
                "validation_loss",
            ],
            [{
                "experiment": run_id,
                "seed": seed,
                "training_strategy": strategy_name,
                "augmentation": augmentation_name,
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "validation_loss": val_loss,
            }],
            mode="a",
        )
        LOGGER.info(
            f"{run_id} epoch {epoch + 1}/{EPOCHS}: "
            f"train_loss={train_loss:.4f}, val_loss={val_loss:.4f}"
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }

    training_seconds = time.perf_counter() - training_started
    if best_state is None:
        raise RuntimeError(f"{run_id} did not produce a validation checkpoint")
    model.load_state_dict(best_state)
    test_metrics, predictions = evaluate_metrics(
        model, test_loader, len(class_names)
    )

    return (
        {
            "experiment": run_id,
            "seed": seed,
            "training_strategy": strategy_name,
            "augmentation": augmentation_name,
            "epochs": EPOCHS,
            "best_epoch": best_epoch,
            "best_validation_loss": best_val_loss,
            **test_metrics,
            "training_time_seconds": training_seconds,
            "trainable_parameters": trainable_parameters,
            "total_parameters": total_parameters,
        },
        history,
        predictions,
        best_state,
    )


def main():
    configure_logging()
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Device: %s", DEVICE)

    split_path = PROJECT_ROOT / "data" / "splits.json"
    with split_path.open("r", encoding="utf-8") as file:
        split_info = json.load(file)
    if split_info["dataset_id"] != DATASET_ID:
        raise ValueError(
            f"Experiment config expects {DATASET_ID}, but {split_path} "
            f"uses {split_info['dataset_id']}."
        )
    if split_info["seed"] != SPLIT_SEED:
        raise ValueError(
            f"Experiment config split seed {SPLIT_SEED} does not match "
            f"{split_path} seed {split_info['seed']}."
        )

    base_train_loader, val_loader, test_loader, class_names = create_dataloaders(
        batch_size=BATCH_SIZE,
        dataset_id=DATASET_ID,
    )
    if len(class_names) != CONFIG["model"]["num_classes"]:
        raise ValueError(
            f"Config expects {CONFIG['model']['num_classes']} classes, "
            f"but the split file contains {len(class_names)}."
        )
    LOGGER.info(
        f"Split sizes: train={len(base_train_loader.dataset)}, "
        f"validation={len(val_loader.dataset)}, "
        f"test={len(test_loader.dataset)}"
    )
    LOGGER.info("Configuration file: %s", CONFIG_PATH)
    runtime_versions = get_runtime_versions()

    result_fields = [
        "experiment",
        "seed",
        "training_strategy",
        "augmentation",
        "epochs",
        "best_epoch",
        "best_validation_loss",
        "test_images",
        "test_accuracy",
        "test_macro_f1",
        "training_time_seconds",
        "trainable_parameters",
        "total_parameters",
        "checkpoint_path",
    ]
    history_fields = [
        "experiment",
        "seed",
        "training_strategy",
        "augmentation",
        "epoch",
        "train_loss",
        "validation_loss",
    ]
    write_rows(RESULTS_PATH, result_fields, [])
    write_rows(LOSS_HISTORY_PATH, history_fields, [])

    results = []
    histories = {}
    prediction_data = {}
    for seed in SEEDS:
        for strategy, augmentation in RUNS:
            result, history, predictions, best_state = train_experiment(
                strategy,
                augmentation,
                base_train_loader,
                val_loader,
                test_loader,
                class_names,
                seed,
            )
            checkpoint_path = (
                CHECKPOINT_DIR / f"{result['experiment']}_best.pth"
            )
            result["checkpoint_path"] = str(
                checkpoint_path.relative_to(PROJECT_ROOT)
            )
            torch.save(
                {
                    "model_state_dict": best_state,
                    "class_names": class_names,
                    "experiment": result,
                    "configuration": CONFIG,
                    "runtime_versions": runtime_versions,
                },
                checkpoint_path,
            )
            results.append(result)
            histories[result["experiment"]] = history
            prediction_data[result["experiment"]] = predictions
            write_rows(RESULTS_PATH, result_fields, [result], mode="a")
            LOGGER.info(
                "%s: accuracy=%.4f, macro_f1=%.4f, train_time=%.2f min; "
                "best epoch=%s; checkpoint=%s",
                result["experiment"],
                result["test_accuracy"],
                result["test_macro_f1"],
                result["training_time_seconds"] / 60,
                result["best_epoch"],
                checkpoint_path,
            )

    best_run_id = save_diagnostics(
        histories,
        prediction_data,
        test_loader.dataset,
        class_names,
        results,
    )
    summaries = summarize_results(results)
    comparison_analysis = build_comparison_analysis(summaries)
    summary_fields = [
        "configuration",
        "training_strategy",
        "augmentation",
        "seed_count",
        "seeds",
        "test_accuracy_mean_percent",
        "test_accuracy_std_percentage_points",
        "test_macro_f1_mean_percent",
        "test_macro_f1_std_percentage_points",
        "best_validation_loss_mean",
        "best_validation_loss_std",
        "training_time_mean_minutes",
        "training_time_std_minutes",
        "trainable_parameters",
        "total_parameters",
        "accuracy_percentage_points_per_minute",
        "macro_f1_percentage_points_per_million_parameters",
        "pareto_efficient",
    ]
    write_rows(SUMMARY_RESULTS_PATH, summary_fields, summaries)
    with ANALYSIS_PATH.open("w", encoding="utf-8") as file:
        json.dump(comparison_analysis, file, indent=2)

    metadata = {
        "dataset_id": DATASET_ID,
        "split_seed": SPLIT_SEED,
        "training_seeds": list(SEEDS),
        "device": str(DEVICE),
        "cuda_version": torch.version.cuda,
        "gpu_name": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        ),
        "runtime_versions": runtime_versions,
        "configuration_path": str(CONFIG_PATH.relative_to(PROJECT_ROOT)),
        "configuration": CONFIG,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "head_learning_rate": HEAD_LEARNING_RATE,
        "features_learning_rate": FEATURES_LEARNING_RATE,
        "model": CONFIG["model"],
        "augmentation_parameters": CONFIG["augmentations"],
        "train_images": len(base_train_loader.dataset),
        "validation_images": len(val_loader.dataset),
        "test_images": len(test_loader.dataset),
        "class_names": class_names,
        "example_run_selected_by_validation_loss": best_run_id,
        "comparison_analysis": comparison_analysis,
        "checkpoint_directory": str(CHECKPOINT_DIR.relative_to(PROJECT_ROOT)),
        "diagnostic_files": [
            str(path.relative_to(PROJECT_ROOT))
            for path in (
                LOG_PATH,
                RESULTS_PATH,
                SUMMARY_RESULTS_PATH,
                METADATA_PATH,
                ANALYSIS_PATH,
                LOSS_HISTORY_PATH,
                PER_CLASS_METRICS_PATH,
                PER_CLASS_SUMMARY_PATH,
                ERROR_ANALYSIS_PATH,
                CONFUSION_COUNTS_PATH,
                AUGMENTATION_EFFECTS_PATH,
                AUGMENTATION_EFFECTS_SUMMARY_PATH,
                LOSS_CURVES_PATH,
                CONFUSION_PLOT_PATH,
                EFFICIENCY_PLOT_PATH,
                EXAMPLES_CSV_PATH,
                EXAMPLES_PLOT_PATH,
            )
        ],
        "summary_results": summaries,
        "results": results,
    }
    with METADATA_PATH.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    LOGGER.info("CSV results: %s", RESULTS_PATH)
    LOGGER.info("Seed-aggregated results: %s", SUMMARY_RESULTS_PATH)
    LOGGER.info("Comparison analysis: %s", ANALYSIS_PATH)
    LOGGER.info("JSON results: %s", METADATA_PATH)
    LOGGER.info("Training log: %s", LOG_PATH)
    LOGGER.info("Checkpoints: %s", CHECKPOINT_DIR)
    LOGGER.info("Loss curves: %s", LOSS_CURVES_PATH)
    LOGGER.info("Per-class metrics: %s", PER_CLASS_METRICS_PATH)
    LOGGER.info("Class-wise errors: %s", ERROR_ANALYSIS_PATH)
    LOGGER.info("Augmentation effects: %s", AUGMENTATION_EFFECTS_PATH)
    LOGGER.info("Confusion matrices: %s", CONFUSION_PLOT_PATH)
    LOGGER.info("Efficiency plot: %s", EFFICIENCY_PLOT_PATH)
    LOGGER.info("Examples: %s", EXAMPLES_PLOT_PATH)


if __name__ == "__main__":
    main()
