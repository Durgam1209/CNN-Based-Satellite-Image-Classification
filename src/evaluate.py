
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from src.dataset import create_dataloaders
from src.model import create_model


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_PATH = ROOT / "models" / "terravision_mobilenetv3_best.pth"
REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(exist_ok=True)


def main():
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {CHECKPOINT_PATH}"
        )

    print("Device:", DEVICE)
    print("Loading saved best model...")

    # Use the same batch size and preprocessing as training.
    _, _, test_loader, class_names = create_dataloaders(
        batch_size=16
    )

    model = create_model(num_classes=len(class_names))

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    all_labels = []
    all_predictions = []

    print("Evaluating on the test set...")

    with torch.no_grad():
        for batch_index, (images, labels) in enumerate(
            test_loader, start=1
        ):
            images = images.to(DEVICE)

            logits = model(images)
            predictions = logits.argmax(dim=1)

            all_labels.extend(labels.tolist())
            all_predictions.extend(predictions.cpu().tolist())

            if batch_index % 50 == 0:
                print(
                    f"Processed {batch_index}/{len(test_loader)} batches"
                )

    accuracy = accuracy_score(all_labels, all_predictions)
    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        labels=list(range(len(class_names))),
        average="macro",
        zero_division=0,
    )

    print("\n--- TEST RESULTS ---")
    print(f"Test images: {len(all_labels)}")
    print(f"Test accuracy: {accuracy:.2%}")
    print(f"Macro F1-score: {macro_f1:.4f}")

    report = classification_report(
        all_labels,
        all_predictions,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    print("\n--- PER-CLASS REPORT ---")
    print(
        classification_report(
            all_labels,
            all_predictions,
            labels=list(range(len(class_names))),
            target_names=class_names,
            digits=4,
            zero_division=0,
        )
    )

    # Save detailed metrics.
    pd.DataFrame(report).transpose().to_csv(
        REPORT_DIR / "classification_report.csv"
    )

    with (REPORT_DIR / "test_metrics.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            {
                "test_images": len(all_labels),
                "test_accuracy": accuracy,
                "macro_f1": macro_f1,
                "checkpoint_epoch": checkpoint["epoch"],
                "checkpoint_validation_loss": checkpoint["val_loss"],
            },
            file,
            indent=2,
        )

    # Create and save the confusion matrix.
    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(len(class_names))),
    )

    pd.DataFrame(
        cm, index=class_names, columns=class_names
    ).to_csv(REPORT_DIR / "confusion_matrix.csv")

    fig, ax = plt.subplots(figsize=(12, 10))
    image = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=ax)

    ax.set(
        title="TerraVision AI — Test Confusion Matrix",
        xlabel="Predicted class",
        ylabel="True class",
        xticks=range(len(class_names)),
        yticks=range(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
    )

    plt.setp(
        ax.get_xticklabels(),
        rotation=45,
        ha="right",
        rotation_mode="anchor",
    )

    threshold = cm.max() / 2 if cm.size else 0
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            ax.text(
                col,
                row,
                str(cm[row, col]),
                ha="center",
                va="center",
                color="white" if cm[row, col] > threshold else "black",
                fontsize=8,
            )

    fig.tight_layout()
    fig.savefig(
        REPORT_DIR / "confusion_matrix.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(fig)

    print("\nReports saved in:", REPORT_DIR)
    print("Test evaluation completed.")


if __name__ == "__main__":
    main()
