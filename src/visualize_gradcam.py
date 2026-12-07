import csv
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from src.dataset import create_dataloaders
from src.gradcam import GradCAM
from src.model import create_model


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_PATH = PROJECT_ROOT / "models" / "terravision_mobilenetv3_best.pth"
REPORT_DIR = PROJECT_ROOT / "reports"
MAX_EXAMPLES_PER_KIND = 2


def collect_examples(model, loader, dataset, device):
    selected = {True: [], False: []}
    fallback = []

    model.eval()
    with torch.no_grad():
        for position, (images, labels) in enumerate(loader):
            image_tensor = images.to(device)
            predicted_index = model(image_tensor).argmax(dim=1).item()
            actual_index = labels.item()
            correct = predicted_index == actual_index

            sample = {
                "dataset_index": dataset.indices[position],
                "image_tensor": images.detach().cpu(),
                "actual_index": actual_index,
                "predicted_index": predicted_index,
                "correct": correct,
            }
            if len(selected[correct]) < MAX_EXAMPLES_PER_KIND:
                sample["image"] = dataset.dataset[
                    sample["dataset_index"]
                ]["image"].convert("RGB")
                selected[correct].append(sample)
            elif len(fallback) < MAX_EXAMPLES_PER_KIND * 2:
                sample["image"] = dataset.dataset[
                    sample["dataset_index"]
                ]["image"].convert("RGB")
                fallback.append(sample)

            if all(
                len(selected[kind]) == MAX_EXAMPLES_PER_KIND
                for kind in (True, False)
            ):
                break

    examples = selected[True] + selected[False]
    for sample in fallback:
        if len(examples) >= MAX_EXAMPLES_PER_KIND * 2:
            break
        examples.append(sample)
    if not examples:
        raise RuntimeError("No validation images were available for Grad-CAM.")
    return examples


def save_examples(model, examples, class_names, device, gradcam):
    rows = []
    figure, axes = plt.subplots(
        len(examples),
        4,
        figsize=(18, 4 * len(examples)),
        gridspec_kw={"width_ratios": [1.3, 2.3, 2.3, 2.3]},
        squeeze=False,
    )

    for row_index, sample in enumerate(examples):
        heatmap, _ = gradcam.generate(
            sample["image_tensor"].to(device),
            class_index=sample["predicted_index"],
        )
        heatmap = F.interpolate(
            heatmap[None, None],
            size=(sample["image"].height, sample["image"].width),
            mode="bilinear",
            align_corners=False,
        )[0, 0].numpy()

        actual_class = class_names[sample["actual_index"]]
        predicted_class = class_names[sample["predicted_index"]]
        status = "Correct" if sample["correct"] else "Incorrect"

        axes[row_index, 0].text(
            0.5,
            0.5,
            f"{status}\n\nPredicted:\n"
            f"{textwrap.fill(predicted_class, width=18)}\n\n"
            f"Actual:\n{textwrap.fill(actual_class, width=18)}",
            ha="center",
            va="center",
            fontsize=9,
        )
        axes[row_index, 0].axis("off")
        axes[row_index, 1].imshow(sample["image"])
        axes[row_index, 1].set_title("Original satellite image")
        axes[row_index, 2].imshow(heatmap, cmap="jet", vmin=0, vmax=1)
        axes[row_index, 2].set_title("Grad-CAM heatmap")
        axes[row_index, 3].imshow(sample["image"])
        axes[row_index, 3].imshow(
            heatmap, cmap="jet", alpha=0.4, vmin=0, vmax=1
        )
        axes[row_index, 3].set_title("Overlay")
        for axis in axes[row_index, 1:]:
            axis.axis("off")

        rows.append({
            "dataset_index": sample["dataset_index"],
            "predicted_class": predicted_class,
            "actual_class": actual_class,
            "correct": sample["correct"],
        })

    figure.suptitle(
        "Grad-CAM visualizes model attribution; it is not proof that the "
        "model understands the scene.",
        fontsize=13,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    REPORT_DIR.mkdir(exist_ok=True)
    image_path = REPORT_DIR / "gradcam_examples.png"
    csv_path = REPORT_DIR / "gradcam_examples.csv"
    figure.savefig(image_path, dpi=160, bbox_inches="tight")
    plt.close(figure)

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "dataset_index",
                "predicted_class",
                "actual_class",
                "correct",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    return image_path, csv_path, rows


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {CHECKPOINT_PATH}")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True,
    )
    class_names = checkpoint["class_names"]
    model = create_model(num_classes=len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    _, val_loader, _, _ = create_dataloaders(batch_size=1)
    examples = collect_examples(model, val_loader, val_loader.dataset, device)
    gradcam = GradCAM(model, model.features[-1])

    try:
        image_path, csv_path, rows = save_examples(
            model, examples, class_names, device, gradcam
        )
    finally:
        gradcam.close()

    print(f"Grad-CAM image collection saved to: {image_path}")
    print(f"Example labels saved to: {csv_path}")
    for row in rows:
        print(
            f"{row['actual_class']} -> {row['predicted_class']} "
            f"({'correct' if row['correct'] else 'incorrect'})"
        )
    print(
        "Grad-CAM visualizes model attribution; it is not proof that the "
        "model understands the scene."
    )


if __name__ == "__main__":
    main()
