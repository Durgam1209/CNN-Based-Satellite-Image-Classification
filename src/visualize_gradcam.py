
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from src.dataset import create_dataloaders
from src.model import create_model
from src.gradcam import GradCAM


def main():
    device = torch.device("cpu")
    checkpoint_path = "models/terravision_mobilenetv3_best.pth"

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    class_names = checkpoint["class_names"]

    model = create_model(num_classes=len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    _, val_loader, _, _ = create_dataloaders(batch_size=1)
    images, labels = next(iter(val_loader))
    image_tensor = images[0:1].to(device)

    gradcam = GradCAM(model, model.features[-1])

    try:
        heatmap, predicted_index = gradcam.generate(image_tensor)
    finally:
        gradcam.close()

    # Convert normalized heatmap to a NumPy array.
    heatmap_np = heatmap.numpy()
    print("Heatmap min:", float(heatmap_np.min()))
    print("Heatmap max:", float(heatmap_np.max()))
    print("Heatmap mean:", float(heatmap_np.mean()))
    print("Heatmap std:", float(heatmap_np.std()))
    print("Unique values:", len(np.unique(heatmap_np)))

    # Recover the visible image from the normalized model input.
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    image_np = images[0].permute(1, 2, 0).numpy()
    image_np = np.clip(image_np * std + mean, 0, 1)

    # Save the original image, heatmap, and overlay.
    output_dir = Path("reports")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "gradcam_visualization_.png"

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(image_np, interpolation="nearest")
    axes[0].set_title("Satellite Image")
    axes[0].axis("off")

    axes[1].imshow(heatmap_np, cmap="jet", vmin=0.15, vmax=0.85)
    axes[1].set_title("Grad-CAM Heatmap")

    axes[2].imshow(image_np)
    axes[2].imshow(heatmap_np, cmap="jet", alpha=0.35, vmin=0, vmax=1)
    axes[2].set_title("Grad-CAM Overlay")
    axes[2].axis("off")
    for ax in axes:
        ax.axis("off")

    actual_class = class_names[labels[0].item()]
    predicted_class = class_names[predicted_index]

    fig.suptitle(
        f"Predicted: {predicted_class} | Actual: {actual_class}"
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("Grad-CAM visualization saved to:", output_path)
    print("Predicted class:", predicted_class)
    print("Actual class:", actual_class)


if __name__ == "__main__":
    main()
