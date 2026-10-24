
import torch

from src.dataset import create_dataloaders
from src.model import create_model
from src.gradcam import GradCAM


def main():
    device = torch.device("cpu")
    checkpoint_path = "models/terravision_mobilenetv3_best.pth"

    # Load the trained model.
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

    # Use one validation image for this functionality test.
    _, val_loader, _,_ = create_dataloaders(batch_size=1)
    images, labels = next(iter(val_loader))
    image_tensor = images[0:1].to(device)

    # Generate Grad-CAM from the final feature-extraction layer.
    gradcam = GradCAM(model, model.features[-1])

    try:
        heatmap, predicted_index = gradcam.generate(image_tensor)
    finally:
        gradcam.close()

    print("Grad-CAM test successful!")
    print("Predicted class:", class_names[predicted_index])
    print("Actual class:", class_names[labels[0].item()])
    print("Heatmap shape:", tuple(heatmap.shape))
    print("Heatmap minimum:", round(heatmap.min().item(), 4))
    print("Heatmap maximum:", round(heatmap.max().item(), 4))
    print("All heatmap values finite:", torch.isfinite(heatmap).all().item())


if __name__ == "__main__":
    main()
