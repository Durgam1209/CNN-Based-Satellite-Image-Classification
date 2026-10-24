
import torch
import torch.nn as nn
from torchvision.models import (
    mobilenet_v3_small,
    MobileNet_V3_Small_Weights,
)


def create_model(num_classes=10):
    # Load CNN weights learned from ImageNet.
    weights = MobileNet_V3_Small_Weights.DEFAULT
    model = mobilenet_v3_small(weights=weights)

    # Freeze the pretrained CNN feature extractor.
    for param in model.features.parameters():
        param.requires_grad = False

    # Find the input size of the final classification layer.
    input_features = model.classifier[-1].in_features

    # Replace the final layer for EuroSAT's 10 classes.
    model.classifier[-1] = nn.Linear(
        input_features, num_classes
    )

    return model


if __name__ == "__main__":
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = create_model(num_classes=10).to(device)
    model.eval()

    # Simulate a batch of 4 preprocessed images.
    dummy_images = torch.randn(4, 3, 224, 224).to(device)

    with torch.no_grad():
        logits = model(dummy_images)

    print("Device:", device)
    print("Output shape:", tuple(logits.shape))
    print("Trainable parameters:",
          sum(p.numel() for p in model.parameters()
              if p.requires_grad))
    print("Total parameters:",
          sum(p.numel() for p in model.parameters()))
    print("Model verification passed!")
