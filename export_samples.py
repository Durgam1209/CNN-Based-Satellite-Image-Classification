
from pathlib import Path
import json

from PIL import Image
from src.dataset import create_dataloaders

OUTPUT_DIR = Path("sample_images")
OUTPUT_DIR.mkdir(exist_ok=True)

# Use the existing fixed dataset split.
_, _, test_loader, class_names = create_dataloaders(batch_size=1)

saved_classes = set()
max_samples = 10

for images, labels in test_loader:
    class_index = labels[0].item()
    class_name = class_names[class_index]

    # Save only one image per class.
    if class_name in saved_classes:
        continue

    # Reopen the original dataset image instead of saving
    # the normalized 224x224 model input.
    # The dataset loader returns transformed images, so save
    # a visualization of the restored RGB tensor.
    import torch

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    rgb = (images[0].cpu() * std + mean).clamp(0, 1)
    rgb = (rgb.permute(1, 2, 0).numpy() * 255).astype("uint8")

    safe_name = (
        class_name.lower()
        .replace(" ", "_")
        .replace("/", "_")
    )

    filename = f"{safe_name}.jpg"
    Image.fromarray(rgb).save(OUTPUT_DIR / filename, quality=95)

    saved_classes.add(class_name)
    print(f"Saved: {filename} — {class_name}")

    if len(saved_classes) >= max_samples:
        break

print(f"\nExported {len(saved_classes)} sample images to {OUTPUT_DIR.resolve()}")
