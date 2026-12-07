
import json
from pathlib import Path

import torch
from datasets import load_dataset
from torch.utils.data import Dataset, DataLoader
from torchvision.models import MobileNet_V3_Small_Weights


class EuroSATDataset(Dataset):
    def __init__(self, dataset, indices, transform):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        real_index = self.indices[index]
        sample = self.dataset[real_index]

        image = sample["image"].convert("RGB")
        label = sample["label"]

        image = self.transform(image)

        return image, label


def create_dataloaders(batch_size=32, dataset_id="tanganke/eurosat"):
    project_root = Path(__file__).resolve().parent.parent

    with (project_root / "data" / "splits.json").open(
        "r", encoding="utf-8"
    ) as file:
        split_info = json.load(file)

    print("Loading EuroSAT...")
    dataset = load_dataset(dataset_id, split="train")

    weights = MobileNet_V3_Small_Weights.DEFAULT
    transform = weights.transforms()

    train_data = EuroSATDataset(
        dataset, split_info["splits"]["train"], transform
    )
    val_data = EuroSATDataset(
        dataset, split_info["splits"]["validation"], transform
    )
    test_data = EuroSATDataset(
        dataset, split_info["splits"]["test"], transform
    )

    train_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_data, batch_size=batch_size, shuffle=False, num_workers=0
    )
    test_loader = DataLoader(
        test_data, batch_size=batch_size, shuffle=False, num_workers=0
    )

    return train_loader, val_loader, test_loader, split_info["class_names"]


if __name__ == "__main__":
    train_loader, val_loader, test_loader, class_names = create_dataloaders()

    images, labels = next(iter(train_loader))

    print("\n--- Verification ---")
    print("Classes:", len(class_names))
    print("Class names:", class_names)
    print("Training images:", len(train_loader.dataset))
    print("Validation images:", len(val_loader.dataset))
    print("Test images:", len(test_loader.dataset))
    print("Batch image shape:", tuple(images.shape))
    print("Batch label shape:", tuple(labels.shape))
    print("Image tensor dtype:", images.dtype)
    print("Label dtype:", labels.dtype)
    print("Pixel value range:", (images.min().item(), images.max().item()))

    assert images.shape == (32, 3, 224, 224)
    assert labels.shape == (32,)
    assert len(class_names) == 10

    print("\nDataset and DataLoader verification passed!")
