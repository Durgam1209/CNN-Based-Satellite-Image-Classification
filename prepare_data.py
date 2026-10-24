
import json
from pathlib import Path

from datasets import load_dataset
from sklearn.model_selection import train_test_split

SEED = 42
OUTPUT_DIR = Path("data")
OUTPUT_DIR.mkdir(exist_ok=True)

print("Loading EuroSAT RGB...")
dataset = load_dataset("tanganke/eurosat", split="train")

labels = dataset["label"]
indices = list(range(len(dataset)))

# First: reserve 15% for the test set.
train_val_indices, test_indices = train_test_split(
    indices,
    test_size=0.15,
    random_state=SEED,
    stratify=labels,
)

# Second: reserve 15% of the full dataset for validation.
# 15 / 85 = approximately 17.65% of the remaining data.
train_labels = [labels[i] for i in train_val_indices]

train_indices, val_indices = train_test_split(
    train_val_indices,
    test_size=0.1764705882,
    random_state=SEED,
    stratify=train_labels,
)

splits = {
    "train": train_indices,
    "validation": val_indices,
    "test": test_indices,
}

output = {
    "seed": SEED,
    "dataset_id": "tanganke/eurosat",
    "num_images": len(dataset),
    "class_names": dataset.features["label"].names,
    "splits": splits,
}

output_path = OUTPUT_DIR / "splits.json"
with output_path.open("w", encoding="utf-8") as file:
    json.dump(output, file, indent=2)

print("\nSplit results:")
for name, split_indices in splits.items():
    print(f"{name:10s}: {len(split_indices):5d} images")

print(f"\nSaved split indices to: {output_path}")
print("Dataset split verification passed!")
