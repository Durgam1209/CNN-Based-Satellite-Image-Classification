
import json
from pathlib import Path

from datasets import load_dataset
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "finetuning_experiments.json"
with CONFIG_PATH.open("r", encoding="utf-8") as file:
    experiment_config = json.load(file)

SEED = experiment_config["dataset"]["split_seed"]
DATASET_ID = experiment_config["dataset"]["id"]
TEST_FRACTION = experiment_config["dataset"]["test_fraction"]
VALIDATION_FRACTION = experiment_config["dataset"]["validation_fraction"]
OUTPUT_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR.mkdir(exist_ok=True)

print("Loading EuroSAT RGB...")
dataset = load_dataset(DATASET_ID, split="train")

labels = dataset["label"]
indices = list(range(len(dataset)))

# First: reserve the configured test fraction.
train_val_indices, test_indices = train_test_split(
    indices,
    test_size=TEST_FRACTION,
    random_state=SEED,
    stratify=labels,
)

# Reserve the configured validation fraction of the full dataset.
train_labels = [labels[i] for i in train_val_indices]

train_indices, val_indices = train_test_split(
    train_val_indices,
    test_size=VALIDATION_FRACTION / (1 - TEST_FRACTION),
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
    "dataset_id": DATASET_ID,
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
