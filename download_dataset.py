
from datasets import load_dataset
from collections import Counter

print("Downloading EuroSAT RGB dataset...")

dataset = load_dataset(
    "tanganke/eurosat",
    split="train",
)

print("\nDataset downloaded successfully!")
print("Total images:", len(dataset))
print("Available columns:", dataset.column_names)

label_feature = dataset.features["label"]
class_names = label_feature.names

print("\nClasses:")
for index, name in enumerate(class_names):
    print(f"{index}: {name}")

print("\nImages per class:")
counts = Counter(dataset["label"])

for index, name in enumerate(class_names):
    print(f"{name}: {counts[index]}")

sample = dataset[0]
print("\nSample image size:", sample["image"].size)
print("Sample image mode:", sample["image"].mode)

print("\nDataset inspection passed!")
