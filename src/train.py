
import csv
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam

from src.dataset import create_dataloaders
from src.model import create_model


# Configuration
EPOCHS = 2
BATCH_SIZE = 16
LEARNING_RATE = 0.001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

BEST_MODEL_PATH = MODEL_DIR / "terravision_mobilenetv3_best.pth"
HISTORY_PATH = REPORT_DIR / "training_history.csv"


def evaluate(model, loader, criterion):
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = model(images)
            loss = criterion(logits, labels)

            total_loss += loss.item() * labels.size(0)
            predictions = logits.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


def main():
    print("Device:", DEVICE)
    print("Loading datasets...")

    train_loader, val_loader, _, class_names = (
        create_dataloaders(batch_size=BATCH_SIZE)
    )

    model = create_model(num_classes=len(class_names)).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    # Only train parameters whose requires_grad is True.
    optimizer = Adam(
        (p for p in model.parameters() if p.requires_grad),
        lr=LEARNING_RATE,
    )

    best_val_loss = float("inf")

    with HISTORY_PATH.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow([
            "epoch",
            "train_loss",
            "train_accuracy",
            "val_loss",
            "val_accuracy",
        ])

        for epoch in range(EPOCHS):
            model.train()

            # Keep the frozen feature extractor in evaluation mode.
            # This prevents its BatchNorm running statistics from changing.
            model.features.eval()

            total_loss = 0.0
            correct = 0
            total = 0

            for batch_index, (images, labels) in enumerate(
                train_loader, start=1
            ):
                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                optimizer.zero_grad()

                logits = model(images)
                loss = criterion(logits, labels)

                loss.backward()
                optimizer.step()

                total_loss += loss.item() * labels.size(0)
                predictions = logits.argmax(dim=1)
                correct += (predictions == labels).sum().item()
                total += labels.size(0)

                if batch_index % 100 == 0:
                    print(
                        f"Epoch {epoch + 1}/{EPOCHS} | "
                        f"Batch {batch_index}/{len(train_loader)}"
                    )

            train_loss = total_loss / total
            train_accuracy = correct / total

            val_loss, val_accuracy = evaluate(
                model, val_loader, criterion
            )

            print(f"\nEpoch {epoch + 1}/{EPOCHS}")
            print(f"Train loss:     {train_loss:.4f}")
            print(f"Train accuracy: {train_accuracy:.2%}")
            print(f"Val loss:       {val_loss:.4f}")
            print(f"Val accuracy:   {val_accuracy:.2%}")

            writer.writerow([
                epoch + 1,
                train_loss,
                train_accuracy,
                val_loss,
                val_accuracy,
            ])
            file.flush()

            if val_loss < best_val_loss:
                best_val_loss = val_loss

                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "class_names": class_names,
                        "epoch": epoch + 1,
                        "val_loss": val_loss,
                        "val_accuracy": val_accuracy,
                    },
                    BEST_MODEL_PATH,
                )

                print("Saved new best model.")

            print("-" * 45)

    print("\nTraining finished.")
    print("Best model:", BEST_MODEL_PATH)
    print("Training history:", HISTORY_PATH)


if __name__ == "__main__":
    main()
