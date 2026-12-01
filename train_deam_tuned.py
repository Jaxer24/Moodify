"""Train the existing CNN on prepared DEAM data and save separate result CSVs."""

import argparse
import csv
import json
import math
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data_loader import SpectrogramDataset
from Moodify_CNN import MoodCNN, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("deam_dataset.pt"))
    parser.add_argument("--run-name", type=Path, required=True,
                        help="Output prefix for the model and training/testing CSVs")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch size must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("learning rate must be finite and positive")

    prefix = str(args.run_name)
    checkpoint_path = Path(prefix + "_model.pt")
    normalization_path = Path(prefix + "_normalization.json")
    training_path = Path(prefix + "_training.csv")
    testing_path = Path(prefix + "_testing.csv")
    for path in (checkpoint_path, normalization_path, training_path, testing_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = torch.load(args.dataset, map_location="cpu", weights_only=True, mmap=True)
    for name in ("train", "validation", "test"):
        if name + "_indices" not in data or len(data[name + "_indices"]) == 0:
            raise ValueError(f"Dataset must contain a nonempty {name} split")
    mean = float(data["norm_mean"])
    std = float(data["norm_std"])
    if not math.isfinite(mean) or not math.isfinite(std) or std <= 0:
        raise ValueError("Dataset must contain valid training normalization statistics")

    with normalization_path.open("x", encoding="utf-8") as file:
        json.dump({"norm_mean": mean, "norm_std": std}, file, indent=2)
        file.write("\n")

    train_set = SpectrogramDataset(
        data["spectrograms"], data["labels"], data["train_indices"]
    )
    validation_set = SpectrogramDataset(
        data["spectrograms"], data["labels"], data["validation_indices"]
    )
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    validation_loader = DataLoader(validation_set, batch_size=args.batch_size)

    model = MoodCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    loss_fn = nn.MSELoss()
    best_mse = float("inf")
    best_epoch = 0

    with training_path.open("x", newline="", encoding="utf-8") as file:
        fields = [
            "epoch", "train_mse", "validation_mse", "validation_mae",
            "learning_rate", "batch_size", "seed", "best_checkpoint",
        ]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        file.flush()
        for epoch in range(1, args.epochs + 1):
            model.train()
            running_loss = 0.0
            batches = 0
            for inputs, targets in train_loader:
                inputs = inputs.to(device)
                targets = targets.to(device)
                optimizer.zero_grad()
                loss = loss_fn(model(inputs), targets)
                if not torch.isfinite(loss):
                    raise ValueError(f"Non-finite training loss at epoch {epoch}")
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
                batches += 1

            train_mse = running_loss / batches
            validation_mse, validation_mae = evaluate(model, validation_loader, device)
            if not math.isfinite(validation_mse) or not math.isfinite(validation_mae):
                raise ValueError(f"Non-finite validation metric at epoch {epoch}")
            improved = validation_mse < best_mse
            if improved:
                best_mse = validation_mse
                best_epoch = epoch
                with checkpoint_path.open("xb" if epoch == 1 else "wb") as checkpoint:
                    torch.save(model.state_dict(), checkpoint)
            writer.writerow({
                "epoch": epoch,
                "train_mse": train_mse,
                "validation_mse": validation_mse,
                "validation_mae": validation_mae,
                "learning_rate": args.learning_rate,
                "batch_size": args.batch_size,
                "seed": args.seed,
                "best_checkpoint": improved,
            })
            file.flush()
            print(
                f"Epoch {epoch:02d}: train MSE={train_mse:.6f}, "
                f"validation MSE={validation_mse:.6f}, MAE={validation_mae:.6f}"
                + (" (saved best)" if improved else ""),
                flush=True,
            )

    del train_loader, validation_loader, train_set, validation_set
    test_set = SpectrogramDataset(
        data["spectrograms"], data["labels"], data["test_indices"]
    )
    test_loader = DataLoader(test_set, batch_size=args.batch_size)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    test_mse, test_mae = evaluate(model, test_loader, device)
    if not math.isfinite(test_mse) or not math.isfinite(test_mae):
        raise ValueError("Non-finite test metric")
    with testing_path.open("x", newline="", encoding="utf-8") as file:
        fields = ["split", "samples", "mse", "mae", "selected_epoch", "selection_metric"]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerow({
            "split": "test",
            "samples": len(test_set),
            "mse": test_mse,
            "mae": test_mae,
            "selected_epoch": best_epoch,
            "selection_metric": "validation_mse",
        })
    print(
        f"Best epoch {best_epoch}: validation MSE={best_mse:.6f}; "
        f"test MSE={test_mse:.6f}, MAE={test_mae:.6f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
