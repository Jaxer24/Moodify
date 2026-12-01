"""Predict valence and arousal from an audio file or directory."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from Moodify_CNN import MoodCNN
from prepare_deam_data import AUDIO_EXTENSIONS, audio_to_windows

PROJECT_DIR = Path(__file__).resolve().parent


def assign_playlist(valence, arousal, threshold=0.5):
    if valence >= threshold and arousal >= threshold:
        return "High Valence / High Arousal"
    if valence >= threshold and arousal < threshold:
        return "High Valence / Low Arousal"
    if valence < threshold and arousal >= threshold:
        return "Low Valence / High Arousal"
    return "Low Valence / Low Arousal"


def load_normalization(path):
    with path.open(encoding="utf-8") as file:
        data = json.load(file)
    mean = float(data["norm_mean"])
    std = float(data["norm_std"])
    if not math.isfinite(mean) or not math.isfinite(std) or std <= 0:
        raise ValueError(f"Invalid normalization statistics in {path}")
    return mean, std


def predict_song(model, path, mean, std, device):
    windows = audio_to_windows(str(path))[:10]
    if not len(windows):
        raise ValueError(f"No complete spectrogram windows after 15 seconds: {path}")
    if not np.isfinite(windows).all():
        raise ValueError(f"Non-finite spectrogram values: {path}")
    inputs = torch.from_numpy((windows - mean) / std).unsqueeze(1).to(device)
    with torch.inference_mode():
        prediction = model(inputs).mean(dim=0)
    if not torch.isfinite(prediction).all():
        raise ValueError(f"Non-finite prediction: {path}")
    valence, arousal = prediction.tolist()
    return {
        "song": path.name,
        "valence": f"{valence:.6f}",
        "arousal": f"{arousal:.6f}",
        "category": assign_playlist(valence, arousal),
        "windows": len(windows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="Audio file or directory")
    parser.add_argument(
        "--checkpoint", type=Path, default=PROJECT_DIR / "deam_tuned_v1_model.pt",
        help="CNN weights (default: presentation V2)",
    )
    parser.add_argument(
        "--normalization", type=Path, default=PROJECT_DIR / "deam_normalization.json",
        help="Training-set normalization statistics matching the checkpoint",
    )
    parser.add_argument("--output", type=Path, help="Write predictions to a new CSV")
    args = parser.parse_args()

    if args.output is not None and args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    if args.audio.is_dir():
        files = sorted(
            (path for path in args.audio.iterdir()
             if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS),
            key=lambda path: path.name.casefold(),
        )
    elif args.audio.is_file() and args.audio.suffix.lower() in AUDIO_EXTENSIONS:
        files = [args.audio]
    else:
        raise ValueError(f"Expected a supported audio file or directory: {args.audio}")
    if not files:
        raise ValueError(f"No supported audio files in {args.audio}")

    mean, std = load_normalization(args.normalization)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MoodCNN().to(device)
    model.load_state_dict(
        torch.load(args.checkpoint, map_location=device, weights_only=True)
    )
    model.eval()
    rows = [predict_song(model, path, mean, std, device) for path in files]
    for row in rows:
        print(
            f"{row['song']} | valence={row['valence']} | arousal={row['arousal']} | "
            f"{row['category']} | windows={row['windows']}"
        )
    if args.output is not None:
        with args.output.open("x", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(
                file, fieldnames=["song", "valence", "arousal", "category", "windows"]
            )
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved predictions to {args.output}")


if __name__ == "__main__":
    main()
