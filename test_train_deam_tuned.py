import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from train_deam_tuned import main


class TunedTrainingTests(unittest.TestCase):
    def test_training_saves_separate_results_and_preserves_existing_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "data.pt"
            prefix = root / "run"
            torch.save({
                "spectrograms": torch.randn(10, 1, 8, 8),
                "labels": torch.rand(10, 2),
                "train_indices": torch.arange(6),
                "validation_indices": torch.arange(6, 8),
                "test_indices": torch.arange(8, 10),
                "norm_mean": -12.0,
                "norm_std": 4.0,
            }, dataset)
            arguments = [
                "train_deam_tuned.py", "--dataset", str(dataset),
                "--run-name", str(prefix), "--epochs", "2", "--batch-size", "2",
            ]
            with patch.object(sys, "argv", arguments):
                main()
            with (root / "run_training.csv").open(newline="", encoding="utf-8") as file:
                training = list(csv.DictReader(file))
            with (root / "run_testing.csv").open(newline="", encoding="utf-8") as file:
                testing = list(csv.DictReader(file))
            self.assertEqual(len(training), 2)
            self.assertEqual(len(testing), 1)
            with (root / "run_normalization.json").open(encoding="utf-8") as file:
                self.assertEqual(json.load(file), {"norm_mean": -12.0, "norm_std": 4.0})
            self.assertEqual(testing[0]["samples"], "2")
            best = min(training, key=lambda row: float(row["validation_mse"]))
            self.assertEqual(testing[0]["selected_epoch"], best["epoch"])
            checkpoint = (root / "run_model.pt").read_bytes()
            with patch.object(sys, "argv", arguments), self.assertRaises(FileExistsError):
                main()
            self.assertEqual((root / "run_model.pt").read_bytes(), checkpoint)


if __name__ == "__main__":
    unittest.main()
