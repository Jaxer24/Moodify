import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from inference import MoodCNN, main, predict_song


class InferenceTests(unittest.TestCase):
    def test_prediction_normalizes_and_averages_at_most_ten_windows(self):
        windows = np.full((12, 128, 128), 4.0, dtype=np.float32)

        class RecordingModel(torch.nn.Module):
            def forward(self, inputs):
                self.inputs = inputs
                return torch.tensor([[0.7, 0.3]]).repeat(len(inputs), 1)

        model = RecordingModel().eval()
        with patch("inference.audio_to_windows", return_value=windows):
            row = predict_song(model, Path("song.wav"), 2.0, 2.0, torch.device("cpu"))
        self.assertEqual(tuple(model.inputs.shape), (10, 1, 128, 128))
        self.assertTrue(torch.all(model.inputs == 1))
        self.assertEqual(row["windows"], 10)
        self.assertEqual(row["category"], "High Valence / Low Arousal")
        self.assertAlmostEqual(float(row["valence"]), 0.7, places=6)

    def test_cli_writes_predictions_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audio = root / "song.wav"
            audio.touch()
            checkpoint = root / "model.pt"
            torch.save(MoodCNN().state_dict(), checkpoint)
            normalization = root / "normalization.json"
            normalization.write_text(
                json.dumps({"norm_mean": -2.0, "norm_std": 3.0}), encoding="utf-8"
            )
            output = root / "predictions.csv"
            args = [
                "inference.py", str(audio), "--checkpoint", str(checkpoint),
                "--normalization", str(normalization), "--output", str(output),
            ]
            windows = np.zeros((2, 128, 128), dtype=np.float32)
            with patch.object(sys, "argv", args), patch(
                "inference.audio_to_windows", return_value=windows
            ):
                main()
            with output.open(newline="", encoding="utf-8-sig") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["song"], "song.wav")
            self.assertEqual(rows[0]["windows"], "2")
            contents = output.read_bytes()
            with patch.object(sys, "argv", args), self.assertRaises(FileExistsError):
                main()
            self.assertEqual(output.read_bytes(), contents)

    def test_short_audio_reports_error(self):
        with patch("inference.audio_to_windows", return_value=np.empty((0, 128, 128))):
            with self.assertRaisesRegex(ValueError, "No complete spectrogram windows"):
                predict_song(MoodCNN(), Path("short.wav"), 0.0, 1.0, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
