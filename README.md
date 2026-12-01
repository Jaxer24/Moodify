# Moodify

Moodify predicts a song's normalized valence and arousal from audio using a
convolutional neural network trained on DEAM song-level ratings. A score of
0.5 or greater is classified as high for each dimension. These four
categories are threshold-based predictions, not guarantees about a song's mood.

## Setup

From this directory in PowerShell, create an environment and install the
dependencies:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The experiments were run locally with Python 3.14.2, CPU PyTorch 2.14.0,
NumPy 2.5.3, pandas 3.0.5, librosa 0.11.0, scikit-learn 1.9.0, and
soundfile 0.13.1. The requirements file specifies ranges rather than an exact
environment lock; results may vary across environments and hardware.

## Predict from audio

The default checkpoint is presentation **V2**. Inference does not require the
prepared DEAM dataset. Run it on a supported audio file or a directory of
MP3, WAV, FLAC, or OGG files:

```powershell
python inference.py "C:\path\to\song.mp3"
python inference.py "C:\path\to\songs" --output predictions.csv
```

The optional CSV contains song, valence, arousal, category, and window count.
The output file must not already exist. Directory processing is non-recursive;
an unreadable or too-short song causes the command to fail. Decoding support
depends on the installed audio backend.

| Presentation version | Checkpoint | Test MSE | Test MAE |
| --- | --- | ---: | ---: |
| V1 (original) | `best_cnn_model.pt` | 0.012347 | 0.088279 |
| V2 (tuned v1) | `deam_tuned_v1_model.pt` | 0.012141 | 0.087791 |
| V3 (tuned v2) | `deam_tuned_v2_model.pt` | 0.012231 | 0.088319 |

Select a checkpoint with `--checkpoint`, for example:

```powershell
python inference.py "C:\path\to\song.mp3" --checkpoint .\best_cnn_model.pt
```

The three included checkpoints share [deam_normalization.json](deam_normalization.json).
For another checkpoint, provide the normalization file saved with that
training run using `--normalization`; mismatched statistics produce invalid
predictions. Inference uses the default preprocessing settings below. Models
trained with custom preparation settings require matching inference changes.

For each song the pipeline starts at 15 seconds and loads up to 30 seconds,
resamples to 22,050 Hz mono, and computes a log-Mel spectrogram with 128 Mel
bands. It standardizes up to the first ten complete 128-frame windows using
the training-set mean and standard deviation, then averages the CNN's window
predictions. A complete window must be available after the 15-second offset.

## Prepare training data

Obtain DEAM audio and song-level annotation CSVs separately, subject to their
distribution terms. Place audio in a directory with files named by song ID
(for example, `123.mp3`). The annotation CSVs must contain `song_id`,
`valence_mean`, and `arousal_mean` columns. For example:

```powershell
python prepare_deam_data.py --audio-dir "C:\path\to\DEAM_audio" --annotations "C:\path\to\annotations\*.csv" --output deam_dataset.pt --splits-csv generated_splits.csv
```

This command **overwrites** its dataset and split outputs if they exist; choose
different output names to preserve existing files. It scales ratings from 1-9
to 0-1, creates song-level train/validation/test splits, and calculates
normalization statistics using training windows only. The default split seed
is 42. The original run retained 1,802 songs and 18,019 windows: 1,261
training songs, 270 validation songs, and 271 test songs.

[splits.csv](splits.csv) records the assignments used for the reported run.
The preparation script generates a new split file; it does **not** read that
file as input. A fixed seed alone does not ensure the same assignments if the
available songs, annotations, or software differ. Compare generated
assignments against the recorded file before claiming exact reproduction.

The large prepared dataset and raw audio are not included. Do not commit raw
audio without the rights to distribute it.

## Train and evaluate

Prepare `deam_dataset.pt` first. The tuned trainer accepts a unique output
prefix and refuses to overwrite an existing output:

```powershell
python train_deam_tuned.py --dataset deam_dataset.pt --run-name results\new_run --epochs 15 --learning-rate 0.0003
python inference.py "C:\path\to\song.mp3" --checkpoint results\new_run_model.pt --normalization results\new_run_normalization.json
```

The trainer saves the best checkpoint selected by validation MSE, training
and test CSVs, and matching normalization metadata. Newly trained checkpoints
are ignored by Git unless explicitly allowed. `python baseline.py` evaluates
a constant training-mean baseline on the validation split. The original
training entry point, `python Moodify_CNN.py`, uses the prepared dataset and
refuses to overwrite the included original checkpoint.

The reported V1 used a learning rate of 0.001 for 10 epochs, selecting epoch
5. V2 and V3 used learning rates of 0.0003 and 0.00015 respectively for 15
epochs, both selecting epoch 9.

```powershell
python -m unittest -v test_inference test_train_deam_tuned
```

## Results and limitations

[results](results) contains charts, logs, inference CSVs, and the historical
song-level comparison manifest. The table above reports window-level error,
averaged across both normalized target coordinates. The training-mean
baseline's test MSE was 0.023903. The same test set was inspected across
multiple experiments, so it is not a fresh independent final evaluation.

The old song-level experiment used different preprocessing, loss aggregation,
and one fewer training song. Its comparison with the window model does not
isolate the effect of preprocessing. Its separate code and checkpoint are not
included in this project. Scores close to 0.5 can change categories with
small prediction changes.
