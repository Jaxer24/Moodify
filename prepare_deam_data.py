import argparse
import glob
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

SAMPLE_RATE = 22050
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
WINDOW_FRAMES = 128

CLIP_OFFSET_SEC = 15.0
CLIP_DURATION_SEC = 30.0

SEED = 42
AUDIO_EXTENSIONS = (".mp3", ".wav", ".flac", ".ogg")


def audio_to_windows(path, offset=CLIP_OFFSET_SEC, duration=CLIP_DURATION_SEC):
 
    import librosa

    y, _ = librosa.load(
        path, sr=SAMPLE_RATE, mono=True, offset=offset, duration=duration
    )
    if len(y) < N_FFT:
        return np.empty((0, N_MELS, WINDOW_FRAMES), dtype=np.float32)

    mel = librosa.feature.melspectrogram(
        y=y, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
    )
    mel_db = librosa.power_to_db(mel, ref=1.0, top_db=80.0).astype(np.float32)

    n_windows = mel_db.shape[1] // WINDOW_FRAMES
    windows = [
        mel_db[:, i * WINDOW_FRAMES:(i + 1) * WINDOW_FRAMES]
        for i in range(n_windows)
    ]
    if not windows:
        return np.empty((0, N_MELS, WINDOW_FRAMES), dtype=np.float32)
    return np.stack(windows)


def _load_one(args):
    song_id, path, offset, duration = args
    try:
        return song_id, audio_to_windows(path, offset, duration)
    except Exception as error:
        return song_id, error


def read_annotations(patterns):
    paths = []
    for pattern in patterns:
        paths.extend(sorted(glob.glob(pattern)))
    if not paths:
        raise SystemExit(f"No annotation files matched: {patterns}")

    frames = []
    for path in paths:
        frame = pd.read_csv(path, skipinitialspace=True)
        frame.columns = [column.strip() for column in frame.columns]
        frames.append(frame)
    table = pd.concat(frames, ignore_index=True)

    needed = ["song_id", "valence_mean", "arousal_mean"]
    missing = [column for column in needed if column not in table.columns]
    if missing:
        raise SystemExit(
            f"Annotation columns {missing} not found. Columns present: "
            f"{list(table.columns)}"
        )
    table = table[needed].dropna().drop_duplicates("song_id")
    table["song_id"] = table["song_id"].astype(int)
    return table


def find_audio(audio_dir, song_id):
    for extension in AUDIO_EXTENSIONS:
        path = os.path.join(audio_dir, f"{song_id}{extension}")
        if os.path.exists(path):
            return path
    return None


def split_songs(song_ids, labels, train_frac, val_frac, seed):

    from sklearn.model_selection import train_test_split

    quadrant = (labels[:, 0] >= 0.5).astype(int) * 2 + (labels[:, 1] >= 0.5).astype(int)
    holdout_frac = 1.0 - train_frac
    test_share_of_holdout = (1.0 - train_frac - val_frac) / holdout_frac

    def do_split(stratify):
        train_ids, holdout_ids, _, holdout_q = train_test_split(
            song_ids, quadrant, test_size=holdout_frac, random_state=seed,
            stratify=quadrant if stratify else None,
        )
        validation_ids, test_ids = train_test_split(
            holdout_ids, test_size=test_share_of_holdout, random_state=seed,
            stratify=holdout_q if stratify else None,
        )
        return train_ids, validation_ids, test_ids

    try:
        return do_split(stratify=True)
    except ValueError:
        print("Warning: a quadrant has too few songs to stratify; using a random split.")
        return do_split(stratify=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--audio-dir", required=True, help="folder with DEAM audio files named <song_id>.mp3")
    parser.add_argument("--annotations", required=True, nargs="+",
                        help="song-level annotation CSV path(s) or glob(s)")
    parser.add_argument("--output", default="deam_dataset.pt")
    parser.add_argument("--splits-csv", default="splits.csv",
                        help="also write song_id,split here so everyone can share the split")
    parser.add_argument("--scale-min", type=float, default=1.0, help="lowest possible raw rating")
    parser.add_argument("--scale-max", type=float, default=9.0, help="highest possible raw rating")
    parser.add_argument("--train-frac", type=float, default=0.70)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--max-windows", type=int, default=10, help="max windows kept per song")
    parser.add_argument("--offset", type=float, default=CLIP_OFFSET_SEC, help="start second of the clip")
    parser.add_argument("--duration", type=float, default=CLIP_DURATION_SEC, help="seconds of audio per song")
    parser.add_argument("--limit", type=int, default=None, help="only use the first N songs (quick test)")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    if not 0 < args.train_frac < 1 or args.train_frac + args.val_frac >= 1:
        raise SystemExit("Need train_frac + val_frac < 1 so a test split remains.")

    table = read_annotations(args.annotations)
    print(f"Annotation rows: {len(table)}")
    print(f"Raw valence range: {table.valence_mean.min():.2f} to {table.valence_mean.max():.2f}")
    print(f"Raw arousal range: {table.arousal_mean.min():.2f} to {table.arousal_mean.max():.2f}")
    low, high = args.scale_min, args.scale_max
    raw = table[["valence_mean", "arousal_mean"]].to_numpy()
    if raw.min() < low or raw.max() > high:
        print(f"Warning: ratings fall outside [{low}, {high}]. Check --scale-min/--scale-max.")

    jobs, missing = [], []
    for song_id in table.song_id:
        path = find_audio(args.audio_dir, song_id)
        if path is None:
            missing.append(song_id)
        else:
            jobs.append((song_id, path, args.offset, args.duration))
    if args.limit:
        jobs = jobs[:args.limit]
    print(f"Songs with audio: {len(jobs)}  (annotated but no audio file: {len(missing)})")
    if not jobs:
        raise SystemExit(f"No audio files found in {args.audio_dir}")

    label_by_song = {
        int(row.song_id): (row.valence_mean, row.arousal_mean)
        for row in table.itertuples()
    }
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as pool:
            results = list(pool.map(_load_one, jobs, chunksize=8))
    else:
        results = [_load_one(job) for job in jobs]

    song_windows, failed = {}, []
    for song_id, outcome in results:
        if isinstance(outcome, Exception) or len(outcome) == 0:
            failed.append((song_id, outcome))
        else:
            song_windows[song_id] = outcome[:args.max_windows]
    if failed:
        print(f"Skipped {len(failed)} unreadable/too-short songs, e.g. {failed[:3]}")
    if not song_windows:
        raise SystemExit("No songs could be loaded. Is soundfile/ffmpeg able to read the audio?")

    kept_ids = np.array(sorted(song_windows))
    kept_labels = np.array([label_by_song[int(s)] for s in kept_ids], dtype=np.float32)
    kept_labels = np.clip((kept_labels - low) / (high - low), 0.0, 1.0)

    train_ids, val_ids, test_ids = split_songs(
        kept_ids, kept_labels, args.train_frac, args.val_frac, args.seed
    )
    split_of = {int(s): "train" for s in train_ids}
    split_of.update({int(s): "validation" for s in val_ids})
    split_of.update({int(s): "test" for s in test_ids})

    label_of = {int(s): kept_labels[i] for i, s in enumerate(kept_ids)}
    spectrograms, labels, window_song_ids = [], [], []
    for song_id in kept_ids:
        windows = song_windows[int(song_id)]
        spectrograms.append(windows)
        labels.extend([label_of[int(song_id)]] * len(windows))
        window_song_ids.extend([int(song_id)] * len(windows))
    spectrograms = np.concatenate(spectrograms)
    labels = np.stack(labels).astype(np.float32)
    window_song_ids = np.array(window_song_ids, dtype=np.int64)
    window_split = np.array([split_of[int(s)] for s in window_song_ids])

    train_mask = window_split == "train"
    norm_mean = float(spectrograms[train_mask].mean())
    norm_std = float(spectrograms[train_mask].std() + 1e-8)
    spectrograms = (spectrograms - norm_mean) / norm_std

    dataset = {
        "spectrograms": torch.from_numpy(spectrograms).unsqueeze(1).contiguous(),
        "labels": torch.from_numpy(labels),
        "train_indices": torch.from_numpy(np.where(window_split == "train")[0]).long(),
        "validation_indices": torch.from_numpy(np.where(window_split == "validation")[0]).long(),
        "test_indices": torch.from_numpy(np.where(window_split == "test")[0]).long(),
        "song_ids": torch.from_numpy(window_song_ids),
        "norm_mean": norm_mean,
        "norm_std": norm_std,
    }
    torch.save(dataset, args.output)

    pd.DataFrame({"song_id": kept_ids, "split": [split_of[int(s)] for s in kept_ids]}) \
        .to_csv(args.splits_csv, index=False)

    print(f"\nSaved {args.output}")
    print(f"Spectrograms: {tuple(dataset['spectrograms'].shape)}  labels: {tuple(dataset['labels'].shape)}")
    for name, ids in (("train", train_ids), ("validation", val_ids), ("test", test_ids)):
        n_windows = int((window_split == name).sum())
        print(f"{name:>10}: {len(ids):4d} songs, {n_windows:5d} windows")
    print(f"Label means (valence, arousal): {labels.mean(0).round(3).tolist()}")
    print(f"Normalization: mean={norm_mean:.3f} std={norm_std:.3f}")
    print(f"Saved song split to {args.splits_csv}")


if __name__ == "__main__":
    main()