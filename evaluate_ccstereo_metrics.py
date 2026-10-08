"""Evaluate saved binaural WAVs with CCStereo's published test metrics.

The formulas follow SonyResearch/CCStereo's util/eval.py and
src/training/ccstereo_trainer.py.  Each clip is peak-normalized independently,
as in the existing DenseSSL evaluation (--normalization True) and CCStereo's
test-time get_results path.  Scores are averaged over clips, not frames.

Example:
    python evaluate_ccstereo_metrics.py \
      --model Ours=/path/to/ours/outputs \
      --model CCStereo=/path/to/ccstereo/test_outputs \
      --output-dir /path/to/report
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics

import librosa
import numpy as np
from scipy.signal import hilbert
import torch


SAMPLE_RATE = 16_000
FFT_SIZE = 512
HOP_LENGTH = 160
WIN_LENGTH = 400
METRICS = ("STFT", "ENV", "WAV", "Mag", "Phs", "SNR")


def load_audio(path: Path) -> np.ndarray:
    audio, sample_rate = librosa.load(str(path), sr=SAMPLE_RATE, mono=False)
    if sample_rate != SAMPLE_RATE or audio.ndim != 2 or audio.shape[0] != 2:
        raise ValueError(f"Expected 16-kHz stereo audio: {path}")
    if not np.isfinite(audio).all() or not np.any(audio):
        raise ValueError(f"Empty or non-finite audio: {path}")
    # Matches DenseSSL evaluate.py --normalization True and CCStereo's
    # normalize() before its in-memory metric calculation.
    return audio / max(1e-20, float(np.max(np.abs(audio))))


def phase_distance(predicted: np.ndarray, target: np.ndarray) -> float:
    """CCStereo PhaseLoss per channel, with its 0.2 energy threshold."""
    window = torch.hann_window(WIN_LENGTH)
    distances = []
    for channel in range(2):
        pred_spec = torch.stft(
            torch.from_numpy(predicted[channel]),
            n_fft=FFT_SIZE, hop_length=HOP_LENGTH, win_length=WIN_LENGTH,
            window=window, center=True, pad_mode="reflect", return_complex=True,
        )
        gt_spec = torch.stft(
            torch.from_numpy(target[channel]),
            n_fft=FFT_SIZE, hop_length=HOP_LENGTH, win_length=WIN_LENGTH,
            window=window, center=True, pad_mode="reflect", return_complex=True,
        )
        # Official PhaseLoss uses abs(real) + abs(imag), rather than |STFT|.
        gt_energy = gt_spec.real.abs() + gt_spec.imag.abs()
        pred_energy = pred_spec.real.abs() + pred_spec.imag.abs()
        threshold = 0.2 * gt_energy.mean()
        mask = (gt_energy > threshold) & (pred_energy > threshold)
        if not mask.any():
            raise ValueError("No STFT bins passed CCStereo's phase threshold")
        angle_delta = (pred_spec.angle()[mask] - gt_spec.angle()[mask]).abs()
        distances.append(float(torch.minimum(angle_delta, 2 * math.pi - angle_delta).mean()))
    return sum(distances)


def evaluate_pair(predicted: np.ndarray, target: np.ndarray) -> dict[str, float]:
    if predicted.shape != target.shape:
        raise ValueError(f"Prediction/GT lengths differ: {predicted.shape}, {target.shape}")

    pred_spec = [librosa.stft(np.asfortranarray(channel), n_fft=FFT_SIZE,
                             hop_length=HOP_LENGTH, win_length=WIN_LENGTH,
                             center=True) for channel in predicted]
    gt_spec = [librosa.stft(np.asfortranarray(channel), n_fft=FFT_SIZE,
                           hop_length=HOP_LENGTH, win_length=WIN_LENGTH,
                           center=True) for channel in target]

    # In CCStereo, Mag = sum(mean(abs(predicted complex STFT - GT)**2)) over
    # channels.  STFT separately averages real/imag, hence Mag = 2 * STFT.
    mag = sum(float(np.mean(np.abs(p - g) ** 2)) for p, g in zip(pred_spec, gt_spec))
    env = sum(float(np.sqrt(np.mean((np.abs(hilbert(p)) - np.abs(hilbert(g))) ** 2)))
              for p, g in zip(predicted, target))
    wav = 1_000 * sum(float(np.mean((p - g) ** 2))
                      for p, g in zip(predicted, target))
    mse = float(np.mean((predicted - target) ** 2))
    snr = 10 * math.log10((float(np.mean(target ** 2)) + 1e-4) / (mse + 1e-4))
    return {"STFT": mag / 2, "ENV": env, "WAV": wav, "Mag": mag,
            "Phs": phase_distance(predicted, target), "SNR": snr}


def clip_ids(root: Path) -> list[str]:
    if not root.is_dir():
        raise FileNotFoundError(root)
    ids = sorted(path.name for path in root.iterdir() if path.is_dir())
    if not ids:
        raise ValueError(f"No clip directories found under {root}")
    for clip_id in ids:
        for filename in ("predicted_binaural.wav", "input_binaural.wav"):
            if not (root / clip_id / filename).is_file():
                raise FileNotFoundError(root / clip_id / filename)
    return ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", required=True, metavar="NAME=PATH",
                        help="Repeat for each model to compare")
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument("--common-gt", metavar="MODEL_NAME",
                           help="Score every model against this model's GT WAVs")
    reference.add_argument("--common-gt-dir", type=Path,
                           help="Score every model against ID.wav files in this source directory")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    models: dict[str, Path] = {}
    for item in args.model:
        name, separator, path = item.partition("=")
        if not separator or not name or not path or name in models:
            parser.error(f"Invalid --model value: {item!r}")
        models[name] = Path(path).expanduser().resolve()
    if args.common_gt and args.common_gt not in models:
        parser.error("--common-gt must name one of the --model entries")
    if args.common_gt_dir:
        args.common_gt_dir = args.common_gt_dir.expanduser().resolve()
        if not args.common_gt_dir.is_dir():
            parser.error(f"Missing --common-gt-dir: {args.common_gt_dir}")

    reference_ids = None
    per_clip = []
    gt_differences = []
    reference_gt = {}
    for name, root in models.items():
        ids = clip_ids(root)
        if reference_ids is None:
            reference_ids = ids
        elif ids != reference_ids:
            raise ValueError(f"Clip IDs for {name} differ from the first model")
        for index, clip_id in enumerate(ids, start=1):
            clip_dir = root / clip_id
            predicted = load_audio(clip_dir / "predicted_binaural.wav")
            native_target = load_audio(clip_dir / "input_binaural.wav")
            if args.common_gt_dir:
                target = load_audio(args.common_gt_dir / f"{clip_id}.wav")
            elif args.common_gt:
                target = load_audio(models[args.common_gt] / clip_id / "input_binaural.wav")
            else:
                target = native_target
            if clip_id in reference_gt:
                if native_target.shape != reference_gt[clip_id].shape:
                    raise ValueError(f"GT lengths differ for {clip_id}")
                gt_differences.append(float(np.sqrt(np.mean((native_target - reference_gt[clip_id]) ** 2))))
            else:
                reference_gt[clip_id] = native_target
            per_clip.append({"model": name, "clip_id": clip_id,
                             **evaluate_pair(predicted, target)})
            if index % 20 == 0 or index == len(ids):
                print(f"{name}: {index}/{len(ids)} clips", flush=True)

    summary = {}
    for name, root in models.items():
        rows = [row for row in per_clip if row["model"] == name]
        summary[name] = {
            "results_root": str(root), "clips": len(rows),
            "metrics": {
                metric: {
                    "mean": statistics.mean(row[metric] for row in rows),
                    "sample_std": statistics.stdev(row[metric] for row in rows) if len(rows) > 1 else None,
                }
                for metric in METRICS
            },
        }

    report = {
        "protocol": {
            "sample_rate_hz": SAMPLE_RATE, "n_fft": FFT_SIZE,
            "hop_length": HOP_LENGTH, "win_length": WIN_LENGTH,
            "audio_normalization": "independent peak normalization per WAV",
            "aggregation": "arithmetic mean over complete clips",
            "ground_truth": (f"shared raw WAVs from {args.common_gt_dir}"
                             if args.common_gt_dir else
                             f"shared from {args.common_gt}" if args.common_gt else
                             "each model's saved GT"),
            "directions": "lower is better except SNR",
            "reference": "https://github.com/SonyResearch/CCStereo/blob/main/util/eval.py",
        },
        "max_normalized_gt_rms_difference": max(gt_differences, default=0),
        "models": summary,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "ccstereo_metrics_per_clip.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("model", "clip_id", *METRICS))
        writer.writeheader()
        writer.writerows(per_clip)
    (args.output_dir / "ccstereo_metrics_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name, info in summary.items():
        print(name, " ".join(f"{metric}={info['metrics'][metric]['mean']:.6f}" for metric in METRICS))
    print(f"Maximum normalized GT RMS difference: {report['max_normalized_gt_rms_difference']:.8f}")
    print(f"Saved: {args.output_dir}")


if __name__ == "__main__":
    main()
