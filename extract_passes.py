#!/usr/bin/env python3
"""
extract_passes.py — Slice long AudioMoth recordings into triggered-style pass clips.

Scans the 20–80 kHz band for bat signal energy, cuts wherever silence exceeds
the gap threshold, and writes short clips named in triggered AudioMoth format
(YYYYMMDD_HHMMSSt.WAV). Designed to pre-process archived full-spectrum data
before running it through the main analysis pipeline.

Algorithm:
  1. Read WAV (any AudioMoth sample rate)
  2. Compute short-time energy per frame in the 20–80 kHz band (spectrogram)
  3. Noise floor  = 10th percentile of per-frame band energy
  4. Active frame = energy > noise_floor + THRESHOLD_DB  (default +15 dB)
  5. Merge active regions where the gap between them < GAP_S (default 3 s)
  6. Add PAD_S padding (default 0.5 s) on each side
  7. Write each segment: {YYYYMMDD_HHMMSSt.WAV}  → passes/ next to source

Usage:
    python extract_passes.py                        # drag-and-drop prompt
    python extract_passes.py /path/to/folder        # all WAVs in that folder
    python extract_passes.py a.WAV b.WAV            # explicit files

Options (all have defaults, tune if over/under-detecting):
    --out DIR         Output folder (default: passes/ alongside each source file)
    --gap SECS        Silence gap before cutting  (default: 3.0)
    --pad SECS        Padding around each clip     (default: 0.5)
    --threshold DB    dB above noise floor         (default: 15.0)
    --band-low  KHZ   Lower detection edge kHz     (default: 20.0)
    --band-high KHZ   Upper detection edge kHz     (default: 80.0)
"""

import argparse
import re
import shlex
import sys
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.io import wavfile as _wf
from scipy.signal import spectrogram as _spectrogram

# ── Defaults ──────────────────────────────────────────────────────────────────

_GAP_S            = 3.0    # cut when silence exceeds this many seconds
_PAD_S            = 0.5    # padding added before and after each extracted segment
_THRESH_DB        = 25.0   # dB above the estimated noise floor → frame is "active"
_NOISE_PERCENTILE = 30     # percentile used to estimate the noise floor
                           # (30th rather than 10th so background noise/wind doesn't
                           # drag the floor down and let everything appear "active")
_BAND_LO_KHZ      = 20.0  # lower edge of bat detection band
_BAND_HI_KHZ      = 80.0  # upper edge of bat detection band
_MIN_DUR_S        = 0.2   # discard segments shorter than this (likely noise spikes)
_NPERSEG          = 512   # FFT window size — 512 samples ≈ 2.7 ms at 192 kHz


# ── Datetime parsing ──────────────────────────────────────────────────────────

def _parse_datetime(wav_path: Path) -> datetime:
    """Extract recording start time from the AudioMoth filename (YYYYMMDD_HHMMSS)."""
    m = re.search(r"(\d{8})_(\d{6})", wav_path.stem)
    if m:
        try:
            return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
        except ValueError:
            pass
    return datetime.fromtimestamp(wav_path.stat().st_mtime)


# ── Core detection ────────────────────────────────────────────────────────────

def find_segments(
    audio: np.ndarray,
    sr: int,
    band_low_hz: float,
    band_high_hz: float,
    gap_s: float,
    pad_s: float,
    threshold_db: float,
    min_dur_s: float,
    noise_percentile: int = _NOISE_PERCENTILE,
) -> list[tuple[float, float]]:
    """
    Return (start_s, end_s) pairs for active bat signal regions.

    Uses short-time energy in the specified frequency band.  The noise floor is
    estimated as the 10th percentile of per-frame energies so the threshold
    adapts to each recording's background level automatically.
    """
    total_s = len(audio) / sr

    # Short-time energy spectrogram (no overlap — resolution is fine for 3 s gaps)
    freqs, times, Sxx = _spectrogram(
        audio, fs=sr, nperseg=_NPERSEG, noverlap=0,
        window="hann", scaling="density",
    )
    if len(times) == 0:
        return []

    # Mean power per frame across the bat band
    band_mask = (freqs >= band_low_hz) & (freqs <= band_high_hz)
    if not np.any(band_mask):
        return []
    band_power_db = 10.0 * np.log10(
        np.maximum(Sxx[band_mask, :].mean(axis=0), 1e-20)
    )

    # Adaptive threshold: N dB above the estimated noise floor.
    # Using the 30th percentile rather than 10th so that wind / electronic
    # background noise in the ultrasonic band doesn't pull the floor too low
    # and make the whole recording appear "active".
    noise_floor = float(np.percentile(band_power_db, noise_percentile))
    threshold   = noise_floor + threshold_db
    active      = band_power_db > threshold

    if not np.any(active):
        return []

    # Find contiguous active runs via edge detection
    padded = np.concatenate([[False], active, [False]])
    diff   = np.diff(padded.astype(np.int8))
    starts = np.where(diff > 0)[0]   # frame index where a True run begins
    ends   = np.where(diff < 0)[0]   # frame index where a True run ends (exclusive)

    # Frame duration in seconds
    frame_s   = float(times[1] - times[0]) if len(times) > 1 else _NPERSEG / sr
    gap_frames = gap_s / frame_s

    # Merge runs whose gap is smaller than the cut threshold
    merged: list[list[int]] = [[int(starts[0]), int(ends[0])]]
    for s, e in zip(starts[1:], ends[1:]):
        if int(s) - merged[-1][1] <= gap_frames:
            merged[-1][1] = int(e)
        else:
            merged.append([int(s), int(e)])

    # Convert frame indices → padded time ranges, filter out very short segments
    n_times = len(times)
    result: list[tuple[float, float]] = []
    for s, e in merged:
        t_start = max(0.0, float(times[s])                    - pad_s)
        t_end   = min(total_s, float(times[min(e - 1, n_times - 1)]) + pad_s)
        if t_end - t_start >= min_dur_s:
            result.append((t_start, t_end))

    return result


# ── Per-file processing ───────────────────────────────────────────────────────

def process_file(
    wav_path: Path,
    out_dir: Path,
    gap_s:            float = _GAP_S,
    pad_s:            float = _PAD_S,
    threshold_db:     float = _THRESH_DB,
    noise_percentile: int   = _NOISE_PERCENTILE,
    band_low_khz:     float = _BAND_LO_KHZ,
    band_high_khz:    float = _BAND_HI_KHZ,
) -> int:
    """
    Slice one WAV file into triggered-style clips.
    Returns the number of clips written.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sr, raw = _wf.read(str(wav_path))

    audio    = raw.astype(np.float32) / 32768.0
    dt_start = _parse_datetime(wav_path)

    segments = find_segments(
        audio, sr,
        band_low_hz      = band_low_khz  * 1000.0,
        band_high_hz     = band_high_khz * 1000.0,
        gap_s            = gap_s,
        pad_s            = pad_s,
        threshold_db     = threshold_db,
        min_dur_s        = _MIN_DUR_S,
        noise_percentile = noise_percentile,
    )

    out_dir.mkdir(parents=True, exist_ok=True)

    for t_start, t_end in segments:
        s_start = int(t_start * sr)
        s_end   = min(int(t_end * sr), len(audio))
        seg     = audio[s_start:s_end]

        clip_dt  = dt_start + timedelta(seconds=t_start)
        out_name = clip_dt.strftime("%Y%m%d_%H%M%S") + "T.WAV"
        sf.write(str(out_dir / out_name), seg, sr, subtype="PCM_16")

    return len(segments)


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Slice long AudioMoth WAVs into triggered-style pass clips.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--gap",               type=float, default=_GAP_S,            metavar="SECS", help="Silence gap before cutting")
    parser.add_argument("--pad",               type=float, default=_PAD_S,            metavar="SECS", help="Padding around each clip")
    parser.add_argument("--threshold",         type=float, default=_THRESH_DB,        metavar="DB",   help="dB above noise floor to call a frame active")
    parser.add_argument("--noise-percentile",  type=int,   default=_NOISE_PERCENTILE, metavar="PCT",  help="Percentile used to estimate the noise floor (lower = more sensitive)")
    parser.add_argument("--band-low",          type=float, default=_BAND_LO_KHZ,      metavar="KHZ",  help="Lower detection band edge")
    parser.add_argument("--band-high",         type=float, default=_BAND_HI_KHZ,      metavar="KHZ",  help="Upper detection band edge")
    args = parser.parse_args()

    # ── Prompt for source folder ──────────────────────────────────────────────
    print("\nDrag the folder of WAV files into this window, then press Enter:\n")
    try:
        raw = input("  → ").strip()
    except (EOFError, KeyboardInterrupt):
        sys.exit(0)

    if not raw:
        sys.exit("No folder provided.")
    try:
        raw = shlex.split(raw)[0]
    except ValueError:
        raw = raw.strip("'\"")

    source = Path(raw)
    if not source.is_dir():
        sys.exit(f"Not a folder: {source}")

    wav_files = sorted(f for f in source.iterdir() if f.suffix.upper() == ".WAV")
    if not wav_files:
        sys.exit(f"No WAV files found in {source}")

    out_dir = source / "passes"

    print(f"\n  {len(wav_files)} file(s) in {source.name}/")
    print(f"  Output → {out_dir}/")
    print(f"  band: {args.band_low}–{args.band_high} kHz  |  "
          f"gap: {args.gap} s  |  pad: {args.pad} s  |  "
          f"threshold: +{args.threshold} dB  |  "
          f"noise floor: {args.noise_percentile}th percentile\n")

    total = 0
    for wav in wav_files:
        print(f"  {wav.name}", end="  ", flush=True)
        try:
            n = process_file(
                wav, out_dir,
                gap_s             = args.gap,
                pad_s             = args.pad,
                threshold_db      = args.threshold,
                noise_percentile  = args.noise_percentile,
                band_low_khz      = args.band_low,
                band_high_khz     = args.band_high,
            )
            total += n
            print(f"→ {n} clip(s)" if n else "→ no activity detected")
        except Exception as exc:
            print(f"ERROR: {exc}")

    print(f"\n  Done — {total} clip(s) written to {out_dir}/")


if __name__ == "__main__":
    main()
