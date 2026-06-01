#!/usr/bin/env python3
"""
enrich_acoustics.py — Append FM slope, call shape, SNR, and amplitude to existing Excel data.

Re-runs the NABat spectrogram (STFT only — no TF model) on each WAV clip
referenced in the Pulse - Accepted sheet, matches each detection window back to
its row by detection time, then writes new acoustic columns in place.

New columns written to Pulse - Accepted:
  Sweep Rate (kHz/ms)  — linear regression slope over the full pulse frequency track
  FM Slope (kHz/ms)    — slope of the post-elbow FM tail (= Sweep Rate when no elbow)
  Call Shape           — CF / FM / CF-FM
  SNR                  — signal-to-noise ratio from the NABat window detector
  Amplitude (dB)       — peak amplitude in dB from the NABat window detector

Idempotent: rows that already have a non-empty Sweep Rate are skipped.

Usage:
    python enrich_acoustics.py
    python enrich_acoustics.py --excel /path/to/Bat_Data_v1.xlsx
    python enrich_acoustics.py --reprocess   # re-run even rows that already have data
"""

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn
from rich.table import Table
from rich import box as rich_box

from bat_config import NABAT_ML_PATH, ACCEPTED_SR

if not Path(NABAT_ML_PATH).is_dir():
    sys.exit(
        f"NABat ML repo not found at {NABAT_ML_PATH}\n"
        "Clone it or set NABAT_ML_PATH in bat_config.py"
    )
sys.path.insert(0, NABAT_ML_PATH)

warnings.filterwarnings("ignore", category=UserWarning)

console = Console()

# ── Constants (match bat_classifier.py) ──────────────────────────────────────

_HOP_MS     = 0.25   # ms per STFT time bin  (root_size/4 / sr * 1000 = 0.25 for all SRs)
_FREQ_RES   = 1.0    # kHz per STFT freq bin (sr / root_size / 1000 = 1.0 for all SRs)
_MATCH_TOL  = 0.002  # seconds — tolerance when matching re-detected windows to Excel rows

EXCEL_FILENAME = "Bat_Data_v1.xlsx"
PULSE_SHEET    = "Pulse - Accepted"
CONFIG_DIR     = Path(__file__).parent / "config"
SETTINGS_FILE  = CONFIG_DIR / "settings.json"

# New columns to add — (header label, dict key, number format)
NEW_COLS: list[tuple[str, str, str | None]] = [
    ("Sweep Rate (kHz/ms)", "sweep_rate_khz_ms", "0.000"),
    ("FM Slope (kHz/ms)",   "fm_slope_khz_ms",   "0.000"),
    ("Call Shape",          "call_shape",         None),
    ("SNR",                 "snr",                "0.0"),
    ("Amplitude (dB)",      "amplitude_db",       "0.0"),
]

_HDR_FILL = PatternFill("solid", fgColor="1A3A5C")
_HDR_FONT = Font(bold=True, color="FFFFFF", size=10)


# ── Slope / shape computation ─────────────────────────────────────────────────

def _compute_slope_metrics(window: np.ndarray) -> dict:
    """
    Derive FM slope, call shape, sweep rate from a denoised NABat STFT window.
    Returns an empty dict if no valid pulse is found in the window.
    """
    col_max  = window.max(axis=0)
    peak_bin = int(np.argmax(col_max))
    peak_val = float(col_max[peak_bin])
    if peak_val <= 0:
        return {}

    # Pulse extent at -20 dB below peak (mirrors bat_classifier._analyze_pulse_window)
    thresh = max(0.0, peak_val - 20.0)
    left, right = peak_bin, peak_bin
    while left > 0 and col_max[left - 1] >= thresh:
        left -= 1
    while right < len(col_max) - 1 and col_max[right + 1] >= thresh:
        right += 1

    dur_ms = (right - left + 1) * _HOP_MS
    if not 0.5 <= dur_ms <= 50.0:
        return {}

    pulse_slice = window[:, left : right + 1]
    freq_track  = np.array(
        [float(np.argmax(pulse_slice[:, t])) * _FREQ_RES
         for t in range(pulse_slice.shape[1])]
    )

    if len(freq_track) < 2:
        return {}

    times = np.arange(len(freq_track)) * _HOP_MS

    # Full-pulse linear regression slope (kHz/ms; negative = sweeping down)
    slope_full = float(np.polyfit(times, freq_track, 1)[0])

    # Elbow detection — find bin of maximum second-derivative curvature
    elbow_bin = None
    if len(freq_track) >= 5:
        try:
            from scipy.ndimage import uniform_filter1d
            sm  = uniform_filter1d(freq_track, size=3)
            d2  = np.abs(np.diff(sm, n=2))
            idx = int(np.argmax(d2)) + 1
            if d2[idx - 1] > 1.0:   # only accept inflections >1 kHz/bin²
                elbow_bin = idx
        except Exception:
            pass

    # Post-elbow FM tail slope
    if elbow_bin is not None and elbow_bin < len(freq_track) - 2:
        fm_t = times[elbow_bin:]
        fm_f = freq_track[elbow_bin:]
        slope_fm = float(np.polyfit(fm_t, fm_f, 1)[0]) if len(fm_t) >= 2 else slope_full
    else:
        slope_fm = slope_full

    # Call shape classification
    bw = float(freq_track.max() - freq_track.min())
    if bw < 5.0:
        shape = "CF"
    elif elbow_bin is not None and abs(slope_fm) > abs(slope_full) * 1.5:
        shape = "CF-FM"
    else:
        shape = "FM"

    return {
        "sweep_rate_khz_ms": round(abs(slope_full), 3),
        "fm_slope_khz_ms":   round(abs(slope_fm),   3),
        "call_shape":        shape,
    }


# ── WAV scanning ──────────────────────────────────────────────────────────────

def _build_wav_index(import_root: Path) -> dict[str, Path]:
    """Walk import_root and return {filename_lower: Path} for every WAV found."""
    idx = {}
    for p in import_root.rglob("*.WAV"):
        idx[p.name.lower()] = p
    for p in import_root.rglob("*.wav"):
        idx[p.name.lower()] = p
    return idx


# ── Per-file enrichment ───────────────────────────────────────────────────────

def _enrich_file(
    wav_path: Path,
    target_times: list[float],
) -> dict[float, dict]:
    """
    Run NABat spectrogram on wav_path and return a mapping of
    {detection_time_s: metrics_dict} for windows that match target_times.
    """
    from spectrogram.spectrogram_v2 import Spectrogram

    spec = Spectrogram()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data = spec.process_file(str(wav_path))

    if data is None or not data.metadata:
        return {}

    results: dict[float, dict] = {}
    for m in data.metadata:
        det_s = round(m.offset / 1000.0, 4)
        # Match to any target time within tolerance
        matched = next(
            (t for t in target_times if abs(t - det_s) <= _MATCH_TOL),
            None
        )
        if matched is None:
            continue
        metrics = _compute_slope_metrics(m.window)
        metrics["snr"]          = round(float(m.snr), 1)
        metrics["amplitude_db"] = round(float(m.amplitude), 1)
        results[matched] = metrics

    return results


# ── Excel read / write ────────────────────────────────────────────────────────

def _get_col_index(ws, header: str) -> int | None:
    """Return 1-based column index for header in row 1, or None if absent."""
    for cell in ws[1]:
        if cell.value == header:
            return cell.column
    return None


def _ensure_new_cols(ws) -> dict[str, int]:
    """
    Add any missing new-column headers to the sheet and return
    {dict_key: col_index} for all new columns.
    """
    last_col = ws.max_column
    col_map  = {}
    for label, key, _ in NEW_COLS:
        idx = _get_col_index(ws, label)
        if idx is None:
            last_col += 1
            idx = last_col
            cell = ws.cell(row=1, column=idx, value=label)
            cell.fill = _HDR_FILL
            cell.font = _HDR_FONT
        col_map[key] = idx
    return col_map


def _apply_number_format(ws, col_idx: int, fmt: str | None) -> None:
    if fmt is None:
        return
    for row in ws.iter_rows(min_row=2, min_col=col_idx, max_col=col_idx):
        for cell in row:
            if cell.value is not None:
                cell.number_format = fmt


# ── Settings / paths ──────────────────────────────────────────────────────────

def _load_settings() -> dict:
    if SETTINGS_FILE.exists():
        with open(SETTINGS_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _resolve_paths(args) -> tuple[Path, Path]:
    if args.excel:
        excel_path = Path(args.excel)
        import_root = excel_path.parent
    else:
        settings    = _load_settings()
        import_root = Path(settings.get("import_root", "."))
        excel_path  = import_root / EXCEL_FILENAME

    if not excel_path.exists():
        sys.exit(f"Excel not found: {excel_path}")
    if not import_root.is_dir():
        sys.exit(f"Import root not found: {import_root}")

    return excel_path, import_root


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Enrich Pulse - Accepted sheet with FM slope, call shape, SNR, amplitude",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--excel",      metavar="PATH",
                        help="Path to Bat_Data_v1.xlsx (default: reads import_root from settings.json)")
    parser.add_argument("--reprocess",  action="store_true",
                        help="Re-compute and overwrite rows that already have Sweep Rate data")
    args = parser.parse_args()

    console.rule("[bold]Bat Analysis — Acoustic Enrichment[/bold]")

    excel_path, import_root = _resolve_paths(args)
    console.print(f"  Excel:       [cyan]{excel_path}[/cyan]")
    console.print(f"  Import root: [cyan]{import_root}[/cyan]\n")

    # ── Load workbook ─────────────────────────────────────────────────────────
    wb = load_workbook(str(excel_path))
    if PULSE_SHEET not in wb.sheetnames:
        sys.exit(f"Sheet '{PULSE_SHEET}' not found in workbook.")
    ws = wb[PULSE_SHEET]

    col_map = _ensure_new_cols(ws)

    # ── Read existing rows into a list of {col_header: cell} dicts ───────────
    headers = {cell.value: cell.column for cell in ws[1] if cell.value}

    fn_col   = headers.get("Filename")
    time_col = headers.get("Time in File (s)")
    sweep_col = col_map.get("sweep_rate_khz_ms")

    if fn_col is None or time_col is None:
        sys.exit("Required columns 'Filename' / 'Time in File (s)' not found in sheet.")

    # Build: {filename_lower: [(row_number, detection_time_s), ...]}
    file_rows: dict[str, list[tuple[int, float]]] = {}
    n_skip = 0
    for row in ws.iter_rows(min_row=2):
        fn_cell   = row[fn_col - 1]
        time_cell = row[time_col - 1]
        if fn_cell.value is None:
            continue
        if not args.reprocess and sweep_col:
            already = row[sweep_col - 1].value
            if already not in (None, ""):
                n_skip += 1
                continue
        key = str(fn_cell.value).strip().lower()
        try:
            t = float(time_cell.value)
        except (TypeError, ValueError):
            continue
        file_rows.setdefault(key, []).append((fn_cell.row, t))

    n_files = len(file_rows)
    n_rows  = sum(len(v) for v in file_rows.values())

    if n_skip:
        console.print(f"  [dim]{n_skip} rows already enriched — skipping (use --reprocess to override)[/dim]")
    if not n_rows:
        console.print("  [green]Nothing to do.[/green]")
        return
    console.print(f"  {n_files} WAV file(s)  |  {n_rows} pulse(s) to enrich\n")

    # ── Index WAVs ────────────────────────────────────────────────────────────
    console.print("  Scanning import root for WAV files…")
    wav_index = _build_wav_index(import_root)
    console.print(f"  Found {len(wav_index)} WAV file(s)\n")

    # ── Process each file ─────────────────────────────────────────────────────
    n_matched  = 0
    n_unmatched = 0
    n_missing  = 0
    failed: list[str] = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Processing…", total=n_files)

        for fn_lower, rows in file_rows.items():
            progress.update(task, description=fn_lower[:50])

            wav_path = wav_index.get(fn_lower)
            if wav_path is None:
                n_missing += len(rows)
                failed.append(fn_lower)
                progress.advance(task)
                continue

            target_times = [t for _, t in rows]
            try:
                metrics_by_time = _enrich_file(wav_path, target_times)
            except Exception as exc:
                console.print(f"  [red]Error processing {fn_lower}: {exc}[/red]")
                n_missing += len(rows)
                progress.advance(task)
                continue

            for row_num, det_s in rows:
                metrics = metrics_by_time.get(det_s)
                if metrics is None:
                    # Try nearest match within tolerance (floating-point stored precision)
                    best = min(metrics_by_time.keys(), key=lambda t: abs(t - det_s), default=None)
                    if best is not None and abs(best - det_s) <= _MATCH_TOL:
                        metrics = metrics_by_time[best]

                if metrics is None:
                    n_unmatched += 1
                    continue

                n_matched += 1
                for label, key, fmt in NEW_COLS:
                    cidx = col_map[key]
                    cell = ws.cell(row=row_num, column=cidx)
                    cell.value = metrics.get(key)
                    if fmt:
                        cell.number_format = fmt

            progress.advance(task)

    # ── Save ─────────────────────────────────────────────────────────────────
    console.print()
    with console.status("[bold]Saving workbook…[/bold]"):
        wb.save(str(excel_path))

    # ── Summary ──────────────────────────────────────────────────────────────
    tbl = Table(box=rich_box.SIMPLE_HEAVY, show_header=False, padding=(0, 2))
    tbl.add_column(style="dim")
    tbl.add_column(justify="right", style="bold")
    tbl.add_row("Pulses enriched",   f"[green]{n_matched}[/green]")
    tbl.add_row("Window not matched", str(n_unmatched))
    tbl.add_row("WAV files missing",  str(n_missing))
    if failed:
        tbl.add_row("Missing filenames", ", ".join(failed[:5]) + ("…" if len(failed) > 5 else ""))
    console.print(tbl)
    console.print(f"\n  [dim]Saved:[/dim] [cyan]{excel_path}[/cyan]")

    new_col_names = ", ".join(label for label, _, _ in NEW_COLS)
    console.print(f"  [dim]New columns:[/dim] {new_col_names}\n")


if __name__ == "__main__":
    main()
