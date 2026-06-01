#!/usr/bin/env python3
"""
Bat call ingest, classification, and Excel export — v3.

Workflow:
  1. Select site (Site 1 Spit Road / Site 2 Cattermole Creek)
  2. Drag-and-drop source folder of WAV files
  3. Copy and sort WAVs into {import_root}/{site_folder}/{YYYYMMDD}/ by recording date
  4. Run NABat ML classification (parallel, CPU-only TF inference)
  5. Append results to {import_root}/Bat_Data_v1.xlsx
       Files tab    — per-WAV summary + majority-vote species
       Pulses tab   — per-accepted-pulse acoustic parameters
       Rejected tab — NOISE, low-confidence, and Fc-mismatch pulses

Usage:
    python Bat_Analysis_v3.py
    python Bat_Analysis_v3.py --debug   # save annotated pulse PNGs
"""

import argparse
import json
import multiprocessing
import os
import queue as _queue_mod
import shlex
import shutil
import sys
import threading
import time
import warnings
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

# forkserver: workers are forked from one clean server process rather than
# freshly spawned. Forked processes don't get new Dock icons on macOS.
# TF is imported lazily (inside functions) so the forkserver stays TF-free.
_MP_CTX = multiprocessing.get_context("forkserver")

import numpy as np
from rich.console import Console
from rich.table import Table
from rich import box as rich_box
import questionary

# ── NABat ML path setup (must happen before TF import) ───────────────────────
from bat_config import NABAT_ML_PATH, N_FILE_WORKERS, SPECIES_INFO, SITE_INFO

if not Path(NABAT_ML_PATH).is_dir():
    sys.exit(
        f"NABat ML repo not found at {NABAT_ML_PATH}\n"
        "Clone it: git clone https://code.usgs.gov/fort/nabat/nabat-ml.git\n"
        "Or set NABAT_ML_PATH=/path/to/nabat-ml"
    )
sys.path.insert(0, NABAT_ML_PATH)

# ── TF / logging suppression ──────────────────────────────────────────────────
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ["GRPC_VERBOSITY"]    = "ERROR"
os.environ["GLOG_minloglevel"]  = "3"
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*unrestored values.*")

# ── Project modules ───────────────────────────────────────────────────────────
from bat_metadata import (_read_audiomoth_comment, _extract_temperature,
                          _parse_file_datetime, _update_icmt)
from bat_classifier import _load_nabat_model, _classify_pulses, _assign_passes
from bat_excel import build_or_append, load_existing_filenames
from bat_guano import write_guano, build_clip_fields

console = Console()

_Q_STYLE = questionary.Style([
    ("qmark",       "fg:#5f9ea0 bold"),
    ("question",    "bold"),
    ("answer",      "fg:#5f9ea0 bold"),
    ("pointer",     "fg:#5f9ea0 bold"),
    ("highlighted", "fg:#ffffff bold"),
    ("selected",    "fg:#5f9ea0"),
    ("separator",   "fg:#555555"),
    ("instruction", "fg:#555555 italic"),
])

EXCEL_FILENAME = "Bat_Data_v1.xlsx"
# Stable substring used to detect whether the ingest metadata has already been
# written to a WAV's ICMT comment (prevents double-appending on re-copy).
_ICMT_MARKER = "GAW334 Membrane"

# ── Config persistence ────────────────────────────────────────────────────────

CONFIG_DIR    = Path(__file__).parent / "config"
SETTINGS_FILE = CONFIG_DIR / "settings.json"


def _load_settings() -> dict:
    if SETTINGS_FILE.exists():
        with open(SETTINGS_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_settings(s: dict) -> None:
    CONFIG_DIR.mkdir(exist_ok=True)
    with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
        json.dump(s, f, indent=2)


# ── Path / prompt helpers ─────────────────────────────────────────────────────

def _parse_dropped_path(raw: str) -> str | None:
    raw = raw.strip()
    if not raw:
        return None
    try:
        parts = shlex.split(raw)
        return parts[0].strip() if parts else None
    except ValueError:
        return raw.strip("'\"")


def _prompt_folder(label: str) -> Path | None:
    console.print(f"\n{label}:\n")
    raw   = input("  → ").strip()
    p_str = _parse_dropped_path(raw)
    if not p_str:
        return None
    p = Path(p_str)
    if not p.is_dir():
        console.print(f"  [red]Not a valid folder:[/red] {p}")
        return None
    return p


# ── Import root setup ─────────────────────────────────────────────────────────

def _ensure_import_root(settings: dict) -> Path:
    """Return the configured import root, prompting if not set."""
    cached = settings.get("import_root")
    if cached and Path(cached).is_dir():
        console.print(f"  [dim]Import root: {cached}[/dim]")
        return Path(cached)

    console.print("\n  [bold]No import root configured.[/bold]")
    folder = _prompt_folder(
        "Drag the survey root folder (where WAVs will be copied to) into this window, then press Enter"
    )
    if folder is None:
        sys.exit("Aborted — no import root provided.")
    settings["import_root"] = str(folder)
    _save_settings(settings)
    console.print(f"  [green]✓[/green]  Import root saved: [cyan]{folder}[/cyan]")
    return folder


# ── Site selection ────────────────────────────────────────────────────────────

def _select_site(settings: dict) -> tuple[str, dict]:
    """
    Prompt the user to choose a site from SITE_INFO.
    Remembers the last choice in settings. Returns (site_key, site_dict).
    """
    site_keys  = list(SITE_INFO.keys())
    site_names = [SITE_INFO[k]["name"] for k in site_keys]

    last = settings.get("last_site")
    default_idx = site_keys.index(last) if last in site_keys else 0

    # Put the last-used site at the top of the list
    ordered_keys  = [site_keys[default_idx]]  + [k for k in site_keys  if k != site_keys[default_idx]]
    ordered_names = [site_names[default_idx]] + [n for n in site_names if n != site_names[default_idx]]

    choice = questionary.select(
        "Which site are these recordings from?",
        choices=ordered_names,
        style=_Q_STYLE,
    ).ask()

    if choice is None:
        sys.exit("Aborted.")

    key  = ordered_keys[ordered_names.index(choice)]
    site = SITE_INFO[key]
    settings["last_site"] = key
    _save_settings(settings)
    return key, site


# ── File ingestion ────────────────────────────────────────────────────────────

def _ingest_files(
    source: Path, site: dict, import_root: Path
) -> dict[str, list[Path]]:
    """
    Copy WAV files from source into {import_root}/{site_folder}/{YYYYMMDD}/.

    Files are sorted into date subfolders using the datetime parsed from the filename.
    If the date can't be parsed, files go into an 'unknown_date' folder.
    Existing files with the same size are skipped (idempotent re-runs).

    Returns {date_str: [list of destination Paths]}.
    """
    wavs = sorted(f for f in source.iterdir() if f.suffix.upper() == ".WAV")
    if not wavs:
        console.print("  [yellow]No WAV files found in the source folder.[/yellow]")
        return {}

    console.print(f"\n  Found [bold]{len(wavs)}[/bold] WAV file(s) in [cyan]{source.name}[/cyan]\n")

    by_date: dict[str, list[Path]] = {}
    n_copied  = 0
    n_skipped = 0

    for wav in wavs:
        try:
            dt       = _parse_file_datetime(wav)
            date_str = dt.strftime("%Y%m%d")
        except Exception:
            date_str = "unknown_date"

        dest_dir = import_root / site["folder"] / date_str
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / wav.name

        if dest.exists() and dest.stat().st_size == wav.stat().st_size:
            console.print(f"  [dim]skip  {wav.name}  (already exists)[/dim]")
            n_skipped += 1
        else:
            shutil.copy2(wav, dest)
            # Append hardware and location metadata to the copied WAV's ICMT comment
            # so the recording setup is fully traceable from the file header itself.
            existing_comment = _read_audiomoth_comment(dest) or ""
            if _ICMT_MARKER not in existing_comment:
                lat, lon   = site["lat"], site["lon"]
                lat_str    = f"{abs(lat):.4f}{'N' if lat >= 0 else 'S'}"
                lon_str    = f"{abs(lon):.4f}{'E' if lon >= 0 else 'W'}"
                # Normalise common non-ASCII punctuation so the text encodes cleanly as ASCII
                site_name = (site["name"]
                             .replace("—", "-")   # em dash
                             .replace("–", "-")   # en dash
                             .replace("‘", "'")   # left single quote
                             .replace("’", "'")   # right single quote (e.g. Skwelwil'em)
                             )
                icmt_suffix = (
                    f"Mounted in AudioMoth Case (GAW334 Membrane). "
                    f"Site: {site_name}. "
                    f"GPS: {lat_str}, {lon_str}."
                )
                new_comment = existing_comment.rstrip() + " " + icmt_suffix
                if not _update_icmt(dest, new_comment):
                    console.print(f"  [yellow]warn:[/yellow] could not update ICMT for {wav.name}")
            console.print(f"  [green]copy[/green]  {wav.name}  →  {site['folder']}/{date_str}/")
            n_copied += 1

        by_date.setdefault(date_str, []).append(dest)

    console.print(
        f"\n  Ingested: [bold green]{n_copied}[/bold green] copied, "
        f"[dim]{n_skipped} already present[/dim]"
    )
    return by_date


# ── Per-file orchestration ────────────────────────────────────────────────────

def process_file(wav_path: Path, infer_fn, class_names, debug: bool = False, _progress=None):
    """
    Full pipeline for one WAV file.

    Returns (pulse_rows, rejected_rows, error_str | None, wav_path, fstats).
    fstats includes recording_datetime and temperature_c for the file-level summary.
    """
    try:
        comment     = _read_audiomoth_comment(wav_path)
        temperature = _extract_temperature(comment)
        dt          = _parse_file_datetime(wav_path)

        pulses, rejected, _audio, _sr, fstats = _classify_pulses(
            wav_path, infer_fn, class_names, debug=debug, _progress=_progress
        )

        # Build accepted pulse rows (with file metadata and pulse IDs)
        pulse_rows: list[dict] = []
        for seq, p in enumerate(pulses, 1):
            code           = p["species"]
            common, scient = SPECIES_INFO.get(code, (code, ""))
            det_dt         = dt + timedelta(seconds=p["detection_time_s"])
            pulse_rows.append({
                "filename":               wav_path.name,
                "pulse_id":               f"{wav_path.stem}_{seq:04d}",
                "recording_datetime":     dt.strftime("%Y-%m-%d %H:%M:%S"),
                "detection_datetime":     det_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "temperature_c":          "" if temperature is None else temperature,
                "detection_time_s":       p["detection_time_s"],
                "peak_freq_khz":          p["peak_freq_khz"],
                "fmax_khz":               p.get("fmax_khz", ""),
                "fmin_khz":               p.get("fmin_khz", ""),
                "bw_khz":                 p.get("bw_khz", ""),
                "call_duration_ms":       p.get("call_duration_ms", ""),
                "elbow_khz":              p.get("elbow_khz", ""),
                "has_echo":               p.get("has_echo", ""),
                "interpulse_interval_ms": p.get("interpulse_interval_ms", ""),
                "species_code":           code,
                "species_common":         common,
                "species_scientific":     scient,
                "species_confidence":     p["species_confidence"],
                "alt1_code":              p["alt1_code"],
                "alt1_confidence":        p["alt1_confidence"],
                "alt2_code":              p["alt2_code"],
                "alt2_confidence":        p["alt2_confidence"],
                "raw1_code":              p.get("raw1_code", ""),
                "raw1_conf":              p.get("raw1_conf", ""),
                "raw2_code":              p.get("raw2_code", ""),
                "raw2_conf":              p.get("raw2_conf", ""),
                "raw3_code":              p.get("raw3_code", ""),
                "raw3_conf":              p.get("raw3_conf", ""),
            })

        # Pass grouping — adds pass_id, pass_species_*, pulse_agrees
        pulse_rows = _assign_passes(pulse_rows)

        # Build rejected pulse rows
        rejected_rows: list[dict] = []
        for seq, r in enumerate(rejected, 1):
            det_dt = dt + timedelta(seconds=r["detection_time_s"])
            rejected_rows.append({
                "filename":           wav_path.name,
                "pulse_id":           f"{wav_path.stem}_R{seq:04d}",
                "recording_datetime": dt.strftime("%Y-%m-%d %H:%M:%S"),
                "detection_datetime": det_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "detection_time_s":   r["detection_time_s"],
                "peak_freq_khz":      r["peak_freq_khz"],
                "fmax_khz":           r.get("fmax_khz", ""),
                "fmin_khz":           r.get("fmin_khz", ""),
                "bw_khz":             r.get("bw_khz", ""),
                "call_duration_ms":   r.get("call_duration_ms", ""),
                "elbow_khz":          r.get("elbow_khz", ""),
                "has_echo":           r.get("has_echo", ""),
                "species_code":       r["species_code"],
                "species_confidence": r["species_confidence"],
                "alt1_code":          r["alt1_code"],
                "alt1_confidence":    r["alt1_confidence"],
                "alt2_code":          r["alt2_code"],
                "alt2_confidence":    r["alt2_confidence"],
                "rejection_reason":   r["rejection_reason"],
                "raw1_code":          r.get("raw1_code", ""),
                "raw1_conf":          r.get("raw1_conf", ""),
                "raw2_code":          r.get("raw2_code", ""),
                "raw2_conf":          r.get("raw2_conf", ""),
                "raw3_code":          r.get("raw3_code", ""),
                "raw3_conf":          r.get("raw3_conf", ""),
            })

        fstats["recording_datetime"] = dt.strftime("%Y-%m-%d %H:%M:%S")
        fstats["temperature_c"]      = "" if temperature is None else temperature

        return pulse_rows, rejected_rows, None, wav_path, fstats

    except Exception as exc:
        return [], [], str(exc), wav_path, {}


# ── Multiprocessing workers ───────────────────────────────────────────────────
# Must be module-level (not nested) for pickling.

_proc_infer_fn    = None
_proc_class_names: list[str] = []
_proc_progress_q  = None
_proc_debug: bool = False


def _proc_init(progress_q, debug: bool = False) -> None:
    """Called once per worker process: loads the TF model."""
    global _proc_infer_fn, _proc_class_names, _proc_progress_q, _proc_debug
    _proc_progress_q = progress_q
    _proc_debug      = debug
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("GRPC_VERBOSITY",        "ERROR")
    os.environ.setdefault("GLOG_minloglevel",       "3")
    _proc_infer_fn, _proc_class_names = _load_nabat_model()
    progress_q.put_nowait(("__worker_ready__", "ready"))


def _proc_classify(wav_path: Path) -> tuple:
    """Worker entry point — returns (pulse_rows, rejected_rows, err, wpath, fstats)."""
    def _progress(msg: str) -> None:
        if _proc_progress_q is not None:
            _proc_progress_q.put_nowait((wav_path.name, msg))

    return process_file(wav_path, _proc_infer_fn, _proc_class_names,
                        debug=_proc_debug, _progress=_progress)


# ── Classification orchestration ──────────────────────────────────────────────

def _fmt_eta(seconds: float) -> str:
    if seconds < 60:
        return f"{int(seconds)}s"
    if seconds < 3600:
        return f"{int(seconds // 60)}m {int(seconds % 60)}s"
    return f"{int(seconds // 3600)}h {int((seconds % 3600) // 60)}m"


def _run_classification(
    wav_files: list[Path], site: dict, debug: bool = False
) -> tuple[list[dict], list[dict], list[dict], list[dict], list[tuple[str, str]]]:
    """
    Classify all WAV files in parallel with a Rich Live progress display.
    Returns (file_accepted_rows, file_rejected_rows, pulse_rows, rejected_rows, failed).
    """
    from rich.live  import Live
    from rich.panel import Panel
    from rich.text  import Text

    N         = len(wav_files)
    n_workers = min(N_FILE_WORKERS, N)

    _PENDING     = "pending"
    _CLASSIFYING = "classifying"
    _INFERENCE   = "inference"
    _DONE        = "done"
    _ERROR       = "error"

    file_status: dict[str, dict] = {
        w.name: {"idx": i, "status": _PENDING,
                 "chunk": 0, "n_chunks": 0, "chunk_times": [], "t_last_chunk": None,
                 "n_pulses": 0, "n_rejected": 0, "total_s": 0.0, "error": ""}
        for i, w in enumerate(wav_files, 1)
    }
    status_lock   = threading.Lock()
    n_ready       = [0]          # workers that have finished loading TF
    file_times:   list[float] = []   # completed file durations for ETA
    t_run_start   = time.perf_counter()

    def _build_display() -> Panel:
        with status_lock:
            counts  = Counter(st["status"] for st in file_status.values())
            done    = counts[_DONE] + counts[_ERROR]
            active  = counts[_CLASSIFYING] + counts[_INFERENCE]
            waiting = counts[_PENDING]
            ready   = n_ready[0]

            # ETA
            elapsed = time.perf_counter() - t_run_start
            if file_times and done > 0:
                avg_s   = sum(file_times) / len(file_times)
                eta_s   = max(0.0, (N - done) * avg_s / n_workers)
                eta_str = _fmt_eta(eta_s)
            else:
                eta_str = "calculating..."

            tbl = Table(box=rich_box.SIMPLE, show_header=False,
                        padding=(0, 1), expand=True)
            tbl.add_column("idx",    style="dim",   width=12, no_wrap=True)
            tbl.add_column("name",   width=36,      no_wrap=True)
            tbl.add_column("detail", ratio=1)

            # Startup row — shown until all workers are ready
            if ready < n_workers:
                bar   = "█" * ready + "░" * (n_workers - ready)
                tbl.add_row(
                    "",
                    f"[bold]Loading TF model[/bold]",
                    f"[cyan]{bar}[/cyan]  {ready}/{n_workers} workers ready",
                )
                tbl.add_row("", "", "")

            # Active files
            active_rows = [w for w in wav_files
                           if file_status[w.name]["status"] in (_CLASSIFYING, _INFERENCE)]
            for w in active_rows:
                st = file_status[w.name]
                if st["status"] == _CLASSIFYING:
                    c, nc = st["chunk"], st["n_chunks"]
                    ts    = st["chunk_times"]
                    avg   = f"  ~{sum(ts)/len(ts):.1f}s/chunk" if ts else ""
                    detail = f"chunk [bold]{c}/{nc}[/bold]{avg}"
                else:
                    detail = "[dim]inference...[/dim]"
                tbl.add_row(
                    f"[{st['idx']:>4}/{N}]",
                    w.name,
                    detail,
                )

            # Spacer + recent completions (last 6)
            recent = [w for w in reversed(wav_files)
                      if file_status[w.name]["status"] in (_DONE, _ERROR)][:6]
            if recent:
                tbl.add_row("", "", "[dim]── recent ──[/dim]")
                for w in recent:
                    st = file_status[w.name]
                    if st["status"] == _DONE:
                        det = (f"[green]✓[/green]  "
                               f"{st['n_pulses']} accepted  "
                               f"[dim]{st['n_rejected']} rejected  "
                               f"{st['total_s']:.1f}s[/dim]")
                    else:
                        det = f"[red]✗  {st['error'][:50]}[/red]"
                    tbl.add_row(
                        f"[dim][{st['idx']:>4}/{N}][/dim]",
                        f"[dim]{w.name}[/dim]",
                        det,
                    )

        title = (f"[bold]{done}[/bold] done  |  "
                 f"[bold cyan]{active}[/bold cyan] active  |  "
                 f"[dim]{waiting} waiting[/dim]  |  "
                 f"ETA [cyan]{eta_str}[/cyan]  |  "
                 f"[dim]{_fmt_eta(elapsed)} elapsed[/dim]")
        return Panel(tbl, title=title, border_style="dim")

    progress_q = multiprocessing.Queue()

    all_file_accepted: list[dict] = []
    all_file_rejected: list[dict] = []
    all_pulse_rows:    list[dict] = []
    all_rejected_rows: list[dict] = []
    failed: list[tuple[str, str]] = []

    with Live(_build_display(), console=console, refresh_per_second=4,
              vertical_overflow="visible") as live:

        def _printer() -> None:
            while True:
                try:
                    item = progress_q.get(timeout=0.3)
                except _queue_mod.Empty:
                    live.update(_build_display())
                    continue
                if item is None:
                    break
                fname, msg = item
                now = time.perf_counter()
                with status_lock:
                    if fname == "__worker_ready__":
                        n_ready[0] = min(n_ready[0] + 1, n_workers)
                    else:
                        st = file_status.get(fname)
                        if st and st["status"] in (_PENDING, _CLASSIFYING, _INFERENCE):
                            if msg.startswith("chunk "):
                                parts = msg.split()
                                nums  = parts[1].split("/")
                                cn, cm = int(nums[0]), int(nums[1])
                                if st["t_last_chunk"] is not None:
                                    st["chunk_times"].append(now - st["t_last_chunk"])
                                st.update({"t_last_chunk": now, "chunk": cn,
                                           "n_chunks": cm, "status": _CLASSIFYING})
                            elif msg == "model":
                                st["status"] = _INFERENCE
                live.update(_build_display())

        printer_thread = threading.Thread(target=_printer, daemon=True)
        printer_thread.start()

        try:
            with ProcessPoolExecutor(max_workers=N_FILE_WORKERS,
                                     mp_context=_MP_CTX,
                                     initializer=_proc_init,
                                     initargs=(progress_q, debug)) as pool:
                futures = {pool.submit(_proc_classify, w): (w, time.perf_counter())
                           for w in wav_files}

                for future in as_completed(futures):
                    wav_path, t0 = futures[future]
                    total_s = time.perf_counter() - t0
                    try:
                        pulse_rows, rejected_rows, err, _, fstats = future.result()
                    except Exception as exc:
                        pulse_rows, rejected_rows, err, fstats = [], [], str(exc), {}

                    with status_lock:
                        st = file_status[wav_path.name]
                        if err:
                            st.update({"status": _ERROR, "error": err,
                                       "total_s": total_s})
                            failed.append((wav_path.name, err))
                        else:
                            st.update({"status":     _DONE,
                                       "n_pulses":   len(pulse_rows),
                                       "n_rejected": len(rejected_rows),
                                       "total_s":    total_s})
                            file_times.append(total_s)

                            if pulse_rows:
                                sp_votes   = Counter(r["species_code"] for r in pulse_rows)
                                maj_code   = sp_votes.most_common(1)[0][0]
                                maj_common = SPECIES_INFO.get(maj_code, (maj_code, ""))[0]
                                mean_conf  = (sum(r["species_confidence"] for r in pulse_rows)
                                              / len(pulse_rows))
                            else:
                                maj_code = maj_common = mean_conf = ""

                            n_passes = len({r["pass_id"] for r in pulse_rows
                                            if "pass_id" in r})
                            n_noise  = sum(1 for r in rejected_rows
                                           if r.get("rejection_reason") == "noise_class")
                            n_lc     = sum(1 for r in rejected_rows
                                           if r.get("rejection_reason") == "low_confidence")
                            n_fc     = sum(1 for r in rejected_rows
                                           if r.get("rejection_reason") == "fc_rejected")

                            file_row = {
                                "filename":                wav_path.name,
                                "site":                    site["name"],
                                "date":                    wav_path.parent.name,
                                "recording_datetime":      fstats.get("recording_datetime", ""),
                                "temperature_c":           fstats.get("temperature_c", ""),
                                "n_pulses":                len(pulse_rows),
                                "n_passes":                n_passes,
                                "n_rejected_noise":        n_noise,
                                "n_rejected_low_conf":     n_lc,
                                "n_rejected_fc":           n_fc,
                                "majority_species_code":   maj_code,
                                "majority_species_common": maj_common,
                                "mean_confidence":         round(mean_conf, 3) if mean_conf else "",
                            }
                            if pulse_rows:
                                all_file_accepted.append(file_row)
                            else:
                                all_file_rejected.append(file_row)
                            all_pulse_rows.extend(pulse_rows)
                            all_rejected_rows.extend(rejected_rows)

                    live.update(_build_display())

        finally:
            progress_q.put(None)
            printer_thread.join()

    return all_file_accepted, all_file_rejected, all_pulse_rows, all_rejected_rows, failed


# ── Summary display ───────────────────────────────────────────────────────────

def _print_summary(
    wav_files:          list[Path],
    file_accepted_rows: list[dict],
    file_rejected_rows: list[dict],
    n_fa: int, n_fr: int, n_p: int, n_r: int,
    failed:             list[tuple[str, str]],
    excel_path:         Path,
    skipped_files:      set[str],
) -> None:
    console.print()

    tbl = Table(
        box=rich_box.SIMPLE_HEAVY, show_header=True, header_style="bold white",
        title="Classification results",
    )
    tbl.add_column("File",           style="cyan", no_wrap=True)
    tbl.add_column("Result",         justify="center")
    tbl.add_column("Accepted",       justify="right")
    tbl.add_column("Rejected",       justify="right")
    tbl.add_column("Majority Species")

    row_by_name = {r["filename"]: r
                   for r in file_accepted_rows + file_rejected_rows}

    for w in wav_files:
        if w.name in skipped_files:
            tbl.add_row(w.name, "[dim]already in Excel[/dim]", "—", "—", "—")
            continue
        fr = row_by_name.get(w.name)
        if fr:
            maj = (f"{fr['majority_species_code']}  {fr['majority_species_common']}"
                   if fr["majority_species_code"] else "—")
            n_rej = fr["n_rejected_noise"] + fr["n_rejected_low_conf"] + fr["n_rejected_fc"]
            status = "[green]accepted[/green]" if fr["n_pulses"] > 0 else "[yellow]no detections[/yellow]"
            tbl.add_row(w.name, status, str(fr["n_pulses"]), str(n_rej), maj)
        else:
            err_msg = next((e for n, e in failed if n == w.name), "unknown error")
            tbl.add_row(w.name, "[red]error[/red]", "—", "—", err_msg[:50])

    console.print(tbl)

    console.print(
        f"\n  Files → accepted: [bold]{n_fa}[/bold]  rejected/silent: [bold]{n_fr}[/bold]\n"
        f"  Pulses → accepted: [bold]{n_p}[/bold]  rejected: [bold]{n_r}[/bold]"
    )
    console.print(f"  [dim]Excel:[/dim] [cyan]{excel_path}[/cyan]")

    if failed:
        console.print(f"\n  [red]Failed ({len(failed)}):[/red]")
        for name, err in failed:
            console.print(f"    [red]{name}:[/red] {err}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Bat Analysis v3 — ingest, classify, Excel")
    parser.add_argument("--debug", action="store_true",
                        help="Save annotated debug PNG for every pulse candidate")
    parser.add_argument("--reset-root", action="store_true",
                        help="Clear the saved import root and prompt for a new one")
    parser.add_argument("--rerun", action="store_true",
                        help="Skip file ingest and classify all WAVs already in the "
                             "import root for the selected site (use after moving the "
                             "Excel out to force a full reclassification)")
    args = parser.parse_args()

    console.rule("[bold]Bat Analysis v3[/bold]")

    settings = _load_settings()

    if args.reset_root:
        settings.pop("import_root", None)
        _save_settings(settings)
        console.print("  [dim]Import root cleared.[/dim]")

    # 1. Import root
    import_root = _ensure_import_root(settings)

    # 2. Site selection
    _site_key, site = _select_site(settings)
    console.print(f"  Site: [cyan]{site['name']}[/cyan]\n")

    # 3. Source folder / rerun scan
    if args.rerun:
        site_dir = import_root / site["folder"]
        if not site_dir.is_dir():
            console.print(f"  [red]Site folder not found:[/red] {site_dir}")
            return
        all_wavs = sorted(site_dir.rglob("*.WAV"))
        if not all_wavs:
            console.print(f"  [yellow]No WAV files found under {site_dir}[/yellow]")
            return
        console.print(f"  [dim]--rerun: found [bold]{len(all_wavs)}[/bold] WAV(s) "
                      f"under {site_dir.name}[/dim]")
        all_copied = all_wavs
    else:
        source = _prompt_folder(
            "Drag the source folder of WAV files into this window, then press Enter"
        )
        if source is None:
            console.print("  [yellow]No folder provided — exiting.[/yellow]")
            return

        # 4. Ingest (copy + sort by date)
        by_date = _ingest_files(source, site, import_root)
        if not by_date:
            return
        all_copied = [p for paths in by_date.values() for p in paths]

    # 5. Check which files are already in the Excel (skip classification for those)
    excel_path     = import_root / EXCEL_FILENAME
    already_in_xl  = load_existing_filenames(excel_path)
    to_classify    = [p for p in all_copied if p.name not in already_in_xl]
    skipped_names  = {p.name for p in all_copied if p.name in already_in_xl}

    if skipped_names:
        console.print(
            f"\n  [dim]{len(skipped_names)} file(s) already in Excel — skipping classification.[/dim]"
        )

    if not to_classify:
        console.print("  [green]All files already recorded in Excel — nothing to classify.[/green]")
        return

    console.print(
        f"\n  Classifying [bold]{len(to_classify)}[/bold] file(s) "
        f"with {N_FILE_WORKERS} workers...\n"
    )

    # 6. Classification
    file_accepted, file_rejected, pulse_rows, rejected_rows, failed = _run_classification(
        to_classify, site, debug=args.debug
    )

    # 7. Write GUANO metadata to each accepted clip
    from rich.status import Status
    console.print()
    with Status("[bold]Writing GUANO metadata...[/bold]", console=console, spinner="dots"):
        for row in file_accepted:
            matches = list(import_root.rglob(row["filename"]))
            if not matches:
                continue
            wav_p   = matches[0]
            rec_dt  = datetime.strptime(row["recording_datetime"], "%Y-%m-%d %H:%M:%S") \
                      if row.get("recording_datetime") else datetime.now()
            try:
                import soundfile as _sf
                with _sf.SoundFile(str(wav_p)) as _wf:
                    sr_wav  = _wf.samplerate
                    dur_s   = len(_wf) / sr_wav
            except Exception:
                sr_wav, dur_s = 250000, 0.0
            guano_fields = build_clip_fields(
                recording_dt=rec_dt,
                site=site,
                species_code=row.get("majority_species_code", ""),
                species_confidence=row.get("mean_confidence", ""),
                temperature_c=row.get("temperature_c", ""),
                n_pulses=row.get("n_pulses", 0),
                n_passes=row.get("n_passes", 0),
                sample_rate=sr_wav,
                duration_s=dur_s,
            )
            write_guano(wav_p, guano_fields)

    # 8. Write / append Excel
    with Status("[bold]Writing Excel...[/bold]", console=console, spinner="dots") as _st:
        def _excel_progress(msg: str) -> None:
            _st.update(f"[bold]Writing Excel[/bold]  [dim]{msg}[/dim]")
        n_fa, n_fr, n_p, n_r = build_or_append(
            excel_path, file_accepted, file_rejected, pulse_rows, rejected_rows,
            _progress=_excel_progress,
        )

    # 10. Summary
    _print_summary(all_copied, file_accepted, file_rejected,
                   n_fa, n_fr, n_p, n_r, failed, excel_path, skipped_names)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
