#!/usr/bin/env python3
"""
process_legacy.py — Classify full-night recordings and extract pass-level clips.

For use with archived 10-minute AudioMoth recordings (continuous, not amplitude-triggered).

Workflow:
  1. Select site
  2. Drag-and-drop source folder of 10-minute WAV files
  3. Run NABat ML classifier on each source recording (chunked, CPU-only)
  4. Group accepted pulses into passes (inter-pulse gap > PASS_MAX_IPI_MS → new pass)
  5. Extract one triggered-style clip per pass (YYYYMMDD_HHMMSSt.WAV) with padding
  6. Copy clips to {import_root}/{site_folder}/{YYYYMMDD}/ (same layout as main script)
  7. Inject AudioMoth ICMT header (original temperature comment + GPS/site suffix)
  8. Append results to Bat_Data_v1.xlsx in the same format as Bat_Analysis_v3.py

Idempotent: source files already recorded in config/processed_files.json are skipped.

Usage:
    python process_legacy.py
    python process_legacy.py --debug
    python process_legacy.py --pad 0.5   # seconds of padding around each pass clip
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

_MP_CTX = multiprocessing.get_context("forkserver")

import numpy as np
from rich.console import Console
from rich.table import Table
from rich import box as rich_box
import questionary
import soundfile as sf

from bat_config import (
    NABAT_ML_PATH, N_FILE_WORKERS, SPECIES_INFO, SITE_INFO, PASS_MAX_IPI_MS,
)

if not Path(NABAT_ML_PATH).is_dir():
    sys.exit(
        f"NABat ML repo not found at {NABAT_ML_PATH}\n"
        "Clone it: git clone https://code.usgs.gov/fort/nabat/nabat-ml.git\n"
        "Or set NABAT_ML_PATH=/path/to/nabat-ml"
    )
sys.path.insert(0, NABAT_ML_PATH)

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ["GRPC_VERBOSITY"]   = "ERROR"
os.environ["GLOG_minloglevel"] = "3"
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*unrestored values.*")

from bat_metadata import (_read_audiomoth_comment, _extract_temperature,
                          _parse_file_datetime, _inject_icmt)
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
_ICMT_MARKER   = "GAW334 Membrane"
_PAD_S_DEFAULT = 0.5   # padding (seconds) added before and after each pass clip


def _fmt_eta(seconds: float) -> str:
    if seconds < 60:    return f"{int(seconds)}s"
    if seconds < 3600:  return f"{int(seconds // 60)}m {int(seconds % 60)}s"
    return f"{int(seconds // 3600)}h {int((seconds % 3600) // 60)}m"

# ── Config persistence ────────────────────────────────────────────────────────

CONFIG_DIR        = Path(__file__).parent / "config"
SETTINGS_FILE     = CONFIG_DIR / "settings.json"
PROCESSED_FILE    = CONFIG_DIR / "processed_files.json"


def _load_settings() -> dict:
    if SETTINGS_FILE.exists():
        with open(SETTINGS_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_settings(s: dict) -> None:
    CONFIG_DIR.mkdir(exist_ok=True)
    with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
        json.dump(s, f, indent=2)


def _load_processed() -> set[str]:
    """Return the set of source file absolute paths already processed by this script."""
    if not PROCESSED_FILE.exists():
        return set()
    try:
        with open(PROCESSED_FILE, encoding="utf-8") as f:
            data = json.load(f)
        return set(data.get("legacy", []))
    except Exception:
        return set()


def _save_processed(processed: set[str]) -> None:
    CONFIG_DIR.mkdir(exist_ok=True)
    existing = {}
    if PROCESSED_FILE.exists():
        try:
            with open(PROCESSED_FILE, encoding="utf-8") as f:
                existing = json.load(f)
        except Exception:
            pass
    existing["legacy"] = sorted(processed)
    with open(PROCESSED_FILE, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2)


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
    cached = settings.get("import_root")
    if cached and Path(cached).is_dir():
        console.print(f"  [dim]Import root: {cached}[/dim]")
        return Path(cached)

    console.print("\n  [bold]No import root configured.[/bold]")
    folder = _prompt_folder(
        "Drag the survey root folder (where clips will be stored) into this window, then press Enter"
    )
    if folder is None:
        sys.exit("Aborted — no import root provided.")
    settings["import_root"] = str(folder)
    _save_settings(settings)
    console.print(f"  [green]✓[/green]  Import root saved: [cyan]{folder}[/cyan]")
    return folder


# ── Site selection ────────────────────────────────────────────────────────────

def _select_site(settings: dict) -> tuple[str, dict]:
    site_keys  = list(SITE_INFO.keys())
    site_names = [SITE_INFO[k]["name"] for k in site_keys]

    last = settings.get("last_site")
    default_idx = site_keys.index(last) if last in site_keys else 0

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


# ── ICMT helper ───────────────────────────────────────────────────────────────

def _build_icmt(orig_comment: str, site: dict) -> str:
    """Return an ICMT string: original comment + GPS/site suffix (if not already present)."""
    if _ICMT_MARKER in orig_comment:
        return orig_comment   # already annotated (e.g. source was processed before)
    lat, lon  = site["lat"], site["lon"]
    lat_str   = f"{abs(lat):.4f}{'N' if lat >= 0 else 'S'}"
    lon_str   = f"{abs(lon):.4f}{'E' if lon >= 0 else 'W'}"
    site_name = (site["name"]
                 .replace("—", "-").replace("–", "-")
                 .replace("‘", "'").replace("’", "'"))
    suffix = (
        f"Mounted in AudioMoth Case (GAW334 Membrane). "
        f"Site: {site_name}. "
        f"GPS: {lat_str}, {lon_str}."
    )
    return (orig_comment.rstrip() + " " + suffix).strip()


# ── Core per-source-file worker ───────────────────────────────────────────────

def _process_source(
    wav_path:    Path,
    site:        dict,
    import_root: Path,
    pad_s:       float,
    infer_fn,
    class_names: list[str],
    debug:       bool = False,
    _progress=None,
) -> tuple[list[dict], list[dict], list[dict], list[dict], list[Path], str | None]:
    """
    Classify one 10-minute source recording, group accepted pulses into passes,
    and write one clip per pass to import_root.

    Returns:
        file_accepted_rows  — one dict per clip that contains accepted pulses
        file_rejected_rows  — one dict if the source file had no accepted pulses at all
        pulse_rows          — one dict per accepted pulse (filename = clip name)
        rejected_rows       — one dict per rejected pulse (filename = source file)
        clip_paths          — Paths of clips written this run
        error               — error string, or None on success
    """
    try:
        orig_comment = _read_audiomoth_comment(wav_path) or ""
        temperature  = _extract_temperature(orig_comment)
        dt_start     = _parse_file_datetime(wav_path)
        icmt_text    = _build_icmt(orig_comment, site)

        # Classify full source recording (internally chunked at NABAT_CHUNK_S)
        pulses, rejected, audio_f32, sr, fstats = _classify_pulses(
            wav_path, infer_fn, class_names, debug=debug, _progress=_progress
        )

        total_s = len(audio_f32) / sr

        # ── Rejected pulses — logged against source filename ──────────────────
        rejected_rows: list[dict] = []
        for seq, r in enumerate(rejected, 1):
            det_dt = dt_start + timedelta(seconds=r["detection_time_s"])
            rejected_rows.append({
                "filename":           wav_path.name,
                "pulse_id":           f"{wav_path.stem}_R{seq:04d}",
                "recording_datetime": dt_start.strftime("%Y-%m-%d %H:%M:%S"),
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

        if not pulses:
            file_rejected_rows = [{
                "filename":                wav_path.name,
                "site":                    site["name"],
                "date":                    dt_start.strftime("%Y%m%d"),
                "recording_datetime":      dt_start.strftime("%Y-%m-%d %H:%M:%S"),
                "temperature_c":           "" if temperature is None else temperature,
                "n_pulses":                0,
                "n_passes":                0,
                "n_rejected_noise":        sum(1 for r in rejected_rows if r.get("rejection_reason") == "noise_class"),
                "n_rejected_low_conf":     sum(1 for r in rejected_rows if r.get("rejection_reason") == "low_confidence"),
                "n_rejected_fc":           sum(1 for r in rejected_rows if r.get("rejection_reason") == "fc_rejected"),
                "majority_species_code":   "",
                "majority_species_common": "",
                "mean_confidence":         "",
            }]
            return [], file_rejected_rows, [], rejected_rows, [], None

        # ── Group accepted pulses into passes by inter-pulse gap ──────────────
        pulses_sorted = sorted(pulses, key=lambda p: p["detection_time_s"])
        pass_groups: list[list[dict]] = [[pulses_sorted[0]]]
        for pulse in pulses_sorted[1:]:
            gap_ms = (pulse["detection_time_s"] - pass_groups[-1][-1]["detection_time_s"]) * 1000
            if gap_ms <= PASS_MAX_IPI_MS:
                pass_groups[-1].append(pulse)
            else:
                pass_groups.append([pulse])

        # ── Extract one clip per pass ─────────────────────────────────────────
        file_accepted_rows: list[dict] = []
        all_pulse_rows:     list[dict] = []
        clip_paths:         list[Path] = []
        used_names: set[str] = set()   # prevent filename collisions within one source file

        for pass_pulses in pass_groups:
            t_pass_start = pass_pulses[0]["detection_time_s"]
            t_pass_end   = pass_pulses[-1]["detection_time_s"]

            clip_t_start = max(0.0, t_pass_start - pad_s)
            clip_t_end   = min(total_s, t_pass_end + pad_s)
            clip_dt      = dt_start + timedelta(seconds=clip_t_start)
            date_str     = clip_dt.strftime("%Y%m%d")

            # Ensure unique filename when two passes fall in the same second
            base = clip_dt.strftime("%Y%m%d_%H%M%S") + "T"
            if base in used_names:
                n = 2
                while f"{base}_{n}" in used_names:
                    n += 1
                base = f"{base}_{n}"
            used_names.add(base)
            out_name = base + ".WAV"

            dest_dir = import_root / site["folder"] / date_str
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / out_name

            if not dest.exists():
                s_start = int(clip_t_start * sr)
                s_end   = min(int(clip_t_end * sr), len(audio_f32))
                sf.write(str(dest), audio_f32[s_start:s_end], sr, subtype="PCM_16")
                if not _inject_icmt(dest, icmt_text):
                    pass   # non-fatal — clip is still usable without ICMT

            clip_paths.append(dest)

            # Build pulse rows with detection_time_s relative to this clip's start
            clip_pulse_rows: list[dict] = []
            for seq, p in enumerate(pass_pulses, 1):
                code           = p["species"]
                common, scient = SPECIES_INFO.get(code, (code, ""))
                det_t_in_clip  = p["detection_time_s"] - clip_t_start
                det_dt         = clip_dt + timedelta(seconds=det_t_in_clip)
                clip_pulse_rows.append({
                    "filename":               out_name,
                    "pulse_id":               f"{base}_{seq:04d}",
                    "recording_datetime":     clip_dt.strftime("%Y-%m-%d %H:%M:%S"),
                    "detection_datetime":     det_dt.strftime("%Y-%m-%d %H:%M:%S"),
                    "temperature_c":          "" if temperature is None else temperature,
                    "detection_time_s":       round(det_t_in_clip, 4),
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

            # Assign pass IDs within this clip (all pulses here form one pass,
            # but _assign_passes handles any multi-pass edge cases consistently)
            clip_pulse_rows = _assign_passes(clip_pulse_rows)
            all_pulse_rows.extend(clip_pulse_rows)

            # File-level row for this clip
            sp_votes   = Counter(r["species_code"] for r in clip_pulse_rows)
            maj_code   = sp_votes.most_common(1)[0][0]
            maj_common = SPECIES_INFO.get(maj_code, (maj_code, ""))[0]
            mean_conf  = sum(r["species_confidence"] for r in clip_pulse_rows) / len(clip_pulse_rows)
            n_passes   = len({r.get("pass_id", 0) for r in clip_pulse_rows})

            file_accepted_rows.append({
                "filename":                out_name,
                "site":                    site["name"],
                "date":                    date_str,
                "recording_datetime":      clip_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "temperature_c":           "" if temperature is None else temperature,
                "n_pulses":                len(clip_pulse_rows),
                "n_passes":                n_passes,
                "n_rejected_noise":        0,   # per-clip counts unavailable; see Pulse-Rejected tab
                "n_rejected_low_conf":     0,
                "n_rejected_fc":           0,
                "majority_species_code":   maj_code,
                "majority_species_common": maj_common,
                "mean_confidence":         round(mean_conf, 3),
            })

            guano_fields = build_clip_fields(
                recording_dt=clip_dt,
                site=site,
                species_code=maj_code,
                species_confidence=round(mean_conf, 3),
                temperature_c=temperature,
                n_pulses=len(clip_pulse_rows),
                n_passes=n_passes,
                sample_rate=sr,
                duration_s=clip_t_end - clip_t_start,
                original_filename=wav_path.name,
            )
            write_guano(dest, guano_fields)

        return file_accepted_rows, [], all_pulse_rows, rejected_rows, clip_paths, None

    except Exception as exc:
        return [], [], [], [], [], str(exc)


# ── Multiprocessing workers ───────────────────────────────────────────────────

_proc_infer_fn    = None
_proc_class_names: list[str] = []
_proc_progress_q  = None
_proc_debug: bool = False


def _proc_init(progress_q, debug: bool = False) -> None:
    global _proc_infer_fn, _proc_class_names, _proc_progress_q, _proc_debug
    _proc_progress_q = progress_q
    _proc_debug      = debug
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("GRPC_VERBOSITY",        "ERROR")
    os.environ.setdefault("GLOG_minloglevel",       "3")
    _proc_infer_fn, _proc_class_names = _load_nabat_model()
    progress_q.put_nowait(("__worker_ready__", "ready"))


def _proc_classify_legacy(wav_path: Path, site: dict, import_root: Path, pad_s: float) -> tuple:
    def _progress(msg: str) -> None:
        if _proc_progress_q is not None:
            _proc_progress_q.put_nowait((wav_path.name, msg))

    return _process_source(
        wav_path, site, import_root, pad_s,
        _proc_infer_fn, _proc_class_names,
        debug=_proc_debug, _progress=_progress,
    )


# ── Classification orchestration ──────────────────────────────────────────────

def _run_classification(
    wav_files:   list[Path],
    site:        dict,
    import_root: Path,
    pad_s:       float,
    debug:       bool = False,
) -> tuple[list[dict], list[dict], list[dict], list[dict], list[Path], list[tuple[str, str]]]:
    """
    Process source recordings in parallel.

    Returns (file_accepted_rows, file_rejected_rows, pulse_rows, rejected_rows,
             all_clip_paths, failed_list).
    """
    N = len(wav_files)

    _PENDING     = "pending"
    _CLASSIFYING = "classifying"
    _INFERENCE   = "inference"
    _DONE        = "done"
    _ERROR       = "error"

    file_status: dict[str, dict] = {
        w.name: {"idx": i, "status": _PENDING,
                 "chunk": 0, "n_chunks": 0, "chunk_times": [], "t_last_chunk": None,
                 "n_clips": 0, "n_pulses": 0, "total_s": 0.0, "error": ""}
        for i, w in enumerate(wav_files, 1)
    }
    status_lock  = threading.Lock()
    n_ready      = [0]
    file_times:  list[float] = []
    t_run_start  = time.perf_counter()
    n_workers    = min(N_FILE_WORKERS, N)

    from rich.live  import Live
    from rich.panel import Panel

    def _build_display() -> Panel:
        with status_lock:
            counts  = Counter(st["status"] for st in file_status.values())
            done    = counts[_DONE] + counts[_ERROR]
            active  = counts[_CLASSIFYING] + counts[_INFERENCE]
            waiting = counts[_PENDING]
            ready   = n_ready[0]
            elapsed = time.perf_counter() - t_run_start

            if file_times and done > 0:
                avg_s   = sum(file_times) / len(file_times)
                eta_s   = max(0.0, (N - done) * avg_s / n_workers)
                eta_str = _fmt_eta(eta_s)
            else:
                eta_str = "calculating..."

            tbl = Table(box=rich_box.SIMPLE, show_header=False,
                        padding=(0, 1), expand=True)
            tbl.add_column("idx",  style="dim", width=12, no_wrap=True)
            tbl.add_column("name", width=36,    no_wrap=True)
            tbl.add_column("detail", ratio=1)

            if ready < n_workers:
                bar = "█" * ready + "░" * (n_workers - ready)
                tbl.add_row("", "[bold]Loading TF model[/bold]",
                            f"[cyan]{bar}[/cyan]  {ready}/{n_workers} workers ready")
                tbl.add_row("", "", "")

            for w in [w for w in wav_files
                      if file_status[w.name]["status"] in (_CLASSIFYING, _INFERENCE)]:
                st = file_status[w.name]
                if st["status"] == _CLASSIFYING:
                    c, nc = st["chunk"], st["n_chunks"]
                    ts    = st["chunk_times"]
                    avg   = f"  ~{sum(ts)/len(ts):.1f}s/chunk" if ts else ""
                    detail = f"chunk [bold]{c}/{nc}[/bold]{avg}"
                else:
                    detail = "[dim]inference...[/dim]"
                tbl.add_row(f"[{st['idx']:>4}/{N}]", w.name, detail)

            recent = [w for w in reversed(wav_files)
                      if file_status[w.name]["status"] in (_DONE, _ERROR)][:6]
            if recent:
                tbl.add_row("", "", "[dim]── recent ──[/dim]")
                for w in recent:
                    st = file_status[w.name]
                    if st["status"] == _DONE:
                        det = (f"[green]✓[/green]  "
                               f"{st['n_clips']} clip(s)  "
                               f"{st['n_pulses']} pulses  "
                               f"[dim]{st['total_s']:.1f}s[/dim]")
                    else:
                        det = f"[red]✗  {st['error'][:50]}[/red]"
                    tbl.add_row(f"[dim][{st['idx']:>4}/{N}][/dim]",
                                f"[dim]{w.name}[/dim]", det)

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
    all_clip_paths:    list[Path] = []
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
                                parts = msg.split(); nums = parts[1].split("/")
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
                futures = {
                    pool.submit(_proc_classify_legacy, w, site, import_root, pad_s):
                        (w, time.perf_counter())
                    for w in wav_files
                }

                for future in as_completed(futures):
                    wav_path, t0 = futures[future]
                    total_s = time.perf_counter() - t0
                    try:
                        fa, fr, pr, rr, cp, err = future.result()
                    except Exception as exc:
                        fa, fr, pr, rr, cp, err = [], [], [], [], [], str(exc)

                    with status_lock:
                        st = file_status[wav_path.name]
                        if err:
                            st.update({"status": _ERROR, "error": err,
                                       "total_s": total_s})
                            failed.append((wav_path.name, err))
                        else:
                            st.update({"status":   _DONE,
                                       "n_clips":  len(cp),
                                       "n_pulses": len(pr),
                                       "total_s":  total_s})
                            file_times.append(total_s)
                            all_file_accepted.extend(fa)
                            all_file_rejected.extend(fr)
                            all_pulse_rows.extend(pr)
                            all_rejected_rows.extend(rr)
                            all_clip_paths.extend(cp)

                    live.update(_build_display())

        finally:
            progress_q.put(None)
            printer_thread.join()

    return (all_file_accepted, all_file_rejected,
            all_pulse_rows, all_rejected_rows,
            all_clip_paths, failed)


# ── Summary display ───────────────────────────────────────────────────────────

def _print_summary(
    wav_files:          list[Path],
    file_accepted_rows: list[dict],
    file_rejected_rows: list[dict],
    n_fa: int, n_fr: int, n_p: int, n_r: int,
    n_clips_total:      int,
    failed:             list[tuple[str, str]],
    excel_path:         Path,
) -> None:
    console.print()

    tbl = Table(
        box=rich_box.SIMPLE_HEAVY, show_header=True, header_style="bold white",
        title="Classification results",
    )
    tbl.add_column("Source File",    style="cyan", no_wrap=True)
    tbl.add_column("Result",         justify="center")
    tbl.add_column("Clips",          justify="right")
    tbl.add_column("Accepted Pulses",justify="right")

    # Map source filename → counts from returned rows
    clips_by_source: dict[str, int] = {}
    pulses_by_source: dict[str, int] = {}
    for r in file_accepted_rows:
        # We can't directly map clip filenames back to source files in this summary,
        # so we use the per-file clip_paths count stored during the run.
        pass

    err_map = dict(failed)
    for w in wav_files:
        if w.name in err_map:
            tbl.add_row(w.name, "[red]error[/red]", "—", err_map[w.name][:50])
        else:
            tbl.add_row(w.name, "[green]done[/green]", "—", "—")

    console.print(tbl)

    console.print(
        f"\n  Clips written:  [bold green]{n_clips_total}[/bold green]\n"
        f"  File rows  → accepted: [bold]{n_fa}[/bold]  rejected/silent: [bold]{n_fr}[/bold]\n"
        f"  Pulse rows → accepted: [bold]{n_p}[/bold]   rejected: [bold]{n_r}[/bold]"
    )
    console.print(f"  [dim]Excel:[/dim] [cyan]{excel_path}[/cyan]")

    if failed:
        console.print(f"\n  [red]Failed ({len(failed)}):[/red]")
        for name, err in failed:
            console.print(f"    [red]{name}:[/red] {err}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Legacy bat pipeline — classify 10-min recordings, extract pass clips, update Excel",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--debug",      action="store_true",
                        help="Save annotated debug PNG for every pulse candidate")
    parser.add_argument("--reset-root", action="store_true",
                        help="Clear the saved import root and prompt for a new one")
    parser.add_argument("--pad",        type=float, default=_PAD_S_DEFAULT, metavar="SECS",
                        help="Padding (seconds) added before and after each pass clip")
    parser.add_argument("--reprocess",  action="store_true",
                        help="Ignore the processed-files log and reprocess all source files")
    args = parser.parse_args()

    console.rule("[bold]Bat Analysis — Legacy Ingest[/bold]")

    settings  = _load_settings()
    processed = set() if args.reprocess else _load_processed()

    if args.reset_root:
        settings.pop("import_root", None)
        _save_settings(settings)
        console.print("  [dim]Import root cleared.[/dim]")

    # 1. Import root
    import_root = _ensure_import_root(settings)

    # 2. Site selection
    _site_key, site = _select_site(settings)
    console.print(f"  Site: [cyan]{site['name']}[/cyan]\n")

    # 3. Source folder (10-minute recordings)
    source = _prompt_folder(
        "Drag the folder of 10-minute WAV recordings into this window, then press Enter"
    )
    if source is None:
        console.print("  [yellow]No folder provided — exiting.[/yellow]")
        return

    # 4. Collect source WAVs, skip already-processed files
    all_wavs = sorted(f for f in source.iterdir() if f.suffix.upper() == ".WAV")
    if not all_wavs:
        console.print("  [yellow]No WAV files found.[/yellow]")
        return

    to_process = [w for w in all_wavs if str(w.resolve()) not in processed]
    n_skipped  = len(all_wavs) - len(to_process)

    console.print(f"\n  Found [bold]{len(all_wavs)}[/bold] source recording(s)")
    if n_skipped:
        console.print(f"  [dim]{n_skipped} already processed — skipping[/dim]")
    if not to_process:
        console.print("  [green]All source files already processed — nothing to do.[/green]")
        return

    console.print(
        f"\n  Processing [bold]{len(to_process)}[/bold] file(s) with "
        f"[bold]{N_FILE_WORKERS}[/bold] workers  |  "
        f"pass clip padding: [bold]{args.pad}[/bold] s\n"
    )

    # 5. Classify + extract (parallel, one source file per worker)
    excel_path = import_root / EXCEL_FILENAME
    already_in_xl = load_existing_filenames(excel_path)

    file_accepted, file_rejected, pulse_rows, rejected_rows, clip_paths, failed = \
        _run_classification(to_process, site, import_root, args.pad, debug=args.debug)

    # Filter out any clips already in Excel (handles re-run after partial failure)
    file_accepted = [r for r in file_accepted if r.get("filename") not in already_in_xl]
    file_rejected = [r for r in file_rejected if r.get("filename") not in already_in_xl]
    pulse_rows    = [r for r in pulse_rows    if r.get("filename") not in already_in_xl]
    rejected_rows = [r for r in rejected_rows if r.get("filename") not in already_in_xl]

    # 6. Write / append Excel
    from rich.status import Status as _Status
    console.print()
    with _Status("[bold]Writing Excel...[/bold]", console=console, spinner="dots") as _st:
        def _prog(msg: str) -> None:
            _st.update(f"[bold]Writing Excel[/bold]  [dim]{msg}[/dim]")
        n_fa, n_fr, n_p, n_r = build_or_append(
            excel_path, file_accepted, file_rejected, pulse_rows, rejected_rows,
            _progress=_prog,
        )

    # 7. Mark successfully processed source files
    succeeded = {str(w.resolve()) for w in to_process
                 if w.name not in {n for n, _ in failed}}
    processed |= succeeded
    _save_processed(processed)

    # 8. Summary
    _print_summary(
        to_process, file_accepted, file_rejected,
        n_fa, n_fr, n_p, n_r,
        n_clips_total=len(clip_paths),
        failed=failed,
        excel_path=excel_path,
    )


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
