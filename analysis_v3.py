#!/usr/bin/env python3
"""
analysis_v3.py — Interactive analysis and charting for Bat_Data_v1.xlsx.

Drop any processed WAV from the project to locate the data automatically,
or run without arguments to use the configured import root.

Analyses available:
    1. Activity over time       — nightly pass counts per site, coloured by species
    2. Species composition      — pass totals per species, split by site
    3. Temperature vs activity  — scatter of temperature vs pass count per recording
    4. Acoustic parameters      — violin plots of Fc / BW / duration per species
    5. Single-file spectrogram  — annotated spectrogram for the dropped WAV

All plots are saved to {import_root}/Analyses/ as PNG files.

Usage:
    python analysis_v3.py                    # menu-driven, uses saved import root
    python analysis_v3.py /path/to/file.WAV  # locate project from the WAV path
    python analysis_v3.py --all              # generate all charts non-interactively
"""

import argparse
import json
import shlex
import sys
import warnings
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # no display needed — we save PNGs
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
from matplotlib.colors import to_rgba
from rich.console import Console
from rich.table import Table
from rich import box as rich_box
import questionary

from bat_config import SPECIES_INFO, SPECIES_COLOURS, SITE_INFO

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

EXCEL_FILENAME  = "Bat_Data_v1.xlsx"
ANALYSES_FOLDER = "Analyses"
CONFIG_DIR      = Path(__file__).parent / "config"
SETTINGS_FILE   = CONFIG_DIR / "settings.json"

# Fallback colour for species not in SPECIES_COLOURS
_FALLBACK_COLOUR = "#aaaaaa"

# Plotting style
plt.rcParams.update({
    "font.family":        "sans-serif",
    "font.size":          10,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.grid":          True,
    "grid.alpha":         0.35,
    "figure.dpi":         150,
    "savefig.bbox":       "tight",
    "savefig.pad_inches": 0.15,
})


# ── Data loading ──────────────────────────────────────────────────────────────

def load_excel(excel_path: Path) -> dict[str, pd.DataFrame]:
    """
    Load all four sheets from Bat_Data_v1.xlsx.
    Returns a dict keyed by short names: file_acc, file_rej, pulse_acc, pulse_rej.
    """
    console.print(f"  Loading [cyan]{excel_path.name}[/cyan]  ", end="")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        file_acc  = pd.read_excel(excel_path, sheet_name="File - Accepted",  engine="openpyxl")
        file_rej  = pd.read_excel(excel_path, sheet_name="File - Rejected",  engine="openpyxl")
        pulse_acc = pd.read_excel(excel_path, sheet_name="Pulse - Accepted", engine="openpyxl")
        pulse_rej = pd.read_excel(excel_path, sheet_name="Pulse - Rejected", engine="openpyxl")

    # Normalise datetime columns
    for df in (file_acc, file_rej):
        if "Recording Start" in df.columns:
            df["recording_dt"] = pd.to_datetime(df["Recording Start"], errors="coerce")
        if "Date" in df.columns:
            df["date_str"] = df["Date"].astype(str)

    for df in (pulse_acc, pulse_rej):
        if "Detection Time" in df.columns:
            df["detection_dt"] = pd.to_datetime(df["Detection Time"], errors="coerce")

    n_files  = len(file_acc) + len(file_rej)
    n_pulses = len(pulse_acc)
    console.print(f"[green]✓[/green]  {n_files} file rows  |  {n_pulses} accepted pulses")
    return dict(file_acc=file_acc, file_rej=file_rej,
                pulse_acc=pulse_acc, pulse_rej=pulse_rej)


def _species_colour(code: str) -> str:
    return SPECIES_COLOURS.get(code, _FALLBACK_COLOUR)


def _species_label(code: str) -> str:
    common = SPECIES_INFO.get(code, (code, ""))[0]
    return f"{code}  {common}" if common else code


# ── Project root discovery ────────────────────────────────────────────────────

def _find_import_root_from_wav(wav_path: Path) -> Path | None:
    """
    Walk up from a WAV file to find the import root (the folder that contains
    Bat_Data_v1.xlsx).  Expects: import_root/site_folder/YYYYMMDD/file.WAV
    """
    # Try up to 5 levels up
    p = wav_path.resolve()
    for _ in range(5):
        p = p.parent
        if (p / EXCEL_FILENAME).exists():
            return p
    return None


def _load_settings() -> dict:
    if SETTINGS_FILE.exists():
        with open(SETTINGS_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _resolve_import_root(wav_arg: str | None) -> Path | None:
    if wav_arg:
        wav = Path(wav_arg.strip("'\" "))
        if wav.exists():
            root = _find_import_root_from_wav(wav)
            if root:
                return root
            console.print(f"  [yellow]Could not locate {EXCEL_FILENAME} from {wav.name}[/yellow]")

    settings = _load_settings()
    cached   = settings.get("import_root")
    if cached and Path(cached).is_dir():
        return Path(cached)

    console.print("  [red]No import root found.[/red]  "
                  "Run Bat_Analysis_v3.py first to configure it, "
                  "or drag a processed WAV file as an argument.")
    return None


# ── Output folder ─────────────────────────────────────────────────────────────

def _analyses_dir(import_root: Path) -> Path:
    d = import_root / ANALYSES_FOLDER
    d.mkdir(exist_ok=True)
    return d


# ── Plot 1: Activity over time ────────────────────────────────────────────────

def plot_activity_over_time(data: dict, out_dir: Path,
                            species_filter: list[str] | None = None) -> Path:
    """
    Stacked bar chart: nightly pass counts per site, species-stacked within each bar.
    One panel per site, sharing the time axis.
    Pass species_filter to restrict to a subset of species.
    """
    fa = data["file_acc"].copy()
    if fa.empty or "recording_dt" not in fa.columns:
        console.print("  [yellow]No accepted file data — skipping activity chart.[/yellow]")
        return None

    fa["night"] = fa["recording_dt"].dt.normalize()   # midnight of the recording date
    fa["site"]  = fa.get("Site", fa.get("site", pd.Series(["Unknown"] * len(fa))))

    # Sum passes per (night, site, majority species)
    col_sp = "Majority Species Code" if "Majority Species Code" in fa.columns else "majority_species_code"
    col_np = "Passes" if "Passes" in fa.columns else "n_passes"

    if col_sp not in fa.columns or col_np not in fa.columns:
        console.print("  [yellow]Missing columns — skipping activity chart.[/yellow]")
        return None

    fa = fa.rename(columns={col_sp: "sp_code", col_np: "n_passes"})
    fa["n_passes"] = pd.to_numeric(fa["n_passes"], errors="coerce").fillna(0)
    fa["sp_code"]  = fa["sp_code"].fillna("Unknown")

    if species_filter:
        fa = fa[fa["sp_code"].isin(species_filter)]
        if fa.empty:
            console.print("  [yellow]No data for the selected species.[/yellow]")
            return None

    sites  = sorted(fa["site"].unique())
    nights = sorted(fa["night"].unique())
    if not nights:
        return None

    all_species = [s for s in fa["sp_code"].unique() if s and s != "Unknown"]
    all_species.sort()

    n_sites = len(sites)
    fig, axes = plt.subplots(n_sites, 1, figsize=(max(10, len(nights) * 0.6 + 2), 4 * n_sites),
                              sharex=True, squeeze=False)
    sp_title = (
        "  —  " + ", ".join(_species_label(s) for s in species_filter)
        if species_filter and len(species_filter) <= 4
        else ("  —  selected species" if species_filter else "")
    )
    fig.suptitle(f"Bat Pass Activity Over Time{sp_title}", fontsize=13, fontweight="bold", y=1.01)

    x = np.arange(len(nights))
    night_labels = [n.strftime("%d %b") for n in nights]

    for ax_row, site in zip(axes, sites):
        ax = ax_row[0]
        site_df = fa[fa["site"] == site]

        bottoms = np.zeros(len(nights))
        for sp in all_species:
            sp_df    = site_df[site_df["sp_code"] == sp]
            nightly  = sp_df.groupby("night")["n_passes"].sum().reindex(nights, fill_value=0).values
            colour   = _species_colour(sp)
            ax.bar(x, nightly, bottom=bottoms, width=0.75,
                   color=colour, label=sp, alpha=0.85)
            bottoms += nightly

        # Total activity line
        total = site_df.groupby("night")["n_passes"].sum().reindex(nights, fill_value=0).values
        ax.plot(x, total, color="white", lw=1.5, zorder=5)
        ax.plot(x, total, color="#333333", lw=1.0, zorder=6, alpha=0.6)

        ax.set_ylabel("Passes", fontsize=9)
        ax.set_title(site, fontsize=10, fontweight="bold", loc="left")
        ax.set_xticks(x)
        ax.set_xticklabels(night_labels, rotation=45, ha="right", fontsize=8)
        ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=5))

    # Shared legend
    handles = [mpatches.Patch(color=_species_colour(sp), label=_species_label(sp))
               for sp in all_species]
    if handles:
        fig.legend(handles=handles, loc="upper right", fontsize=8,
                   framealpha=0.9, title="Species", title_fontsize=8)

    if species_filter:
        sp_slug = "_".join(species_filter)
        fname = f"activity_over_time_{sp_slug}.png"
    else:
        fname = "activity_over_time.png"
    out = out_dir / fname
    fig.savefig(out)
    plt.close(fig)
    return out


# ── Plot 2: Species composition ───────────────────────────────────────────────

def plot_species_composition(data: dict, out_dir: Path) -> Path:
    """
    Horizontal stacked bar chart: pass totals per species, one bar per site.
    Species with < 1% of total passes at a site are grouped into 'Other'.
    """
    fa = data["file_acc"].copy()
    if fa.empty:
        return None

    col_sp = "Majority Species Code" if "Majority Species Code" in fa.columns else "majority_species_code"
    col_np = "Passes" if "Passes" in fa.columns else "n_passes"
    col_si = "Site" if "Site" in fa.columns else "site"

    if not all(c in fa.columns for c in (col_sp, col_np, col_si)):
        return None

    fa = fa.rename(columns={col_sp: "sp_code", col_np: "n_passes", col_si: "site"})
    fa["n_passes"] = pd.to_numeric(fa["n_passes"], errors="coerce").fillna(0)
    fa["sp_code"]  = fa["sp_code"].fillna("Unknown")

    sites = sorted(fa["site"].unique())
    fig, axes = plt.subplots(1, len(sites), figsize=(6 * len(sites), 5), squeeze=False)
    fig.suptitle("Species Composition by Site", fontsize=13, fontweight="bold")

    for ax, site in zip(axes[0], sites):
        counts = (fa[fa["site"] == site]
                  .groupby("sp_code")["n_passes"].sum()
                  .sort_values(ascending=False))
        total = counts.sum()
        if total == 0:
            ax.set_title(site)
            continue

        # Group species < 2% into "Other"
        threshold = 0.02 * total
        main = counts[counts >= threshold]
        other_sum = counts[counts < threshold].sum()
        if other_sum > 0:
            main["Other"] = other_sum

        colours = [_species_colour(sp) if sp != "Other" else _FALLBACK_COLOUR
                   for sp in main.index]
        wedges, texts, autotexts = ax.pie(
            main.values, labels=None, colors=colours,
            autopct=lambda p: f"{p:.0f}%" if p >= 4 else "",
            pctdistance=0.75, startangle=90,
            wedgeprops=dict(linewidth=0.5, edgecolor="white"),
        )
        for at in autotexts:
            at.set_fontsize(8)

        ax.set_title(f"{site}\n{int(total)} passes", fontsize=9, fontweight="bold")

        # Legend inside axis
        labels = [_species_label(sp) if sp != "Other" else "Other (<2%)"
                  for sp in main.index]
        ax.legend(wedges, labels, loc="lower center",
                  bbox_to_anchor=(0.5, -0.22), fontsize=7,
                  ncol=2, framealpha=0.8)

    out = out_dir / "species_composition.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ── Plot 3: Temperature vs activity ──────────────────────────────────────────

def plot_temperature_vs_activity(data: dict, out_dir: Path) -> Path:
    """
    Scatter plot: temperature (°C) vs pass count per recording file.
    Points coloured by site; one trend line per site plus an overall fit.
    """
    fa = data["file_acc"].copy()
    if fa.empty:
        return None

    col_temp = "Temperature (°C)" if "Temperature (°C)" in fa.columns else "temperature_c"
    col_np   = "Passes" if "Passes" in fa.columns else "n_passes"
    col_si   = "Site"   if "Site"   in fa.columns else "site"

    if not all(c in fa.columns for c in (col_temp, col_np, col_si)):
        return None

    fa = fa.rename(columns={col_temp: "temp", col_np: "n_passes", col_si: "site"})
    fa["temp"]    = pd.to_numeric(fa["temp"],    errors="coerce")
    fa["n_passes"]= pd.to_numeric(fa["n_passes"],errors="coerce")
    fa = fa.dropna(subset=["temp", "n_passes"])

    if fa.empty:
        console.print("  [yellow]No temperature data — skipping temperature chart.[/yellow]")
        return None

    site_colours = {}
    palette = ["#4e9af1", "#f0ad4e", "#5cb85c", "#d9534f", "#9b59b6"]
    for i, site in enumerate(sorted(fa["site"].unique())):
        site_colours[site] = palette[i % len(palette)]

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.suptitle("Temperature vs Bat Activity", fontsize=13, fontweight="bold")

    for site, sdf in fa.groupby("site"):
        colour = site_colours[site]
        ax.scatter(sdf["temp"], sdf["n_passes"], color=colour,
                   alpha=0.65, s=35, label=site, zorder=3)
        if len(sdf) >= 3:
            z = np.polyfit(sdf["temp"], sdf["n_passes"], 1)
            xs = np.linspace(sdf["temp"].min(), sdf["temp"].max(), 100)
            ax.plot(xs, np.polyval(z, xs), color=colour, lw=1.5, alpha=0.8)

    # Overall trend
    if len(fa) >= 5:
        z = np.polyfit(fa["temp"], fa["n_passes"], 1)
        xs = np.linspace(fa["temp"].min(), fa["temp"].max(), 100)
        r  = np.corrcoef(fa["temp"], fa["n_passes"])[0, 1]
        ax.plot(xs, np.polyval(z, xs), color="#333333", lw=2,
                linestyle="--", label=f"Overall trend  (r = {r:.2f})", zorder=5)

    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Passes per recording")
    ax.legend(fontsize=8, framealpha=0.85)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    out = out_dir / "temperature_vs_activity.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ── Plot 4: Acoustic parameters ───────────────────────────────────────────────

def plot_acoustic_params(data: dict, out_dir: Path) -> Path:
    """
    Violin plots of peak frequency, call bandwidth, and call duration per species.
    Only species with ≥ 5 accepted pulses are shown.
    """
    pa = data["pulse_acc"].copy()
    if pa.empty:
        return None

    col_sp  = "Species Code"          if "Species Code"          in pa.columns else "species_code"
    col_fc  = "Fc — Peak Freq (kHz)"  if "Fc — Peak Freq (kHz)"  in pa.columns else "peak_freq_khz"
    col_bw  = "Bandwidth (kHz)"       if "Bandwidth (kHz)"        in pa.columns else "bw_khz"
    col_dur = "Call Duration (ms)"    if "Call Duration (ms)"     in pa.columns else "call_duration_ms"

    needed = [c for c in (col_sp, col_fc, col_bw, col_dur) if c in pa.columns]
    if len(needed) < 2:
        return None

    pa = pa.rename(columns={col_sp: "sp", col_fc: "fc", col_bw: "bw", col_dur: "dur"})
    for c in ("fc", "bw", "dur"):
        if c in pa.columns:
            pa[c] = pd.to_numeric(pa[c], errors="coerce")

    counts = pa.groupby("sp").size()
    species = sorted(counts[counts >= 5].index)
    if not species:
        return None

    params = [c for c in ("fc", "bw", "dur") if c in pa.columns]
    labels = {"fc": "Peak Freq (kHz)", "bw": "Bandwidth (kHz)", "dur": "Call Duration (ms)"}

    fig, axes = plt.subplots(1, len(params), figsize=(5 * len(params), max(4, len(species) * 0.45 + 2)))
    fig.suptitle("Acoustic Parameters by Species", fontsize=13, fontweight="bold")
    if len(params) == 1:
        axes = [axes]

    y_pos    = np.arange(len(species))
    colours  = [_species_colour(sp) for sp in species]

    for ax, param in zip(axes, params):
        groups = [pa.loc[pa["sp"] == sp, param].dropna().values for sp in species]

        parts = ax.violinplot(groups, positions=y_pos, vert=False,
                              showmedians=True, showextrema=False)

        for i, (pc, colour) in enumerate(zip(parts["bodies"], colours)):
            pc.set_facecolor(colour)
            pc.set_edgecolor("white")
            pc.set_alpha(0.75)
        parts["cmedians"].set_color("#333333")
        parts["cmedians"].set_linewidth(1.5)

        ax.set_yticks(y_pos)
        ax.set_yticklabels([_species_label(sp) for sp in species], fontsize=8)
        ax.set_xlabel(labels[param])
        ax.invert_yaxis()

    out = out_dir / "acoustic_parameters.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ── Plot 5: Single-file spectrogram ──────────────────────────────────────────

def plot_spectrogram_clean(
    wav_path: Path,
    data: dict | None,
    out_dir: Path,
    show_annotations: bool = True,
    window_ms: float = 0,
    freq_low_khz: float = 20.0,
    freq_high_khz: float = 90.0,
    species_code: str = "",
) -> list[Path]:
    """
    High-quality spectrogram for a single WAV file.

    window_ms sets the pixel scale: 1000 px = window_ms of audio.
    Images are capped at 10,000 px wide; longer recordings are split into
    separate numbered segment files.  Each call generates a unique timestamp
    ref so files are never overwritten.

    Returns a list of saved Path objects (one per segment).
    """
    _DPI     = 600
    _HEIGHT  = 1500    # px — fixed height
    _MAX_W   = 5_000 # px — max width per file

    try:
        from scipy.io import wavfile as _wf
        from scipy.signal import spectrogram as _spec
    except ImportError:
        console.print("  [yellow]scipy not available — cannot generate spectrograms.[/yellow]")
        return []

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sr, raw = _wf.read(str(wav_path))
        if raw.ndim > 1:
            raw = raw[:, 0]
        if np.issubdtype(raw.dtype, np.integer):
            audio = raw.astype(np.float32) / np.iinfo(raw.dtype).max
        else:
            audio = raw.astype(np.float32)
    except Exception as exc:
        console.print(f"  [red]Could not read {wav_path.name}: {exc}[/red]")
        return []

    nperseg  = max(256, min(1024, sr // 375))
    noverlap = nperseg * 3 // 4

    freqs, times, Sxx = _spec(
        audio, fs=sr, nperseg=nperseg, noverlap=noverlap,
        window="hann", scaling="density",
    )

    # Frequency band — cap at Nyquist (sr/2)
    nyquist_khz = sr / 2000.0
    lo_hz = freq_low_khz * 1000.0
    hi_hz = min(freq_high_khz, nyquist_khz) * 1000.0
    mask      = (freqs >= lo_hz) & (freqs <= hi_hz)
    freqs_khz = freqs[mask] / 1000.0
    if freqs_khz.size == 0:
        console.print("  [red]No FFT bins in the requested frequency range.[/red]")
        return []
    console.print(
        f"  [dim]Sample rate {sr/1000:.0f} kHz  →  "
        f"Nyquist {nyquist_khz:.0f} kHz  |  "
        f"Plotting {freqs_khz[0]:.0f}–{freqs_khz[-1]:.0f} kHz[/dim]"
    )
    Sxx_db = 10 * np.log10(np.maximum(Sxx[mask, :], 1e-20))

    # Noise reduction: per-bin 10th-percentile subtraction
    # Per-bin noise floor: 30th percentile across time.  Bat calls are brief so
    # the 30th percentile is still dominated by background noise frames even in
    # active recordings, but it cuts the floor much more aggressively than 10%.
    noise_floor = np.percentile(Sxx_db, 30, axis=1, keepdims=True)
    Sxx_db      = np.maximum(Sxx_db - noise_floor, 0.0)

    # Normalise to [0, 1] then apply a power curve (gamma > 1) so residual
    # near-zero noise gets pushed hard to black while the call stays bright.
    # gamma=2: noise at 10% of peak → 0.01; call at 80% of peak → 0.64.
    _peak = np.percentile(Sxx_db, 99.5)
    if _peak > 0:
        Sxx_db = np.power(np.clip(Sxx_db / _peak, 0.0, 1.0), 3.0)
    vmax = 1.0

    # Frequency axis ticks within the chosen range
    all_ticks = [10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100]
    freq_ticks = [t for t in all_ticks if freqs_khz[0] <= t <= freqs_khz[-1]]

    # ── Pixel scale and segmentation ─────────────────────────────────────────
    duration_ms = len(audio) / sr * 1000.0

    if window_ms > 0:
        px_per_ms = 1000.0 / window_ms
    else:
        # Auto: fit whole file into 1500–6000 px
        auto_px   = max(1500, min(6000, int(duration_ms * 2)))
        px_per_ms = auto_px / duration_ms

    total_px      = duration_ms * px_per_ms
    ms_per_seg    = _MAX_W / px_per_ms          # how many ms fit in one 10k-px image
    seg_dur_s     = ms_per_seg / 1000.0
    n_segs        = max(1, int(np.ceil(len(audio) / sr / seg_dur_s)))

    # Each generation gets its own folder: YYYYMMDD_HHMMSS_SPECIES
    ref      = datetime.now().strftime("%Y%m%d_%H%M%S")
    sp_tag   = species_code.strip() or "unknown"
    spec_dir = out_dir / "spectrograms" / f"{ref}_{sp_tag}"
    spec_dir.mkdir(parents=True, exist_ok=True)

    # Collect pass data once for the whole file
    pass_groups: list[tuple[float, float, str]] = []
    if show_annotations and data is not None:
        pa      = data["pulse_acc"]
        col_fn  = "Filename"         if "Filename"         in pa.columns else "filename"
        col_t   = "Time in File (s)" if "Time in File (s)" in pa.columns else "detection_time_s"
        col_sp  = "Species Code"     if "Species Code"     in pa.columns else "species_code"
        col_pid = "Pass ID"          if "Pass ID"          in pa.columns else "pass_id"
        if col_fn in pa.columns:
            fp = pa[pa[col_fn] == wav_path.name].copy()
            if not fp.empty and col_pid in fp.columns:
                fp[col_t]   = pd.to_numeric(fp[col_t],   errors="coerce")
                fp[col_pid] = pd.to_numeric(fp[col_pid], errors="coerce")
                for _pid, grp in fp.groupby(col_pid):
                    t0 = grp[col_t].min()
                    t1 = grp[col_t].max()
                    sp = grp[col_sp].mode().iloc[0] if col_sp in grp.columns else "?"
                    pass_groups.append((t0, t1, sp))

    saved: list[Path] = []

    for seg_i in range(n_segs):
        t_start  = seg_i * seg_dur_s
        t_end    = min((seg_i + 1) * seg_dur_s, len(audio) / sr)
        seg_ms   = (t_end - t_start) * 1000.0
        seg_w_px = max(1, int(seg_ms * px_per_ms))

        t_mask   = (times >= t_start - 1e-4) & (times <= t_end + 1e-4)
        t_seg    = times[t_mask]
        Sxx_seg  = Sxx_db[:, t_mask]

        fig_w_in = seg_w_px / _DPI
        fig_h_in = _HEIGHT  / _DPI

        with plt.rc_context({"axes.grid": True}):
            fig, ax = plt.subplots(figsize=(fig_w_in, fig_h_in))
        fig.patch.set_facecolor("#0d0d0d")
        ax.set_facecolor("#0d0d0d")
        fig.subplots_adjust(left=0.04, right=1.0, top=0.93, bottom=0.10)

        if t_seg.size > 0:
            ax.pcolormesh(
                t_seg, freqs_khz, Sxx_seg,
                cmap="inferno", vmin=0.0, vmax=vmax,
                shading="gouraud", rasterized=True,
            )

        ax.set_yscale("log")
        ax.set_yticks(freq_ticks)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_locator(mticker.LogLocator(subs="auto", numticks=10))
        ax.grid(True, which="major", color="#444444", linewidth=0.5, alpha=0.6)
        ax.grid(True, which="minor", color="#333333", linewidth=0.3, alpha=0.4)
        ax.set_ylim(freqs_khz[0], freqs_khz[-1])
        ax.set_xlim(t_start, t_end)

        # X-axis ticks aligned to window_ms; show in ms when zoomed in
        if window_ms > 0:
            tick_s = window_ms / 1000.0
            ax.xaxis.set_major_locator(mticker.MultipleLocator(tick_s))
            if window_ms < 1000:
                # Display in milliseconds so labels read "50", "100" not "0.050", "0.100"
                ax.xaxis.set_major_formatter(
                    mticker.FuncFormatter(lambda x, _: f"{x * 1000:.0f}")
                )
                x_label = "Time (ms)"
            else:
                decimals = max(0, -int(np.floor(np.log10(tick_s))))
                ax.xaxis.set_major_formatter(
                    mticker.FormatStrFormatter(f"%.{decimals}f")
                )
                x_label = "Time (s)"
        else:
            x_label = "Time (s)"

        ax.set_ylabel("kHz",      color="white", fontsize=9)
        ax.set_xlabel(x_label,    color="white", fontsize=9)
        ax.tick_params(colors="white", labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor("#444444")

        title = wav_path.name
        if n_segs > 1:
            title += f"   [{t_start*1000:.0f}–{t_end*1000:.0f} ms]"
        ax.set_title(title, color="white", fontsize=9, fontweight="bold", pad=4)

        # Annotations visible in this segment
        for t0, t1, sp in pass_groups:
            if t1 < t_start or t0 > t_end:
                continue
            c = _species_colour(sp)
            ax.axvspan(max(t0 - 0.005, t_start), min(t1 + 0.005, t_end),
                       ymin=0.0, ymax=0.03,
                       color=c, alpha=0.95, zorder=5, linewidth=0)
            mid = (max(t0, t_start) + min(t1, t_end)) / 2
            ax.text(mid, freqs_khz[0] * 1.15, sp,
                    color=c, fontsize=7, ha="center", va="bottom",
                    fontweight="bold", zorder=6)

        if n_segs == 1:
            fname = f"{wav_path.stem}.png"
        else:
            fname = f"{wav_path.stem}_{seg_i + 1:03d}.png"

        out = spec_dir / fname
        fig.savefig(out, dpi=_DPI, facecolor=fig.get_facecolor())
        plt.close(fig)
        saved.append(out)
        console.print(f"  [dim]  {fname}  ({seg_w_px:,} × {_HEIGHT} px)[/dim]")

    return saved


# ── Plot 6: Combined spectrogram + ZC ────────────────────────────────────────

def _compute_zc_full(
    audio: np.ndarray,
    sr:    int,
    freq_lo_hz: float,
    freq_hi_hz: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute interpolated, amplitude-gated zero-crossing points for a full audio
    array.  Returns (times_s, freqs_khz) using real (non-compressed) time so
    the ZC panel shares the same x-axis as the spectrogram.
    """
    filtered  = _zc_highpass(audio, sr, freq_lo_hz)
    win       = max(1, int(0.5e-3 * sr))
    envelope  = np.convolve(np.abs(filtered), np.ones(win) / win, mode="same")

    noise_floor = float(np.percentile(envelope, 20))
    # In-signal peak: 99th pct of envelope where RMS > noise (rough call mask)
    call_mask = envelope > noise_floor * 3
    sig_peak  = float(np.percentile(envelope[call_mask], 99)) if call_mask.any() else float(envelope.max())
    amp_thresh = max(noise_floor * 6.0, sig_peak * 0.10)

    signs = np.sign(filtered).astype(np.int8)
    signs[signs == 0] = 1
    xi = np.where(np.diff(signs) != 0)[0]
    if len(xi) < 2:
        return np.array([]), np.array([])

    a     = np.abs(filtered[xi].astype(np.float64))
    b     = np.abs(filtered[np.minimum(xi + 1, len(filtered) - 1)].astype(np.float64))
    denom = a + b
    frac  = np.where(denom > 0, a / denom, 0.5)
    xf    = xi.astype(np.float64) + frac

    dt    = np.diff(xf) / sr
    dt    = np.maximum(dt, 1.0 / sr)
    freqs = 1.0 / (2.0 * dt)
    t_mid = (xf[:-1] + xf[1:]) / (2.0 * sr)

    mid_idx = np.clip((xi[:-1] + xi[1:]) // 2, 0, len(envelope) - 1)
    amp     = envelope[mid_idx]

    mask = (freqs >= freq_lo_hz) & (freqs <= freq_hi_hz) & (amp >= amp_thresh)
    return t_mid[mask], freqs[mask] / 1000.0


def plot_combined(
    wav_path:         Path,
    data:             dict | None,
    out_dir:          Path,
    show_annotations: bool  = True,
    window_ms:        float = 0,
    freq_low_khz:     float = 20.0,
    freq_high_khz:    float = 90.0,
    species_code:     str   = "",
    remove_silence:   bool  = False,
) -> list[Path]:
    """
    Combined spectrogram (top) + zero-crossing (bottom) image, segmented the
    same way as plot_spectrogram_clean so files are never more than _MAX_W px
    wide.  Both panels share the same time axis.
    """
    _DPI     = 600
    _SPEC_PX = 1200   # spectrogram panel height px
    _ZC_PX   = 1200   # ZC panel height px — equal split
    _GAP_PX  = 120    # gap between panels px
    _MAX_W   = 5_000

    try:
        from scipy.signal import spectrogram as _spec
    except ImportError:
        console.print("  [yellow]scipy not available — cannot generate combined graph.[/yellow]")
        return []

    try:
        import soundfile as sf
        audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    except Exception as exc:
        console.print(f"  [red]Cannot read {wav_path.name}: {exc}[/red]")
        return []

    if audio.ndim > 1:
        audio = audio[:, 0]

    nyquist_khz  = sr / 2000.0
    freq_lo_hz   = freq_low_khz  * 1000.0
    freq_hi_hz   = min(freq_high_khz * 1000.0, sr / 2 * 0.98)

    # ── STFT ─────────────────────────────────────────────────────────────────
    nperseg  = max(64, sr // 1000)
    noverlap = nperseg * 3 // 4
    freqs_hz, times, Sxx = _spec(audio, fs=sr, nperseg=nperseg,
                                  noverlap=noverlap, scaling="spectrum")
    lo_hz, hi_hz = freq_lo_hz, freq_hi_hz
    mask      = (freqs_hz >= lo_hz) & (freqs_hz <= hi_hz)
    freqs_khz = freqs_hz[mask] / 1000.0
    if freqs_khz.size == 0:
        console.print("  [red]No FFT bins in the requested frequency range.[/red]")
        return []

    Sxx_db      = 10 * np.log10(np.maximum(Sxx[mask, :], 1e-20))
    noise_floor = np.percentile(Sxx_db, 30, axis=1, keepdims=True)
    Sxx_db      = np.maximum(Sxx_db - noise_floor, 0.0)
    _peak       = np.percentile(Sxx_db, 99.5)
    if _peak > 0:
        Sxx_db = np.power(np.clip(Sxx_db / _peak, 0.0, 1.0), 3.0)
    vmax = 1.0

    all_ticks  = [10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100]
    freq_ticks = [t for t in all_ticks if freqs_khz[0] <= t <= freqs_khz[-1]]

    # ── ZC (full file, real time) ─────────────────────────────────────────────
    zc_t, zc_f = _compute_zc_full(audio, sr, freq_lo_hz, freq_hi_hz)

    # ── Silence detection (used when remove_silence=True) ────────────────────
    filtered_hp = _zc_highpass(audio, sr, freq_lo_hz)
    call_segs   = _zc_detect_calls(filtered_hp, sr, pad_ms=6.0, min_gap_ms=15.0)
    if not call_segs:
        call_segs = [(0.0, len(audio) / sr)]

    # ── Segmentation ─────────────────────────────────────────────────────────
    duration_ms = len(audio) / sr * 1000.0
    if window_ms > 0:
        px_per_ms = 1000.0 / window_ms
    else:
        if remove_silence:
            # Scale to compressed duration so the output isn't tiny
            compressed_ms = sum((e - s) * 1000 for s, e in call_segs)
            auto_px   = max(1500, min(6000, int(compressed_ms * 6)))
            px_per_ms = auto_px / max(compressed_ms, 1.0)
        else:
            auto_px   = max(1500, min(6000, int(duration_ms * 2)))
            px_per_ms = auto_px / duration_ms

    if remove_silence:
        # One image covering all compressed call time
        compressed_s  = sum(e - s for s, e in call_segs)
        gap_s         = 0.004   # small visual gap between calls
        total_comp_ms = compressed_s * 1000 + len(call_segs) * gap_s * 1000
        seg_w_px      = int(np.clip(total_comp_ms * px_per_ms, 800, _MAX_W))
        n_segs        = 1
    else:
        ms_per_seg = _MAX_W / px_per_ms
        seg_dur_s  = ms_per_seg / 1000.0
        n_segs     = max(1, int(np.ceil(len(audio) / sr / seg_dur_s)))

    # ── Output folder ─────────────────────────────────────────────────────────
    ref      = datetime.now().strftime("%Y%m%d_%H%M%S")
    sp_tag   = species_code.strip() or "unknown"
    out_dir2 = out_dir / "combined" / f"{ref}_{sp_tag}"
    out_dir2.mkdir(parents=True, exist_ok=True)

    # ── Pass annotations ──────────────────────────────────────────────────────
    pass_groups: list[tuple[float, float, str]] = []
    if show_annotations and data is not None:
        pa      = data["pulse_acc"]
        col_fn  = "Filename"         if "Filename"         in pa.columns else "filename"
        col_t   = "Time in File (s)" if "Time in File (s)" in pa.columns else "detection_time_s"
        col_sp  = "Species Code"     if "Species Code"     in pa.columns else "species_code"
        col_pid = "Pass ID"          if "Pass ID"          in pa.columns else "pass_id"
        if col_fn in pa.columns:
            fp = pa[pa[col_fn] == wav_path.name].copy()
            if not fp.empty and col_pid in fp.columns:
                fp[col_t]   = pd.to_numeric(fp[col_t],   errors="coerce")
                fp[col_pid] = pd.to_numeric(fp[col_pid], errors="coerce")
                for _pid, grp in fp.groupby(col_pid):
                    t0 = grp[col_t].min(); t1 = grp[col_t].max()
                    sp = grp[col_sp].mode().iloc[0] if col_sp in grp.columns else "?"
                    pass_groups.append((t0, t1, sp))

    saved: list[Path] = []
    _gap_s = 0.004   # visual gap between compressed call segments

    for seg_i in range(n_segs):
        if remove_silence:
            t_start = 0.0
            t_end   = len(audio) / sr
        else:
            t_start  = seg_i * seg_dur_s
            t_end    = min((seg_i + 1) * seg_dur_s, len(audio) / sr)
            seg_ms   = (t_end - t_start) * 1000.0
            seg_w_px = max(1, int(seg_ms * px_per_ms))

        fig_w_in  = seg_w_px / _DPI
        total_h   = _SPEC_PX + _GAP_PX + _ZC_PX
        fig_h_in  = total_h / _DPI
        hspace    = _GAP_PX / ((_SPEC_PX + _ZC_PX) / 2)

        _zc_rc = {"axes.grid": False, "axes.spines.top": True,
                  "axes.spines.right": True}
        with plt.rc_context(_zc_rc):
            fig, (ax_s, ax_z) = plt.subplots(
                2, 1, figsize=(fig_w_in, fig_h_in),
                sharex=True,
                gridspec_kw={"height_ratios": [_SPEC_PX, _ZC_PX],
                             "hspace": hspace},
            )

        fig.patch.set_facecolor("#0d0d0d")
        fig.subplots_adjust(left=0.05, right=1.0, top=0.94, bottom=0.08)

        # ── Spectrogram panel ─────────────────────────────────────────────────
        ax_s.set_facecolor("#0d0d0d")

        if remove_silence:
            cursor = 0.0
            for cs, ce in call_segs:
                t_mask  = (times >= cs - 1e-4) & (times <= ce + 1e-4)
                t_seg   = times[t_mask]
                Sxx_seg = Sxx_db[:, t_mask]
                if t_seg.size > 0:
                    t_plot = cursor + (t_seg - cs)
                    ax_s.pcolormesh(t_plot, freqs_khz, Sxx_seg, cmap="inferno",
                                    vmin=0.0, vmax=vmax, shading="gouraud", rasterized=True)
                cursor += (ce - cs) + _gap_s
            x_lim_end = cursor - _gap_s
            x_label   = "Time (ms, silence removed)"
        else:
            t_mask  = (times >= t_start - 1e-4) & (times <= t_end + 1e-4)
            t_seg   = times[t_mask]
            Sxx_seg = Sxx_db[:, t_mask]
            if t_seg.size > 0:
                ax_s.pcolormesh(t_seg, freqs_khz, Sxx_seg, cmap="inferno",
                                vmin=0.0, vmax=vmax, shading="gouraud", rasterized=True)
            x_lim_end = t_end
            x_label   = "Time (ms)"

        ax_s.set_yscale("log")
        ax_s.set_yticks(freq_ticks)
        ax_s.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
        ax_s.yaxis.set_minor_locator(mticker.LogLocator(subs="auto", numticks=10))
        ax_s.grid(True, which="major", color="#444444", linewidth=0.5, alpha=0.6)
        ax_s.grid(True, which="minor", color="#333333", linewidth=0.3, alpha=0.4)
        ax_s.set_ylim(freqs_khz[0], freqs_khz[-1])
        ax_s.set_xlim(t_start if not remove_silence else 0.0, x_lim_end)
        ax_s.set_ylabel("kHz", color="white", fontsize=8)
        ax_s.tick_params(colors="white", labelsize=7)
        for spine in ax_s.spines.values():
            spine.set_edgecolor("#444444")

        title = wav_path.name
        if n_segs > 1:
            title += f"   [{t_start*1000:.0f}–{t_end*1000:.0f} ms]"
        sp_label = _species_label(species_code) if species_code else ""
        if sp_label:
            title += f"   {sp_label}"
        if remove_silence:
            title += "   [silence removed]"
        ax_s.set_title(title, color="white", fontsize=8, fontweight="bold", pad=3)

        # Pass annotations — remap to compressed time if needed
        if remove_silence:
            # Build a lookup: original time → compressed time
            def _compress_t(t_orig):
                cursor = 0.0
                for cs, ce in call_segs:
                    if cs <= t_orig <= ce:
                        return cursor + (t_orig - cs)
                    cursor += (ce - cs) + _gap_s
                return None

            for t0, t1, sp in pass_groups:
                ct0 = _compress_t(t0); ct1 = _compress_t(t1)
                if ct0 is None or ct1 is None:
                    continue
                c = _species_colour(sp)
                ax_s.axvspan(ct0, ct1, ymin=0.0, ymax=0.03,
                             color=c, alpha=0.95, zorder=5, linewidth=0)
                ax_s.text((ct0 + ct1) / 2, freqs_khz[0] * 1.15, sp,
                          color=c, fontsize=6, ha="center", va="bottom",
                          fontweight="bold", zorder=6)
        else:
            for t0, t1, sp in pass_groups:
                if t1 < t_start or t0 > t_end:
                    continue
                c = _species_colour(sp)
                ax_s.axvspan(max(t0 - 0.005, t_start), min(t1 + 0.005, t_end),
                             ymin=0.0, ymax=0.03, color=c, alpha=0.95, zorder=5, linewidth=0)
                mid = (max(t0, t_start) + min(t1, t_end)) / 2
                ax_s.text(mid, freqs_khz[0] * 1.15, sp, color=c, fontsize=6,
                          ha="center", va="bottom", fontweight="bold", zorder=6)

        # ── ZC panel — dark theme matching spectrogram ────────────────────────
        ax_z.set_facecolor("#0d0d0d")
        for spine in ax_z.spines.values():
            spine.set_edgecolor("#444444")
            spine.set_linewidth(0.8)

        # Filter + compress ZC points, then bin to one dot per 0.5 ms
        if remove_silence:
            t_zc_plot, c_segs_zc = _zc_compress(zc_t, call_segs, gap_s=_gap_s)
            valid = ~np.isnan(t_zc_plot) if len(t_zc_plot) else np.array([], dtype=bool)
            t_seg_zc = t_zc_plot[valid] if valid.any() else np.array([])
            f_seg_zc = zc_f[valid]      if valid.any() else np.array([])
        else:
            zc_mask  = (zc_t >= t_start) & (zc_t < t_end)
            t_seg_zc = zc_t[zc_mask]
            f_seg_zc = zc_f[zc_mask]

        if len(t_seg_zc):
            t_bin, f_bin = _zc_bin(t_seg_zc, f_seg_zc, bin_ms=0.5)
            if len(t_bin):
                dot_s = max(0.8, 1.8 * seg_w_px / 2000)
                ax_z.scatter(t_bin, f_bin, s=dot_s, color="white",
                             linewidths=0, zorder=3, rasterized=True)

        ax_z.set_yscale("log")
        ax_z.set_yticks(freq_ticks)
        ax_z.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
        ax_z.yaxis.set_minor_locator(mticker.LogLocator(subs="auto", numticks=10))
        ax_z.set_ylim(freqs_khz[0], freqs_khz[-1])
        # y-axis grid only — explicitly disable x grid (shared x-axis can bleed through)
        ax_z.xaxis.grid(False)
        ax_z.grid(True, which="major", axis="y", color="#444444", linewidth=0.5, alpha=0.6, zorder=1)
        ax_z.grid(True, which="minor", axis="y", color="#333333", linewidth=0.3, alpha=0.4, zorder=1)
        ax_z.set_ylabel("kHz", fontsize=8, color="white")
        ax_z.tick_params(colors="white", labelsize=7)   # matches spectrogram

        # X-axis on ZC panel only (spectrogram labels hidden by sharex)
        if window_ms > 0 and not remove_silence:
            tick_s = window_ms / 1000.0
            ax_z.xaxis.set_major_locator(mticker.MultipleLocator(tick_s))
            if window_ms < 1000:
                ax_z.xaxis.set_major_formatter(
                    mticker.FuncFormatter(lambda x, _: f"{x * 1000:.0f}")
                )
            else:
                decimals = max(0, -int(np.floor(np.log10(tick_s))))
                ax_z.xaxis.set_major_formatter(
                    mticker.FormatStrFormatter(f"%.{decimals}f")
                )
        else:
            ax_z.xaxis.set_major_formatter(
                mticker.FuncFormatter(lambda x, _: f"{x * 1000:.0f}")
            )
        ax_z.set_xlabel(x_label, fontsize=8, color="white")

        fname = (f"{wav_path.stem}.png" if n_segs == 1
                 else f"{wav_path.stem}_{seg_i + 1:03d}.png")
        out_path = out_dir2 / fname
        fig.savefig(out_path, dpi=_DPI, facecolor=fig.get_facecolor())
        plt.close(fig)
        saved.append(out_path)
        console.print(f"  [dim]  {fname}  ({seg_w_px:,} × {total_h} px)[/dim]")

    return saved


# ── Plot 6: Zero-crossing graph ───────────────────────────────────────────────

_ZC_DPI    = 200
_ZC_HEIGHT = 480   # px
_ZC_NAVY   = "#1a2c56"
_ZC_GRID   = "#c8cdd8"


def _zc_highpass(audio: np.ndarray, sr: int, lo_hz: float) -> np.ndarray:
    """
    High-pass filter only — removes DC and infrasound without inducing the
    ringing artefacts that a full bandpass creates at its resonant frequency.
    Frequency gating is done afterwards via the instantaneous-frequency values,
    not by the filter itself.
    """
    from scipy.signal import butter, sosfilt
    nyq = sr / 2.0
    sos = butter(4, max(lo_hz, 5000.0) / nyq, btype="high", output="sos")
    return sosfilt(sos, audio).astype(np.float32)


def _zc_detect_calls(
    audio: np.ndarray, sr: int,
    frame_ms:   float = 2.0,
    pad_ms:     float = 6.0,
    min_gap_ms: float = 15.0,
    thresh_db:  float = 25.0,
) -> list[tuple[float, float]]:
    """
    Detect call segments in (pre-filtered) audio via RMS energy.
    thresh_db above the 20th-percentile noise floor.
    Returns list of (start_s, end_s) with padding applied and close segments merged.
    """
    frame = max(1, int(frame_ms / 1000 * sr))
    n     = len(audio) // frame
    rms   = np.array([
        np.sqrt(np.mean(audio[i * frame : (i + 1) * frame] ** 2) + 1e-12)
        for i in range(n)
    ])
    db          = 20 * np.log10(rms)
    noise_floor = np.percentile(db, 20)
    active      = db > (noise_floor + thresh_db)

    segs: list[tuple[float, float]] = []
    in_seg = False
    for i, a in enumerate(active):
        t = i * frame_ms / 1000
        if a and not in_seg:
            t_start, in_seg = t, True
        elif not a and in_seg:
            segs.append((t_start, t))
            in_seg = False
    if in_seg:
        segs.append((t_start, n * frame_ms / 1000))

    if not segs:
        return []

    dur    = len(audio) / sr
    padded = [(max(0.0, s - pad_ms / 1000), min(dur, e + pad_ms / 1000))
              for s, e in segs]

    merged: list[tuple[float, float]] = [padded[0]]
    for s, e in padded[1:]:
        if s - merged[-1][1] < min_gap_ms / 1000:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    return merged


def _zc_compute(
    filtered: np.ndarray,
    sr:       int,
    segs:     list[tuple[float, float]],
    lo_hz:    float,
    hi_hz:    float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute zero-crossing instantaneous frequency within call segments using
    sub-sample interpolation and amplitude gating.

    WHY INTERPOLATION IS ESSENTIAL
    At 250 kHz sample rate a 50 kHz bat call has only ~2.5 samples per half-cycle.
    Integer-sample ZC can only produce discrete frequencies:
      2 samples → 62.5 kHz, 3 → 41.7 kHz, 4 → 31.25 kHz …
    This quantisation makes every FM sweep appear as a horizontal line.
    Linear interpolation between the two samples that straddle each zero crossing
    gives sub-sample crossing times and continuous frequency resolution.

    AMPLITUDE GATING
    After high-pass filtering, broadband noise still creates zero crossings
    between calls. Only crossings where the smoothed signal envelope exceeds
    8 % of the in-segment peak are kept (≈ −22 dB), suppressing noise without
    clipping the tails of genuine sweeps.
    """
    # Smoothed amplitude envelope: 0.5 ms moving average of |signal|
    win      = max(1, int(0.5e-3 * sr))
    envelope = np.convolve(np.abs(filtered), np.ones(win) / win, mode="same")

    # Adaptive amplitude threshold — must be above noise floor, not just a
    # fraction of the call peak.  On clean recordings the peak-fraction term
    # dominates; on noisy recordings (low SNR) the noise-floor term dominates
    # and aggressively suppresses noise crossings.
    #
    # noise_floor : 20th-percentile of the WHOLE-FILE envelope (not just segments)
    #               — this is unaffected by how long/noisy the segments are.
    # seg_peak    : 99th-percentile of the envelope INSIDE detected segments
    #               — this captures the loudest part of an actual call.
    # threshold   = max( noise_floor × 6,  seg_peak × 0.15 )
    #   ~ noise_floor × 6  ≈ +15 dB above noise floor  (rejects noise)
    #   ~ seg_peak  × 0.15 ≈ −16 dB below call peak    (includes sweep tails)
    noise_floor = float(np.percentile(envelope, 20))
    seg_peaks   = []
    for t_start, t_end in segs:
        s0, s1 = int(t_start * sr), min(int(t_end * sr), len(envelope))
        if s1 > s0:
            seg_peaks.append(float(np.percentile(envelope[s0:s1], 99)))
    seg_peak   = max(seg_peaks) if seg_peaks else float(envelope.max())
    amp_thresh = max(noise_floor * 6.0, seg_peak * 0.15)

    all_t: list[np.ndarray] = []
    all_f: list[np.ndarray] = []

    for t_start, t_end in segs:
        s0  = int(t_start * sr)
        s1  = min(int(t_end * sr), len(filtered))
        seg = filtered[s0:s1]
        if len(seg) < 4:
            continue

        # Integer zero-crossing positions (where sign changes)
        signs = np.sign(seg).astype(np.int8)
        signs[signs == 0] = 1
        xi = np.where(np.diff(signs) != 0)[0]  # index of sample BEFORE crossing
        if len(xi) < 2:
            continue

        # Sub-sample interpolation: linear interpolation to find exact crossing time.
        # crossing = xi + |seg[xi]| / (|seg[xi]| + |seg[xi+1]|)
        a     = np.abs(seg[xi].astype(np.float64))
        b     = np.abs(seg[np.minimum(xi + 1, len(seg) - 1)].astype(np.float64))
        denom = a + b
        frac  = np.where(denom > 0, a / denom, 0.5)
        xf    = xi.astype(np.float64) + frac   # fractional sample index

        # Instantaneous frequency from interpolated half-periods
        dt    = np.diff(xf) / sr
        dt    = np.maximum(dt, 1.0 / sr)        # floor at one sample
        freqs = 1.0 / (2.0 * dt)               # Hz

        # Time at midpoint between consecutive crossings
        t_mid = t_start + (xf[:-1] + xf[1:]) / (2.0 * sr)

        # Amplitude at the integer midpoint (envelope already smoothed)
        mid_idx = np.clip((xi[:-1] + xi[1:]) // 2, 0, len(envelope) - s0 - 1)
        amp     = envelope[s0 + mid_idx]

        # Gate: frequency in bat range AND amplitude above noise threshold
        mask = (freqs >= lo_hz) & (freqs <= hi_hz) & (amp >= amp_thresh)
        all_t.append(t_mid[mask])
        all_f.append(freqs[mask] / 1000.0)   # Hz → kHz

    if not all_t:
        return np.array([]), np.array([])
    return np.concatenate(all_t), np.concatenate(all_f)


def _zc_compress(
    t_orig: np.ndarray,
    segs:   list[tuple[float, float]],
    gap_s:  float = 0.004,
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Remap original times to compressed axis; return mapped times and segment boundaries."""
    out    = np.empty_like(t_orig)
    c_segs: list[tuple[float, float]] = []
    cursor = 0.0

    for s, e in segs:
        width = e - s
        mask  = (t_orig >= s) & (t_orig < e)
        out[mask] = cursor + (t_orig[mask] - s)
        c_segs.append((cursor, cursor + width))
        cursor += width + gap_s

    return out, c_segs


def _zc_bin(
    t: np.ndarray, f: np.ndarray, bin_ms: float = 0.5
) -> tuple[np.ndarray, np.ndarray]:
    """
    Reduce ZC scatter to a single representative dot per time bin.
    Divides the compressed time axis into bin_ms-wide windows and takes the
    median frequency inside each occupied window, giving one dot per bin — the
    same single-line appearance produced by Analook and hardware ZC detectors.
    """
    if len(t) == 0:
        return t, f
    bin_s  = bin_ms / 1000.0
    edges  = np.arange(0.0, t.max() + bin_s, bin_s)
    idx    = np.searchsorted(edges, t, side="right") - 1  # bin index for each point
    t_out: list[float] = []
    f_out: list[float] = []
    for b in np.unique(idx):
        mask = idx == b
        if mask.sum() == 0:
            continue
        t_out.append(float(np.median(t[mask])))
        f_out.append(float(np.median(f[mask])))
    order = np.argsort(t_out)
    return np.array(t_out)[order], np.array(f_out)[order]


def plot_zerocrossing(
    wav_path:      Path,
    data:          dict,
    out_dir:       Path,
    freq_low_khz:  float = 20.0,
    freq_high_khz: float = 125.0,
    species_code:  str   = "",
    pad_ms:        float = 6.0,
    min_gap_ms:    float = 15.0,
    window_ms:     float = 0.0,
) -> Path | None:
    """
    Zero-crossing graph: instantaneous frequency dots with silence compressed out.
    Bandpass-filters to the bat frequency range before ZC so only bat signal
    crossings appear — not broadband noise.
    """
    try:
        import soundfile as sf
    except ImportError:
        console.print("  [yellow]soundfile not available — cannot generate ZC graph.[/yellow]")
        return None

    audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio[:, 0]

    freq_lo_hz = freq_low_khz  * 1000.0
    freq_hi_hz = min(freq_high_khz * 1000.0, sr / 2.0 * 0.98)

    # 1. High-pass filter only — removes DC/wind without inducing IIR ringing
    #    at a fixed frequency (which would create horizontal lines).
    #    Frequency gating happens later via instantaneous-frequency values.
    filtered = _zc_highpass(audio, sr, freq_lo_hz)

    # 2. Detect call segments on the filtered signal
    segs = _zc_detect_calls(filtered, sr, pad_ms=pad_ms, min_gap_ms=min_gap_ms)
    if not segs:
        console.print("  [yellow]No call segments detected in this file.[/yellow]")
        return None

    # 3. Compute ZC only inside detected segments
    t_orig, f_khz = _zc_compute(filtered, sr, segs, freq_lo_hz, freq_hi_hz)

    if len(t_orig) == 0:
        console.print("  [yellow]No zero-crossing points found in call segments.[/yellow]")
        return None

    # 4. Compress time axis
    t_comp, c_segs = _zc_compress(t_orig, segs)
    total_s = c_segs[-1][1] if c_segs else float(t_comp.max())

    # 5. Bin to one dot per 0.5 ms window → single-line trace like Analook
    t_plot, f_plot = _zc_bin(t_comp, f_khz, bin_ms=0.5)

    if len(t_plot) == 0:
        console.print("  [yellow]No ZC points after binning.[/yellow]")
        return None

    # ── Figure sizing ─────────────────────────────────────────────────────────
    if window_ms > 0:
        px_per_s = 1_000_000.0 / window_ms   # window_ms ms → 1000 px → px/s
        w_px     = int(total_s * px_per_s)
    else:
        px_per_s = 3000
        w_px     = int(np.clip(total_s * px_per_s, 1200, 5000))
    fig_w_in = w_px / _ZC_DPI
    fig_h_in = _ZC_HEIGHT / _ZC_DPI

    # rc_context blocks the global "axes.grid: True" from auto-adding gridlines
    _zc_rc = {"axes.grid": False, "axes.spines.top": True, "axes.spines.right": True}
    with plt.rc_context(_zc_rc):
        fig, ax = plt.subplots(figsize=(fig_w_in, fig_h_in))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.14)

    # ── Dots — fixed size, one per bin ────────────────────────────────────────
    ax.scatter(t_plot, f_plot, s=3.5, color=_ZC_NAVY,
               linewidths=0, zorder=3, rasterized=True)

    # ── Y axis — frequency grid ───────────────────────────────────────────────
    y_lo   = max(10, int(freq_low_khz  // 10) * 10)
    y_hi   = min(int(freq_high_khz // 10) * 10 + 10, int(sr / 2000))
    yticks = list(range(y_lo, y_hi + 1, 10))
    ax.set_ylim(freq_low_khz, min(freq_high_khz, sr / 2000.0))
    ax.set_yticks(yticks)
    ax.set_yticklabels([str(y) for y in yticks], fontsize=8, color="#333333")
    ax.yaxis.set_minor_locator(mticker.MultipleLocator(5))
    ax.grid(True, which="major", axis="y", color=_ZC_GRID, linewidth=0.8, zorder=1)
    ax.grid(True, which="minor", axis="y", color=_ZC_GRID, linewidth=0.4,
            linestyle=":", zorder=1)
    ax.set_ylabel("kHz", fontsize=8, color="#333333")
    ax.tick_params(axis="y", colors="#333333", length=3, width=0.5)

    # ── X axis — bottom ticks in ms, spacing adapts to total width ────────────
    ax.set_xlim(0, total_s)
    major_s = max(0.005, round(total_s / 8, 3))   # ~8 major ticks
    minor_s = major_s / 5
    ax.xaxis.set_major_locator(mticker.MultipleLocator(major_s))
    ax.xaxis.set_minor_locator(mticker.MultipleLocator(minor_s))
    ax.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"{x * 1000:.0f}")
    )
    ax.set_xlabel("Time (ms, silence removed)", fontsize=8, color="#333333")
    ax.tick_params(axis="x", which="major", direction="out",
                   length=5, width=0.8, colors="#333333", labelsize=7,
                   bottom=True, top=False)
    ax.tick_params(axis="x", which="minor", direction="out",
                   length=2.5, width=0.5, colors="#666666",
                   bottom=True, top=False)

    # ── Border ────────────────────────────────────────────────────────────────
    for spine in ax.spines.values():
        spine.set_edgecolor("#333333")
        spine.set_linewidth(0.8)

    # ── Call dividers (faint dashed lines between segments) ───────────────────
    for i, (cs, _) in enumerate(c_segs):
        if i > 0:
            ax.axvline(cs, color="#bbbbbb", lw=0.5, ls="--", zorder=2)

    # ── Title ─────────────────────────────────────────────────────────────────
    sp_label = _species_label(species_code) if species_code else ""
    nyq_khz  = sr / 2000.0
    title    = wav_path.name + (f"   {sp_label}" if sp_label else "")
    title   += f"   [{freq_low_khz:.0f}–{min(freq_high_khz, nyq_khz):.0f} kHz]"
    title   += f"   {len(segs)} call(s)"
    ax.set_title(title, fontsize=8, color="#333333", loc="left", pad=4)

    # ── Save ─────────────────────────────────────────────────────────────────
    sp_tag   = species_code.strip() or "unknown"
    zc_dir   = out_dir / "zerocrossing" / f"{wav_path.stem}_{sp_tag}"
    zc_dir.mkdir(parents=True, exist_ok=True)
    out_path = zc_dir / f"{wav_path.stem}_zc.png"

    fig.savefig(out_path, dpi=_ZC_DPI, facecolor="white")
    plt.close(fig)
    console.print(f"  [dim]  {out_path.name}  ({w_px:,} × {_ZC_HEIGHT} px)[/dim]")
    return out_path


# ── Spectrogram file browser ──────────────────────────────────────────────────

def run_spectrogram_menu(
    data: dict, import_root: Path, out_dir: Path
) -> None:
    """
    Sub-menu: filter files from the Excel, select one or many,
    and generate clean spectrograms.
    """
    fa = data["file_acc"]
    fr = data["file_rej"]

    col_fn = "Filename"              if "Filename"              in fa.columns else "filename"
    col_si = "Site"                  if "Site"                  in fa.columns else "site"
    col_sp = "Majority Species Code" if "Majority Species Code" in fa.columns else "majority_species_code"
    col_np = "Passes"                if "Passes"                in fa.columns else "n_passes"
    col_dt = "Date"                  if "Date"                  in fa.columns else "date"

    all_files = pd.concat([fa, fr], ignore_index=True).fillna("")

    while True:
        # ── Filter step ───────────────────────────────────────────────────────
        sites   = sorted(s for s in all_files[col_si].astype(str).unique()
                         if s and s != "nan") if col_si in all_files.columns else []
        dates   = sorted(d for d in all_files[col_dt].astype(str).unique()
                         if d and d != "nan") if col_dt in all_files.columns else []
        species = sorted(s for s in all_files[col_sp].astype(str).unique()
                         if s and s not in ("", "nan")) if col_sp in all_files.columns else []

        filter_options = ["Drop file or paste filename"]
        if len(sites) > 1:
            filter_options.append("Filter by site")
        if dates:
            filter_options.append("Filter by date")
        if species:
            filter_options.append("Filter by species")
        filter_options.append("Back")

        f_choice = questionary.select(
            "Spectrograms — select files:",
            choices=filter_options,
            style=_Q_STYLE,
        ).ask()

        if f_choice is None or f_choice == "Back":
            return

        # ── Drop a WAV directly ───────────────────────────────────────────────
        if f_choice == "Drop file or paste filename":
            console.print(
                "\n  Drag a WAV file in, or type just the filename "
                "(e.g. [cyan]20260511_212045T.WAV[/cyan]):\n"
            )
            raw = input("  → ").strip()
            try:
                import shlex as _shlex
                wav_str = _shlex.split(raw)[0].strip("'\" ")
            except (ValueError, IndexError):
                wav_str = raw.strip("'\" ")

            # Bare filename (no path separators) → search in import root
            if "/" not in wav_str and "\\" not in wav_str:
                name = wav_str if wav_str.upper().endswith(".WAV") else wav_str + ".WAV"
                matches = list(import_root.rglob(name))
                if not matches:
                    console.print(f"  [red]File not found in import root:[/red] {name}")
                    continue
                wav = matches[0]
            else:
                wav = Path(wav_str)
                if not wav.exists() or wav.suffix.upper() != ".WAV":
                    console.print(f"  [red]Not a valid WAV file:[/red] {wav_str}")
                    continue

            selected_fns = [wav.name]
            _direct_wav_paths = {wav.name: wav}
        else:
            _direct_wav_paths = {}
            subset = all_files.copy()

            if "site" in f_choice and len(sites) > 1:
                pick = questionary.select("Select site:", choices=sites, style=_Q_STYLE).ask()
                if pick is None:
                    continue
                subset = subset[subset[col_si].astype(str) == pick]

            elif "date" in f_choice and dates:
                pick = questionary.select("Select date (YYYYMMDD):", choices=dates,
                                          style=_Q_STYLE).ask()
                if pick is None:
                    continue
                subset = subset[subset[col_dt].astype(str) == pick]

            elif "species" in f_choice and species:
                pick = questionary.select(
                    "Select majority species:",
                    choices=[f"{sp}  {SPECIES_INFO.get(sp,(sp,''))[0]}" for sp in species],
                    style=_Q_STYLE,
                ).ask()
                if pick is None:
                    continue
                sp_code = pick.split()[0]
                subset = subset[subset[col_sp].astype(str) == sp_code]

            if subset.empty:
                console.print("  [yellow]No files match that filter.[/yellow]")
                continue

        # ── File selection (skipped when WAV was dropped directly) ──────────────
        if not _direct_wav_paths:
            def _file_label(row) -> str:
                fn  = str(row.get(col_fn, ""))
                sp  = str(row.get(col_sp, "—") or "—")
                nps = str(row.get(col_np, "0") or "0")
                dt  = str(row.get(col_dt, "") or "")
                return f"{fn}   {sp}  {nps}p   {dt}"

            file_choices = [
                questionary.Choice(title=_file_label(row), value=str(row.get(col_fn, "")))
                for _, row in subset.iterrows()
                if str(row.get(col_fn, ""))
            ]

            if not file_choices:
                console.print("  [yellow]No files in selection.[/yellow]")
                continue

            console.print(f"\n  [dim]{len(file_choices)} files — use Space to select, Enter to confirm[/dim]")
            selected_fns = questionary.checkbox(
                "Select files to generate spectrograms for:",
                choices=file_choices,
                style=_Q_STYLE,
            ).ask()

            if not selected_fns:
                continue

        # ── Options ───────────────────────────────────────────────────────────
        raw_lo = questionary.text(
            "Frequency range — low kHz:",
            default="20",
            validate=lambda v: "Enter a kHz value" if not _is_float_in(v, 1, 200) else True,
            style=_Q_STYLE,
        ).ask()
        if raw_lo is None:
            continue

        raw_hi = questionary.text(
            "Frequency range — high kHz  (capped at recording Nyquist):",
            default="250",
            validate=lambda v: "Enter a kHz value" if not _is_float_in(v, 1, 500) else True,
            style=_Q_STYLE,
        ).ask()
        if raw_hi is None:
            continue

        freq_low  = float(raw_lo)
        freq_high = float(raw_hi)

        annotate = questionary.confirm(
            "Show species annotations?",
            default=True,
            style=_Q_STYLE,
        ).ask()
        if annotate is None:
            continue

        raw_win = questionary.text(
            "Pixel scale — ms per 1000 px  (lower = more zoomed in)  [Enter for auto]:",
            default="",
            validate=lambda v: True if v == "" else (
                "Enter a number > 0" if not _is_float_in(v, 1, 600_000) else True
            ),
            style=_Q_STYLE,
        ).ask()
        if raw_win is None:
            continue
        window_ms = float(raw_win) if raw_win.strip() else 0.0

        rem_sil = questionary.confirm(
            "Remove silence between calls?",
            default=False,
            style=_Q_STYLE,
        ).ask()
        if rem_sil is None:
            continue

        # ── Generate ──────────────────────────────────────────────────────────
        # Build a filename → majority species lookup from the loaded data
        sp_lookup: dict[str, str] = {}
        for df in (data["file_acc"], data["file_rej"]):
            c_fn = "Filename"              if "Filename"              in df.columns else "filename"
            c_sp = "Majority Species Code" if "Majority Species Code" in df.columns else "majority_species_code"
            if c_fn in df.columns and c_sp in df.columns:
                for _, row in df.iterrows():
                    fn_val = str(row.get(c_fn, "") or "")
                    sp_val = str(row.get(c_sp, "") or "")
                    if fn_val and sp_val and sp_val not in ("", "nan"):
                        sp_lookup[fn_val] = sp_val

        n_ok = n_fail = 0
        last_dir: Path | None = None

        for fn in selected_fns:
            if fn in _direct_wav_paths:
                wav = _direct_wav_paths[fn]
            else:
                matches = list(import_root.rglob(fn))
                if not matches:
                    console.print(f"  [red]WAV not found in import root:[/red] {fn}")
                    n_fail += 1
                    continue
                wav = matches[0]

            sp = sp_lookup.get(fn, "")
            console.print(f"  [cyan]{wav.name}[/cyan]" + (f"  [dim]{sp}[/dim]" if sp else ""))

            outs = plot_combined(wav, data, out_dir,
                                 show_annotations=annotate,
                                 window_ms=window_ms,
                                 freq_low_khz=freq_low,
                                 freq_high_khz=freq_high,
                                 species_code=sp,
                                 remove_silence=rem_sil)
            if outs:
                for o in outs:
                    console.print(f"  [green]✓[/green]  {o.parent.name}/{o.name}")
                last_dir = outs[0].parent
                n_ok += 1
            else:
                n_fail += 1

        console.print(f"\n  {n_ok} file(s) done, {n_fail} failed")
        if last_dir:
            console.print(f"  [cyan]{last_dir.parent}[/cyan]")
        break


# Alias used by --all mode and the drag-drop single-file path in run_menu
def plot_spectrogram(wav_path: Path, data: dict, out_dir: Path) -> Path | None:
    results = plot_combined(wav_path, data, out_dir, show_annotations=True)
    return results[0] if results else None


# ── Excel rebuild with new thresholds ────────────────────────────────────────

def _is_float_in(v: str, lo: float, hi: float) -> bool:
    try:
        return lo <= float(v) <= hi
    except ValueError:
        return False


def _delta_str(d: int) -> str:
    if d > 0:   return f"[green]+{d}[/green]"
    if d < 0:   return f"[red]{d}[/red]"
    return "[dim]0[/dim]"


def _fc_ok(code: str, fc_khz: float, fc_ranges: dict) -> bool:
    """True if fc_khz falls within the species' Fc range (no range defined → pass)."""
    rng = fc_ranges.get(str(code))
    if not rng or not fc_khz or pd.isna(fc_khz):
        return True
    return rng[0] <= fc_khz <= rng[1]


def _reapply(
    sp_code: str, sp_conf: float,
    alt1_code: str, alt1_conf: float,
    alt2_code: str, alt2_conf: float,
    fc_khz: float,
    conf_thresh: float,
    band_low: float, band_high: float,
    fc_ranges: dict,
    prior: dict | None = None,
    raw1_code: str = "", raw1_conf: float = 0.0,
    raw2_code: str = "", raw2_conf: float = 0.0,
    raw3_code: str = "", raw3_conf: float = 0.0,
) -> tuple[str | None, str | None]:
    """
    Re-evaluate one pulse against new thresholds.
    Returns (accepted_species_code, None) or (None, rejection_reason).

    When raw CNN scores are present (raw1_code etc.) and a prior is supplied,
    the prior is re-applied to the raw scores and species are re-ranked before
    thresholding. This is the correct path for prior changes — it can recover
    a species that was knocked out of the top slot by the old prior.

    When raw scores are absent (older Excel without those columns), falls back
    to re-thresholding the stored post-prior scores directly.
    """
    if fc_khz and pd.notna(fc_khz) and not (band_low <= fc_khz <= band_high):
        return None, "fc_rejected"

    # ── Path A: re-apply prior to raw scores and re-rank ─────────────────────
    if prior is not None and raw1_code:
        candidates = [
            (raw1_code, raw1_conf),
            (raw2_code, raw2_conf),
            (raw3_code, raw3_conf),
        ]
        weighted = [(c, s * prior.get(c, 0.01)) for c, s in candidates if c]
        total    = sum(s for _, s in weighted) or 1.0
        ranked   = sorted(((c, s / total) for c, s in weighted), key=lambda x: -x[1])

        fallback_floor = conf_thresh * 0.5
        first = True
        for code, conf in ranked:
            if first:
                if conf < conf_thresh:
                    return None, "low_confidence"
                first = False
                if _fc_ok(code, fc_khz, fc_ranges):
                    return code, None
            else:
                if conf >= fallback_floor and _fc_ok(code, fc_khz, fc_ranges):
                    return code, None

        return None, "fc_rejected"

    # ── Path B: no raw scores — re-threshold stored post-prior scores ─────────
    if pd.isna(sp_conf) or sp_conf < conf_thresh:
        return None, "low_confidence"

    if _fc_ok(sp_code, fc_khz, fc_ranges):
        return sp_code, None

    fallback_floor = conf_thresh * 0.5
    for alt_sp, alt_cf in ((alt1_code, alt1_conf), (alt2_code, alt2_conf)):
        if alt_sp and pd.notna(alt_cf) and alt_cf >= fallback_floor:
            if _fc_ok(alt_sp, fc_khz, fc_ranges):
                return alt_sp, None

    return None, "fc_rejected"


def _preview_rebuild(
    data: dict,
    conf_thresh: float, band_low: float, band_high: float,
    fc_ranges: dict,
    prior: dict | None = None,
) -> None:
    """Print a before/after pulse count table without writing anything."""
    pa = data["pulse_acc"]
    pr = data["pulse_rej"]

    # Column name aliases (Excel headers may vary between file versions)
    def _col(df, *names, default=""):
        for n in names:
            if n in df.columns:
                return n
        return default

    c_sp_a  = _col(pa, "Species Code",          "species_code")
    c_sp_r  = _col(pr, "Top Species Code",       "species_code")
    c_conf  = _col(pa, "Confidence",             "species_confidence")
    c_fc    = _col(pa, "Fc — Peak Freq (kHz)",   "peak_freq_khz")
    c_a1    = _col(pa, "Alt 1 Code",             "alt1_code")
    c_a1c   = _col(pa, "Alt 1 Confidence",       "alt1_confidence")
    c_a2    = _col(pa, "Alt 2 Code",             "alt2_code")
    c_a2c   = _col(pa, "Alt 2 Confidence",       "alt2_confidence")
    c_rr    = _col(pr, "Rejection Reason",       "rejection_reason")

    n_acc_stays = n_acc_drops = n_rej_gains = n_rej_stays = n_noise = 0

    c_r1  = _col(pa, "Raw 1 Code",       "raw1_code")
    c_r1c = _col(pa, "Raw 1 Confidence", "raw1_conf")
    c_r2  = _col(pa, "Raw 2 Code",       "raw2_code")
    c_r2c = _col(pa, "Raw 2 Confidence", "raw2_conf")
    c_r3  = _col(pa, "Raw 3 Code",       "raw3_code")
    c_r3c = _col(pa, "Raw 3 Confidence", "raw3_conf")
    has_raw = bool(c_r1 and c_r1 in pa.columns)

    if prior is None:
        from bat_config import BC_SPECIES_PRIOR
        prior = BC_SPECIES_PRIOR

    def _row_reapply(row, sp_col, rr_col=None):
        return _reapply(
            str(row.get(sp_col,  "") or ""), float(row.get(c_conf, 0) or 0),
            str(row.get(c_a1,    "") or ""), float(row.get(c_a1c,  0) or 0),
            str(row.get(c_a2,    "") or ""), float(row.get(c_a2c,  0) or 0),
            float(row.get(c_fc, 0) or 0),
            conf_thresh, band_low, band_high, fc_ranges,
            prior=prior if has_raw else None,
            raw1_code=str(row.get(c_r1,  "") or "") if has_raw else "",
            raw1_conf=float(row.get(c_r1c, 0) or 0) if has_raw else 0.0,
            raw2_code=str(row.get(c_r2,  "") or "") if has_raw else "",
            raw2_conf=float(row.get(c_r2c, 0) or 0) if has_raw else 0.0,
            raw3_code=str(row.get(c_r3,  "") or "") if has_raw else "",
            raw3_conf=float(row.get(c_r3c, 0) or 0) if has_raw else 0.0,
        )

    for row in pa.fillna("").to_dict("records"):
        result, _ = _row_reapply(row, c_sp_a)
        if result: n_acc_stays += 1
        else:      n_acc_drops += 1

    for row in pr.fillna("").to_dict("records"):
        if str(row.get(c_rr, "")) == "noise_class":
            n_noise += 1
            continue
        result, _ = _row_reapply(row, c_sp_r)
        if result: n_rej_gains += 1
        else:      n_rej_stays += 1

    tbl = Table(
        box=rich_box.SIMPLE_HEAVY, show_header=True, header_style="bold white",
        title=f"Impact preview  "
              f"(conf ≥ {conf_thresh}, band {band_low}–{band_high} kHz)",
    )
    tbl.add_column("",        style="dim")
    tbl.add_column("Pulses",  justify="right", style="bold")
    tbl.add_column("Change",  justify="right")

    tbl.add_row("Accepted → still accepted",    str(n_acc_stays), "[dim]—[/dim]")
    tbl.add_row("Accepted → will be rejected",  str(n_acc_drops),
                f"[red]-{n_acc_drops}[/red]" if n_acc_drops else "[dim]0[/dim]")
    tbl.add_row("Rejected → will be accepted",  str(n_rej_gains),
                f"[green]+{n_rej_gains}[/green]" if n_rej_gains else "[dim]0[/dim]")
    tbl.add_row("Rejected → still rejected",    str(n_rej_stays), "[dim]—[/dim]")
    tbl.add_row("Noise class (always rejected)", str(n_noise),    "[dim]—[/dim]")
    tbl.add_row("New accepted total",
                str(n_acc_stays + n_rej_gains),
                _delta_str(n_rej_gains - n_acc_drops))
    console.print(tbl)


def rebuild_excel(
    data:        dict,
    excel_path:  Path,
    conf_thresh: float,
    band_low:    float,
    band_high:   float,
    fc_ranges:   dict[str, tuple[float, float]],
    prior:       dict | None = None,
) -> tuple[int, int, int]:
    """
    Re-evaluate every pulse (accepted + non-noise rejected) with new thresholds,
    rebuild pass groupings and file-level rows, then overwrite the Excel.

    A timestamped backup of the original is saved first.
    Returns (n_accepted_pulses, n_rejected_pulses, n_noise_pulses).
    """
    import shutil as _shutil
    from collections import Counter, defaultdict
    from bat_classifier import _assign_passes
    from bat_excel import build_or_append

    if prior is None:
        from bat_config import BC_SPECIES_PRIOR
        prior = BC_SPECIES_PRIOR

    pa = data["pulse_acc"].copy()
    pr = data["pulse_rej"].copy()
    fa = data["file_acc"].copy()
    fr = data["file_rej"].copy()

    # ── Per-filename metadata from the File tabs ──────────────────────────────
    file_meta: dict[str, dict] = {}
    for df in (fa, fr):
        for _, row in df.iterrows():
            fn = str(row.get("Filename", row.get("filename", "")))
            if fn not in file_meta:
                file_meta[fn] = {
                    "site":               str(row.get("Site",            row.get("site", ""))),
                    "date":               str(row.get("Date",            row.get("date", ""))),
                    "recording_datetime": str(row.get("Recording Start", row.get("recording_datetime", ""))),
                    "temperature_c":      row.get("Temperature (°C)",    row.get("temperature_c", "")),
                }

    # ── Normalise column names → internal keys ────────────────────────────────
    acc_rename = {
        "Filename":             "filename",
        "Pulse ID":             "pulse_id",
        "Detection Time":       "detection_datetime",
        "Time in File (s)":     "detection_time_s",
        "Fc — Peak Freq (kHz)": "peak_freq_khz",
        "Fmax (kHz)":           "fmax_khz",
        "Fmin (kHz)":           "fmin_khz",
        "Bandwidth (kHz)":      "bw_khz",
        "Call Duration (ms)":   "call_duration_ms",
        "Elbow Freq (kHz)":     "elbow_khz",
        "Echo Detected":        "has_echo",
        "IPI (ms)":             "interpulse_interval_ms",
        "Species Code":         "species_code",
        "Species":              "species_common",
        "Confidence":           "species_confidence",
        "Alt 1 Code":           "alt1_code",
        "Alt 1 Confidence":     "alt1_confidence",
        "Alt 2 Code":           "alt2_code",
        "Alt 2 Confidence":     "alt2_confidence",
    }
    # Rejected tab uses "Top Species Code" instead of "Species Code"
    rej_rename = {**acc_rename, "Top Species Code": "species_code",
                  "Rejection Reason": "rejection_reason"}
    rej_rename.pop("Species Code", None)

    pa = pa.rename(columns=acc_rename)
    pr = pr.rename(columns=rej_rename)

    # Add columns that only exist in one tab so the concat stays clean.
    # fillna("") converts NaN from cross-tab missing columns to ""; this matters
    # because float('nan') is truthy in Python so `nan or ""` doesn't sanitise it.
    for col in ("rejection_reason", "species_common", "interpulse_interval_ms"):
        if col not in pa.columns:
            pa[col] = ""
        if col not in pr.columns:
            pr[col] = ""

    # ── Re-evaluate every pulse ───────────────────────────────────────────────
    new_accepted:  list[dict] = []
    new_rejected:  list[dict] = []
    n_noise = 0

    all_rows = pd.concat([pa, pr], ignore_index=True).fillna("").to_dict("records")

    for row in all_rows:
        fn        = str(row.get("filename", "") or "")
        reason    = str(row.get("rejection_reason", "") or "")
        sp_code   = str(row.get("species_code",    "") or "")
        sp_conf   = float(row.get("species_confidence", 0) or 0)
        alt1_code = str(row.get("alt1_code",  "") or "")
        alt1_conf = float(row.get("alt1_confidence", 0) or 0)
        alt2_code = str(row.get("alt2_code",  "") or "")
        alt2_conf = float(row.get("alt2_confidence", 0) or 0)
        fc_khz    = float(row.get("peak_freq_khz", 0) or 0)
        meta      = file_meta.get(fn, {})

        raw1_code = str(row.get("raw1_code", "") or "")
        raw1_conf = float(row.get("raw1_conf", 0) or 0)
        raw2_code = str(row.get("raw2_code", "") or "")
        raw2_conf = float(row.get("raw2_conf", 0) or 0)
        raw3_code = str(row.get("raw3_code", "") or "")
        raw3_conf = float(row.get("raw3_conf", 0) or 0)
        has_raw   = bool(raw1_code)

        base = {
            "filename":               fn,
            "pulse_id":               str(row.get("pulse_id", "") or ""),
            "recording_datetime":     meta.get("recording_datetime", ""),
            "detection_datetime":     str(row.get("detection_datetime", "") or ""),
            "temperature_c":          meta.get("temperature_c", ""),
            "detection_time_s":       row.get("detection_time_s", ""),
            "peak_freq_khz":          fc_khz or "",
            "fmax_khz":               row.get("fmax_khz", ""),
            "fmin_khz":               row.get("fmin_khz", ""),
            "bw_khz":                 row.get("bw_khz",   ""),
            "call_duration_ms":       row.get("call_duration_ms", ""),
            "elbow_khz":              row.get("elbow_khz", ""),
            "has_echo":               row.get("has_echo", ""),
            "interpulse_interval_ms": row.get("interpulse_interval_ms", ""),
            "species_confidence":     sp_conf,
            "alt1_code":              alt1_code,
            "alt1_confidence":        alt1_conf,
            "alt2_code":              alt2_code,
            "alt2_confidence":        alt2_conf,
            "raw1_code":              raw1_code,
            "raw1_conf":              raw1_conf,
            "raw2_code":              raw2_code,
            "raw2_conf":              raw2_conf,
            "raw3_code":              raw3_code,
            "raw3_conf":              raw3_conf,
        }

        # Noise class is fixed — no threshold adjustment can recover it
        if reason == "noise_class":
            n_noise += 1
            new_rejected.append({**base, "species_code": sp_code,
                                  "rejection_reason": "noise_class"})
            continue

        accepted_sp, new_reason = _reapply(
            sp_code, sp_conf, alt1_code, alt1_conf, alt2_code, alt2_conf,
            fc_khz, conf_thresh, band_low, band_high, fc_ranges,
            prior=prior if has_raw else None,
            raw1_code=raw1_code, raw1_conf=raw1_conf,
            raw2_code=raw2_code, raw2_conf=raw2_conf,
            raw3_code=raw3_code, raw3_conf=raw3_conf,
        )

        if accepted_sp:
            common, scient = SPECIES_INFO.get(accepted_sp, (accepted_sp, ""))
            new_accepted.append({
                **base,
                "species_code":       accepted_sp,
                "species_common":     common,
                "species_scientific": scient,
            })
        else:
            new_rejected.append({**base, "species_code": sp_code,
                                  "rejection_reason": new_reason})

    # ── Re-assign passes ──────────────────────────────────────────────────────
    by_file: dict[str, list[dict]] = defaultdict(list)
    for r in new_accepted:
        by_file[r["filename"]].append(r)

    final_accepted: list[dict] = []
    for fn, rows in by_file.items():
        rows = sorted(rows, key=lambda r: float(r.get("detection_time_s") or 0))
        for i, r in enumerate(rows, 1):
            r["pulse_id"] = f"{Path(fn).stem}_{i:04d}"
        final_accepted.extend(_assign_passes(rows))

    # ── Rebuild file-level rows ───────────────────────────────────────────────
    acc_by_file: dict[str, list[dict]] = defaultdict(list)
    for r in final_accepted:
        acc_by_file[r["filename"]].append(r)

    rej_by_file: dict[str, list[dict]] = defaultdict(list)
    for r in new_rejected:
        rej_by_file[r["filename"]].append(r)

    new_file_accepted: list[dict] = []
    new_file_rejected: list[dict] = []

    for fn in sorted(file_meta):
        meta    = file_meta[fn]
        acc_pls = acc_by_file.get(fn, [])
        rej_pls = rej_by_file.get(fn, [])

        file_row = {
            "filename":                fn,
            "site":                    meta.get("site", ""),
            "date":                    meta.get("date", ""),
            "recording_datetime":      meta.get("recording_datetime", ""),
            "temperature_c":           meta.get("temperature_c", ""),
            "n_pulses":                len(acc_pls),
            "n_passes":                len({r.get("pass_id", 0) for r in acc_pls}),
            "n_rejected_noise":        sum(1 for r in rej_pls if r.get("rejection_reason") == "noise_class"),
            "n_rejected_low_conf":     sum(1 for r in rej_pls if r.get("rejection_reason") == "low_confidence"),
            "n_rejected_fc":           sum(1 for r in rej_pls if r.get("rejection_reason") == "fc_rejected"),
            "majority_species_code":   "",
            "majority_species_common": "",
            "mean_confidence":         "",
        }
        if acc_pls:
            sp_votes = Counter(r["species_code"] for r in acc_pls)
            maj      = sp_votes.most_common(1)[0][0]
            file_row.update({
                "majority_species_code":   maj,
                "majority_species_common": SPECIES_INFO.get(maj, (maj, ""))[0],
                "mean_confidence":         round(
                    sum(r["species_confidence"] for r in acc_pls) / len(acc_pls), 3),
            })
            new_file_accepted.append(file_row)
        else:
            new_file_rejected.append(file_row)

    # ── Write new timestamped rebuild file (original Excel is never modified) ──
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = excel_path.with_name(
        f"{excel_path.stem}_rebuild_{ts}{excel_path.suffix}"
    )

    params = {
        "timestamp":    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source_excel": excel_path.name,
        "conf_thresh":  conf_thresh,
        "band_low":     band_low,
        "band_high":    band_high,
        "prior":        prior,
        "fc_ranges":    fc_ranges,
    }

    from rich.status import Status as _Status
    with _Status("[bold]Writing Excel...[/bold]", console=console, spinner="dots") as _st:
        def _prog(msg: str) -> None:
            _st.update(f"[bold]Writing Excel[/bold]  [dim]{msg}[/dim]")
        build_or_append(out_path,
                        new_file_accepted, new_file_rejected,
                        final_accepted, new_rejected,
                        _progress=_prog,
                        params=params)

    return len(final_accepted), len(new_rejected) - n_noise, n_noise, out_path


def run_rebuild_menu(data: dict, excel_path: Path) -> dict | None:
    """
    Interactive threshold editor.  Prompts for new values, shows impact
    preview, asks for confirmation, then rebuilds.
    Returns freshly loaded data dict on success, None if cancelled.
    """
    from bat_config import (CONFIDENCE_THRESH, DETECTION_BAND_LOW_KHZ,
                            DETECTION_BAND_HIGH_KHZ, SPECIES_FC_KHZ, BC_SPECIES_PRIOR)

    console.print()
    console.print("  [bold]Current pipeline thresholds[/bold]")
    console.print(f"    Confidence threshold : [cyan]{CONFIDENCE_THRESH}[/cyan]")
    console.print(f"    Detection band       : [cyan]{DETECTION_BAND_LOW_KHZ}–"
                  f"{DETECTION_BAND_HIGH_KHZ} kHz[/cyan]")
    console.print(
        "\n  [dim]When raw CNN scores are present the prior is re-applied from scratch, "
        "so toggling a species between 1.0 and 0.01 can recover or suppress detections "
        "regardless of confidence threshold.[/dim]\n"
    )

    # ── Confidence threshold ──────────────────────────────────────────────────
    raw = questionary.text(
        f"New confidence threshold  (current {CONFIDENCE_THRESH}):",
        default=str(CONFIDENCE_THRESH),
        validate=lambda v: "Enter a number 0–1" if not _is_float_in(v, 0, 1) else True,
        style=_Q_STYLE,
    ).ask()
    if raw is None:
        return None
    new_conf = float(raw)

    # ── Band limits ───────────────────────────────────────────────────────────
    raw_lo = questionary.text(
        f"Band low kHz  (current {DETECTION_BAND_LOW_KHZ}):",
        default=str(DETECTION_BAND_LOW_KHZ),
        validate=lambda v: "Enter a kHz value" if not _is_float_in(v, 0, 200) else True,
        style=_Q_STYLE,
    ).ask()
    if raw_lo is None:
        return None

    raw_hi = questionary.text(
        f"Band high kHz  (current {DETECTION_BAND_HIGH_KHZ}):",
        default=str(DETECTION_BAND_HIGH_KHZ),
        validate=lambda v: "Enter a kHz value" if not _is_float_in(v, 0, 200) else True,
        style=_Q_STYLE,
    ).ask()
    if raw_hi is None:
        return None

    new_band_lo, new_band_hi = float(raw_lo), float(raw_hi)

    # ── Geographic prior ──────────────────────────────────────────────────────
    working_prior: dict[str, float] = dict(BC_SPECIES_PRIOR)

    # Collect all species codes that appear in the pulse data (accepted + rejected)
    pa  = data["pulse_acc"]
    pr  = data["pulse_rej"]
    c_a = "Species Code"     if "Species Code"     in pa.columns else "species_code"
    c_r = "Top Species Code" if "Top Species Code" in pr.columns else "species_code"
    # Also look at raw columns so excluded species that appeared in raw scores are editable
    raw_cols = ["Raw 1 Code", "raw1_code", "Raw 2 Code", "raw2_code",
                "Raw 3 Code", "raw3_code"]
    raw_codes: set[str] = set()
    for col in raw_cols:
        for df in (pa, pr):
            if col in df.columns:
                raw_codes.update(df[col].dropna().astype(str).unique())

    all_in_data = sorted({
        *pa[c_a].dropna().astype(str).unique(),
        *pr[c_r].dropna().astype(str).unique(),
        *(c for c in raw_codes if c and c not in ("", "nan", "NOISE")),
    } - {"", "NOISE", "nan"})

    if all_in_data:
        # Show current prior for each species seen in the data
        prior_tbl = Table(box=rich_box.SIMPLE, show_header=True,
                          header_style="bold white", title="Species Prior (current)")
        prior_tbl.add_column("Code",    style="cyan")
        prior_tbl.add_column("Species", style="dim")
        prior_tbl.add_column("Prior",   justify="right")
        for sp in all_in_data:
            w = working_prior.get(sp, 0.01)
            common = SPECIES_INFO.get(sp, (sp, ""))[0]
            prior_tbl.add_row(
                sp, common,
                f"[green]1.0  present[/green]" if w >= 1.0 else f"[dim]0.01 excluded[/dim]",
            )
        console.print(prior_tbl)

        if questionary.confirm(
            "Adjust species prior weights?",
            default=False,
            style=_Q_STYLE,
        ).ask():
            # Checkbox — ticked = present at site (1.0), unticked = excluded (0.01)
            choices_prior = [
                questionary.Choice(
                    title=f"{sp}  {SPECIES_INFO.get(sp, (sp,''))[0]}",
                    value=sp,
                    checked=(working_prior.get(sp, 0.01) >= 1.0),
                )
                for sp in all_in_data
            ]
            selected = questionary.checkbox(
                "Mark species PRESENT at this site (prior = 1.0); "
                "uncheck to exclude (prior = 0.01):",
                choices=choices_prior,
                style=_Q_STYLE,
            ).ask()
            if selected is not None:
                for sp in all_in_data:
                    working_prior[sp] = 1.0 if sp in selected else 0.01
                console.print("  [green]✓[/green]  Prior updated.")

    # ── Per-species Fc range overrides ────────────────────────────────────────
    fc_ranges: dict[str, tuple[float, float]] = dict(SPECIES_FC_KHZ)

    # Reuse the species list already built for the prior section
    present = sorted({
        *pa[c_a].dropna().astype(str).unique(),
        *pr[c_r].dropna().astype(str).unique(),
    } - {"", "NOISE", "nan"})

    if present and questionary.confirm(
        "Adjust per-species Fc ranges?",
        default=False,
        style=_Q_STYLE,
    ).ask():
        sp_menu = [
            f"{sp}  {SPECIES_INFO.get(sp, (sp,''))[0]}  "
            f"[{fc_ranges.get(sp, ('?','?'))[0]}–{fc_ranges.get(sp, ('?','?'))[1]} kHz]"
            for sp in present if sp in fc_ranges
        ] + ["Done"]

        while True:
            pick = questionary.select(
                "Select species to edit (Done when finished):",
                choices=sp_menu,
                style=_Q_STYLE,
            ).ask()
            if pick is None or pick.startswith("Done"):
                break

            sp_code       = pick.split()[0]
            cur_lo, cur_hi = fc_ranges.get(sp_code, (20.0, 80.0))

            lo = questionary.text(
                f"  {sp_code} Fc min kHz (current {cur_lo}):",
                default=str(cur_lo),
                validate=lambda v: "Enter kHz" if not _is_float_in(v, 0, 200) else True,
                style=_Q_STYLE,
            ).ask()
            hi = questionary.text(
                f"  {sp_code} Fc max kHz (current {cur_hi}):",
                default=str(cur_hi),
                validate=lambda v: "Enter kHz" if not _is_float_in(v, 0, 200) else True,
                style=_Q_STYLE,
            ).ask()
            if lo and hi:
                fc_ranges[sp_code] = (float(lo), float(hi))
                console.print(f"    [green]✓[/green]  {sp_code}: {float(lo)}–{float(hi)} kHz")

    # ── Preview ───────────────────────────────────────────────────────────────
    console.print("\n  Computing impact preview...")
    _preview_rebuild(data, new_conf, new_band_lo, new_band_hi, fc_ranges,
                     prior=working_prior)

    confirmed = questionary.confirm(
        "\n  Proceed? (original Excel will be backed up before overwriting)",
        default=False,
        style=_Q_STYLE,
    ).ask()
    if not confirmed:
        console.print("  [dim]Cancelled.[/dim]")
        return None

    console.print("\n  Rebuilding Excel...")
    n_acc, n_rej, n_noise, out_path = rebuild_excel(
        data, excel_path, new_conf, new_band_lo, new_band_hi, fc_ranges,
        prior=working_prior,
    )
    console.print(
        f"  [green]✓ Done.[/green]  "
        f"Accepted pulses: [bold]{n_acc}[/bold]  |  "
        f"Rejected: [bold]{n_rej}[/bold]  |  "
        f"Noise (fixed): [bold]{n_noise}[/bold]"
    )
    console.print(
        f"\n  Rebuild saved to: [cyan]{out_path.name}[/cyan]\n"
        f"  [dim]Baseline [bold]{excel_path.name}[/bold] is unchanged.[/dim]\n"
        f"  [dim]Run  python analysis_v3.py  and select the rebuild file to analyse it.[/dim]"
    )
    # Return None — session stays loaded with the baseline data.
    # The rebuild is a separate file; load it explicitly if needed.
    return None


# ── Console summary table ─────────────────────────────────────────────────────

def print_summary(data: dict) -> None:
    fa = data["file_acc"]
    pa = data["pulse_acc"]

    col_si = "Site"   if "Site"   in fa.columns else "site"
    col_np = "Passes" if "Passes" in fa.columns else "n_passes"
    col_sp = "Majority Species Code" if "Majority Species Code" in fa.columns else "majority_species_code"
    col_psp= "Species Code" if "Species Code" in pa.columns else "species_code"

    console.print()
    tbl = Table(box=rich_box.SIMPLE_HEAVY, show_header=True, header_style="bold white",
                title="Dataset Summary")
    tbl.add_column("Metric",  style="dim")
    tbl.add_column("Value",   justify="right", style="bold")

    tbl.add_row("Accepted file rows",  str(len(fa)))
    tbl.add_row("Rejected file rows",  str(len(data["file_rej"])))
    tbl.add_row("Accepted pulses",     str(len(pa)))
    tbl.add_row("Rejected pulses",     str(len(data["pulse_rej"])))

    if col_si in fa.columns:
        sites = fa[col_si].dropna().unique()
        tbl.add_row("Sites",           ", ".join(sorted(str(s) for s in sites)))

    if "recording_dt" in fa.columns:
        mn = fa["recording_dt"].min()
        mx = fa["recording_dt"].max()
        tbl.add_row("Date range", f"{mn.strftime('%Y-%m-%d')} → {mx.strftime('%Y-%m-%d')}")

    if col_np in fa.columns:
        total_passes = pd.to_numeric(fa[col_np], errors="coerce").sum()
        tbl.add_row("Total passes", str(int(total_passes)))

    console.print(tbl)

    # Species breakdown
    if col_psp in pa.columns:
        counts = pa[col_psp].value_counts().head(10)
        sp_tbl = Table(box=rich_box.SIMPLE_HEAVY, show_header=True,
                       header_style="bold white", title="Top Species (by pulse count)")
        sp_tbl.add_column("Code")
        sp_tbl.add_column("Species")
        sp_tbl.add_column("Pulses", justify="right")
        for code, n in counts.items():
            common = SPECIES_INFO.get(str(code), (str(code), ""))[0]
            sp_tbl.add_row(str(code), common, str(n))
        console.print(sp_tbl)


# ── Menu runner ───────────────────────────────────────────────────────────────

def run_menu(data: dict, out_dir: Path, wav_path: Path | None,
             excel_path: Path, import_root: Path) -> dict:
    """
    Interactive analysis menu.  Returns the (possibly reloaded) data dict
    so that a rebuild is reflected in any subsequent analysis in the same session.
    """
    spec_choice = f"5. Spectrogram — {wav_path.name}" if wav_path else None

    while True:
        choices = [
            "1. Activity over time",
            "2. Species composition",
            "3. Temperature vs activity",
            "4. Acoustic parameters",
        ]
        if spec_choice:
            choices.append(spec_choice)
        choices += [
            "S. Spectrograms — browse files",
            "All charts",
            "─────────────────────────",
            "R. Rebuild Excel with new thresholds",
            "Quit",
        ]

        print()
        choice = questionary.select(
            "Choose an option:",
            choices=choices,
            style=_Q_STYLE,
        ).ask()

        if choice is None or choice == "Quit":
            break

        if choice.startswith("─"):
            continue

        if choice.startswith("R."):
            updated = run_rebuild_menu(data, excel_path)
            if updated is not None:
                data = updated
                print_summary(data)
            continue

        if choice.startswith("S."):
            run_spectrogram_menu(data, import_root, out_dir)
            continue

        run = choice == "All charts"

        if run or "1." in choice:
            species_filter = None
            if "1." in choice:
                fa = data.get("file_acc", pd.DataFrame())
                col_sp = (
                    "Majority Species Code" if "Majority Species Code" in fa.columns
                    else "majority_species_code"
                )
                avail_sp = sorted([
                    s for s in fa[col_sp].dropna().unique()
                    if s and s != "Unknown"
                ]) if col_sp in fa.columns else []

                if avail_sp:
                    sp_mode = questionary.select(
                        "Activity over time — which species?",
                        choices=["All species", "Select species…"],
                        style=_Q_STYLE,
                    ).ask()
                    if sp_mode is None:
                        continue
                    if sp_mode == "Select species…":
                        sp_choices = [
                            f"{sp}  {SPECIES_INFO.get(sp, (sp, ''))[0]}"
                            for sp in avail_sp
                        ]
                        picked = questionary.checkbox(
                            "Select species (Space to toggle, Enter to confirm):",
                            choices=sp_choices,
                            style=_Q_STYLE,
                        ).ask()
                        if not picked:
                            continue
                        species_filter = [c.split()[0] for c in picked]

            out = plot_activity_over_time(data, out_dir, species_filter=species_filter)
            if out:
                console.print(f"  [green]✓[/green]  Saved: [cyan]{out}[/cyan]")

        if run or "2." in choice:
            out = plot_species_composition(data, out_dir)
            if out:
                console.print(f"  [green]✓[/green]  Saved: [cyan]{out}[/cyan]")

        if run or "3." in choice:
            out = plot_temperature_vs_activity(data, out_dir)
            if out:
                console.print(f"  [green]✓[/green]  Saved: [cyan]{out}[/cyan]")

        if run or "4." in choice:
            out = plot_acoustic_params(data, out_dir)
            if out:
                console.print(f"  [green]✓[/green]  Saved: [cyan]{out}[/cyan]")

        if wav_path and (run or (spec_choice and spec_choice in choice)):
            out = plot_spectrogram_clean(wav_path, data, out_dir, show_annotations=True)
            if out:
                console.print(f"  [green]✓[/green]  Saved: [cyan]{out}[/cyan]")

    return data


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bat Analysis v3 — data analysis and charting",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("wav", nargs="?", default=None,
                        help="Path to any WAV from the project (drag-and-drop) "
                             "to locate the data automatically")
    parser.add_argument("--all", action="store_true",
                        help="Generate all charts non-interactively and exit")
    args = parser.parse_args()

    # Handle shell drag-and-drop quoting
    wav_arg = None
    if args.wav:
        try:
            wav_arg = shlex.split(args.wav)[0].strip("'\" ")
        except ValueError:
            wav_arg = args.wav.strip("'\" ")

    console.rule("[bold]Bat Analysis v3 — Data Analysis[/bold]")

    import_root = _resolve_import_root(wav_arg)
    if import_root is None:
        sys.exit(1)

    # Discover available Excel files: baseline + any rebuild snapshots
    baseline   = import_root / EXCEL_FILENAME
    rebuilds   = sorted(import_root.glob(f"{baseline.stem}_rebuild_*.xlsx"))
    all_excels = ([baseline] if baseline.exists() else []) + rebuilds

    if not all_excels:
        console.print(f"  [red]No Excel files found at {import_root}[/red]")
        sys.exit(1)

    if len(all_excels) == 1:
        excel_path = all_excels[0]
    else:
        labels = [f.name + ("  [baseline]" if f == baseline else "") for f in all_excels]
        choice = questionary.select(
            "Which Excel file would you like to analyse?",
            choices=labels,
            style=_Q_STYLE,
        ).ask()
        if choice is None:
            sys.exit("Aborted.")
        excel_path = all_excels[labels.index(choice)]

    console.print(f"  Import root: [cyan]{import_root}[/cyan]")

    data    = load_excel(excel_path)
    out_dir = _analyses_dir(import_root)
    console.print(f"  Output folder: [cyan]{out_dir}[/cyan]")

    print_summary(data)

    # Resolve the WAV path for spectrogram (only if the file is in the project)
    wav_path = None
    if wav_arg:
        p = Path(wav_arg)
        if p.suffix.upper() == ".WAV" and p.exists():
            wav_path = p

    if args.all:
        console.print("\n  Generating all charts...\n")
        for fn in (plot_activity_over_time, plot_species_composition,
                   plot_temperature_vs_activity, plot_acoustic_params):
            out = fn(data, out_dir)
            if out:
                console.print(f"  [green]✓[/green]  {out.name}")
        if wav_path:
            out = plot_spectrogram(wav_path, data, out_dir)
            if out:
                console.print(f"  [green]✓[/green]  {out.name}")
    else:
        run_menu(data, out_dir, wav_path, excel_path, import_root)

    console.print(f"\n  Done.  Charts saved to [cyan]{out_dir}[/cyan]\n")


if __name__ == "__main__":
    main()
