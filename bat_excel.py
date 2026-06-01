"""
Excel workbook builder for bat analysis v3.

Four sheets:
  File - Accepted  — WAV files with ≥1 accepted pulse (majority-vote species shown)
  File - Rejected  — WAV files with zero accepted pulses (all detections rejected or silent)
  Pulse - Accepted — one row per accepted pulse with full acoustic parameters
  Pulse - Rejected — one row per rejected pulse (NOISE, low confidence, Fc mismatch)

Deduplication: any WAV filename already in either File sheet is skipped on append.
"""

from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

# ── Styles ────────────────────────────────────────────────────────────────────

_HDR_FILL_ACCEPTED = PatternFill("solid", fgColor="1A3A5C")   # dark navy  (accepted sheets)
_HDR_FILL_REJECTED = PatternFill("solid", fgColor="5C1A1A")   # dark red   (rejected sheets)
_HDR_FONT          = Font(bold=True, color="FFFFFF", size=10)
_CENTRE            = Alignment(horizontal="center", vertical="center")

# ── Number formats ────────────────────────────────────────────────────────────

_FMT1  = "0.0"     # 1 dp  — frequencies (kHz), durations (ms), temperature
_FMT3  = "0.000"   # 3 dp  — confidence scores
_FMT4  = "0.0000"  # 4 dp  — time in file (seconds)
_FMTI  = "0"       # integer — counts

# ── Column definitions ────────────────────────────────────────────────────────
# Each entry: (header_label, dict_key, number_format | None)

# Shared schema for both File tabs
_FILE_COLS: list[tuple[str, str, str | None]] = [
    ("Filename",                  "filename",               None),
    ("Site",                      "site",                   None),
    ("Date",                      "date",                   None),
    ("Recording Start",           "recording_datetime",     None),
    ("Temperature (°C)",          "temperature_c",          _FMT1),
    ("Accepted Pulses",           "n_pulses",               _FMTI),
    ("Passes",                    "n_passes",               _FMTI),
    ("Rejected — Noise Class",    "n_rejected_noise",       _FMTI),
    ("Rejected — Low Confidence", "n_rejected_low_conf",    _FMTI),
    ("Rejected — Fc Mismatch",    "n_rejected_fc",          _FMTI),
    ("Majority Species Code",     "majority_species_code",  None),
    ("Majority Species",          "majority_species_common",None),
    ("Mean Confidence",           "mean_confidence",        _FMT3),
]

FILE_ACCEPTED_COLS = _FILE_COLS
FILE_REJECTED_COLS = _FILE_COLS

PULSE_ACCEPTED_COLS: list[tuple[str, str, str | None]] = [
    ("Filename",              "filename",               None),
    ("Pulse ID",              "pulse_id",               None),
    ("Detection Time",        "detection_datetime",     None),
    ("Time in File (s)",      "detection_time_s",       _FMT4),
    ("Fmax (kHz)",            "fmax_khz",               _FMT1),
    ("Fmin (kHz)",            "fmin_khz",               _FMT1),
    ("Fc — Peak Freq (kHz)",  "peak_freq_khz",          _FMT1),
    ("Bandwidth (kHz)",       "bw_khz",                 _FMT1),
    ("Call Duration (ms)",    "call_duration_ms",       _FMT1),
    ("Elbow Freq (kHz)",      "elbow_khz",              _FMT1),
    ("Echo Detected",         "has_echo",               None),
    ("Sweep Rate (kHz/ms)",   "sweep_rate_khz_ms",      _FMT3),
    ("FM Slope (kHz/ms)",     "fm_slope_khz_ms",        _FMT3),
    ("Call Shape",            "call_shape",             None),
    ("SNR",                   "snr",                    _FMT1),
    ("Amplitude (dB)",        "amplitude_db",           _FMT1),
    ("IPI (ms)",              "interpulse_interval_ms", _FMT1),
    ("Species Code",          "species_code",           None),
    ("Species",               "species_common",         None),
    ("Confidence",            "species_confidence",     _FMT3),
    ("Alt 1 Code",            "alt1_code",              None),
    ("Alt 1 Confidence",      "alt1_confidence",        _FMT3),
    ("Alt 2 Code",            "alt2_code",              None),
    ("Alt 2 Confidence",      "alt2_confidence",        _FMT3),
    ("Pass ID",               "pass_id",                _FMTI),
    ("Pass Species Code",     "pass_species_code",      None),
    ("Pass Species",          "pass_species_common",    None),
    # Raw CNN scores before geographic prior — re-apply a different prior without
    # re-running TF inference (see analysis_v3.py rebuild option).
    ("Raw 1 Code",            "raw1_code",              None),
    ("Raw 1 Confidence",      "raw1_conf",              _FMT3),
    ("Raw 2 Code",            "raw2_code",              None),
    ("Raw 2 Confidence",      "raw2_conf",              _FMT3),
    ("Raw 3 Code",            "raw3_code",              None),
    ("Raw 3 Confidence",      "raw3_conf",              _FMT3),
]

PULSE_REJECTED_COLS: list[tuple[str, str, str | None]] = [
    ("Filename",              "filename",               None),
    ("Pulse ID",              "pulse_id",               None),
    ("Detection Time",        "detection_datetime",     None),
    ("Time in File (s)",      "detection_time_s",       _FMT4),
    ("Fmax (kHz)",            "fmax_khz",               _FMT1),
    ("Fmin (kHz)",            "fmin_khz",               _FMT1),
    ("Fc — Peak Freq (kHz)",  "peak_freq_khz",          _FMT1),
    ("Bandwidth (kHz)",       "bw_khz",                 _FMT1),
    ("Call Duration (ms)",    "call_duration_ms",       _FMT1),
    ("Elbow Freq (kHz)",      "elbow_khz",              _FMT1),
    ("Echo Detected",         "has_echo",               None),
    ("Sweep Rate (kHz/ms)",   "sweep_rate_khz_ms",      _FMT3),
    ("FM Slope (kHz/ms)",     "fm_slope_khz_ms",        _FMT3),
    ("Call Shape",            "call_shape",             None),
    ("SNR",                   "snr",                    _FMT1),
    ("Amplitude (dB)",        "amplitude_db",           _FMT1),
    ("Top Species Code",      "species_code",           None),
    ("Confidence",            "species_confidence",     _FMT3),
    ("Alt 1 Code",            "alt1_code",              None),
    ("Alt 1 Confidence",      "alt1_confidence",        _FMT3),
    ("Alt 2 Code",            "alt2_code",              None),
    ("Alt 2 Confidence",      "alt2_confidence",        _FMT3),
    ("Rejection Reason",      "rejection_reason",       None),
    ("Raw 1 Code",            "raw1_code",              None),
    ("Raw 1 Confidence",      "raw1_conf",              _FMT3),
    ("Raw 2 Code",            "raw2_code",              None),
    ("Raw 2 Confidence",      "raw2_conf",              _FMT3),
    ("Raw 3 Code",            "raw3_code",              None),
    ("Raw 3 Confidence",      "raw3_conf",              _FMT3),
]

_SHEET_ORDER = [
    ("File - Accepted",  FILE_ACCEPTED_COLS,  _HDR_FILL_ACCEPTED),
    ("File - Rejected",  FILE_REJECTED_COLS,  _HDR_FILL_REJECTED),
    ("Pulse - Accepted", PULSE_ACCEPTED_COLS, _HDR_FILL_ACCEPTED),
    ("Pulse - Rejected", PULSE_REJECTED_COLS, _HDR_FILL_REJECTED),
]


# ── Helpers ───────────────────────────────────────────────────────────────────

_HDR_FILL_PARAMS = PatternFill("solid", fgColor="1F3D1F")   # dark green (parameters sheet)


def _write_params_sheet(wb, params: dict) -> None:
    """
    Write a Parameters sheet as the first sheet in wb.

    params keys:
        timestamp      — ISO datetime string
        source_excel   — filename of the baseline Excel
        conf_thresh    — float
        band_low       — float (kHz)
        band_high      — float (kHz)
        prior          — dict[str, float]   species code → weight
        fc_ranges      — dict[str, tuple]   species code → (lo_kHz, hi_kHz)
        species_info   — dict[str, tuple]   code → (common, scientific)  [optional]
    """
    from bat_config import SPECIES_INFO as _SI
    si = params.get("species_info", _SI)

    ws = wb.create_sheet("Parameters", 0)
    ws.column_dimensions["A"].width = 28
    ws.column_dimensions["B"].width = 22
    ws.column_dimensions["C"].width = 22
    ws.column_dimensions["D"].width = 22

    _section_font  = Font(bold=True, color="FFFFFF", size=10)
    _label_font    = Font(bold=True, size=9)
    _value_font    = Font(size=9)
    _section_fill  = _HDR_FILL_PARAMS

    def _section(title: str) -> None:
        ws.append([title])
        r = ws.max_row
        for c in range(1, 5):
            cell = ws.cell(row=r, column=c)
            cell.fill = _section_fill
            cell.font = _section_font
        ws.row_dimensions[r].height = 16

    def _kv(label: str, value) -> None:
        ws.append([label, value])
        r = ws.max_row
        ws.cell(row=r, column=1).font = _label_font
        ws.cell(row=r, column=2).font = _value_font

    def _blank() -> None:
        ws.append([""])

    # ── Section 1: rebuild metadata ───────────────────────────────────────────
    _section("Rebuild Parameters")
    _kv("Timestamp",              params.get("timestamp", ""))
    _kv("Source Excel",           params.get("source_excel", ""))
    _kv("Confidence Threshold",   params.get("conf_thresh", ""))
    _kv("Detection Band Low (kHz)",  params.get("band_low", ""))
    _kv("Detection Band High (kHz)", params.get("band_high", ""))
    _blank()

    # ── Section 2: prior ──────────────────────────────────────────────────────
    _section("Species Prior")
    ws.append(["Code", "Species", "Prior Weight", "Status"])
    r = ws.max_row
    for c, label in enumerate(["Code", "Species", "Prior Weight", "Status"], 1):
        cell = ws.cell(row=r, column=c)
        cell.font = _label_font
    prior = params.get("prior", {})
    for code in sorted(prior):
        weight = prior[code]
        common = si.get(code, (code, ""))[0]
        status = "Present at site" if weight >= 1.0 else "Excluded"
        ws.append([code, common, weight, status])
        r = ws.max_row
        ws.cell(row=r, column=3).number_format = "0.00"
        ws.cell(row=r, column=4).font = Font(
            size=9,
            color="2D862D" if weight >= 1.0 else "888888",
        )
    _blank()

    # ── Section 3: Fc ranges ──────────────────────────────────────────────────
    _section("Per-Species Fc Ranges")
    ws.append(["Code", "Species", "Fc Min (kHz)", "Fc Max (kHz)"])
    r = ws.max_row
    for c in range(1, 5):
        ws.cell(row=r, column=c).font = _label_font
    fc_ranges = params.get("fc_ranges", {})
    for code in sorted(fc_ranges):
        lo, hi = fc_ranges[code]
        common = si.get(code, (code, ""))[0]
        ws.append([code, common, lo, hi])
        r = ws.max_row
        ws.cell(row=r, column=3).number_format = "0.0"
        ws.cell(row=r, column=4).number_format = "0.0"


def _write_header(ws, cols: list[tuple], fill: PatternFill) -> None:
    for col_idx, (label, _, _fmt) in enumerate(cols, 1):
        cell = ws.cell(row=1, column=col_idx, value=label)
        cell.font      = _HDR_FONT
        cell.fill      = fill
        cell.alignment = _CENTRE
    ws.freeze_panes        = "A2"
    ws.row_dimensions[1].height = 18


def _col_widths(cols: list[tuple]) -> dict[int, int]:
    return {i + 1: min(len(label) + 3, 40) for i, (label, _, _) in enumerate(cols)}


def _append_rows(ws, cols: list[tuple], rows: list[dict]) -> None:
    for row_dict in rows:
        # ws.append() always adds after the last occupied row — reliable on both
        # new and loaded workbooks, unlike manually computing ws.max_row + 1.
        ws.append([row_dict.get(key, "") for _, key, _ in cols])
        # Apply number formatting to the row just written
        row_num = ws.max_row
        for col_idx, (_, _, fmt) in enumerate(cols, 1):
            if fmt:
                cell = ws.cell(row=row_num, column=col_idx)
                if cell.value not in ("", None):
                    cell.number_format = fmt


def _update_col_widths(ws, cols: list[tuple], widths: dict[int, int],
                       sample_rows: int = 300) -> None:
    end_row = min(ws.max_row, sample_rows + 1)
    for col_idx in range(1, len(cols) + 1):
        current = widths.get(col_idx, 10)
        for row in ws.iter_rows(min_row=2, max_row=end_row,
                                 min_col=col_idx, max_col=col_idx):
            for cell in row:
                if cell.value is not None:
                    current = max(current, min(len(str(cell.value)) + 2, 45))
        widths[col_idx] = current
    for col_idx, width in widths.items():
        ws.column_dimensions[get_column_letter(col_idx)].width = width


# ── Public API ────────────────────────────────────────────────────────────────

def load_existing_filenames(excel_path: Path) -> set[str]:
    """
    Return the set of WAV filenames already present in either File sheet.
    Returns an empty set if the file doesn't exist or can't be read.
    """
    if not excel_path.exists():
        return set()
    try:
        wb    = load_workbook(excel_path, read_only=True, data_only=True)
        names: set[str] = set()
        for sheet_name in ("File - Accepted", "File - Rejected"):
            if sheet_name in wb.sheetnames:
                for row in wb[sheet_name].iter_rows(min_row=2, max_col=1, values_only=True):
                    if row and row[0]:
                        names.add(str(row[0]))
        wb.close()
        return names
    except Exception:
        return set()


def build_or_append(
    excel_path:         Path,
    file_accepted_rows: list[dict],
    file_rejected_rows: list[dict],
    pulse_rows:         list[dict],
    rejected_rows:      list[dict],
    _progress=None,
    params:             dict | None = None,
) -> tuple[int, int, int, int]:
    """
    Create or append to the Excel workbook at excel_path.

    Deduplicates by filename: any WAV already in either File sheet is skipped.
    Returns (n_file_accepted, n_file_rejected, n_pulses, n_rejected) rows written.
    _progress: optional callable(str) for status updates.
    params: if provided and the file is being created (not appended), a Parameters
            sheet is written as the first sheet (see _write_params_sheet).
    """
    def _prog(msg: str) -> None:
        if _progress:
            _progress(msg)

    # ── Deduplication ─────────────────────────────────────────────────────────
    _prog("Checking for existing rows...")
    existing = load_existing_filenames(excel_path)
    file_accepted_rows = [r for r in file_accepted_rows if r.get("filename") not in existing]
    file_rejected_rows = [r for r in file_rejected_rows if r.get("filename") not in existing]
    pulse_rows         = [r for r in pulse_rows         if r.get("filename") not in existing]
    rejected_rows      = [r for r in rejected_rows      if r.get("filename") not in existing]

    if not file_accepted_rows and not file_rejected_rows:
        return 0, 0, 0, 0

    # ── Open or create workbook ───────────────────────────────────────────────
    if excel_path.exists():
        _prog("Loading existing workbook...")
        wb = load_workbook(excel_path)
        sheets = {name: wb[name] for name, _, _ in _SHEET_ORDER if name in wb.sheetnames}
        widths = {}
        for name, cols, _ in _SHEET_ORDER:
            ws = sheets.get(name)
            if ws:
                widths[name] = {
                    i + 1: int(ws.column_dimensions.get(
                        get_column_letter(i + 1),
                        type("_", (), {"width": 12})()
                    ).width or 12)
                    for i in range(len(cols))
                }
    else:
        excel_path.parent.mkdir(parents=True, exist_ok=True)
        wb = Workbook()
        wb.remove(wb.active)
        sheets = {}
        widths = {}
        if params:
            _write_params_sheet(wb, params)
        for name, cols, fill in _SHEET_ORDER:
            ws = wb.create_sheet(name)
            _write_header(ws, cols, fill)
            sheets[name] = ws
            widths[name] = _col_widths(cols)

    # ── Append rows ───────────────────────────────────────────────────────────
    data_map = {
        "File - Accepted":  (FILE_ACCEPTED_COLS,  file_accepted_rows),
        "File - Rejected":  (FILE_REJECTED_COLS,  file_rejected_rows),
        "Pulse - Accepted": (PULSE_ACCEPTED_COLS, pulse_rows),
        "Pulse - Rejected": (PULSE_REJECTED_COLS, rejected_rows),
    }
    for name, (cols, rows) in data_map.items():
        _prog(f"Writing {name} ({len(rows):,} rows)...")
        _append_rows(sheets[name], cols, rows)
        _prog(f"Updating column widths — {name}...")
        _update_col_widths(sheets[name], cols, widths.get(name, _col_widths(cols)))

    _prog("Saving workbook to disk...")
    wb.save(str(excel_path))

    return len(file_accepted_rows), len(file_rejected_rows), len(pulse_rows), len(rejected_rows)
