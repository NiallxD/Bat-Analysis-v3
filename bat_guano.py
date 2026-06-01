"""
bat_guano.py — Read and write GUANO metadata in WAV files.

GUANO (Grand Unified Acoustic Notation Ontology) is an open standard for
embedding bat acoustic recording metadata inside WAV RIFF containers.
Spec: https://github.com/riggsd/guano-spec

The metadata lives in a RIFF sub-chunk with ID 'guan' as UTF-8 key:value lines.

Public API
----------
read_guano(wav_path)                    → dict[str, str]
write_guano(wav_path, fields)           → bool
build_clip_fields(...)                  → dict[str, str]
"""

import struct
from datetime import datetime
from pathlib import Path

# ── Constants ─────────────────────────────────────────────────────────────────

GUANO_VERSION    = "1.0"
_CHUNK_ID        = b"guan"
_BAT_ANALYSIS_NS = "BatAnalysis"   # our vendor namespace


# ── RIFF helpers ──────────────────────────────────────────────────────────────

def _iter_chunks(data: bytes):
    """
    Yield (chunk_id, start_of_data, data_size) for every chunk in a RIFF WAVE file.
    start_of_data is the byte offset of the chunk's data (after the 8-byte header).
    """
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return
    pos = 12
    while pos + 8 <= len(data):
        chunk_id   = data[pos : pos + 4]
        chunk_size = struct.unpack_from("<I", data, pos + 4)[0]
        yield chunk_id, pos + 8, chunk_size
        # Each chunk is padded to an even byte boundary
        pos += 8 + chunk_size + (chunk_size % 2)


# ── Read ──────────────────────────────────────────────────────────────────────

def read_guano(wav_path: Path) -> dict[str, str]:
    """
    Parse GUANO metadata from a WAV file.
    Returns an empty dict if no 'guan' chunk is found or the file can't be read.
    """
    try:
        data = wav_path.read_bytes()
    except OSError:
        return {}

    for chunk_id, data_start, chunk_size in _iter_chunks(data):
        if chunk_id == _CHUNK_ID:
            raw = data[data_start : data_start + chunk_size]
            return _parse_guano(raw.decode("utf-8", errors="replace"))

    return {}


def _parse_guano(text: str) -> dict[str, str]:
    """Parse GUANO text block into a {key: value} dict."""
    fields: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        sep = line.find(":")
        if sep < 0:
            continue
        key = line[:sep].strip()
        val = line[sep + 1:].strip()
        if key:
            fields[key] = val
    return fields


# ── Write ─────────────────────────────────────────────────────────────────────

def write_guano(wav_path: Path, fields: dict[str, str]) -> bool:
    """
    Write (or replace) a GUANO 'guan' chunk in a WAV file.
    Existing 'guan' chunks are removed before the new one is appended.
    Returns True on success, False on any error.
    """
    try:
        data = wav_path.read_bytes()
    except OSError:
        return False

    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return False

    # Rebuild the file body without any existing 'guan' chunk
    body = bytearray(data[8:12])  # 'WAVE'
    pos  = 12
    while pos + 8 <= len(data):
        chunk_id   = data[pos : pos + 4]
        chunk_size = struct.unpack_from("<I", data, pos + 4)[0]
        padded     = chunk_size + (chunk_size % 2)
        if chunk_id != _CHUNK_ID:
            body.extend(data[pos : pos + 8 + padded])
        pos += 8 + padded

    # Serialise fields to UTF-8
    text    = _serialise_guano(fields)
    encoded = text.encode("utf-8")
    # Pad to even byte boundary
    if len(encoded) % 2:
        encoded += b" "

    # Append new 'guan' chunk
    body.extend(_CHUNK_ID)
    body.extend(struct.pack("<I", len(encoded)))
    body.extend(encoded)

    # Prepend RIFF header with updated total size
    riff_size = len(body)
    out = b"RIFF" + struct.pack("<I", riff_size) + bytes(body)

    try:
        wav_path.write_bytes(out)
        return True
    except OSError:
        return False


def _serialise_guano(fields: dict[str, str]) -> str:
    """
    Serialise fields to a GUANO text block.
    GUANO|Version must appear first; BatAnalysis namespace fields go last.
    """
    lines: list[str] = []

    # GUANO namespace first (required by spec)
    lines.append(f"GUANO|Version: {GUANO_VERSION}")

    skip = {"GUANO|Version"}
    standard: list[str] = []
    vendor:   list[str] = []

    for key, val in fields.items():
        if key in skip:
            continue
        if key.startswith(f"{_BAT_ANALYSIS_NS}|"):
            vendor.append(f"{key}: {val}")
        else:
            standard.append(f"{key}: {val}")

    lines.extend(standard)
    if vendor:
        lines.append("")   # blank line before vendor namespace
        lines.extend(vendor)

    return "\n".join(lines) + "\n"


# ── Field builder ─────────────────────────────────────────────────────────────

def build_clip_fields(
    recording_dt:      datetime,
    site:              dict,
    species_code:      str,
    species_confidence: float | str,
    temperature_c,
    n_pulses:          int,
    n_passes:          int,
    sample_rate:       int,
    duration_s:        float,
    original_filename: str = "",
    note:              str = "",
) -> dict[str, str]:
    """
    Build a GUANO field dict for one classified bat clip.

    site must be a SITE_INFO dict with keys: name, lat, lon.
    species_confidence may be a float or "" if unknown.
    temperature_c may be a float, int, or "" if unknown.
    """
    fields: dict[str, str] = {}

    # ── Standard GUANO fields ─────────────────────────────────────────────────
    fields["Timestamp"]  = recording_dt.strftime("%Y-%m-%dT%H:%M:%S")
    fields["Samplerate"] = str(sample_rate)
    fields["Length"]     = f"{duration_s:.3f}"
    fields["TE"]         = "1"
    fields["Filter HP"]  = "20.0"
    fields["Make"]       = "Open Acoustic Devices"
    fields["Model"]      = "AudioMoth"

    lat = site.get("lat")
    lon = site.get("lon")
    if lat is not None and lon is not None:
        fields["Loc Position"] = f"{lat:.6f} {lon:.6f}"

    if temperature_c not in ("", None):
        fields["Temperature Ext"] = f"{float(temperature_c):.1f}"

    if species_code and species_code not in ("", "Unknown"):
        fields["Species Auto ID"] = species_code

    if original_filename:
        fields["Original Filename"] = original_filename

    if note:
        # GUANO multiline strings encode literal newlines as \n
        fields["Note"] = note.replace("\n", "\\n")

    # ── BatAnalysis vendor namespace ──────────────────────────────────────────
    ns = _BAT_ANALYSIS_NS
    fields[f"{ns}|Pipeline"]    = "Bat_Analysis_v3"
    fields[f"{ns}|Site"]        = site.get("name", "")
    fields[f"{ns}|PulseCount"]  = str(n_pulses)
    fields[f"{ns}|PassCount"]   = str(n_passes)

    if species_confidence not in ("", None):
        fields[f"{ns}|Confidence"] = f"{float(species_confidence):.3f}"

    return fields
