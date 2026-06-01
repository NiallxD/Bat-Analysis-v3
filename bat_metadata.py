"""
AudioMoth WAV/FLAC metadata parsing: timestamp and temperature extraction.

WAV files: metadata is in the RIFF ICMT chunk (raw bytes).
FLAC files: metadata is in Vorbis Comment tags written by the archive step.
            Tag key: AUDIOMOTH_COMMENT — stores the original ICMT string verbatim.
"""

import re                        # standard library: regular expression search/match
import struct                    # standard library: unpack binary data from raw bytes
from datetime import datetime    # datetime type used to represent recording start times
from pathlib import Path         # object-oriented file path (avoids manual string joins)


def log_temperatures(wav_paths: list[Path], log_csv: Path) -> tuple[int, int]:
    """
    Read AudioMoth metadata from a list of WAV files and append any new records
    to log_csv (creating it if it doesn't exist).

    Columns: site, date, filename, recording_datetime, temperature_c, logged_at
    Deduplication key: (site, date, filename) — already-logged files are skipped.
    Returns (n_new, n_skipped).
    """
    import csv as _csv
    from datetime import datetime as _dt

    COLS = ["site", "date", "filename", "recording_datetime", "temperature_c", "logged_at"]

    # Load existing records to avoid duplicates
    existing: set[tuple[str, str, str]] = set()
    existing_rows: list[dict] = []
    if log_csv.exists():
        with open(log_csv, newline="", encoding="utf-8") as f:
            for r in _csv.DictReader(f):
                existing.add((r["site"], r["date"], r["filename"]))
                existing_rows.append(r)

    new_rows: list[dict] = []
    for wav in wav_paths:
        wav = Path(wav)
        # Infer site and date from path: .../Data/{site}/{date}/file.WAV
        parts = wav.resolve().parts
        try:
            data_idx = next(i for i, p in enumerate(parts) if p == "01 - Input Data")
            site = parts[data_idx + 1]
            date = parts[data_idx + 2]
        except (StopIteration, IndexError):
            site = wav.parent.parent.name
            date = wav.parent.name

        if (site, date, wav.name) in existing:
            continue

        comment = _read_audiomoth_comment(wav)
        temp    = _extract_temperature(comment)
        try:
            rec_dt = _parse_file_datetime(wav).strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            rec_dt = ""

        new_rows.append({
            "site":               site,
            "date":               date,
            "filename":           wav.name,
            "recording_datetime": rec_dt,
            "temperature_c":      "" if temp is None else str(temp),
            "logged_at":          _dt.now().strftime("%Y-%m-%d %H:%M:%S"),
        })

    if new_rows:
        write_header = not log_csv.exists() or log_csv.stat().st_size == 0
        with open(log_csv, "a", newline="", encoding="utf-8") as f:
            w = _csv.DictWriter(f, fieldnames=COLS)
            if write_header:
                w.writeheader()
            w.writerows(new_rows)

    return len(new_rows), len(wav_paths) - len(new_rows)


def _inject_icmt(wav_path: Path, comment: str) -> bool:
    """
    Write ICMT comment to a WAV file, creating the LIST/INFO chunk if absent.

    Falls back to _update_icmt() when an ICMT chunk already exists.
    Used for freshly-written clip WAVs (e.g. from soundfile) that have no
    RIFF metadata yet.
    """
    if _update_icmt(wav_path, comment):
        return True  # existing ICMT chunk updated in place
    if wav_path.suffix.lower() != ".wav":
        return False
    try:
        raw = bytearray(wav_path.read_bytes())
        if raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
            return False
        comment_bytes = comment.encode("ascii", errors="replace")
        padded = comment_bytes + (b"\x00" if len(comment_bytes) % 2 else b"")
        icmt_chunk = b"ICMT" + struct.pack("<I", len(comment_bytes)) + padded
        info_data  = b"INFO" + icmt_chunk
        list_chunk = b"LIST" + struct.pack("<I", len(info_data)) + info_data
        raw.extend(list_chunk)
        struct.pack_into("<I", raw, 4, len(raw) - 8)
        wav_path.write_bytes(bytes(raw))
        return True
    except Exception:
        return False


def _update_icmt(wav_path: Path, new_comment: str) -> bool:
    """
    Overwrite the ICMT chunk of a WAV file with new_comment.
    Updates ICMT, LIST, and RIFF chunk size fields to match the new length.
    Returns True on success, False if no ICMT chunk found or write fails.
    Only operates on .wav files — silently skips anything else.
    """
    if wav_path.suffix.lower() != ".wav":
        return False
    try:
        raw = bytearray(wav_path.read_bytes())

        icmt_pos = raw.find(b"ICMT")
        if icmt_pos == -1:
            return False

        # Encode new text. RIFF requires chunks to start on even byte boundaries,
        # so append a null padding byte when the text length is odd.
        comment_bytes = new_comment.encode("ascii", errors="replace")
        padded = comment_bytes + (b"\x00" if len(comment_bytes) % 2 else b"")

        # Measure old chunk occupancy: tag(4) + size_field(4) + data + optional_pad
        old_size   = struct.unpack_from("<I", raw, icmt_pos + 4)[0]
        old_padded = old_size + (old_size % 2)
        old_total  = 8 + old_padded
        new_total  = 8 + len(padded)
        delta      = new_total - old_total

        # Splice in the new ICMT chunk
        new_chunk = bytearray(b"ICMT" + struct.pack("<I", len(comment_bytes)) + padded)
        raw = raw[:icmt_pos] + new_chunk + raw[icmt_pos + old_total:]

        # Propagate size change up the chunk hierarchy.
        # LIST always precedes ICMT in the file so raw[:icmt_pos] is unchanged.
        if delta != 0:
            list_pos = raw.rfind(b"LIST", 0, icmt_pos)
            if list_pos != -1:
                lst = struct.unpack_from("<I", raw, list_pos + 4)[0]
                struct.pack_into("<I", raw, list_pos + 4, lst + delta)
            riff = struct.unpack_from("<I", raw, 4)[0]
            struct.pack_into("<I", raw, 4, riff + delta)

        wav_path.write_bytes(bytes(raw))
        return True
    except Exception:
        return False


def _read_audiomoth_comment(path: Path) -> str | None:
    """Return the AudioMoth comment string from a WAV or FLAC file, or None."""
    if path.suffix.lower() == ".flac":
        return _read_flac_comment(path)
    return _read_wav_comment(path)


def _read_wav_comment(wav_path: Path) -> str | None:
    """Extract the ICMT string from a WAV RIFF header."""
    with open(wav_path, "rb") as f:
        header = f.read(8192)        # RIFF INFO chunk is always near the start
    idx = header.find(b"ICMT")
    if idx == -1:
        return None
    size = struct.unpack_from("<I", header, idx + 4)[0]
    return header[idx + 8 : idx + 8 + size].rstrip(b"\x00").decode("ascii", errors="replace")


def _read_flac_comment(flac_path: Path) -> str | None:
    """Read the AUDIOMOTH_COMMENT Vorbis tag from a FLAC file."""
    try:
        from mutagen.flac import FLAC
        tags = FLAC(str(flac_path))
        values = tags.get("audiomoth_comment")  # mutagen keys are lowercase
        return values[0] if values else None
    except Exception:
        return None


def _extract_temperature(comment: str | None) -> float | None:
    if not comment:                  # guard: if there is no comment string, there is no temperature
        return None
    m = re.search(r"temperature was ([-\d.]+)C", comment, re.IGNORECASE)  # AudioMoth ICMT format: "Temperature was X.XC"
    return float(m.group(1)) if m else None  # group(1) is the captured number; None if the pattern was not found


def _parse_file_datetime(wav_path: Path) -> datetime:
    stem = wav_path.stem             # filename without the extension, e.g. "20230615_213045"
    m = re.search(r"(\d{8})_(\d{6})", stem)  # primary format: YYYYMMDD_HHMMSS (standard AudioMoth naming)
    if m:
        try:
            return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")  # concatenate date+time groups and parse
        except ValueError:           # catches impossible dates like month 13 — fall through to next pattern
            pass
    m = re.search(r"(\d{4}-\d{2}-\d{2})[_\s](\d{2}[-:]\d{2}[-:]\d{2})", stem)  # alternate ISO format: YYYY-MM-DD HH-MM-SS
    if m:
        try:
            return datetime.strptime(
                m.group(1) + " " + m.group(2).replace("-", ":"), "%Y-%m-%d %H:%M:%S"  # normalise hyphens to colons before parsing
            )
        except ValueError:
            pass
    return datetime.fromtimestamp(wav_path.stat().st_mtime)  # last resort: use file system modification time


def _read_guano_temperature(wav_path: Path) -> float | None:
    """
    Try to read Temperature Ext from a GUANO 'guan' RIFF chunk.
    Used as a fallback when the AudioMoth ICMT comment has no temperature.
    """
    try:
        from bat_guano import read_guano
        fields = read_guano(wav_path)
        raw = fields.get("Temperature Ext")
        return float(raw) if raw is not None else None
    except Exception:
        return None


def _extract_temperature_any(wav_path: Path) -> float | None:
    """
    Extract recording temperature, checking AudioMoth ICMT first then GUANO.
    Returns None if temperature is not available from either source.
    """
    comment = _read_audiomoth_comment(wav_path)
    temp    = _extract_temperature(comment)
    if temp is None:
        temp = _read_guano_temperature(wav_path)
    return temp
