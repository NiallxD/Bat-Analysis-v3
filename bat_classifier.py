"""
NABat ML pulse detection, species classification, and pass grouping.

IMPORTANT: inference is forced to CPU via tf.device("/CPU:0").
tensorflow-metal (Apple GPU) causes the NABat m-1 model to produce saturated
wrong outputs due to Metal floating-point precision differences from the CPU
environment the model was trained in. Do not remove the CPU device wrapper.
See DECISIONS.md and CLAUDE.md for full rationale.

v3 changes vs v1:
- _analyze_pulse_window() added: extracts Fmax, Fmin, bandwidth, elbow, echo per pulse
- _measure_pulse_duration_ms() removed (replaced by _analyze_pulse_window)
- NOISE-class pulses now captured in rejected_pulses (reason: "noise_class")
- All accepted and rejected pulse dicts include full acoustic parameters
"""

import math
import pickle
import sys
import tempfile
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.io import wavfile as _wf
# tensorflow is imported lazily inside _load_nabat_model() and _classify_pulses()
# so that the forkserver process (which workers are forked from) never loads TF,
# preventing the 8 Dock icons that appear when TF triggers AppKit on macOS.

from bat_config import (
    NABAT_MODEL_PATH, NABAT_HISTORY_PATH, NABAT_CHUNK_S, ACCEPTED_SR,
    CONFIDENCE_THRESH, DETECTION_BAND_LOW_KHZ, DETECTION_BAND_HIGH_KHZ,
    BC_SPECIES_PRIOR, _PRIOR_DEFAULT, SPECIES_FC_KHZ,
    PASS_MAX_IPI_MS, PASS_MIN_PULSES, SPECIES_INFO,
)


def _load_nabat_model():
    """Load the NABat TF SavedModel and class name list."""
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")
    try:
        import absl.logging as _absl_log
        _absl_log.set_verbosity(_absl_log.ERROR)
    except ImportError:
        pass

    if not Path(NABAT_MODEL_PATH).is_dir():
        sys.exit(
            f"NABat fixed model not found at {NABAT_MODEL_PATH}\n"
            "Run the optimizer-strip step first (see README)."
        )
    model    = tf.saved_model.load(NABAT_MODEL_PATH)
    infer_fn = model.signatures["serving_default"]
    with open(NABAT_HISTORY_PATH, "rb") as f:
        class_names = pickle.load(f)[1]
    return infer_fn, class_names


def _apply_bc_prior(prob: np.ndarray, class_names: list[str]) -> np.ndarray:
    """Multiply raw CNN probabilities by BC species prior then renormalise."""
    prior    = np.array([BC_SPECIES_PRIOR.get(c, _PRIOR_DEFAULT) for c in class_names],
                        dtype=np.float32)
    weighted = prob * prior
    total    = weighted.sum(axis=-1, keepdims=True)
    return np.where(total > 0, weighted / total, prob)


def _analyze_pulse_window(window: np.ndarray, hop_ms: float, freq_res_khz: float) -> dict | None:
    """
    Extract acoustic parameters from a single denoised NABat STFT window.

    window        : (n_freq_bins, n_time_bins) float32, background=0, signal=+dB
    hop_ms        : time per bin — always 0.25 ms for all supported AudioMoth sample rates
    freq_res_khz  : frequency per bin — always 1.0 kHz (root_size = sr/1000, bins = sr/root_size)

    Returns a dict of pulse metrics or None if no valid pulse found.
    Keys: duration_ms, fmax_khz, fmin_khz, bw_khz, elbow_khz, has_echo,
          sweep_rate_khz_ms, fm_slope_khz_ms, call_shape
    """
    col_max  = window.max(axis=0)
    peak_bin = int(np.argmax(col_max))
    peak_val = float(col_max[peak_bin])
    if peak_val <= 0:
        return None

    # Direct-pulse extent at -20 dB below peak
    thresh = max(0.0, peak_val - 20.0)
    left = peak_bin
    while left > 0 and col_max[left - 1] >= thresh:
        left -= 1
    right = peak_bin
    while right < len(col_max) - 1 and col_max[right + 1] >= thresh:
        right += 1

    dur_ms = (right - left + 1) * hop_ms
    if not 0.5 <= dur_ms <= 50.0:
        return None

    # Per-time-bin peak frequency within the pulse extent
    pulse_slice = window[:, left : right + 1]
    freq_track  = np.array(
        [float(np.argmax(pulse_slice[:, t])) * freq_res_khz
         for t in range(pulse_slice.shape[1])]
    )
    fmax_khz = round(float(freq_track.max()), 1)
    fmin_khz = round(float(freq_track.min()), 1)

    # Elbow: bin with maximum absolute second derivative of smoothed frequency track.
    # A strong elbow indicates a CF→FM transition.
    elbow_khz = None
    elbow_bin = None
    if len(freq_track) >= 5:
        try:
            from scipy.ndimage import uniform_filter1d
            sm  = uniform_filter1d(freq_track, size=3)
            d2  = np.abs(np.diff(sm, n=2))
            idx = int(np.argmax(d2)) + 1   # +1 for double-diff offset
            elbow_khz = round(float(sm[idx]), 1)
            if d2[idx - 1] > 1.0:   # only record elbow bin when curvature is meaningful
                elbow_bin = idx
        except Exception:
            pass

    # FM sweep rate — linear regression slope over the full pulse (kHz/ms, magnitude)
    times = np.arange(len(freq_track)) * hop_ms
    slope_full = float(np.polyfit(times, freq_track, 1)[0]) if len(freq_track) >= 2 else 0.0

    # FM tail slope — post-elbow portion only (steeper for CF-FM species)
    if elbow_bin is not None and elbow_bin < len(freq_track) - 2:
        fm_t = times[elbow_bin:]
        fm_f = freq_track[elbow_bin:]
        slope_fm = float(np.polyfit(fm_t, fm_f, 1)[0]) if len(fm_t) >= 2 else slope_full
    else:
        slope_fm = slope_full

    # Call shape: CF = narrow-band, CF-FM = strong elbow, FM = broadband sweep
    bw = fmax_khz - fmin_khz
    if bw < 5.0:
        call_shape = "CF"
    elif elbow_bin is not None and abs(slope_fm) > abs(slope_full) * 1.5:
        call_shape = "CF-FM"
    else:
        call_shape = "FM"

    # Echo: secondary energy peak after the direct pulse (≥3 ms gap, ≥-15 dB)
    has_echo   = False
    min_gap    = max(1, int(3.0 / hop_ms))
    search_start = right + min_gap
    if search_start < len(col_max):
        echo_thresh = peak_val - 15.0
        above = np.where(col_max[search_start:] >= echo_thresh)[0]
        if len(above) > 0:
            ep = search_start + int(above[0])
            e_thresh = max(0.0, col_max[ep] - 20.0)
            el, er = ep, ep
            while el > search_start and col_max[el - 1] >= e_thresh:
                el -= 1
            while er < len(col_max) - 1 and col_max[er + 1] >= e_thresh:
                er += 1
            ed = (er - el + 1) * hop_ms
            if 0.5 <= ed <= 40.0:
                has_echo = True

    return {
        "duration_ms":       round(dur_ms, 1),
        "fmax_khz":          fmax_khz,
        "fmin_khz":          fmin_khz,
        "bw_khz":            round(bw, 1),
        "elbow_khz":         elbow_khz,
        "has_echo":          has_echo,
        "sweep_rate_khz_ms": round(abs(slope_full), 3),
        "fm_slope_khz_ms":   round(abs(slope_fm),   3),
        "call_shape":        call_shape,
    }


def _save_debug_images(
    wav_path: Path,
    candidates: list[tuple],
    outcomes: list[dict],
) -> None:
    """
    Save one PNG per candidate pulse into debug/{wav_stem}/.
    candidates items are (img_arr, metadata, chunk_offset_s, acoustic_params).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec

    parts = wav_path.resolve().parent.parts
    for i, part in enumerate(parts):
        if part == "Data":
            debug_base = Path(*parts[:i]).joinpath("Outputs", *parts[i + 1:]) / "debug"
            break
    else:
        debug_base = wav_path.parent / "debug"

    out_dir      = debug_base / wav_path.stem
    accepted_dir = out_dir / "accepted"
    rejected_dir = out_dir / "rejected"
    accepted_dir.mkdir(parents=True, exist_ok=True)
    rejected_dir.mkdir(parents=True, exist_ok=True)

    STATUS_HEX = {
        "accepted":  "#ff69b4",
        "low_conf":  "#ffa500",
        "fc_reject": "#dc143c",
        "noise":     "#555555",
    }
    STATUS_LABEL = {
        "accepted":  "ACCEPTED",
        "low_conf":  "REJECTED — low confidence",
        "fc_reject": "REJECTED — Fc mismatch",
        "noise":     "SUPPRESSED — NOISE class",
    }
    PINK_F = np.array([1.0, 0.41, 0.71], dtype=np.float32)
    DPI       = 200
    IMG_IN    = 4.0
    HEADER_IN = 1.2

    for idx, ((img_arr, m, chunk_offset_s, _acoustic), od) in enumerate(zip(candidates, outcomes)):
        status    = od["status"]
        species   = od["species"]
        conf      = od["conf"]
        alt1_code = od["alt1_code"]
        alt1_conf = od["alt1_conf"]
        alt2_code = od["alt2_code"]
        alt2_conf = od["alt2_conf"]
        peak_khz  = od["peak_khz"]
        t_s       = od["t_s"]

        color_hex = STATUS_HEX.get(status, "#555555")
        if status == "accepted":
            brightness = img_arr.max(axis=-1, keepdims=True)
            img_show   = (img_arr * 0.65 + PINK_F * brightness * 0.35).clip(0.0, 1.0)
        else:
            img_show = img_arr

        fig = plt.figure(figsize=(IMG_IN, HEADER_IN + IMG_IN), facecolor="#0d0d0d", dpi=DPI)
        gs  = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[HEADER_IN, IMG_IN], hspace=0.0)

        ax_h = fig.add_subplot(gs[0])
        ax_h.set_facecolor(color_hex)
        ax_h.set_xlim(0, 1)
        ax_h.set_ylim(0, 1)
        ax_h.axis("off")

        common, scientific = SPECIES_INFO.get(species, (species, ""))
        alt1_common, _ = SPECIES_INFO.get(alt1_code, (alt1_code, ""))
        alt2_common, _ = SPECIES_INFO.get(alt2_code, (alt2_code, ""))

        fc_range_str = ""
        fc = SPECIES_FC_KHZ.get(species)
        if fc:
            fc_range_str = f"  (expected {fc[0]}–{fc[1]} kHz)"

        lines = [
            STATUS_LABEL.get(status, status),
            f"t = {t_s} s into recording   |   Fc = {peak_khz} kHz{fc_range_str}",
            f"Top:  {species}  {common}  —  {conf:.1%}",
            f"Alt1: {alt1_code}  {alt1_common}  —  {alt1_conf:.1%}     "
            f"Alt2: {alt2_code}  {alt2_common}  —  {alt2_conf:.1%}",
            f"File: {wav_path.name}   |   Pulse #{idx:04d}",
        ]
        n_lines  = len(lines)
        line_gap = 1.0 / (n_lines + 1)
        font_sizes  = [10, 8.5, 8.5, 8, 7.5]
        font_weights = ["bold"] + ["normal"] * (n_lines - 1)
        for li, (line, fs, fw) in enumerate(zip(lines, font_sizes, font_weights)):
            ax_h.text(0.5, 1.0 - (li + 1) * line_gap, line,
                      ha="center", va="center", color="white",
                      fontsize=fs, fontweight=fw, transform=ax_h.transAxes)

        ax_i = fig.add_subplot(gs[1])
        ax_i.imshow(img_show, origin="upper", aspect="equal", interpolation="nearest")
        ax_i.axis("off")
        for spine in ax_i.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor(color_hex)
            spine.set_linewidth(3)

        plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
        dest  = accepted_dir if status == "accepted" else rejected_dir
        fname = f"{idx:04d}_{status}_{t_s}s_{peak_khz}kHz_{species}_{conf:.2f}.png"
        fig.savefig(str(dest / fname), dpi=DPI, bbox_inches="tight", facecolor="#0d0d0d")
        plt.close(fig)

    print(f"  [debug] {len(candidates)} model inputs → {out_dir}/")


def _classify_pulses(
    wav_path: Path, infer_fn, class_names: list[str],
    debug: bool = False,
    _progress=None,
) -> tuple[list[dict], list[dict], np.ndarray, int, dict]:
    """
    Process a WAV file through the NABat ML pipeline.

    Returns (accepted_pulses, rejected_pulses, audio_float32, sample_rate, filter_stats).

    v3 vs v1:
    - Acoustic parameters (Fmax, Fmin, bw, elbow, echo) extracted for every pulse
    - NOISE-class pulses captured in rejected_pulses with rejection_reason="noise_class"
    """
    import tensorflow as tf
    from spectrogram.spectrogram_v2 import Spectrogram

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sr, raw = _wf.read(str(wav_path))

    if sr not in ACCEPTED_SR:
        raise ValueError(f"unexpected sample rate {sr} Hz (accepted: {sorted(ACCEPTED_SR)})")

    audio_f32     = raw.astype("float32") / 32768.0
    chunk_samples = int(NABAT_CHUNK_S * sr)
    n_chunks      = max(1, math.ceil(len(raw) / chunk_samples))
    spec          = Spectrogram()

    # Acoustic parameter constants — these are invariant across all supported sample rates:
    #   root_size = sr / 1000  →  freq_res = sr / root_size / 1000 = 1.0 kHz/bin
    #   hop = root_size / 4    →  hop_ms   = (root_size/4) / sr * 1000 = 0.25 ms
    _HOP_MS      = 0.25
    _FREQ_RES    = 1.0

    # Phase 1 — collect candidate images and acoustic params across all chunks
    # Each entry: (image_array, metadata, chunk_start_s, acoustic_params | None)
    candidates: list[tuple[np.ndarray, object, float, dict | None]] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        chunk_path = str(Path(tmpdir) / "chunk.wav")
        for chunk_idx in range(n_chunks):
            if _progress:
                _progress(f"chunk {chunk_idx + 1}/{n_chunks}")
            chunk_start    = chunk_idx * chunk_samples
            chunk_end      = min(chunk_start + chunk_samples, len(raw))
            chunk_offset_s = chunk_start / sr

            sf.write(chunk_path, raw[chunk_start:chunk_end], sr, subtype="PCM_16")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                data = spec.process_file(chunk_path)

            if data is None or not data.metadata:
                continue

            for m in data.metadata:
                peak_khz = m.frequency / 1000.0
                if not (DETECTION_BAND_LOW_KHZ <= peak_khz <= DETECTION_BAND_HIGH_KHZ):
                    continue
                img_pil = spec.make_training_spectrogram(m.window, data.sample_rate)
                if img_pil is None:
                    continue
                img = np.array(img_pil)[..., :3].astype("float32") / 255.0
                if img.shape != (100, 100, 3):
                    continue
                acoustic = _analyze_pulse_window(m.window, _HOP_MS, _FREQ_RES)
                candidates.append((img, m, chunk_offset_s, acoustic))

    if not candidates:
        return [], [], audio_f32, sr, {
            "candidates": 0, "n_low_conf": 0, "n_fc_reject": 0,
            "n_fc_demoted": 0, "n_noise": 0, "accepted": 0,
        }

    if _progress:
        _progress("model")

    # Phase 2 — single batched TF inference
    batch = np.stack([c[0] for c in candidates])
    with tf.device("/CPU:0"):
        preds = infer_fn(tf.constant(batch))["dense_3"].numpy()

    raw_preds = preds.copy()          # raw softmax before any geographic prior
    preds     = _apply_bc_prior(preds, class_names)

    accepted_pulses: list[dict] = []
    rejected_pulses: list[dict] = []
    n_low_conf   = 0
    n_fc_reject  = 0
    n_fc_demoted = 0
    n_noise      = 0
    outcomes: list[dict] = []

    for pulse_i, ((img_arr, m, chunk_offset_s, acoustic), prob) in enumerate(zip(candidates, preds)):
        peak_khz   = m.frequency / 1000.0
        top3_idx   = np.argsort(prob)[::-1][:3]
        best_idx   = int(top3_idx[0])
        best_code  = class_names[best_idx]
        confidence = float(prob[best_idx])

        # Raw (pre-prior) top-3 — stored in Excel so the prior can be changed
        # and re-applied without re-running TF inference.
        raw_prob  = raw_preds[pulse_i]
        raw_top3  = np.argsort(raw_prob)[::-1][:3]
        raw1_code = class_names[int(raw_top3[0])]
        raw1_conf = round(float(raw_prob[int(raw_top3[0])]), 3)
        raw2_code = class_names[int(raw_top3[1])]
        raw2_conf = round(float(raw_prob[int(raw_top3[1])]), 3)
        raw3_code = class_names[int(raw_top3[2])]
        raw3_conf = round(float(raw_prob[int(raw_top3[2])]), 3)

        # Unpack acoustic params — use empty string for missing fields so CSV/Excel cells are blank
        ac_dur    = acoustic["duration_ms"]       if acoustic else ""
        ac_fmax   = acoustic["fmax_khz"]          if acoustic else ""
        ac_fmin   = acoustic["fmin_khz"]          if acoustic else ""
        ac_bw     = acoustic["bw_khz"]            if acoustic else ""
        ac_elbow  = acoustic["elbow_khz"]         if acoustic else ""
        ac_echo   = acoustic["has_echo"]          if acoustic else ""
        ac_sweep  = acoustic["sweep_rate_khz_ms"] if acoustic else ""
        ac_fmslop = acoustic["fm_slope_khz_ms"]   if acoustic else ""
        ac_shape  = acoustic["call_shape"]         if acoustic else ""
        ac_snr    = round(float(m.snr), 1)
        ac_amp    = round(float(m.amplitude), 1)

        def _outcome(status: str) -> dict:
            return {
                "status":    status,
                "species":   best_code,
                "conf":      confidence,
                "alt1_code": class_names[int(top3_idx[1])],
                "alt1_conf": round(float(prob[int(top3_idx[1])]), 3),
                "alt2_code": class_names[int(top3_idx[2])],
                "alt2_conf": round(float(prob[int(top3_idx[2])]), 3),
                "peak_khz":  round(peak_khz, 1),
                "t_s":       round(chunk_offset_s + m.offset / 1000.0, 2),
            }

        def _base_pulse() -> dict:
            """Fields shared by both accepted and rejected pulse dicts."""
            return {
                "detection_time_s":   round(chunk_offset_s + m.offset / 1000.0, 4),
                "peak_freq_khz":      round(peak_khz, 1),
                "fmax_khz":           ac_fmax,
                "fmin_khz":           ac_fmin,
                "bw_khz":             ac_bw,
                "call_duration_ms":   ac_dur,
                "elbow_khz":          ac_elbow,
                "has_echo":           ac_echo,
                "sweep_rate_khz_ms":  ac_sweep,
                "fm_slope_khz_ms":    ac_fmslop,
                "call_shape":         ac_shape,
                "snr":                ac_snr,
                "amplitude_db":       ac_amp,
                "species_code":       best_code,
                "species_confidence": round(confidence, 3),
                "alt1_code":          class_names[int(top3_idx[1])],
                "alt1_confidence":    round(float(prob[int(top3_idx[1])]), 3),
                "alt2_code":          class_names[int(top3_idx[2])],
                "alt2_confidence":    round(float(prob[int(top3_idx[2])]), 3),
                # Raw CNN scores before geographic prior — kept so the prior can be
                # updated and re-applied from analysis_v3.py without re-running TF.
                "raw1_code":          raw1_code,
                "raw1_conf":          raw1_conf,
                "raw2_code":          raw2_code,
                "raw2_conf":          raw2_conf,
                "raw3_code":          raw3_code,
                "raw3_conf":          raw3_conf,
            }

        # ── NOISE class ───────────────────────────────────────────────────────
        if best_code == "NOISE":
            n_noise += 1
            rejected_pulses.append({**_base_pulse(), "rejection_reason": "noise_class"})
            outcomes.append(_outcome("noise"))
            continue

        # ── Low confidence ────────────────────────────────────────────────────
        if confidence < CONFIDENCE_THRESH:
            n_low_conf += 1
            rejected_pulses.append({**_base_pulse(), "rejection_reason": "low_confidence"})
            outcomes.append(_outcome("low_conf"))
            continue

        # ── Fc validation ─────────────────────────────────────────────────────
        fc_range = SPECIES_FC_KHZ.get(best_code)
        if fc_range and not (fc_range[0] <= peak_khz <= fc_range[1]):
            reassigned = False
            for alt_i in top3_idx[1:]:
                alt_code  = class_names[alt_i]
                alt_range = SPECIES_FC_KHZ.get(alt_code)
                alt_conf  = float(prob[alt_i])
                if (alt_range and alt_range[0] <= peak_khz <= alt_range[1]
                        and alt_conf >= CONFIDENCE_THRESH * 0.5):
                    best_idx, best_code, confidence = alt_i, alt_code, alt_conf
                    reassigned = True
                    n_fc_demoted += 1
                    break
            if not reassigned:
                n_fc_reject += 1
                rejected_pulses.append({**_base_pulse(), "rejection_reason": "fc_rejected"})
                outcomes.append(_outcome("fc_reject"))
                continue

        # ── Accepted ──────────────────────────────────────────────────────────
        outcomes.append(_outcome("accepted"))
        alt1_idx = int(top3_idx[1])
        alt2_idx = int(top3_idx[2])
        accepted_pulses.append({
            **_base_pulse(),
            # Override species fields — Fc fallback may have changed best_code
            # so these must come after _base_pulse() which uses the original best_code.
            "species":            best_code,
            "species_confidence": round(confidence, 3),
            "alt1_code":          class_names[alt1_idx],
            "alt1_confidence":    round(float(prob[alt1_idx]), 3),
            "alt2_code":          class_names[alt2_idx],
            "alt2_confidence":    round(float(prob[alt2_idx]), 3),
        })

    # Compute IPI for accepted pulses (sorted chronologically)
    accepted_pulses.sort(key=lambda x: x["detection_time_s"])
    for curr, nxt in zip(accepted_pulses, accepted_pulses[1:]):
        curr["interpulse_interval_ms"] = round(
            (nxt["detection_time_s"] - curr["detection_time_s"]) * 1000.0, 1
        )
    if accepted_pulses:
        accepted_pulses[-1]["interpulse_interval_ms"] = ""

    if debug and candidates:
        _save_debug_images(wav_path, candidates, outcomes)

    filter_stats = {
        "candidates":   len(candidates),
        "n_noise":      n_noise,
        "n_low_conf":   n_low_conf,
        "n_fc_reject":  n_fc_reject,
        "n_fc_demoted": n_fc_demoted,
        "accepted":     len(accepted_pulses),
    }
    return accepted_pulses, rejected_pulses, audio_f32, sr, filter_stats


def _assign_passes(rows: list[dict]) -> list[dict]:
    """
    Group pulse rows into passes (consecutive pulses with IPI < PASS_MAX_IPI_MS).
    Adds pass_id, pass_species_*, and pulse_agrees fields to each row.
    Drops passes below PASS_MIN_PULSES.
    """
    if not rows:
        return rows

    pass_id = 1
    rows[0]["pass_id"] = pass_id
    for i in range(1, len(rows)):
        ipi = rows[i - 1].get("interpulse_interval_ms", "")
        if ipi == "" or float(ipi) > PASS_MAX_IPI_MS:
            pass_id += 1
        rows[i]["pass_id"] = pass_id

    pass_groups = {}
    for r in rows:
        pass_groups.setdefault(r["pass_id"], []).append(r)

    pass_groups = {pid: pulses for pid, pulses in pass_groups.items()
                   if len(pulses) >= PASS_MIN_PULSES}

    for pid, pulses in pass_groups.items():
        counts         = Counter(p["species_code"] for p in pulses)
        consensus_code = counts.most_common(1)[0][0]
        common, scientific = SPECIES_INFO.get(consensus_code, (consensus_code, ""))

        durations = [float(p["call_duration_ms"]) for p in pulses
                     if p.get("call_duration_ms") not in ("", None)]
        if durations:
            pass_d_min  = round(min(durations), 1)
            pass_d_max  = round(max(durations), 1)
            pass_d_mean = round(sum(durations) / len(durations), 1)
        else:
            pass_d_min = pass_d_max = pass_d_mean = ""

        for p in pulses:
            p["pass_species_code"]       = consensus_code
            p["pass_species_common"]     = common
            p["pass_species_scientific"] = scientific
            p["pulse_agrees"]            = p["species_code"] == consensus_code
            p["pass_duration_ms_min"]    = pass_d_min
            p["pass_duration_ms_max"]    = pass_d_max
            p["pass_duration_ms_mean"]   = pass_d_mean

    surviving_ids = set(pass_groups.keys())
    return [r for r in rows if r["pass_id"] in surviving_ids]
