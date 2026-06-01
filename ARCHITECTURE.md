# Architecture — Bat Analysis v3

Technical reference for the full pipeline. See `DECISIONS.md` for parameter rationale and `CLAUDE.md` for developer quick-start.

---

## System overview

```
AudioMoth WAVs
    │
    ├─ Amplitude-triggered ──► Bat_Analysis_v3.py
    │                               │ copy + sort WAVs
    │                               │ NABat ML inference (batched, CPU)
    │                               │ write GUANO to each clip
    │                               └─► Bat_Data_v1.xlsx
    │
    └─ Continuous 10-min ────► process_legacy.py
                                    │ classify full recording (chunked)
                                    │ group pulses into passes
                                    │ extract one clip per pass
                                    │ write GUANO to each clip
                                    └─► Bat_Data_v1.xlsx
                                              │
                                              ▼
                                        analysis_v3.py
                                        (menu-driven visualisation + rebuild)
                                              │
                                        enrich_acoustics.py
                                        (post-hoc acoustic enrichment)
```

---

## Module reference

### `bat_config.py`
Single source of truth for all tunable values. Nothing in this file requires code logic — only constants.

| Symbol | Type | Purpose |
|---|---|---|
| `NABAT_ML_PATH` | str | Path to NABat ML git repo |
| `NABAT_MODEL_PATH` | str | Path to stripped SavedModel |
| `NABAT_HISTORY_PATH` | str | Path to class name pickle |
| `NABAT_CHUNK_S` | float | Max seconds per STFT chunk (40 s) |
| `ACCEPTED_SR` | set[int] | Valid AudioMoth sample rates |
| `CONFIDENCE_THRESH` | float | Minimum post-prior confidence (0.95) |
| `DETECTION_BAND_LOW/HIGH_KHZ` | float | Fc acceptance window |
| `PASS_MAX_IPI_MS` | float | Max inter-pulse gap within a pass (1000 ms) |
| `PASS_MIN_PULSES` | int | Min pulses to form a pass (2) |
| `BC_SPECIES_PRIOR` | dict | Geographic prior weights per species code |
| `SPECIES_FC_KHZ` | dict | Known Fc range (kHz) per species code |
| `SPECIES_INFO` | dict | `code → (common_name, scientific_name)` |
| `SPECIES_COLOURS` | dict | `code → hex colour` (20 maximally distinct colours) |
| `SITE_INFO` | dict | `key → {name, folder, lat, lon}` per survey site |
| `N_FILE_WORKERS` | int | Parallel workers for classification |

---

### `bat_classifier.py`

Core inference module. Imported by both ingest scripts. Never imports TF at module level — TF is loaded lazily inside `_load_nabat_model()` and `_classify_pulses()` so the forkserver process stays TF-free (prevents 8 macOS Dock icons).

#### `_load_nabat_model() → (infer_fn, class_names)`
Loads the NABat TF SavedModel and class name pickle. Called once per worker process via `_proc_init`.

#### `_analyze_pulse_window(window, hop_ms, freq_res_khz) → dict | None`
Extracts acoustic parameters from a single denoised NABat STFT window array `(n_freq_bins, n_time_bins)`.

Returns: `duration_ms`, `fmax_khz`, `fmin_khz`, `bw_khz`, `elbow_khz`, `has_echo`, `sweep_rate_khz_ms`, `fm_slope_khz_ms`, `call_shape`.

Key implementation: builds a `freq_track` array (per-bin peak frequency), finds pulse extent at −20 dB, detects elbow via second-derivative of smoothed track, computes linear regression slope over full pulse and post-elbow FM tail separately.

#### `_classify_pulses(wav_path, infer_fn, class_names, ...) → (accepted, rejected, audio, sr, stats)`
Main per-file classification function.

1. Load WAV → chunk at `NABAT_CHUNK_S`
2. For each chunk: `Spectrogram.process_file()` → candidate STFT windows + metadata
3. Collect all candidate images across chunks
4. Single batched TF inference on all images at once
5. Apply geographic prior (`_apply_bc_prior`)
6. Per-pulse filtering: NOISE class → reject, low confidence → reject, Fc mismatch → try fallback or reject
7. Accepted pulses sorted chronologically, IPI computed
8. Store raw (pre-prior) top-3 scores alongside post-prior results

All accepted and rejected pulses include full acoustic parameters from `_analyze_pulse_window` and `m.snr` / `m.amplitude` from NABat metadata.

#### `_assign_passes(rows) → rows`
Groups pulse rows into passes using `PASS_MAX_IPI_MS`. Adds `pass_id`, `pass_species_*`, `pulse_agrees`, `pass_duration_ms_*`. Drops passes below `PASS_MIN_PULSES`.

---

### `bat_excel.py`

Builds and appends to `Bat_Data_v1.xlsx`. Four sheets with defined column schemas.

#### `build_or_append(excel_path, file_accepted, file_rejected, pulse_rows, rejected_rows)`
- Creates workbook if absent, otherwise loads and appends
- Deduplicates by filename — rows whose `filename` is already in the sheet are skipped
- Applies number formats and header styling per `PULSE_ACCEPTED_COLS` / `FILE_ACCEPTED_COLS` etc.

#### `load_existing_filenames(excel_path) → set[str]`
Returns all filenames already in `File - Accepted` and `File - Rejected` sheets. Used for deduplication on restart.

Column definitions (`FILE_ACCEPTED_COLS`, `PULSE_ACCEPTED_COLS`, etc.) are lists of `(header_label, dict_key, number_format)` tuples. Adding a new column: add an entry here, add the corresponding key to `_base_pulse()` in `bat_classifier.py`.

---

### `bat_guano.py`

Read/write GUANO metadata (Grand Unified Acoustic Notation Ontology) embedded in WAV RIFF chunks.

#### RIFF structure
WAV files are RIFF containers. GUANO lives in a `guan` sub-chunk: `[ID:4][size:4LE][UTF-8 key:value pairs]`. Chunk must be padded to even byte boundary.

#### `read_guano(wav_path) → dict[str, str]`
Scans RIFF chunks for `guan`, decodes UTF-8, parses `Key: Value` lines.

#### `write_guano(wav_path, fields) → bool`
Reads entire file, rebuilds RIFF body without any existing `guan` chunk, appends new `guan` chunk, updates RIFF total size. In-place rewrite.

#### `build_clip_fields(...) → dict[str, str]`
Assembles a GUANO field dict for a classified clip. Standard fields: `Timestamp`, `Species Auto ID`, `Temperature Ext`, `Loc Position`, `Make`, `Model`, `Samplerate`, `Length`, `TE`, `Filter HP`. Vendor namespace `BatAnalysis|`: `Pipeline`, `Site`, `PulseCount`, `PassCount`, `Confidence`.

---

### `bat_metadata.py`

AudioMoth WAV/FLAC metadata parsing.

| Function | Purpose |
|---|---|
| `_read_audiomoth_comment(path)` | Read ICMT chunk from WAV or Vorbis tag from FLAC |
| `_extract_temperature(comment)` | Parse `"Temperature was X.XC"` from ICMT string |
| `_parse_file_datetime(wav_path)` | Parse recording datetime from filename (`YYYYMMDD_HHMMSS`) with fallbacks |
| `_inject_icmt(wav_path, comment)` | Write/replace ICMT RIFF chunk (used by `process_legacy.py`) |
| `_update_icmt(wav_path, comment)` | Append GPS/site suffix to existing ICMT (used by `Bat_Analysis_v3.py`) |
| `_read_guano_temperature(wav_path)` | Read `Temperature Ext` from GUANO as fallback |
| `_extract_temperature_any(wav_path)` | Try ICMT then GUANO — returns first non-None result |

---

### `Bat_Analysis_v3.py`

**Triggered-clip ingest pipeline.**

Flow:
1. Load settings (`config/settings.json`)
2. Select site
3. Drop source folder of WAV clips
4. Copy + sort WAVs into `{import_root}/{site_folder}/{YYYYMMDD}/`
5. Inject GPS/site suffix into each WAV's ICMT comment (`_update_icmt`)
6. Classify all copied WAVs in parallel (`_run_classification`)
7. Write GUANO metadata to each accepted clip (`build_clip_fields` + `write_guano`)
8. Append results to Excel (`build_or_append`)

Parallelism: `ProcessPoolExecutor` with forkserver context. Workers initialise TF once via `_proc_init`. A `threading.Thread` printer loop reads from a `multiprocessing.Queue` to display per-file progress without blocking the main process.

---

### `process_legacy.py`

**Continuous-recording ingest pipeline.**

Flow:
1. Load settings
2. Select site
3. Drop folder of 10-minute source WAVs
4. Skip files in `config/processed_files.json`
5. Classify each source file in parallel (`_run_classification`)
6. Per source file (`_process_source`):
   - Full-file STFT chunked classification
   - Group accepted pulses into passes by IPI
   - Extract one clip per pass with configurable padding (`--pad`, default 0.5 s)
   - Write clip WAV (`sf.write`)
   - Inject ICMT (`_inject_icmt`)
   - Write GUANO (`write_guano`)
7. Append all clip rows to Excel
8. Mark source files as processed in JSON

Idempotency: source files in JSON are skipped. Clips already in Excel are filtered by `load_existing_filenames`. Safe to restart after crash — Excel is written before JSON is updated, so any files not in JSON will be re-classified and their clips re-attempted (existing clips not overwritten; Excel dedup prevents duplicate rows).

---

### `analysis_v3.py`

**Interactive analysis and visualisation.**

Menu structure:
```
1. Activity over time       ─ stacked bar, species-filtered option
2. Species composition      ─ pie charts per site
3. Temperature vs activity  ─ scatter + trend per site
4. Acoustic parameters      ─ violin plots (Fc, BW, duration)
S. Spectrograms / graphs    ─ combined spectrogram + ZC browser
R. Rebuild Excel            ─ re-apply prior/threshold/Fc from raw scores
```

#### Data loading (`load_excel`)
Loads all four Excel sheets into a `dict[str, DataFrame]` with keys `file_acc`, `file_rej`, `pulse_acc`, `pulse_rej`. Column names normalised to lowercase internally.

#### Combined graph (`plot_combined`)

Two-panel figure per time segment:

**Spectrogram panel (top, 1200 px)**
- SciPy `spectrogram()` → dB conversion → 30th-percentile noise floor subtraction → power-curve normalisation (γ=3)
- Log-frequency y-axis with `LogLocator` minor ticks
- Inferno colourmap

**Zero-crossing panel (bottom, 1200 px)**
- High-pass filter (`_zc_highpass`, 4th-order Butterworth, cutoff = `freq_low_khz`)
- Interpolated ZC: `frac = |a| / (|a| + |b|)` between sign-change samples → sub-sample crossing times
- Amplitude gate: `max(noise_floor × 6, seg_peak × 0.15)` — adaptive to recording SNR
- Time-binned at 0.5 ms → one dot per bin (median frequency)
- Log-frequency y-axis matching spectrogram

Panels share x-axis (`sharex=True`). ZC panel x-grid explicitly disabled via `ax_z.xaxis.grid(False)` to prevent bleed-through from shared axis.

**Silence removal** (`remove_silence=True`): call segments detected via RMS energy on high-passed signal; both panels remap to compressed time axis using `_zc_compress`; spectrogram draws each segment as a separate `pcolormesh` call at its compressed position.

**Segmentation**: files split at `_MAX_W = 5000 px` to keep images manageable. Each segment saved as `{stem}_{n:03d}.png` in `Analyses/combined/{timestamp}_{species}/`.

---

### `enrich_acoustics.py`

Standalone script to back-fill acoustic columns for data classified before FM slope / SNR / amplitude were added to the pipeline.

Flow:
1. Read `Pulse - Accepted` sheet from Excel
2. Find WAV clips in import root (`rglob`)
3. Re-run NABat STFT on each clip (no TF model needed)
4. Match windows to rows by `detection_time_s` (±2 ms tolerance)
5. Compute `sweep_rate_khz_ms`, `fm_slope_khz_ms`, `call_shape`, `snr`, `amplitude_db`
6. Write new columns to workbook in-place

Idempotent: rows with non-empty `Sweep Rate` are skipped unless `--reprocess` is passed.

---

## Data flow — pulse lifecycle

```
Source WAV
    │
    ▼
Spectrogram.process_file()          NABat STFT, 50ms windows, 0.4% overlap
    │ candidate windows + metadata
    │   metadata: (offset_ms, peak_freq_hz, amplitude_db, snr, stft_window)
    ▼
_analyze_pulse_window()             Fc, BW, duration, elbow, echo, FM slope, call shape
    │ acoustic dict
    ▼
CNN inference (batched)             31-class softmax → raw_prob
    │
_apply_bc_prior()                   raw_prob × BC_SPECIES_PRIOR → normalised post-prior prob
    │
Filtering loop                      NOISE → reject
                                    conf < CONFIDENCE_THRESH → reject
                                    Fc outside SPECIES_FC_KHZ → fallback or reject
    │
_assign_passes()                    IPI grouping → pass_id, consensus species, pulse_agrees
    │
build_or_append()                   → Excel (4 sheets)
write_guano()                       → WAV guan RIFF chunk
```

---

## Zero-crossing algorithm detail

Standard ZC on high-sample-rate (250 kHz) ultrasound produces **quantised horizontal lines** because a 50 kHz bat call has only ~2.5 samples per half-cycle — so the only possible integer crossing intervals are 2 samples (→62.5 kHz), 3 samples (→41.7 kHz), 4 samples (→31.25 kHz). These appear as locked horizontal lines regardless of FM sweep.

**Solution — sub-sample interpolation:**
```
a = |audio[xi]|,  b = |audio[xi+1]|
frac = a / (a + b)          # fractional sample of exact crossing
xf   = xi + frac            # sub-sample crossing time
dt   = diff(xf) / sr        # continuous half-period
freq = 1 / (2 * dt)         # continuous frequency
```

At 250 kHz, a 45 kHz call has half-period ≈ 2.78 samples. Integer ZC snaps to 2 or 3. Interpolated ZC correctly measures 2.78 → 45.0 kHz, and tracks the FM sweep continuously.

**Why high-pass only (not bandpass):**
An IIR bandpass filter rings at its own natural frequencies. Applied to inter-call noise, it produces zero crossings clustering at fixed frequencies — exactly the horizontal-line artefact we want to avoid. A high-pass-only filter removes DC/wind noise without introducing any resonant frequency; the frequency range gate is applied after ZC on the computed instantaneous frequencies.

---

## GUANO chunk format

```
Bytes 0–3:   "guan"                     chunk ID
Bytes 4–7:   <size> little-endian uint32
Bytes 8–N:   UTF-8 text, format:

    GUANO|Version: 1.0
    Timestamp: 2026-05-29T22:45:00
    Species Auto ID: MYCA
    Temperature Ext: 12.5
    Loc Position: 49.282700 -123.120700
    Make: Open Acoustic Devices
    Model: AudioMoth
    Samplerate: 250000
    Length: 3.200
    TE: 1
    Filter HP: 20.0

    BatAnalysis|Pipeline: Bat_Analysis_v3
    BatAnalysis|Site: Site 1 Spit Road
    BatAnalysis|PulseCount: 8
    BatAnalysis|PassCount: 2
    BatAnalysis|Confidence: 0.847

Padded to even byte boundary with ASCII space (0x20).
```

GUANO namespace must appear first. `BatAnalysis` vendor namespace fields go last. Keys are case-sensitive. Duplicate keys are not permitted per spec.
