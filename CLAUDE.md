# CLAUDE.md — Bat Analysis v3

Developer guide for Claude Code. Read this before touching any file.

---

## Project purpose

Full-spectrum bat acoustic analysis pipeline for AudioMoth recordings at sites in coastal SW British Columbia. Two input types:

- **Amplitude-triggered clips** (`Bat_Analysis_v3.py`) — standard AudioMoth recordings, one file per bat pass
- **Continuous 10-minute recordings** (`process_legacy.py`) — archived full-night recordings; the script finds passes internally and extracts clips

Both pipelines classify pulses with the NABat ML CNN, write results to a shared Excel workbook, embed GUANO metadata in each clip WAV, and feed into a common analysis/visualisation layer (`analysis_v3.py`).

---

## Critical constraints — do not change without reading DECISIONS.md

### CPU-only TF inference
All TensorFlow inference is wrapped in `with tf.device("/CPU:0"):` in `bat_classifier._classify_pulses`. **Never remove this.** `tensorflow-metal` (Apple GPU) produces saturated wrong outputs with the NABat SavedModel due to floating-point precision differences from the CPU training environment. Confirmed empirically 2026-05-15.

### NABat ML chunking
`spectrogram_v2.process_file()` has an internal 45-second cap. Source files are chunked at `NABAT_CHUNK_S = 40 s` (5 s safety margin). Do not increase this without testing.

### Fc temperature correction
A speed-of-sound Fc correction was implemented and removed — it is physically wrong for direct-sampling digital recorders. Do not re-add it.

---

## Running the pipeline

```bash
# Standard ingest (amplitude-triggered clips)
python Bat_Analysis_v3.py

# Legacy ingest (continuous 10-min recordings)
python process_legacy.py

# Analysis / visualisation menu
python analysis_v3.py

# Enrich existing Excel with FM slope, SNR, amplitude (post-hoc)
python enrich_acoustics.py
```

All scripts are menu-driven. Settings (import root, last site) persist in `config/settings.json`. Processed legacy files are tracked in `config/processed_files.json` — both are gitignored.

---

## Repository layout

| File | Role |
|---|---|
| `Bat_Analysis_v3.py` | Main ingest: copy WAVs → classify → Excel → GUANO |
| `process_legacy.py` | Legacy ingest: 10-min WAV → find passes → extract clips → classify → Excel → GUANO |
| `bat_classifier.py` | NABat ML inference, pulse extraction, `_analyze_pulse_window`, pass grouping |
| `bat_config.py` | All tunable parameters + species priors, Fc ranges, colours, site info |
| `bat_excel.py` | Excel workbook builder (`build_or_append`, column definitions) |
| `bat_guano.py` | GUANO metadata read/write (RIFF `guan` chunk) |
| `bat_metadata.py` | AudioMoth ICMT comment parsing, temperature/datetime extraction |
| `analysis_v3.py` | Interactive analysis menu: charts, spectrogram, zero-crossing, combined graphs |
| `enrich_acoustics.py` | Post-hoc acoustic enrichment: FM slope, call shape, SNR, amplitude |
| `analyse_weather.py` | ECCC weather correlation analysis |
| `get_weather.py` | ECCC climate data downloader |
| `extract_passes.py` | Utility: extract pass clips from longer recordings |
| `DECISIONS.md` | Rationale for all parameter choices and design decisions |
| `ARCHITECTURE.md` | Technical architecture reference |

---

## Excel workbook structure

Four sheets in `Bat_Data_v1.xlsx`:

| Sheet | Content |
|---|---|
| `File - Accepted` | One row per clip with ≥1 accepted pulse — majority species, pass count, temperature |
| `File - Rejected` | One row per clip with zero accepted pulses |
| `Pulse - Accepted` | One row per accepted pulse — full acoustic parameters, species scores, pass grouping |
| `Pulse - Rejected` | One row per rejected pulse — acoustic params + rejection reason |

Column definitions live in `bat_excel.py`. Add new columns there first, then wire them through `bat_classifier._base_pulse()`.

---

## Two-stage pipeline design

**Stage 1 — Inference** (hours, requires GPU/CPU TF)
- Raw CNN softmax scores stored verbatim in Excel (`Raw 1/2/3 Code/Confidence`)
- Geographic prior applied → post-prior species/confidence stored
- Confidence threshold + Fc validation applied → accepted/rejected split

**Stage 2 — Rebuild** (seconds, no TF)
- `analysis_v3.py` → "Rebuild Excel with new thresholds"
- Re-applies current prior from `bat_config.BC_SPECIES_PRIOR` to stored raw scores
- Re-applies confidence threshold and Fc ranges
- Allows changing scientific filtering decisions without re-running classification

**Consequence:** always store raw CNN scores. Never discard them.

---

## Key acoustic parameters

Computed in `bat_classifier._analyze_pulse_window()` from the NABat STFT window:

| Parameter | Description |
|---|---|
| `peak_freq_khz` | Fc — characteristic/peak frequency |
| `fmax_khz` / `fmin_khz` | Frequency extent of pulse |
| `bw_khz` | Bandwidth (fmax − fmin) |
| `call_duration_ms` | Pulse duration at −20 dB below peak |
| `elbow_khz` | CF→FM transition frequency |
| `has_echo` | Secondary energy peak ≥3 ms after direct pulse |
| `sweep_rate_khz_ms` | Linear regression slope over full pulse frequency track |
| `fm_slope_khz_ms` | Post-elbow FM tail slope |
| `call_shape` | CF / FM / CF-FM classification |
| `snr` | Signal-to-noise ratio from NABat window detector |
| `amplitude_db` | Peak amplitude in dB |

`enrich_acoustics.py` can back-fill slope/shape/SNR/amplitude for data classified before these fields were added.

---

## GUANO metadata

Every output clip WAV gets a `guan` RIFF chunk written by `bat_guano.write_guano()` containing:

- Standard fields: `Timestamp`, `Species Auto ID`, `Temperature Ext`, `Loc Position`, `Make`, `Model`, `Samplerate`, `Length`, `TE`, `Filter HP`
- Vendor namespace: `BatAnalysis|Site`, `BatAnalysis|Confidence`, `BatAnalysis|PulseCount`, `BatAnalysis|PassCount`, `BatAnalysis|Pipeline`

GUANO is written after classification in both pipelines. `bat_metadata._extract_temperature_any()` tries ICMT first, then GUANO as fallback.

---

## Visualisation

`analysis_v3.py` provides:

- **Activity over time** — stacked bar chart, species-filtered option
- **Species composition** — pie charts per site
- **Temperature vs activity** — scatter with trend lines
- **Acoustic parameters** — violin plots (Fc, BW, duration) per species
- **Combined spectrogram + ZC** — primary graph output; both panels share same time axis and dark theme

### Combined graph (`plot_combined`)
- Spectrogram panel (top, 1200 px): inferno colourmap, log-frequency y-axis
- ZC panel (bottom, 1200 px): white dots on dark background, log-frequency y-axis matching spectrogram
- Segmented to ≤5000 px wide per file
- Optional silence removal: both panels compress to call segments only
- Output in `Analyses/combined/{timestamp}_{species}/`

### Zero-crossing implementation
1. High-pass filter only (no bandpass — IIR bandpass causes horizontal-line artefacts at resonant frequencies)
2. Interpolated ZC: sub-sample precision via linear interpolation between sign-change samples
3. Amplitude gate: crossings must exceed `max(noise_floor × 6, seg_peak × 0.15)` to suppress noise
4. Time-binned: one dot per 0.5 ms window (median frequency) for clean single-line trace

---

## Adding new species

Edit `bat_config.py`:
1. `SPECIES_INFO` — add `"CODE": ("Common name", "Scientific name")`
2. `SPECIES_FC_KHZ` — add `"CODE": (fc_low, fc_high)` in kHz
3. `BC_SPECIES_PRIOR` — add `"CODE": 1.0` (present) or `"CODE": 0.01` (absent)
4. `SPECIES_COLOURS` — add a hex colour (ensure it's visually distinct from existing ones)

---

## Common pitfalls

- **Don't mock the database in tests** — integration with the real Excel is what matters; schema drift has burned us before
- **Don't add x-axis grid to the ZC panel** — `sharex=True` between spectrogram and ZC means the shared x-axis grid state bleeds; always call `ax_z.xaxis.grid(False)` explicitly
- **`AutoMinorLocator` on log scale** — use `LogLocator(subs="auto")` instead; `AutoMinorLocator` emits a UserWarning on log axes
- **Figure creation in ZC/combined functions** — wrap `plt.subplots()` in `plt.rc_context({"axes.grid": False})` to prevent the global `axes.grid: True` rcParam from adding default grids
- **`process_legacy.py` idempotency** — Excel is written before `processed_files.json` is updated; a crash between the two means those source files get re-classified on restart, but the Excel dedup filter prevents duplicate rows
