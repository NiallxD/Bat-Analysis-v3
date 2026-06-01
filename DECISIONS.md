# Parameter Decisions

This file records the rationale and citations for key tunable parameters and pipeline design decisions in the v3 bat analysis pipeline (`Bat_Analysis_v3.py`, `process_legacy.py`, `analysis_v3.py`).
Update this file whenever a parameter value is changed, a new parameter is added, or a design choice is revisited.

---

## Pipeline Architecture

### Two-stage design: inference then filtering

The pipeline is split into two independent stages:

**Stage 1 — Inference** (`Bat_Analysis_v3.py` / `process_legacy.py`)
- WAV → NABat ML CNN → raw softmax scores (31 classes)
- Raw pre-prior top-3 scores stored in Excel (`Raw 1/2/3 Code`, `Raw 1/2/3 Confidence`)
- Geographic prior applied → post-prior scores stored as `species_code`, `species_confidence`, `alt1/2`
- Confidence threshold and Fc validation applied → accepted / rejected pulses written to Excel
- Runs once per dataset; requires TF inference (~hours for large datasets)

**Stage 2 — Filtering** (`analysis_v3.py` → `Rebuild Excel with new thresholds`)
- Loads all pulses (accepted + rejected) from Excel
- Re-applies geographic prior to raw CNN scores and re-ranks
- Re-applies confidence threshold and Fc validation
- Rebuilds pass groupings and file-level summary rows
- Runs in seconds; no TF inference required
- Allows the team to adjust prior, threshold, or Fc ranges without re-running classification

This split means all scientific filtering decisions (prior weights, confidence threshold, Fc ranges) can be changed and re-applied from the stored raw scores. Only recording new data or changing the CNN model itself requires re-running Stage 1.

---

## Tunable Parameters

All parameters live in `bat_config.py`. Parameters marked **(rebuild)** can be changed and re-applied via `analysis_v3.py` without re-running TF inference.

| Parameter | Value | Rationale | Citation / Source | Date |
|---|---|---|---|---|
| `PASS_MAX_IPI_MS` | 1000.0 ms | Between-pulse gap threshold. Gaps longer than this start a new pass. Literature consensus for separating independent bat passes is 1–2 s. 1000 ms matches the most widely used published definition and the Kaleidoscope Pro default. | Parsons & Szewczak (2009); Adams et al. (2020) "a bat pass could be any call or series of calls separated by more than one second from another call or series of calls"; Kaleidoscope Pro default. | 2026-05-15 |
| `PASS_MIN_PULSES` | 2 | Minimum pulses to constitute a pass. Single isolated pulses are excluded as likely noise or artefact. | Adams et al. (2020); Kaleidoscope Pro default. | 2026-05-15 |
| `CONFIDENCE_THRESH` | 0.95 | Minimum post-prior CNN confidence to accept a pulse. Deliberately high to minimise false positives at the detection stage. **(rebuild)** | Heuristic; see rationale below. | 2026-05-15 |
| `DETECTION_BAND_LOW_KHZ` | 20.0 kHz | Lower Fc bound. BC bat species call from ~20 kHz (EPFU, LACI) upward. Below 20 kHz is birds, insects, and environmental noise. **(rebuild)** | Fenton (1988); Nagorsen & Brigham (1993). | 2026-05-15 |
| `DETECTION_BAND_HIGH_KHZ` | 80.0 kHz | Upper Fc bound. BC Myotis species call up to ~80 kHz (MYCA, MYCI). Above 80 kHz admits insect noise. **(rebuild)** | Nagorsen & Brigham (1993); Obrist et al. (2004). | 2026-05-15 |
| `NABAT_CHUNK_S` | 40 s | NABat `spectrogram_v2.process_file()` has an internal cap of ~45 s per call. 40 s provides a 5 s safety margin. | NABat ML codebase (`spectrogram_v2.py` internal comment). | 2026-05-15 |
| Fc-fallback confidence floor | `CONFIDENCE_THRESH × 0.5` | When the top-1 species fails Fc validation, the pipeline tries alt1 and alt2. An alternative is accepted only if its confidence is at least half the main threshold, preventing near-zero substitutions. **(rebuild)** | Heuristic. | 2026-05-15 |
| Fc fallback depth | Top 3 alternatives | Only the top-3 post-prior CNN classes are examined during Fc fallback. Examining all 31 would risk accepting very low-probability substitutions. | Heuristic. | 2026-05-15 |

---

## ECCC Weather Integration

### ECCC API parameter: `climate_id` not `stationID`

The ECCC bulk download API (`climate_data/bulk_data_e.html`) accepts two ID types. For Squamish Airport, the correct parameter is `climate_id=10476F0`. The numeric `stationID` parameter does not work for this station — the server returns an HTML error page rather than a CSV. Discovered empirically 2026-05-18 when `stationID=1047172` and `stationID=71207` both failed. Confirmed by inspecting the ECCC station page bulk download form, which sends `climate_id` as a hidden input.

### Weather data storage

ECCC weather is stored in `squamish_climate/` at the project level rather than per-session. Weather from the airport covers continuous time regardless of which sessions have been processed. The nightly summary (`squamish_nightly_2006_2026.csv`) is used for climate context in `analyse_weather.py`.

---

## Pipeline Design Decisions

### Confidence thresholding (`CONFIDENCE_THRESH = 0.95`)

The published NABat occupancy and abundance papers (Udell et al. 2022, 2024; Rodhouse et al. 2019) do not hard-threshold CNN confidence scores. Instead they feed raw softmax probabilities into Bayesian false-positive occupancy or N-mixture models, treating classifier uncertainty as signal.

This pipeline applies a hard threshold to minimise false positives at the detection stage. This is appropriate for our use case — establishing a baseline species inventory — where a false positive on the species list is more damaging than a missed detection.

**If this data is ever fed into a formal occupancy model, use the raw CNN scores (`Raw 1/2/3 Confidence` columns in the Excel) rather than the thresholded detections.**

### Geographic prior (`BC_SPECIES_PRIOR`)

The NABat ML model is a purely acoustic CNN — no geographic information is baked into the weights. Geographic filtering in the NABat framework is applied post-inference as a separate geofencing step (Khalighifar et al. 2022, *Journal of Applied Ecology* 59:2849–2862). This pipeline does not implement that geofencing step.

`BC_SPECIES_PRIOR` is this pipeline's replacement for geofencing. It uses a **binary presence/absence approach**:
- **1.0** — species documented in coastal SW BC and plausible at the Squamish sites
- **0.01** — species not recorded in coastal SW BC (US desert, eastern NA, southeastern)

Graduated intermediate weights are not used. The NABat model is purely acoustic with no geographic component, so the only question the prior can meaningfully answer is: *does this species occur here?* Graduated weights would imply the model has geographic weighting to correct for — it does not.

The prior is applied to the raw CNN softmax batch before per-pulse filtering. The raw pre-prior scores are preserved in the Excel (`Raw 1/2/3` columns) so the prior can be changed and re-applied via `analysis_v3.py` without re-running TF inference.

**Update the prior if deployment moves to a new region, or if a species currently set to 0.01 is subsequently confirmed at the site.**

References: Khalighifar et al. (2022); Nagorsen & Brigham (1993); BC Bat Action Plan (2015).

### Peak frequency validation (`SPECIES_FC_KHZ`)

Not described in the NABat ML papers. Added as a post-CNN acoustic plausibility check using published Fc ranges (Fenton 1988; Obrist et al. 2004; Nagorsen & Brigham 1993). Pulses where the measured Fc falls outside the species' known range trigger a fallback to alt1 and alt2 before the pulse is discarded.

High Fc-rejection counts (>50 per triggered clip) indicate equipment noise, insect contamination, or a pipeline bug — not normal operation.

Per-species Fc ranges are tunable via `bat_config.py` and can be re-applied via the Excel rebuild without re-running inference.

### Raw CNN score storage

The raw (pre-prior) top-3 CNN softmax scores are stored in the Excel alongside the post-prior results (`Raw 1 Code`, `Raw 1 Confidence`, `Raw 2 Code`, `Raw 2 Confidence`, `Raw 3 Code`, `Raw 3 Confidence`). This enables full re-evaluation of classification decisions — prior, confidence threshold, Fc ranges — without re-running TF inference.

The rebuild function in `analysis_v3.py` re-applies the current `BC_SPECIES_PRIOR` from `bat_config.py` to the stored raw scores, re-ranks species, then re-applies the confidence threshold and Fc check. This is equivalent to re-running classification with the new parameters.

Files classified before this feature was added (v3.0, 2026-05-31) have empty raw score columns and fall back to re-thresholding the stored post-prior scores — less accurate for prior changes but still correct for threshold and Fc changes.

### CPU-only inference (`tf.device("/CPU:0")`)

Empirically determined on 2026-05-15: `tensorflow-metal` (Apple GPU) causes the NABat m-1 SavedModel to produce saturated outputs (e.g. IDPH=1.000, NYMA=1.000) due to floating-point precision differences from the CPU training environment.

CPU inference is correct. Enforced with `with tf.device("/CPU:0"):` in `_classify_pulses`. **Must not be removed**, even if tensorflow-metal is installed for other work.

### Legacy recording processing (`process_legacy.py`)

The main pipeline (`Bat_Analysis_v3.py`) is designed for amplitude-triggered AudioMoth recordings (short clips, ~seconds each). For archived continuous 10-minute recordings, `process_legacy.py` runs the full NABat ML classifier on each source file, groups accepted pulses into passes using `PASS_MAX_IPI_MS`, and extracts one triggered-style clip per pass (`YYYYMMDD_HHMMSSt.WAV`). Clips are written to the same import root structure as the main pipeline and classified results are written to the same Excel format.

Energy-based pre-detection (spectrogram threshold) was considered but not used — the CNN classifier is the authoritative bat detector, and running it directly on the full recording avoids the parameter overhead of a separate detection stage.

### Batched TF inference

All pulse images from a single file are batched into one `infer_fn()` call, which is substantially faster than per-pulse inference. This has no effect on model outputs — the CNN processes each image independently regardless of batch size.

### Spectral subtraction (removed)

STFT-based noise reduction was tested and removed. The STFT→subtract→ISTFT reconstruction introduced artefacts that `spectrogram_v2.process_file()` interpreted as thousands of false bat pulses, causing Fc-rejection counts to jump from ~5 (normal) to 3000+ per file. Clean audio feeds the detector better than denoised audio. No equivalent pre-processing is described in the NABat ML literature.

### Fc temperature correction (not implemented)

A speed-of-sound Fc correction was implemented and removed. The physical reasoning was that temperature alters the speed of sound (~0.17%/°C), which was assumed to shift apparent Fc.

This is incorrect for full-spectrum real-time digital recordings (AudioMoth). A bat emits at a fixed neurological frequency; the arriving pressure wave has that frequency at the microphone regardless of propagation speed (temperature changes wavelength, not temporal frequency). The correction applies to heterodyne and time-expansion detectors, not to direct-sampling FFT analysis. When applied in testing it introduced ID changes on borderline pulses without acoustic justification.

AudioMoth temperature from the ICMT header is still recorded in the Excel (`Temperature (°C)`) for environmental context but is not used in any detection or classification logic.

---

## References

- Adams, A.M. et al. (2020). *Temporal Pass Plots for bat acoustic analysis.* ResearchGate preprint.
- Fenton, M.B. (1988). *Bats.* Facts on File.
- Irvine, K.M. et al. (2024). *Vignette: Bayesian Site Occupancy Model for Bat Acoustic Data.* USGS Software Release.
- Khalighifar, A. et al. (2022). *Automated species identification of North American bats through echolocation pulse analysis and machine learning.* Journal of Applied Ecology, 59:2849–2862.
- Nagorsen, D.W. & Brigham, R.M. (1993). *Bats of British Columbia.* UBC Press.
- Obrist, M.K. et al. (2004). *Variability in echolocation call design of 26 Swiss bat species.* Mammalia.
- Parsons, S. & Szewczak, J.M. (2009). *Detecting, recording, and analyzing the vocalizations of bats.* In: *Ecological and Behavioral Methods for the Study of Bats*, 2nd ed.
- Reichert, B.E. et al. (2018). *A Guide to Processing Bat Acoustic Data for the North American Bat Monitoring Program (NABat).* USFS General Technical Report RMRS-GTR-376.
- Rodhouse, T.J. et al. (2019). *Evidence of region-wide bat population decline from long-term monitoring and Bayesian occupancy models with empirically informed priors.* Ecology and Evolution.
- Udell, B.J. et al. (2022). *Status and Trends of North American Bats: Summer Occupancy Analysis 2010–2019.* USGS Open-File Report 2022-1052.
- Udell, B.J. et al. (2024). *Using mobile acoustic monitoring and false-positive N-mixture models to estimate bat abundance and population trends.* Ecological Monographs.
