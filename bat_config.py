"""
All configuration constants and species data tables for the bat analysis pipeline.
Edit this file to tune detection thresholds, parallelism, or output settings.
See DECISIONS.md for rationale and citations behind each value.
"""

import os           # standard library: read environment variables
from pathlib import Path  # object-oriented file paths

# ── NABat ML repo path ────────────────────────────────────────────────────────
NABAT_ML_PATH = os.environ.get(          # check NABAT_ML_PATH env var first so it can be overridden at runtime
    "NABAT_ML_PATH",
    str(Path(__file__).parent / "nabat-ml"),  # default: inside project folder
)
NABAT_MODEL_PATH   = str(Path(NABAT_ML_PATH) / "prediction" / "tf-models" / "m-1-fixed")              # TensorFlow SavedModel directory
NABAT_HISTORY_PATH = str(Path(NABAT_ML_PATH) / "prediction" / "tf-models" / "training_history_m-1.p") # pickle file that stores the 31-class name list
NABAT_CHUNK_S      = 40        # NABat spectrogram caps at 45s; process in 40s chunks
ACCEPTED_SR        = {192_000, 250_000, 256_000}   # supported AudioMoth sample rates (Hz)

# ── Detection thresholds ──────────────────────────────────────────────────────
CONFIDENCE_THRESH       = 0.95   # minimum CNN confidence to report a pulse — deliberately high to reduce false positives
DETECTION_BAND_LOW_KHZ  = 20.0  # reject pulses below this frequency (kHz) — filters bird calls and low-frequency noise
DETECTION_BAND_HIGH_KHZ = 80.0  # reject pulses above this frequency (kHz)

# ── Pass grouping ─────────────────────────────────────────────────────────────
PASS_MAX_IPI_MS = 1000.0  # between-pulse gap threshold (ms); gaps longer than this start a new pass — see DECISIONS.md
PASS_MIN_PULSES = 2       # minimum pulses required to form a pass; single isolated pulses are excluded as noise

# ── Parallelism ───────────────────────────────────────────────────────────────
# N_FILE_WORKERS  : WAV files classified simultaneously (ProcessPoolExecutor).
#                   Memory cost ~400 MB per worker because each loads its own TF model.
# N_OUTPUT_WORKERS: heterodyne/sheet/clip building — thread pool, overlaps
#                   with classification in the main process.
N_FILE_WORKERS   = 8    # number of worker processes for WAV classification (reduce if RAM is tight)
N_OUTPUT_WORKERS = 6    # number of threads for writing heterodyne WAV, spectrograms, and clip files

# ── Heterodyne output settings ────────────────────────────────────────────────
HETERODYNE_REF_HZ = 50_000    # reference oscillator frequency (Hz); 45 kHz suits Myotis, 25 kHz suits big brown bats
HETERODYNE_OUT_SR = 44_100    # output sample rate for the audible heterodyne WAV (standard CD quality)
CALL_PAD_MS       = 80        # extra padding (ms) added before and after each detected pass in clips
PASS_SILENCE_MS   = 600       # silent gap (ms) stitched between consecutive passes in the stitched heterodyne WAV


# ── Species tables ────────────────────────────────────────────────────────────

# Maps 4-letter NABat species code → (common name, scientific name)
# These codes are used throughout the pipeline as compact identifiers.
SPECIES_INFO: dict[str, tuple[str, str]] = {
    "ANPA": ("Pallid bat",                  "Antrozous pallidus"),
    "COTO": ("Townsend's big-eared bat",    "Corynorhinus townsendii"),
    "EPFU": ("Big brown bat",               "Eptesicus fuscus"),
    "EUMA": ("Spotted bat",                 "Euderma maculatum"),
    "EUPE": ("Western mastiff bat",         "Eumops perotis"),
    "IDPH": ("Allen's big-eared bat",       "Idionycteris phyllotis"),
    "LABL": ("Western red bat",             "Lasiurus blossevillii"),
    "LABO": ("Eastern red bat",             "Lasiurus borealis"),
    "LACI": ("Hoary bat",                   "Lasiurus cinereus"),
    "LAIN": ("Northern yellow bat",         "Lasiurus intermedius"),
    "LANO": ("Silver-haired bat",           "Lasionycteris noctivagans"),
    "LASE": ("Seminole bat",                "Lasiurus seminolus"),
    "MYAU": ("Southwestern myotis",         "Myotis auriculus"),
    "MYCA": ("California myotis",           "Myotis californicus"),
    "MYCI": ("Western small-footed myotis", "Myotis ciliolabrum"),
    "MYEV": ("Long-eared myotis",           "Myotis evotis"),
    "MYGR": ("Gray bat",                    "Myotis grisescens"),
    "MYLE": ("Eastern small-footed myotis", "Myotis leibii"),
    "MYLU": ("Little brown bat",            "Myotis lucifugus"),
    "MYSE": ("Northern long-eared bat",     "Myotis septentrionalis"),
    "MYSO": ("Indiana bat",                 "Myotis sodalis"),
    "MYTH": ("Fringed bat",                 "Myotis thysanodes"),
    "MYVE": ("Cave myotis",                 "Myotis velifer"),
    "MYVO": ("Long-legged myotis",          "Myotis volans"),
    "MYYU": ("Yuma myotis",                 "Myotis yumanensis"),
    "NOISE": ("",                           ""),   # special class meaning the CNN thinks this is not a bat call
    "NYHU": ("Evening bat",                 "Nycticeius humeralis"),
    "NYMA": ("Big free-tailed bat",         "Nyctinomops macrotis"),
    "PAHE": ("Canyon bat",                  "Parastrellus hesperus"),
    "PESU": ("Tri-colored bat",             "Perimyotis subflavus"),
    "TABR": ("Mexican free-tailed bat",     "Tadarida brasiliensis"),
}

# ── BC species prior ──────────────────────────────────────────────────────────
# Binary exclusion filter for species known NOT to occur at Squamish / coastal SW BC.
#
# Rationale for binary (1.0 / 0.01) approach:
#   The NABat ML model is a purely acoustic CNN — it has no geographic information
#   baked into the weights. Geographic filtering in the NABat framework is applied
#   post-inference via a separate geofencing step (Khalighifar et al. 2022) that
#   this pipeline does not implement. Without geofencing, the CNN will occasionally
#   assign high confidence to species that are acoustically similar but geographically
#   impossible at this site (e.g. TABR, ANPA).
#
#   This prior IS the geofencing step, implemented as a binary presence/absence
#   filter based on documented occurrence in coastal SW BC. Graduated intermediate
#   weights (0.30, 0.70 etc.) are not used because the model has no geographic
#   weighting to correct for — a species either occurs here or it doesn't.
#   1.0 = known or plausible at this site; 0.01 = not recorded in coastal SW BC.
#
# Site context: Skwelwil'em Squamish Estuary WMA, coastal SW BC.
# References: Khalighifar et al. (2022) J. Applied Ecology 59:2849–2862;
#             Nagorsen & Brigham (1993) Bats of British Columbia;
#             BC Bat Action Plan (2015).
#
# ── Coastal SW BC species (1.0) ──────────────────────────────────────────────
BC_SPECIES_PRIOR: dict[str, float] = {
    "MYLU": 1.00,   # Little brown myotis — most common bat in BC
    "MYYU": 1.00,   # Yuma myotis — common, especially near water
    "MYCA": 1.00,   # California myotis — common coastal BC
    "MYEV": 1.00,   # Long-eared myotis — present, forest edge
    "MYVO": 1.00,   # Long-legged myotis — present coastal BC
    "MYTH": 1.00,   # Fringed myotis — documented BC, possible at site
    "EPFU": 1.00,   # Big brown bat — common
    "LACI": 1.00,   # Hoary bat — common migratory, passes through summer
    "LANO": 1.00,   # Silver-haired bat — common migratory
    "COTO": 1.00,   # Townsend's big-eared bat — confirmed at site
    

# ── Not recorded in coastal SW BC (0.01) ─────────────────────────────────────
# These species are US desert, eastern NA, or southeastern — a CNN hit is a false ID.
    "MYCI": 0.01,   # Western small-footed myotis — present coastal BC
    "LABL": 0.01,   # Western red bat — occasional vagrant to coastal BC
    "MYSE": 0.01,   # Northern long-eared myotis — eastern/boreal, not SW BC
    "PAHE": 0.01,   # Canyon bat — southern BC interior only, not coastal
    "EUMA": 0.01,   # Spotted bat — southern BC interior only
    "PESU": 0.01,   # Tri-colored bat — eastern NA, absent BC
    "MYAU": 0.01,   # Southwestern myotis — US desert southwest
    "LABO": 0.01,   # Eastern red bat — eastern NA
    "LAIN": 0.01,   # Northern yellow bat — southeastern US
    "LASE": 0.01,   # Seminole bat — southeastern US
    "ANPA": 0.01,   # Pallid bat — US desert, not BC
    "TABR": 0.01,   # Mexican free-tailed bat — US/Mexico
    "EUPE": 0.01,   # Western mastiff bat — California/southwest US
    "MYGR": 0.01,   # Gray bat — eastern US
    "MYLE": 0.01,   # Eastern small-footed myotis — eastern NA
    "MYSO": 0.01,   # Indiana bat — eastern US
    "MYVE": 0.01,   # Cave myotis — US desert southwest
    "NYHU": 0.01,   # Evening bat — eastern/southeastern US
    "NYMA": 0.01,   # Big free-tailed bat — US desert southwest
    "IDPH": 0.01,   # Allen's big-eared bat — US desert southwest

    "NOISE": 1.00,  # keep NOISE at full weight — model uncertainty, not a species
}
_PRIOR_DEFAULT = 0.01   # any species not listed above is treated as absent

# ── Species Fc (characteristic frequency) validation ranges (kHz) ─────────────
# Fc is the peak frequency of the call — a physical property of the bat's echolocation.
# After CNN classification, we check that the measured peak frequency falls within the
# species' known Fc range. Mismatches indicate a likely mis-ID.
# Ranges from: Fenton (1992), Obrist et al. (2004), Nagorsen & Brigham (1993).
#   Fenton, M.B. (1992). Bats. Facts on File / Checkmark Books. New York.
#   NOTE: the original code cited Fenton (1988). That year refers to a paper on
#   European/African bat echolocation and is not the intended source for North
#   American Fc values. Fenton (1992) — the "Bats" book — is the likely intended
#   reference. Verify against your actual copy before treating these ranges as
#   authoritative; if a different Fenton work was used, update accordingly.
# Deliberately wide to account for temperature variation (~0.17%/°C shift), clutter, and recording conditions.
SPECIES_FC_KHZ: dict[str, tuple[float, float]] = {
    "MYLU": (32.0, 58.0),   # Little brown myotis — mid-frequency Myotis
    "MYYU": (32.0, 58.0),   # Yuma myotis — acoustically nearly identical to MYLU
    "MYCA": (48.0, 80.0),   # California myotis — higher frequency
    "MYCI": (48.0, 78.0),   # Western small-footed myotis — similar to MYCA
    "MYEV": (22.0, 48.0),   # Long-eared myotis — lower frequency
    "MYVO": (32.0, 58.0),   # Long-legged myotis
    "MYTH": (20.0, 40.0),   # Fringed myotis — lower frequency
    "MYSE": (42.0, 65.0),   # Northern long-eared myotis
    "MYAU": (45.0, 70.0),   # Southwestern myotis
    "MYLE": (48.0, 70.0),   # Eastern small-footed myotis
    "MYGR": (40.0, 60.0),   # Gray bat
    "MYSO": (38.0, 58.0),   # Indiana bat
    "MYVE": (38.0, 58.0),   # Cave myotis
    "EPFU": (18.0, 35.0),   # Big brown bat — low-frequency, loud calls
    "LACI": (18.0, 32.0),   # Hoary bat — lowest frequency Lasiurus
    "LANO": (20.0, 38.0),   # Silver-haired bat
    "LABL": (32.0, 52.0),   # Western red bat
    "LABO": (32.0, 52.0),   # Eastern red bat
    "LAIN": (20.0, 35.0),   # Northern yellow bat
    "LASE": (38.0, 55.0),   # Seminole bat
    "COTO": (30.0, 55.0),   # Townsend's big-eared bat
    "PAHE": (50.0, 78.0),   # Canyon bat — high frequency
    "ANPA": (22.0, 38.0),   # Pallid bat — low-frequency gleaner
    "TABR": (20.0, 35.0),   # Mexican free-tailed bat
    "EUMA": ( 8.0, 18.0),   # Spotted bat — very low frequency, audible to humans
    "EUPE": (16.0, 30.0),   # Western mastiff bat — lowest of all
    "NYHU": (35.0, 55.0),   # Evening bat
    "NYMA": (14.0, 24.0),   # Big free-tailed bat
    "IDPH": (22.0, 38.0),   # Allen's big-eared bat
    "PESU": (42.0, 62.0),   # Tri-colored bat
}

# ── Recorder metadata (for iNat sidecar) ─────────────────────────────────────
AUDIOMOTH_GAIN = "medium"   # AudioMoth gain setting — not stored in the WAV header, set manually here

# ── Survey site info (for iNat sidecar) ──────────────────────────────────────
# Keys are short IDs shown in the startup menu when generating iNaturalist exports.
# Add a new entry here whenever a new deployment site is added.
SITE_INFO: dict[str, dict] = {
    "loc1": {
        "name":        "Skwelwil'em Squamish Estuary WMA — Location 1 (Marsh/Bat Hotel)",
        "folder":      "Site 1 - Spit Road",   # must match the folder name under Outputs/
        "location":    "Open water/marsh interface, Large river, tidal, reed/sedge margin, open sky. Squamish, BC, Canada. ~49.70°N, 123.16°W",
        "habitat":     "Open water/marsh interface — high insect emergence expected. Passive monitoring, stationary AudioMoth deployment.",
        "lat":         49.69624,
        "lon":        -123.18059,
    },
    "loc2": {
        "name":        "Skwelwil'em Squamish Estuary WMA — Location 2 (Forest Edge)",
        "folder":      "Site 2 - Cattermole Creek",
        "location":    "Riparian forest edge, linear infrastructure, standing waterbody, mixed conifer/deciduous understorey. Squamish, BC, Canada. ~49.71°N, 123.17°W",
        "habitat":     "Riparian forest edge — commuting corridor between roost and foraging area. Passive monitoring, stationary AudioMoth deployment.",
        "lat":         49.70344,
        "lon":        -123.16135,
    },
}

# ── Cryptic species pair notes (for iNat sidecar) ────────────────────────────
# If a pass's top alternative (alt1 or alt2) is the paired species most of the time,
# this note is appended to the sidecar to flag the acoustic ambiguity to iNat reviewers.
# frozenset keys are unordered, so {MYYU, MYLU} matches both orderings.
CRYPTIC_PAIR_NOTES: dict[frozenset, str] = {
    frozenset({"MYYU", "MYLU"}): (
        "Note: MYYU and MYLU are acoustically very similar in BC. "
        "Genetic or morphological confirmation required to distinguish these species with certainty."
    ),
    frozenset({"MYCA", "MYCI"}): (
        "Note: MYCA and MYCI are acoustically near-identical and routinely confused in BC. "
        "Even expert reviewers may not be able to separate these from acoustics alone."
    ),
}

# ── Spectrogram colours ───────────────────────────────────────────────────────
# Maps species code → hex colour string used in spectrogram sheets and activity charts.
# Each species gets a distinct colour so passes can be told apart visually at a glance.
SPECIES_COLOURS: dict[str, str] = {
    "MYYU": "#e6194b",  # red
    "MYLU": "#3cb44b",  # green
    "MYCA": "#ffe119",  # yellow
    "MYCI": "#4363d8",  # blue
    "MYVO": "#f58231",  # orange
    "MYEV": "#911eb4",  # purple
    "MYTH": "#42d4f4",  # cyan
    "MYSE": "#f032e6",  # magenta
    "MYAU": "#bfef45",  # lime
    "LACI": "#ff7bac",  # pink
    "LANO": "#469990",  # teal
    "LABL": "#9A6324",  # brown
    "LABO": "#800000",  # maroon
    "EPFU": "#aaffc3",  # mint
    "COTO": "#000075",  # navy
    "PAHE": "#808000",  # olive
    "ANPA": "#ffd8b1",  # apricot
    "TABR": "#dcbeff",  # lavender
    "EUMA": "#a9a9a9",  # grey
    "EUPE": "#fffac8",  # cream
}