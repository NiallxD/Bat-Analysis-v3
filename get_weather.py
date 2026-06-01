import requests
import pandas as pd
import os
from io import StringIO
import time

# ---- CONFIG ----
CLIMATE_ID = "10476F0"
START_YEAR = 2006
END_YEAR = 2026
OUTPUT_DIR = "squamish_climate"
OUTPUT_FILE = "squamish_nightly_2006_2026.csv"
NIGHT_START = 20  # 8pm
NIGHT_END = 6     # 6am

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---- DOWNLOAD ----
all_months = []

for year in range(START_YEAR, END_YEAR + 1):
    for month in range(1, 13):
        url = (
            f"https://climate.weather.gc.ca/climate_data/bulk_data_e.html"
            f"?format=csv&climate_id={CLIMATE_ID}&Year={year}&Month={month}"
            f"&Day=1&timeframe=1&submit=Download+Data"
        )
        print(f"Downloading {year}-{month:02d}...")

        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()

            lines = r.content.decode("latin-1").splitlines()
            header_row = None
            for i, line in enumerate(lines):
                if "Date/Time" in line:
                    header_row = i
                    break

            if header_row is None:
                print(f"  {year}-{month:02d}: could not find header row, skipping")
                continue

            data_str = "\n".join(lines[header_row:])
            df = pd.read_csv(StringIO(data_str), encoding="latin-1")
            all_months.append(df)

        except Exception as e:
            print(f"  {year}-{month:02d}: failed - {e}")

        time.sleep(0.5)

# ---- CONCATENATE ----
print("\nConcatenating...")
combined = pd.concat(all_months, ignore_index=True)

# ---- CLEAN COLUMN NAMES ----
combined.columns = (
    combined.columns
    .str.strip()
    .str.encode("ascii", errors="ignore").str.decode("ascii")
    .str.lower()
    .str.replace(r"[^\w\s]", "", regex=True)
    .str.strip()
    .str.replace(r"\s+", "_", regex=True)
)

# ---- PARSE DATETIME ----
date_col = [c for c in combined.columns if "date" in c and "time" in c][0]
combined["datetime"] = pd.to_datetime(combined[date_col], errors="coerce")
combined = combined.dropna(subset=["datetime"])
combined["hour"] = combined["datetime"].dt.hour

# ---- FILTER TO NIGHTTIME (8pm to 6am) ----
# Night spans two calendar days so we label each row by the night it belongs to
# Hours >= 20 belong to the night starting that calendar date
# Hours < 6 belong to the night that started the previous calendar date
combined["night_date"] = combined["datetime"].dt.date
combined.loc[combined["hour"] < NIGHT_END, "night_date"] = (
    combined.loc[combined["hour"] < NIGHT_END, "datetime"] - pd.Timedelta(days=1)
).dt.date

night = combined[
    (combined["hour"] >= NIGHT_START) | (combined["hour"] < NIGHT_END)
].copy()

print(f"\nNighttime rows (8pm-6am): {len(night)} of {len(combined)} total")

# ---- MAP COLUMNS ----
col_map = {
    "temp_c":        [c for c in night.columns if "temp" in c and "dew" not in c and "flag" not in c and "chill" not in c],
    "precip_mm":     [c for c in night.columns if "precip" in c and "flag" not in c],
    "wind_spd_kmh":  [c for c in night.columns if "wind_spd" in c and "flag" not in c],
    "wind_dir":      [c for c in night.columns if "wind_dir" in c and "flag" not in c],
    "rel_hum":       [c for c in night.columns if "rel_hum" in c and "flag" not in c],
    "visibility_km": [c for c in night.columns if "visibility" in c and "flag" not in c],
}

cols_to_use = {"night_date": "night_date"}
for new_name, matches in col_map.items():
    if matches:
        cols_to_use[matches[0]] = new_name
    else:
        print(f"Warning: no column found for {new_name}")

working = night[list(cols_to_use.keys())].rename(columns=cols_to_use)

# ---- AGGREGATE BY NIGHT ----
print("Aggregating by night...")
nightly = working.groupby("night_date").agg(
    temp_mean=("temp_c",        "mean"),
    temp_max=("temp_c",         "max"),
    temp_min=("temp_c",         "min"),
    precip_total_mm=("precip_mm",    "sum"),
    wind_spd_mean=("wind_spd_kmh",   "mean"),
    wind_spd_max=("wind_spd_kmh",    "max"),
    wind_dir_mean=("wind_dir",       "mean"),
    rel_hum_mean=("rel_hum",         "mean"),
    rel_hum_max=("rel_hum",          "max"),
    visibility_mean=("visibility_km","mean"),
    visibility_min=("visibility_km", "min"),
).reset_index()

nightly["night_date"] = pd.to_datetime(nightly["night_date"])
nightly = nightly.sort_values("night_date").reset_index(drop=True)

# ---- SUMMARY ----
print(f"\nMissing values per column:")
print(nightly.isnull().sum())
print(f"\nTotal nights: {len(nightly)}")
print(f"Date range: {nightly['night_date'].min()} to {nightly['night_date'].max()}")

# ---- SAVE ----
out_path = os.path.join(OUTPUT_DIR, OUTPUT_FILE)
nightly.to_csv(out_path, index=False)
print(f"\nSaved to {out_path}")