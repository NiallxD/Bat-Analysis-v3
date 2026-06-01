import pandas as pd

# ---- CONFIG ----
INPUT_FILE = "squamish_climate/squamish_nightly_2006_2026.csv"

# ---- LOAD ----
df = pd.read_csv(INPUT_FILE, parse_dates=["night_date"])

print(f"Loaded {len(df)} nights")
print(f"Date range: {df['night_date'].min()} to {df['night_date'].max()}\n")

# ---- CALCULATE TABLE VALUES ----
summary = {
    "Temperature": {
        "Low":  round(df["temp_min"].mean(), 2),
        "High": round(df["temp_max"].mean(), 2),
        "Mean": round(df["temp_mean"].mean(), 2),
    },
    "Wind": {
        "Low":  "N/A",
        "High": round(df["wind_spd_max"].mean(), 2),
        "Mean": round(df["wind_spd_mean"].mean(), 2),
    },
    "Precipitation": {
        "Low":  "N/A",
        "High": "N/A",
        "Mean": round(df["precip_total_mm"].mean(), 2),
    },
}

# ---- PRINT TABLE ----
table = pd.DataFrame(summary).T.reset_index()
table.columns = ["Variable", "Low", "High", "Mean"]

print(table.to_string(index=False))

CALM_THRESHOLD_KMH = 3.6  # 1 m/s

calm_wind = (df["wind_spd_mean"] < CALM_THRESHOLD_KMH).sum()
zero_rain = (df["precip_total_mm"] == 0).sum()
total_nights = len(df)

print(f"\nCalm wind nights (<1 m/s): {calm_wind} of {total_nights} ({round(calm_wind/total_nights*100, 1)}%)")
print(f"Zero rain nights: {zero_rain} of {total_nights} ({round(zero_rain/total_nights*100, 1)}%)")