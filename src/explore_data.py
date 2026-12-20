import pandas as pd
import json

with open("data/exif.json", encoding="utf-8") as file:
    df = pd.DataFrame(json.load(file))
print("Anzahl Bilder:", len(df))

print("\nDateiformate:")
print(df["FileType"].value_counts())

# Verfügbarkeit der Metadaten
print("\nVerfügbarkeit der Metadaten:")

columns = [
    "DateTimeOriginal",
    "OffsetTimeOriginal",
    "GPSLatitude",
    "GPSLongitude",
    "Make",
    "Model",
]

for column in columns:
    count = df[column].notna().sum() if column in df else 0
    print(f"{column}: {count}/{len(df)}")

# Verwendete Kameras
if "Model" in df:
    print("\nKameramodelle:")
    print(df["Model"].value_counts(dropna=False))

# Aufnahmezeitpunkte
if "DateTimeOriginal" in df:
    timestamps = pd.to_datetime(
        df["DateTimeOriginal"],
        format="%Y:%m:%d %H:%M:%S",
        errors="coerce",
    )

    timestamps = timestamps.dropna().sort_values()

    print("\nGültige Zeitstempel:", len(timestamps))
    print("Anzahl Tage mit Fotos:", timestamps.dt.date.nunique())

    # Zeitabstände in Minuten
    gaps = timestamps.diff().dt.total_seconds() / 60

    print("\nZeitabstände in Minuten:")
    print(gaps.describe(
        percentiles=[0.5, 0.9, 0.95, 0.99]
    ))

    print("\nZeitlücken:")
    for threshold in [5, 15, 30, 60]:
        count = (gaps > threshold).sum()
        print(f"Über {threshold} Minuten: {count}")

print("\nGPS-Daten nach Kameramodell:")

df["has_gps"] = (
    df["GPSLatitude"].notna()
    & df["GPSLongitude"].notna()
)

print(
    df.groupby("Model", dropna=False)["has_gps"]
    .agg(Fotos="size", Mit_GPS="sum")
)

print("\nZeitzonenoffsets:")
print(df["OffsetTimeOriginal"].value_counts(dropna=False))
