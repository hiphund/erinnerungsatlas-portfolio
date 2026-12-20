import math
import pandas as pd

MAX_GPS_GAP = 15       # Minuten
MIN_DISTANCE = 1.0     # Kilometer


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(
        math.radians,
        [lat1, lon1, lat2, lon2]
    )

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1)
        * math.cos(lat2)
        * math.sin(dlon / 2) ** 2
    )

    return 6371 * 2 * math.asin(
        math.sqrt(min(1.0, a))
    )


# Ursprüngliche Zeitgruppierung laden
df = pd.read_csv(
    "data/time_baseline.csv",
    dtype={"event_id": "Int64"}
)

df["timestamp_utc"] = pd.to_datetime(
    df["timestamp_utc"],
    utc=True,
    errors="coerce"
)

df = (
    df.dropna(subset=["timestamp_utc", "event_id"])
    .sort_values(["timestamp_utc", "SourceFile"])
    .reset_index(drop=True)
)

df["gap_minutes"] = (
    df["timestamp_utc"].diff().dt.total_seconds() / 60
)

df["position"] = (
    df.groupby("event_id").cumcount() + 1
)

# GPS-Ankerpunkte bestimmen
lat = pd.to_numeric(df["GPSLatitude"], errors="coerce")
lon = pd.to_numeric(df["GPSLongitude"], errors="coerce")

has_gps = (
    lat.between(-90, 90)
    & lon.between(-180, 180)
)

anchors = df.index[has_gps]

print("GPS-Ankerpunkte:", len(anchors))

candidates = []

# Aufeinanderfolgende GPS-Anker vergleichen
for left, right in zip(anchors, anchors[1:]):

    first = df.loc[left]
    second = df.loc[right]

    # Bereits getrennte Ereignisse überspringen
    if first["event_id"] != second["event_id"]:
        continue

    elapsed = (
        second["timestamp_utc"]
        - first["timestamp_utc"]
    ).total_seconds() / 60

    if not 0 < elapsed <= MAX_GPS_GAP:
        continue

    distance = haversine(
        lat.loc[left],
        lon.loc[left],
        lat.loc[right],
        lon.loc[right]
    )

    if distance < MIN_DISTANCE:
        continue

    # Größte Fotopause zwischen den Ankern
    boundary = df.loc[
        left + 1:right, "gap_minutes"
    ].idxmax()

    candidates.append({
        "event_id": int(first["event_id"]),
        "split_before_photo": int(
            df.loc[boundary, "position"]
        ),
        "distance_km": round(distance, 2),
        "anchor_gap_min": round(elapsed, 2),
        "photo_gap_min": round(
            df.loc[boundary, "gap_minutes"], 2
        ),
        "cut_before_file": df.loc[
            boundary, "SourceFile"
        ]
    })

columns = [
    "event_id",
    "split_before_photo",
    "distance_km",
    "anchor_gap_min",
    "photo_gap_min",
    "cut_before_file"
]

results = pd.DataFrame(candidates, columns=columns)

results.to_csv(
    "data/gps_candidates.csv",
    index=False
)

print("\nMögliche zusätzliche Ereignisgrenzen:",
      len(results))

print("Betroffene Ereignisse:",
      results["event_id"].nunique())

if not results.empty:
    print(
        results.drop(columns="cut_before_file")
        .to_string(index=False)
    )
