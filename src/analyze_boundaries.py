import sqlite3
from pathlib import Path
from contextlib import closing

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"

candidates = pd.read_csv(
    DATA / "visual_candidates.csv"
)

photos = pd.read_csv(
    DATA / "time_baseline.csv",
    usecols=["SourceFile", "timestamp_utc"]
)

photos["timestamp_utc"] = pd.to_datetime(
    photos["timestamp_utc"],
    utc=True,
    errors="coerce"
)

times = (
    photos.drop_duplicates("SourceFile")
    .set_index("SourceFile")["timestamp_utc"]
)

# Zeitabstand an jeder möglichen Ereignisgrenze
candidates["gap_seconds"] = (
    candidates["right_file"].map(times)
    - candidates["left_file"].map(times)
).dt.total_seconds()

# Menschliche Bewertungen einlesen
with closing(
    sqlite3.connect(DATA / "notes.sqlite3")
) as conn:

    reviews = pd.read_sql_query("""
        SELECT left_file, right_file, rating
        FROM boundary_reviews
    """, conn)

# Bewertungen mit algorithmischen Merkmalen verbinden
result = candidates.merge(
    reviews,
    on=["left_file", "right_file"],
    how="left",
    validate="one_to_one"
)

reviewed = result.dropna(subset=["rating"])

print("Bewertete Grenzen:", len(reviewed))
print("Grenzen insgesamt:", len(result))

if reviewed.empty:
    raise SystemExit("Noch keine Bewertungen gespeichert.")

print("\nBewertungen:")
print(reviewed["rating"].value_counts())

print("\nScore und Zeitabstand nach Bewertung:")

print(
    reviewed.groupby("rating")[
        ["score", "gap_seconds"]
    ].agg(["median", "min", "max"]).round(3)
)

# Score-Bereiche miteinander vergleichen
score_bins = pd.cut(
    reviewed["score"],
    bins=[
        -float("inf"),
        0.4,
        0.5,
        0.6,
        float("inf")
    ],
    right=False
)

print("\nBewertungen nach Score-Bereich:")
print(pd.crosstab(
    score_bins,
    reviewed["rating"]
))

print("\nEinzelne bewertete Kandidaten:")
print(
    reviewed[
        [
            "event_id",
            "cut_before_photo",
            "score",
            "gap_seconds",
            "rating"
        ]
    ].round(3).to_string(index=False)
)

reviewed.to_csv(
    DATA / "reviewed_boundaries.csv",
    index=False
)
