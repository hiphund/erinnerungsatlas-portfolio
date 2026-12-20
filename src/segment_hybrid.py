import numpy as np
import pandas as pd

MIN_TIME_GAP = 7 * 60  # Sekunden
WINDOW = 12

df = pd.read_csv(
    "data/time_baseline.csv",
    dtype={"event_id": "Int64"}
)

df["timestamp_utc"] = pd.to_datetime(
    df["timestamp_utc"],
    utc=True,
    errors="coerce"
)

visual = pd.read_csv("data/visual_candidates.csv")

visual_pairs = {
    (row.left_file, row.right_file): row.score
    for row in visual.itertuples()
}

with np.load(
    "data/embeddings.npz",
    allow_pickle=False
) as data:
    V = data["embeddings"]
    paths = data["paths"]

index = {
    str(path): i
    for i, path in enumerate(paths)
}

candidates = []

for event_id, group in df.groupby("event_id"):

    photo_paths = group["SourceFile"].tolist()

    gaps = (
        group["timestamp_utc"]
        .diff()
        .dt.total_seconds()
        .to_numpy()
    )

    for cut in range(1, len(group)):

        pair = (
            photo_paths[cut - 1],
            photo_paths[cut]
        )

        gap = float(gaps[cut])

        by_time = gap >= MIN_TIME_GAP
        by_visual = pair in visual_pairs

        if not (by_time or by_visual):
            continue

        # Fenster an Ereignisrändern verkleinern
        w = min(WINDOW, cut, len(group) - cut)

        score = visual_pairs.get(pair, np.nan)

        # Visuellen Score für neue Zeitkandidaten
        # zusätzlich berechnen
        if not by_visual:

            relevant = photo_paths[cut-w:cut+w]

            if all(p in index for p in relevant):

                vectors = V[
                    [index[p] for p in relevant]
                ]

                left = vectors[:w].mean(axis=0)
                right = vectors[w:].mean(axis=0)

                denom = (
                    np.linalg.norm(left)
                    * np.linalg.norm(right)
                )

                if denom > 1e-12:
                    score = float(
                        1 - np.clip(
                            left @ right / denom,
                            -1, 1
                        )
                    )

        if by_time and by_visual:
            source = "Zeit + Bild"
        elif by_time:
            source = "Zeit"
        else:
            source = "Bild"

        candidates.append({
            "event_id": int(event_id),
            "cut_before_photo": cut + 1,
            "left_file": pair[0],
            "right_file": pair[1],
            "score": score,
            "gap_seconds": gap,
            "window_size": w,
            "source": source,
            "by_time": by_time,
            "rank": gap if by_time else score
        })

result = pd.DataFrame(candidates, columns=[
    "event_id", "cut_before_photo", "left_file", "right_file", "score",
    "gap_seconds", "window_size", "source", "by_time", "rank"
])

# Zeitliche Kandidaten zuerst,
# danach rein visuelle Kandidaten
result = result.sort_values(
    ["by_time", "rank"],
    ascending=False
)

result.to_csv(
    "data/hybrid_candidates.csv",
    index=False
)

print("Kandidaten insgesamt:", len(result))

print("\nKandidaten nach Methode:")
print(result["source"].value_counts())

print("\nBetroffene Ereignisse:")
print(result["event_id"].nunique())

print("\nErste 20 Kandidaten:")
print(result[
    [
        "event_id",
        "cut_before_photo",
        "score",
        "gap_seconds",
        "source"
    ]
].head(20).round(3).to_string(index=False))
