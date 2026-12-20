import numpy as np
import pandas as pd

WINDOW = 12
MAX_CANDIDATES = 3


def visual_boundaries(vectors, window=12, max_candidates=3):
    n = len(vectors)

    if n < 2 * window:
        return []

    # Präfixsummen für effiziente Fensterberechnung
    prefix = np.vstack([
        np.zeros((1, vectors.shape[1])),
        np.cumsum(vectors, axis=0, dtype=np.float64)
    ])

    cuts = np.arange(window, n - window + 1)

    # Summe der Embeddings links und rechts
    left = prefix[cuts] - prefix[cuts - window]
    right = prefix[cuts + window] - prefix[cuts]

    # Kosinusdistanz der beiden Fenster
    norms = (
        np.linalg.norm(left, axis=1)
        * np.linalg.norm(right, axis=1)
    )

    scores = np.full(len(cuts), -np.inf)
    valid = norms > 1e-12

    scores[valid] = 1 - np.clip(
        np.sum(left[valid] * right[valid], axis=1)
        / norms[valid],
        -1, 1
    )

    # Stärkste Kandidaten auswählen
    chosen = []

    for i in np.argsort(-scores, kind="stable"):

        if not np.isfinite(scores[i]):
            continue

        cut = int(cuts[i])

        # Nicht mehrere fast identische Grenzen wählen
        if all(
            abs(cut - previous) >= 2 * window
            for previous, _ in chosen
        ):
            chosen.append((cut, float(scores[i])))

        if len(chosen) == max_candidates:
            break

    return chosen


def main():
    df = pd.read_csv(
        "data/time_baseline.csv",
        dtype={"event_id": "Int64"}
    )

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
    skipped = 0

    for event_id, group in df.groupby("event_id"):
        photo_paths = group["SourceFile"].tolist()

        if len(photo_paths) < 2 * WINDOW:
            continue

        if any(path not in index for path in photo_paths):
            skipped += 1
            continue

        vectors = V[
            [index[path] for path in photo_paths]
        ]

        boundaries = visual_boundaries(
            vectors,
            WINDOW,
            MAX_CANDIDATES
        )

        for cut, score in boundaries:
            candidates.append({
                "event_id": int(event_id),
                "cut_before_photo": cut + 1,
                "left_file": photo_paths[cut - 1],
                "right_file": photo_paths[cut],
                "score": score
            })

    results = pd.DataFrame(
        candidates,
        columns=[
            "event_id",
            "cut_before_photo",
            "left_file",
            "right_file",
            "score"
        ]
    ).sort_values("score", ascending=False)

    results.to_csv(
        "data/visual_candidates.csv",
        index=False
    )

    print("Mögliche Ereignisgrenzen:", len(results))
    print("Betroffene Ereignisse:", results["event_id"].nunique())
    print("Übersprungene Gruppen:", skipped)

    print("\nDie 15 stärksten Szenenwechsel:")

    print(
        results[
            ["event_id", "cut_before_photo", "score"]
        ].head(15).to_string(index=False)
    )


if __name__ == "__main__":
    main()
