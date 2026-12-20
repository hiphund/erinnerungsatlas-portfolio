"""Read-only GPS benchmark. Place in src/ next to geo_atlas.py."""
from pathlib import Path

import numpy as np
import pandas as pd

from geo_atlas import (
    GPS, OBSERVED, ESTIMATED, UNKNOWN, observed_coordinates,
    reconstruct_locations, haversine_m,
)

DATA = Path(__file__).resolve().parents[1] / 'data'
MAX_SECONDS = 120
MIN_SIMILARITY = 0.90
SIMILARITY_MARGIN = 0.02
CONFLICT_RADIUS_M = 100
METHODS = ('A Interpolation', 'B + Zeitnachbar', 'C + Bildnachbar')


def load_vectors(photos, path):
    """Align existing embeddings by filename, not by CSV row order."""
    with np.load(path, allow_pickle=False) as archive:
        names = archive['paths'].astype(str)
        vectors = np.asarray(archive['embeddings'], dtype=np.float32)
    if vectors.ndim != 2 or len(vectors) != len(names):
        raise ValueError('Ungueltige Embedding-Datei.')
    if len(set(names)) != len(names):
        raise ValueError('Doppelte Dateipfade in Embeddings.')
    norms = np.linalg.norm(vectors, axis=1)
    valid = np.isfinite(vectors).all(axis=1) & np.isfinite(norms) & (norms > 0)
    vectors[valid] /= norms[valid, None]
    vectors[~valid] = 0
    lookup = {name: i for i, name in enumerate(names)}
    indices = np.array([lookup.get(str(p), -1) for p in photos['SourceFile']])
    out = np.zeros((len(photos), vectors.shape[1]), dtype=np.float32)
    found = indices >= 0
    out[found] = vectors[indices[found]]
    return out


def utc_times(photos):
    return pd.to_datetime(photos['timestamp_utc'], format='mixed',
                          utc=True, errors='coerce')


def reconstruct_methods(photos, vectors):
    photos = photos.reset_index(drop=True)
    if len(photos) != len(vectors):
        raise ValueError('Embeddings und Fotos stimmen nicht ueberein.')
    base = reconstruct_locations(photos)
    nearest, visual = base.copy(), base.copy()
    lat, lon, observed = observed_coordinates(photos)
    times = utc_times(photos)
    good_time = times.notna().to_numpy()
    anchor = np.flatnonzero(observed & good_time)
    if not len(anchor):
        return dict(zip(METHODS, (base, nearest, visual)))
    seconds = (times - times[good_time].min()).dt.total_seconds().to_numpy()
    has_vector = np.linalg.norm(vectors, axis=1) > 0

    def compatible(chosen, others):
        d = haversine_m(lat[chosen], lon[chosen], lat[others], lon[others])
        return bool(np.all(d <= CONFLICT_RADIUS_M))

    def write(result, i, j):
        result.loc[i, ['geo_lat', 'geo_lon', 'geo_source']] = [
            lat[j], lon[j], ESTIMATED]

    # Both variants keep existing interpolation results unchanged.
    # Only original EXIF positions are allowed as references.
    targets = np.flatnonzero(base['geo_source'].eq(UNKNOWN).to_numpy() & good_time)
    for i in targets:
        diffs = np.abs(seconds[anchor] - seconds[i])
        pool = anchor[diffs <= MAX_SECONDS]
        if not len(pool):
            continue
        delta = np.abs(seconds[pool] - seconds[i])
        # B: nearest timestamp. Reject tied anchors if spatially conflicting.
        tied = pool[delta == delta.min()]
        j = int(tied[0])
        if compatible(j, tied):
            write(nearest, i, j)

        # C: highest cosine similarity in exactly the same time window.
        if not has_vector[i]:
            continue
        candidates = pool[has_vector[pool]]
        if not len(candidates):
            continue
        sim = vectors[candidates] @ vectors[i]
        # Deterministic tie break: closer in time, then row index.
        order = np.lexsort((candidates, np.abs(seconds[candidates]-seconds[i]), -sim))
        j = int(candidates[order[0]])
        best = float(sim[order[0]])
        if best < MIN_SIMILARITY:
            continue
        similar = candidates[sim >= max(MIN_SIMILARITY, best - SIMILARITY_MARGIN)]
        # Reject visually ambiguous locations and conflicting same-time GPS.
        same_stamp = pool[seconds[pool] == seconds[j]]
        exact = pool[seconds[pool] == seconds[i]]
        if compatible(j, np.unique(np.concatenate([similar, same_stamp, exact]))):
            write(visual, i, j)
    return dict(zip(METHODS, (base, nearest, visual)))


def holdout_mask(photos, by_block=False, seed=42):
    """Same fixed masks as diagnose_gps.py, grouped by timestamp or block."""
    _, _, observed = observed_coordinates(photos)
    times = utc_times(photos)
    eligible = observed & times.notna().to_numpy()
    labels = times.dt.floor('10min') if by_block else times
    choices = sorted(labels[eligible].unique())
    if len(choices) < 2:
        return np.zeros(len(photos), dtype=bool)
    n = min(len(choices)-1, max(1, int(np.ceil(.2 * len(choices)))))
    indices = np.random.default_rng(seed).choice(len(choices), n, replace=False)
    return eligible & labels.isin([choices[i] for i in indices]).to_numpy()


def evaluate(photos, vectors, mask):
    lat, lon, _ = observed_coordinates(photos)
    hidden = photos.copy().reset_index(drop=True)
    for col in GPS:
        hidden[col] = pd.to_numeric(hidden[col], errors='coerce').astype(float)
        hidden.loc[mask, col] = np.nan
    results = reconstruct_methods(hidden, vectors)
    rows = []
    n = int(mask.sum())
    for name, result in results.items():
        pred = mask & result['geo_source'].eq(ESTIMATED).to_numpy()
        err = haversine_m(lat[pred], lon[pred],
                          result.loc[pred, 'geo_lat'].to_numpy(),
                          result.loc[pred, 'geo_lon'].to_numpy())
        m = int(pred.sum())
        rows.append({'Methode': name, 'Testpunkte': n, 'Geschaetzt': m,
                     'Abdeckung_%': 100*m/n if n else np.nan,
                     'Median_m': np.median(err) if m else np.nan,
                     'P90_m': np.quantile(err, .9) if m else np.nan,
                     'Bis_50m_%_aller': 100*np.count_nonzero(err <= 50)/n if n else np.nan})
    return pd.DataFrame(rows)


def main():
    photos = pd.read_csv(DATA / 'time_baseline.csv').reset_index(drop=True)
    vectors = load_vectors(photos, DATA / 'embeddings.npz')
    print('Fotos:', len(photos))
    print('Fotos mit gueltigen Embeddings:', int((np.linalg.norm(vectors, axis=1)>0).sum()))
    print(f'Nachbarfenster: {MAX_SECONDS}s; CLIP-Schwelle: {MIN_SIMILARITY:.2f}')
    print('A: bisherige Interpolation (10 min / 500 m).')
    print('B/C: Alternative nur dort, wo A keine Schaetzung liefert.')
    print('\nTatsaechliche Abdeckung')
    rows = []
    for name, result in reconstruct_methods(photos, vectors).items():
        obs = int(result['geo_source'].eq(OBSERVED).sum())
        est = int(result['geo_source'].eq(ESTIMATED).sum())
        rows.append({'Methode': name, 'EXIF': obs, 'Geschaetzt': est,
                     'Unbekannt': len(result)-obs-est,
                     'Abdeckung_%': 100*(obs+est)/len(result)})
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f'{x:.1f}'))
    for title, block in [('Test A: einzelne GPS-Zeitpunkte', False),
                         ('Test B: ganze 10-Minuten-Bloecke', True)]:
        mask = holdout_mask(photos, by_block=block)
        print('\n'+title)
        print(evaluate(photos, vectors, mask).to_string(index=False,
              float_format=lambda x: f'{x:.1f}', na_rep='--'))
    print('\nBis_50m_%_aller: Anteil aller Testpunkte, die geschaetzt wurden')
    print('und deren Fehler gegenueber dem EXIF-GPS hoechstens 50 m betrug.')
    print('Median/P90 nur fuer geschaetzte Testpunkte; keine Validierung der zweiten Kamera.')
    print('Keine Dateien oder Datenbankeintraege veraendert.')


if __name__ == '__main__':
    main()
