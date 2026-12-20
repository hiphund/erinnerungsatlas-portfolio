"""Read-only GPS coverage and two holdout tests for the Erinnerungsatlas.
Place this file in src/, next to the existing geo_atlas.py.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from geo_atlas import (
    GPS, OBSERVED, ESTIMATED, UNKNOWN, observed_coordinates,
    reconstruct_locations, blocked_holdout, haversine_m,
)

DATA = Path(__file__).resolve().parents[1] / 'data'


def timestamp_holdout(photos, seed=42):
    """Hide all GPS measurements at 20% of unique occupied timestamps."""
    original = photos.copy().reset_index(drop=True)
    lat, lon, observed = observed_coordinates(original)
    times = pd.to_datetime(original['timestamp_utc'], format='mixed',
                           utc=True, errors='coerce')
    eligible = observed & times.notna().to_numpy()
    stamps = times[eligible].drop_duplicates().sort_values().tolist()
    if len(stamps) < 2:
        return None
    n = min(len(stamps) - 1, max(1, int(np.ceil(.2 * len(stamps)))))
    selected = [stamps[i] for i in np.random.default_rng(seed).choice(
        len(stamps), size=n, replace=False)]
    test = eligible & times.isin(selected).to_numpy()

    hidden = original.copy()
    for col in GPS:
        hidden[col] = pd.to_numeric(hidden[col], errors='coerce').astype(float)
        hidden.loc[test, col] = np.nan

    result = reconstruct_locations(hidden)
    predicted = test & result['geo_source'].eq(ESTIMATED).to_numpy()
    errors = haversine_m(lat[predicted], lon[predicted],
                        result.loc[predicted, 'geo_lat'].to_numpy(),
                        result.loc[predicted, 'geo_lon'].to_numpy())
    return {
        'test_count': int(test.sum()),
        'estimated_count': int(predicted.sum()),
        'median_error_m': float(np.median(errors)) if len(errors) else None,
        'p90_error_m': float(np.quantile(errors, .9)) if len(errors) else None,
    }


def time_support(photos):
    """Count timestamp support before applying the spatial restrictions."""
    _, _, observed = observed_coordinates(photos)
    times = pd.to_datetime(photos['timestamp_utc'], format='mixed',
                           utc=True, errors='coerce')
    anchors = pd.DatetimeIndex(times[observed & times.notna().to_numpy()])
    anchors = anchors.unique().sort_values()
    targets = times[~observed & times.notna().to_numpy()]
    exact, both_close = 0, 0
    for t in targets:
        left = int(anchors.searchsorted(t, side='left')) - 1
        right = int(anchors.searchsorted(t, side='right'))
        if right > left + 1:
            exact += 1
        if left >= 0 and right < len(anchors):
            before = (t - anchors[left]).total_seconds()
            after = (anchors[right] - t).total_seconds()
            if max(before, after) <= 600:
                both_close += 1
    return len(anchors), len(targets), exact, both_close


def print_test(title, result):
    print('\n' + title)
    if result is None:
        print('Zu wenige verschiedene GPS-Zeitpunkte/-Bloecke.')
        return
    n, m = result['test_count'], result['estimated_count']
    print(f'Geschaetzt: {m} von {n} ({m/n:.1%})' if n else 'Keine Testpunkte.')
    if m:
        print(f"Median Fehler: {result['median_error_m']:.1f} m")
        print(f"90%-Quantil Fehler: {result['p90_error_m']:.1f} m")
    else:
        print('Kein Fehlerwert berechenbar.')


def main():
    photos = pd.read_csv(DATA / 'time_baseline.csv')
    result = reconstruct_locations(photos)
    print('GPS-Abdeckung ohne kuenstliches Ausblenden')
    print('Fotos insgesamt:', len(result))
    for label in (OBSERVED, ESTIMATED, UNKNOWN):
        print(f'{label}:', int(result['geo_source'].eq(label).sum()))
    anchors, targets, exact, bracket = time_support(photos)
    print('\nZeitliche Referenzen (vor Distanz- und Konfliktpruefung)')
    print('Verschiedene GPS-Zeitpunkte:', anchors)
    print('Fotos ohne GPS, aber mit Zeitstempel:', targets)
    print('Davon GPS-Referenz zur exakt gleichen Zeit:', exact)
    print('Davon GPS-Referenzen davor UND danach (je <= 10 min):', bracket)
    print_test('Test A: 20% der GPS-Zeitpunkte ausgeblendet',
               timestamp_holdout(photos))
    print_test('Test B: 20% der belegten 10-Minuten-Bloecke ausgeblendet',
               blocked_holdout(photos))
    print('\nBeide Tests: unveraenderte Grenzen 10 min / 500 m.')
    print('Fehler nur fuer geschaetzte Testpunkte; keine Validierung der zweiten Kamera.')
    print('Keine Dateien oder Datenbankeintraege veraendert.')


if __name__ == '__main__':
    main()
