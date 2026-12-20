"""Conservative, read-only GPS reconstruction for the Erinnerungsatlas."""
import numpy as np
import pandas as pd

GPS = ['GPSLatitude', 'GPSLongitude']
OBSERVED = 'EXIF-GPS'
ESTIMATED = 'Geschaetzt'
UNKNOWN = 'Unbekannt'


def haversine_m(lat1, lon1, lat2, lon2):
    a, b = np.radians(lat1), np.radians(lat2)
    dlat = b - a
    dlon = np.radians(np.asarray(lon2) - np.asarray(lon1))
    h = np.sin(dlat / 2)**2 + np.cos(a) * np.cos(b) * np.sin(dlon / 2)**2
    return 2 * 6371008.8 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def observed_coordinates(photos):
    lat = pd.to_numeric(photos[GPS[0]], errors='coerce').to_numpy(dtype=float, na_value=np.nan)
    lon = pd.to_numeric(photos[GPS[1]], errors='coerce').to_numpy(dtype=float, na_value=np.nan)
    valid = np.isfinite(lat) & np.isfinite(lon) & (abs(lat) <= 90) & (abs(lon) <= 180)
    return lat, lon, valid


def reconstruct_locations(photos, max_minutes=10, max_distance_m=500,
                          same_time_radius_m=100):
    """Use only original GPS anchors, never inferred ones.

    Strict bracketing in UTC. Ambiguous coincident GPS anchors block estimates.
    Existing coordinates remain untouched, including those without time.
    New columns are separate from the EXIF columns. No extrapolation.
    """
    if max_minutes <= 0 or max_distance_m <= 0 or same_time_radius_m < 0:
        raise ValueError('GPS-Grenzwerte muessen positiv sein.')
    required = ['SourceFile', 'timestamp_utc', *GPS]
    missing = [c for c in required if c not in photos]
    if missing:
        raise ValueError('Fehlende Spalten: ' + ', '.join(missing))
    out = photos.copy().reset_index(drop=True)
    times = pd.to_datetime(out['timestamp_utc'], format='mixed', utc=True, errors='coerce')
    lat, lon, observed = observed_coordinates(out)
    out['geo_time'] = times
    out['geo_lat'] = np.where(observed, lat, np.nan)
    out['geo_lon'] = np.where(observed, lon, np.nan)
    out['geo_source'] = np.where(observed, OBSERVED, UNKNOWN)
    out['geo_anchor_distance_m'] = np.nan
    out['geo_anchor_before_min'] = np.nan
    out['geo_anchor_after_min'] = np.nan
    out['geo_anchor_before'] = pd.Series([None] * len(out), dtype=object)
    out['geo_anchor_after'] = pd.Series([None] * len(out), dtype=object)

    # Keep one representative actual measurement at each timestamp; retain
    # conflicting timestamps as invalid barriers, rather than skipping them.
    anchors = pd.DataFrame({'time': times, 'lat': lat, 'lon': lon,
                            'path': out['SourceFile']})
    anchors = anchors.loc[observed & times.notna().to_numpy()]
    records = []
    for t, g in anchors.groupby('time', sort=True):
        g = g.sort_values('path', kind='stable')
        a, b = g['lat'].to_numpy(), g['lon'].to_numpy()
        d = haversine_m(a[:, None], b[:, None], a[None, :], b[None, :])
        i = int(np.argmin(d.sum(axis=1)))
        records.append((t, a[i], b[i], str(g.iloc[i]['path']),
                        float(d.max()) <= same_time_radius_m))
    if len(records) < 2:
        return out
    anchor_times = pd.DatetimeIndex([r[0] for r in records])
    for i in np.flatnonzero(~observed & times.notna().to_numpy()):
        t = times.iloc[i]
        left = int(anchor_times.searchsorted(t, side='left')) - 1
        right = int(anchor_times.searchsorted(t, side='right'))
        if left < 0 or right >= len(records):
            continue
        ta, la, loa, pa, ok_a = records[left]
        tb, lb, lob, pb, ok_b = records[right]
        if not (ok_a and ok_b):
            continue
        before = (t - ta).total_seconds() / 60
        after = (tb - t).total_seconds() / 60
        d = float(haversine_m(la, loa, lb, lob))
        if max(before, after) > max_minutes or d > max_distance_m:
            continue
        f = before / (before + after)
        lat_i = la + f * (lb - la)
        delta_lon = (lob - loa + 180) % 360 - 180
        lon_i = (loa + f * delta_lon + 180) % 360 - 180
        # If other photographs have GPS at the exact same instant, avoid
        # a reconstruction inconsistent with their measured positions.
        exact = left + 1
        if exact < right:
            _, le, loe, _, ok_e = records[exact]
            if not ok_e or haversine_m(lat_i, lon_i, le, loe) > same_time_radius_m:
                continue
        out.loc[i, ['geo_lat', 'geo_lon', 'geo_source', 'geo_anchor_distance_m',
                    'geo_anchor_before_min', 'geo_anchor_after_min',
                    'geo_anchor_before', 'geo_anchor_after']] = [
                        lat_i, lon_i, ESTIMATED, d, before, after, pa, pb]
    return out


def blocked_holdout(photos, seed=42, **kwargs):
    """Hide original GPS for 20% of occupied ten-minute UTC blocks.

    Reports coverage as well as error, only on reconstructed test points.
    Same-trip/same-camera proxy, not a validation of another camera.
    """
    original = photos.copy().reset_index(drop=True)
    lat, lon, observed = observed_coordinates(original)
    times = pd.to_datetime(original['timestamp_utc'], format='mixed', utc=True, errors='coerce')
    blocks = times.dt.floor('10min')
    eligible = observed & times.notna().to_numpy()
    choices = sorted(blocks[eligible].unique())
    if len(choices) < 2:
        return None
    n = min(len(choices)-1, max(1, int(np.ceil(.2 * len(choices)))))
    selected = [choices[i] for i in np.random.default_rng(seed).choice(len(choices), n, replace=False)]
    test = eligible & blocks.isin(selected).to_numpy()
    hidden = original.copy()
    for col in GPS:
        hidden[col] = pd.to_numeric(hidden[col], errors='coerce').astype(float)
        hidden.loc[test, col] = np.nan
    result = reconstruct_locations(hidden, **kwargs)
    predicted = test & result['geo_source'].eq(ESTIMATED).to_numpy()
    errors = haversine_m(lat[predicted], lon[predicted],
                        result.loc[predicted, 'geo_lat'].to_numpy(),
                        result.loc[predicted, 'geo_lon'].to_numpy())
    return {'test_blocks': n, 'test_count': int(test.sum()),
            'estimated_count': int(predicted.sum()),
            'median_error_m': float(np.median(errors)) if len(errors) else None,
            'p90_error_m': float(np.quantile(errors, .9)) if len(errors) else None}


def reconstruct_with_nearest(photos, max_seconds=120, conflict_radius_m=100, **kwargs):
    """Method B from compare_gps.py, retaining provenance for each estimate."""
    if max_seconds < 0 or conflict_radius_m < 0:
        raise ValueError('GPS-Grenzwerte duerfen nicht negativ sein.')
    out = reconstruct_locations(photos, **kwargs)
    out['geo_method'] = out['geo_source'].map({
        OBSERVED: 'EXIF', ESTIMATED: 'Interpolation', UNKNOWN: 'Unbekannt'})
    out['geo_neighbor'] = pd.Series([None] * len(out), dtype=object)
    out['geo_neighbor_delta_seconds'] = np.nan
    lat, lon, observed = observed_coordinates(out)
    times = out['geo_time']
    good_time = times.notna().to_numpy()
    anchors = np.flatnonzero(observed & good_time)
    if not len(anchors):
        return out
    seconds = (times - times[good_time].min()).dt.total_seconds().to_numpy()
    targets = np.flatnonzero(out['geo_source'].eq(UNKNOWN).to_numpy() & good_time)
    for i in targets:
        delta = np.abs(seconds[anchors] - seconds[i])
        best = delta.min()
        if best > max_seconds:
            continue
        tied = anchors[delta == best]
        j = int(tied[0])
        # Same conflict check and tie-break as the tested method B.
        if not np.all(haversine_m(lat[j], lon[j], lat[tied], lon[tied]) <= conflict_radius_m):
            continue
        out.loc[i, ['geo_lat', 'geo_lon', 'geo_source', 'geo_method',
                    'geo_neighbor', 'geo_neighbor_delta_seconds']] = [
            lat[j], lon[j], ESTIMATED, 'Zeitnachbar',
            str(out.iloc[j]['SourceFile']), seconds[j] - seconds[i]]
    return out


def summarize_event_locations(geo, max_radius_m=500):
    """Representative observed point, or estimated point if no EXIF exists.

    This is an event-level orientation, NOT a new position for any photo.
    A large spread of localized photos rules out a single representative pin.
    Unknown photos give no evidence about the extent of the event.
    """
    if max_radius_m < 0:
        raise ValueError('Radius darf nicht negativ sein.')
    columns = ['current_event_id', 'Fotos', 'EXIF-GPS', 'Interpolation',
               'Zeitnachbar', 'Unbekannt', 'Standorttyp', 'Radius_m',
               'event_lat', 'event_lon']
    rows = []
    for eid, group in geo.groupby('current_event_id', sort=False):
        if eid == 0:
            continue
        points = group.loc[group['geo_source'].isin([OBSERVED, ESTIMATED])
                           & group['geo_lat'].notna() & group['geo_lon'].notna()]
        measured = points.loc[points['geo_source'].eq(OBSERVED)]
        row = dict(current_event_id=eid, Fotos=len(group), **{
            'EXIF-GPS': len(measured),
            'Interpolation': int(group['geo_method'].eq('Interpolation').sum()),
            'Zeitnachbar': int(group['geo_method'].eq('Zeitnachbar').sum()),
            'Unbekannt': int(group['geo_source'].eq(UNKNOWN).sum()),
            'Standorttyp': 'Unbekannt', 'Radius_m': np.nan,
            'event_lat': np.nan, 'event_lon': np.nan})
        if not points.empty:
            refs = measured if not measured.empty else points
            # Repeated identical coordinates should not dominate the centre.
            xy = refs[['geo_lat', 'geo_lon']].drop_duplicates().to_numpy(dtype=float)
            all_xy = points[['geo_lat', 'geo_lon']].drop_duplicates().to_numpy(dtype=float)
            d = haversine_m(xy[:, 0, None], xy[:, 1, None], xy[None, :, 0], xy[None, :, 1])
            centre = xy[int(np.argmin(d.sum(axis=1)))]
            radius = float(np.max(haversine_m(centre[0], centre[1], all_xy[:, 0], all_xy[:, 1])))
            row['Radius_m'] = radius
            if radius > max_radius_m:
                row['Standorttyp'] = 'Räumlich verteilt'
            else:
                row['Standorttyp'] = 'EXIF-gestützt' if not measured.empty else 'Nur geschätzt'
                row['event_lat'], row['event_lon'] = centre
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def evaluate_nearest(photos, by_block=False, seed=42):
    """Same holdout masks as compare_gps.py; evaluate method B."""
    original = photos.copy().reset_index(drop=True)
    lat, lon, observed = observed_coordinates(original)
    times = pd.to_datetime(original['timestamp_utc'], format='mixed', utc=True, errors='coerce')
    eligible = observed & times.notna().to_numpy()
    labels = times.dt.floor('10min') if by_block else times
    choices = sorted(labels[eligible].unique())
    if len(choices) < 2:
        return None
    n = min(len(choices)-1, max(1, int(np.ceil(.2 * len(choices)))))
    idx = np.random.default_rng(seed).choice(len(choices), n, replace=False)
    test = eligible & labels.isin([choices[i] for i in idx]).to_numpy()
    hidden = original.copy()
    for col in GPS:
        hidden[col] = pd.to_numeric(hidden[col], errors='coerce').astype(float)
        hidden.loc[test, col] = np.nan
    out = reconstruct_with_nearest(hidden)
    pred = test & out['geo_source'].eq(ESTIMATED).to_numpy()
    err = haversine_m(lat[pred], lon[pred], out.loc[pred, 'geo_lat'], out.loc[pred, 'geo_lon'])
    return {'test_count': int(test.sum()), 'estimated_count': int(pred.sum()),
            'median_error_m': float(np.median(err)) if len(err) else None,
            'p90_error_m': float(np.quantile(err, .9)) if len(err) else None,
            'within_50m_count': int(np.count_nonzero(err <= 50))}
