"""Local text search and experimental multimodal section ranking."""
import math
from contextlib import closing
import sqlite3

import numpy as np
import pandas as pd

MODEL_NAME = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
WEIGHTS = {'text': 0.5, 'image': 0.2, 'time': 0.3}
TIME_SCALE_HOURS = 6.0


def description(title, note):
    return '\n'.join(s.strip() for s in (title or '', note or '') if s.strip())


def unit(vector):
    v = np.asarray(vector, dtype=np.float64)
    norm = np.linalg.norm(v)
    if not np.isfinite(norm) or norm < 1e-12:
        return None
    return v / norm


def similarity(a, b):
    if a is None or b is None:
        return None
    return float(np.clip(np.dot(a, b), -1.0, 1.0))


def text_index(texts, encode):
    """Use the provided encoder; keys can be event IDs or section IDs."""
    items = [(key, text) for key, text in texts.items() if text.strip()]
    if not items:
        return {}
    vectors = np.asarray(encode([text for _, text in items]))
    if vectors.ndim != 2 or len(vectors) != len(items):
        raise ValueError('Textencoder lieferte eine ungültige Matrix.')
    return {key: unit(v) for (key, _), v in zip(items, vectors)}


def search(query_vector, vectors):
    scores = [(key, similarity(query_vector, v)) for key, v in vectors.items()]
    return sorted(((key, s) for key, s in scores if s is not None),
                  key=lambda item: (-item[1], item[0]))


def event_features(groups, embeddings, paths):
    """One normalized visual centroid and one UTC interval per active event."""
    V = np.asarray(embeddings)
    if V.ndim != 2 or len(V) != len(paths):
        raise ValueError('Bildvektoren und Dateipfade passen nicht zusammen.')
    lookup = {str(path): i for i, path in enumerate(paths)}
    if len(lookup) != len(paths):
        raise ValueError('Doppelte Dateipfade in embeddings.npz.')
    features = {}
    for eid, group in groups.items():
        if eid == 0 or group.empty:
            continue
        indices = [lookup[p] for p in group['SourceFile'].astype(str) if p in lookup]
        vector = unit(V[indices].mean(axis=0, dtype=np.float64)) if indices else None
        times = pd.to_datetime(group['timestamp_utc'], format='mixed', utc=True,
                               errors='coerce').dropna()
        interval = (times.min(), times.max()) if not times.empty else None
        features[eid] = {'image': vector, 'interval': interval}
    return features


def interval_gap_hours(a, b):
    if a is None or b is None:
        return None
    return max(0.0, (a[0] - b[1]).total_seconds() / 3600,
               (b[0] - a[1]).total_seconds() / 3600)


def rank_sections(eid, features, event_text_vectors, section_text_vectors,
                  section_ids, event_memberships):
    """Rank sections without using the queried event as its own reference.

    Compare only modalities available for every candidate section in the
    fused score, so a missing modality cannot accidentally boost a section.
    Raw scores remain available for inspection.
    """
    query = features[eid]
    rows = []
    for sid in section_ids:
        members = [f for other, f in features.items()
                   if other != eid and event_memberships.get(other) == sid]
        vectors = [f['image'] for f in members if f['image'] is not None]
        # Equal weight for each event instead of each photo.
        centroid = unit(np.mean(vectors, axis=0)) if vectors else None
        gaps = [interval_gap_hours(query['interval'], f['interval']) for f in members]
        gaps = [g for g in gaps if g is not None]
        gap = min(gaps) if gaps else None
        rows.append({
            'section_id': sid,
            'text': similarity(event_text_vectors.get(eid), section_text_vectors.get(sid)),
            'image': similarity(query['image'], centroid),
            'time': math.exp(-gap / TIME_SCALE_HOURS) if gap is not None else None,
            'gap_hours': gap,
            'reference_events': len(members),
        })
    if not rows:
        return [], []
    used = [name for name in WEIGHTS if all(row[name] is not None for row in rows)]
    weight_sum = sum(WEIGHTS[name] for name in used)
    for row in rows:
        row['score'] = (sum(WEIGHTS[name] * row[name] for name in used) / weight_sum
                        if used else None)
    if used:
        rows.sort(key=lambda row: (-row['score'], row['section_id']))
    return rows, used


def assign_unassigned(baseline, db_path, event_key, section_id, expected_paths):
    """Explicit section assignment; never modify photos or event notes."""
    from src.event_store import load_state
    from src.sections import read_sections

    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute('BEGIN IMMEDIATE')
        _, groups, keys, _ = load_state(baseline, conn)
        sections, memberships = read_sections(conn)
        matching = [eid for eid, key in keys.items() if key == event_key
                    and eid != 0 and not groups[eid].empty]
        if len(matching) != 1 or section_id not in sections:
            raise ValueError('Ereignis oder Abschnitt existiert nicht mehr.')
        actual_paths = sorted(groups[matching[0]]['SourceFile'].astype(str).tolist())
        if actual_paths != sorted(expected_paths):
            raise ValueError('Die Bilder des Ereignisses haben sich geändert. Bitte neu laden.')
        if event_key in memberships:
            raise ValueError('Ereignis ist bereits einem Abschnitt zugeordnet. Bitte Reisechronik verwenden.')
        conn.execute('INSERT INTO trip_section_members (event_key, section_id) VALUES (?, ?)',
                     (event_key, section_id))
