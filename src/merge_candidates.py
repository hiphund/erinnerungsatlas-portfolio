"""Rank adjacent, non-overlapping events using existing CLIP embeddings."""
import hashlib
import json
import math
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd


def cosine(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if not np.isfinite(denom) or denom <= 1e-12:
        return None
    return float(np.clip(np.dot(a, b) / denom, -1.0, 1.0))


def signature(left_key, right_key, left_paths, right_paths):
    payload = json.dumps([
        left_key, right_key, sorted(left_paths), sorted(right_paths)
    ], ensure_ascii=False)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def rank_candidates(groups, keys, embeddings, paths, max_hours=16, window=8):
    if window < 1 or max_hours < 0:
        raise ValueError('Ungueltige Fenster- oder Zeitgrenze.')
    V = np.asarray(embeddings)
    if V.ndim != 2 or len(V) != len(paths):
        raise ValueError('Embeddings und Dateipfade passen nicht zusammen.')
    index = {str(path): i for i, path in enumerate(paths)}
    if len(index) != len(paths):
        raise ValueError('Doppelte Dateipfade in den Embeddings.')

    events = []
    stats = {'without_time': 0, 'overlap': 0, 'too_far': 0, 'without_embeddings': 0}

    for eid, group in groups.items():
        if eid == 0 or group.empty:
            continue
        all_paths = group['SourceFile'].astype(str).tolist()
        ordered = group[['SourceFile', 'timestamp_utc']].copy()
        ordered['timestamp_utc'] = pd.to_datetime(
            ordered['timestamp_utc'], format='mixed', utc=True, errors='coerce'
        )
        ordered = ordered.dropna(subset=['timestamp_utc']).sort_values(
            ['timestamp_utc', 'SourceFile']
        )
        if ordered.empty:
            stats['without_time'] += 1
            continue
        dated_paths = ordered['SourceFile'].astype(str).tolist()
        embedded_paths = [p for p in all_paths if p in index]
        # Only dated images are eligible for the boundary windows.
        first = [p for p in dated_paths[:window] if p in index]
        last = [p for p in dated_paths[-window:] if p in index]

        def mean_vector(selected):
            if not selected:
                return None
            return V[[index[p] for p in selected]].mean(axis=0, dtype=np.float64)

        events.append({
            'id': int(eid), 'key': keys[eid], 'all_paths': all_paths,
            'start': ordered['timestamp_utc'].iloc[0],
            'end': ordered['timestamp_utc'].iloc[-1],
            'first_paths': dated_paths[:window], 'last_paths': dated_paths[-window:],
            'global': mean_vector(embedded_paths),
            'first': mean_vector(first), 'last': mean_vector(last),
        })

    events.sort(key=lambda e: (e['start'], e['id']))
    candidates = []
    for left, right in zip(events, events[1:]):
        gap = (right['start'] - left['end']).total_seconds() / 3600
        if gap < 0:
            stats['overlap'] += 1
            continue
        if gap > max_hours:
            stats['too_far'] += 1
            continue
        if any(v is None for v in (left['global'], right['global'], left['last'], right['first'])):
            stats['without_embeddings'] += 1
            continue
        global_sim = cosine(left['global'], right['global'])
        local_sim = cosine(left['last'], right['first'])
        if global_sim is None or local_sim is None:
            stats['without_embeddings'] += 1
            continue
        temporal = math.exp(-gap / 3)
        score = 0.45 * local_sim + 0.40 * global_sim + 0.15 * temporal
        candidates.append({
            'pair_id': signature(left['key'], right['key'], left['all_paths'], right['all_paths']),
            'left_id': left['id'], 'right_id': right['id'],
            'left_key': left['key'], 'right_key': right['key'],
            'left_file': left['last_paths'][-1], 'right_file': right['first_paths'][0],
            'left_preview': left['last_paths'][-4:], 'right_preview': right['first_paths'][:4],
            'left_count': len(left['all_paths']), 'right_count': len(right['all_paths']),
            'gap_hours': gap, 'local_similarity': local_sim,
            'global_similarity': global_sim, 'score': score,
        })
    candidates.sort(key=lambda c: (-c['score'], c['left_id'], c['right_id']))
    return candidates, stats


def init_reviews(conn):
    conn.execute('''
        CREATE TABLE IF NOT EXISTS merge_reviews (
            pair_id TEXT PRIMARY KEY,
            left_key TEXT NOT NULL,
            right_key TEXT NOT NULL,
            left_file TEXT NOT NULL,
            right_file TEXT NOT NULL,
            left_count INTEGER NOT NULL,
            right_count INTEGER NOT NULL,
            gap_hours REAL NOT NULL,
            local_similarity REAL NOT NULL,
            global_similarity REAL NOT NULL,
            score REAL NOT NULL,
            decision TEXT NOT NULL,
            updated_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    ''')


def load_reviews(db_path):
    with closing(sqlite3.connect(db_path)) as conn, conn:
        init_reviews(conn)
        return dict(conn.execute('SELECT pair_id, decision FROM merge_reviews'))


def save_review(db_path, candidate, decision):
    if decision not in ('same', 'different', 'unsure'):
        raise ValueError('Unbekannte Bewertung.')
    fields = ('pair_id', 'left_key', 'right_key', 'left_file', 'right_file',
              'left_count', 'right_count', 'gap_hours', 'local_similarity',
              'global_similarity', 'score')
    with closing(sqlite3.connect(db_path)) as conn, conn:
        init_reviews(conn)
        conn.execute('''
            INSERT INTO merge_reviews (
                pair_id, left_key, right_key, left_file, right_file,
                left_count, right_count, gap_hours, local_similarity,
                global_similarity, score, decision
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(pair_id) DO UPDATE SET
                decision = excluded.decision,
                gap_hours = excluded.gap_hours,
                local_similarity = excluded.local_similarity,
                global_similarity = excluded.global_similarity,
                score = excluded.score,
                updated_at = CURRENT_TIMESTAMP
        ''', tuple(candidate[field] for field in fields) + (decision,))
