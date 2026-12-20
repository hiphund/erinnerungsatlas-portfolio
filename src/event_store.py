import hashlib
import json
import sqlite3

from contextlib import closing
from uuid import uuid4

import pandas as pd


def load_state(df, conn):

    conn.execute("""
        CREATE TABLE IF NOT EXISTS notes (
            event_key TEXT PRIMARY KEY,
            title TEXT,
            note TEXT
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS photo_moves (
            id INTEGER PRIMARY KEY,
            source_file TEXT NOT NULL,
            from_key TEXT NOT NULL,
            to_key TEXT NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS custom_events (
            event_id INTEGER PRIMARY KEY,
            event_key TEXT UNIQUE NOT NULL,
            parent_key TEXT NOT NULL,
            left_file TEXT NOT NULL,
            right_file TEXT NOT NULL
        )
    """)

    df = df.copy()

    if df["SourceFile"].isna().any():
        raise ValueError("Fehlende Dateipfade in der Baseline.")
    if df["SourceFile"].duplicated().any():
        raise ValueError("Doppelte Dateipfade in der Baseline.")

    # Ursprüngliche Ereignisse
    original_groups = {
        int(eid): group
        for eid, group in df.groupby("event_id")
    }

    original_groups[0] = df[df["event_id"].isna()]

    # Bisherige Ereigniskennungen beibehalten
    keys = {}

    for eid, group in original_groups.items():

        content = json.dumps(
            sorted(group["SourceFile"].tolist())
        ).encode("utf-8")

        keys[eid] = hashlib.sha256(
            content
        ).hexdigest()

    # Manuell erzeugte Ereignisse ergänzen
    custom = list(conn.execute(
        "SELECT event_id, event_key, parent_key, left_file, right_file FROM custom_events"
    ))
    for eid, key, _, _, _ in custom:
        if eid in keys:
            raise ValueError(
                "Konflikt mit der ursprünglichen Baseline."
            )

        keys[eid] = key

    # Do not silently fall back to baseline assignments if a changed
    # baseline or moved photo directory invalidates persisted identities.
    notes = {
        key: (title, note)
        for key, title, note in conn.execute(
            "SELECT event_key, title, note FROM notes"
        )
    }
    key_to_id = {key: eid for eid, key in keys.items()}
    known_paths = set(df["SourceFile"])
    unknown_keys = set(notes) - set(key_to_id)
    unknown_paths = set()
    for _, _, parent, left, right in custom:
        if parent not in key_to_id:
            unknown_keys.add(parent)
        unknown_paths.update({left, right} - known_paths)

    moves = {}
    for path, source, target in conn.execute("""
        SELECT source_file, from_key, to_key
        FROM photo_moves ORDER BY id
    """):
        if path not in known_paths:
            unknown_paths.add(path)
        unknown_keys.update({source, target} - set(key_to_id))
        moves[path] = target

    if unknown_keys or unknown_paths:
        raise ValueError(
            f"Baseline und Datenbank passen nicht zusammen: "
            f"{len(unknown_keys)} unbekannte Ereigniskennungen, "
            f"{len(unknown_paths)} unbekannte Fotopfade. "
            "Bitte die urspruengliche Baseline und Dateipfade wiederherstellen. "
            "Es wurden keine Zuordnungen verworfen."
        )

    df["current_event_id"] = [
        key_to_id[moves[path]] if path in moves
        else int(eid) if pd.notna(eid) else 0
        for path, eid in zip(df["SourceFile"], df["event_id"])
    ]

    groups = {
        eid: df[df["current_event_id"] == eid]
        for eid in keys
    }

    return df, groups, keys, notes


def plan_split(current, groups, left, right):

    assignments = current.set_index(
        "SourceFile"
    )["current_event_id"]

    if left not in assignments or right not in assignments:
        raise ValueError("Ein Foto wurde nicht gefunden.")

    eid = int(assignments[left])

    if eid == 0 or eid != int(assignments[right]):
        raise ValueError(
            "Die Fotos liegen nicht im selben "
            "zugeordneten Ereignis."
        )

    # Nur chronologisch zuordenbare Bilder aufteilen
    dated = groups[eid].assign(_split_utc=pd.to_datetime(
        groups[eid]["timestamp_utc"], format="mixed", utc=True, errors="coerce"
    )).dropna(subset=["_split_utc"])
    paths = dated.sort_values(["_split_utc", "SourceFile"])["SourceFile"].tolist()

    if right not in paths:
        raise ValueError(
            "Das rechte Foto hat keine Aufnahmezeit."
        )

    cut = paths.index(right)

    if cut == 0 or paths[cut - 1] != left:
        raise ValueError(
            "Die Grenze liegt nicht mehr "
            "zwischen benachbarten Fotos."
        )

    return eid, paths[cut:]


def split_at_boundary(df, db_path, left, right, title=""):

    with closing(sqlite3.connect(db_path)) as conn, conn:

        conn.execute("BEGIN IMMEDIATE")

        current, groups, keys, notes = load_state(
            df, conn
        )

        eid, to_move = plan_split(
            current, groups, left, right
        )

        new_id = max(keys) + 1
        new_key = uuid4().hex

        # Neues Ereignis registrieren
        conn.execute("""
            INSERT INTO custom_events
            (event_id, event_key, parent_key,
             left_file, right_file)
            VALUES (?, ?, ?, ?, ?)
        """, (
            new_id,
            new_key,
            keys[eid],
            left,
            right
        ))

        # Namen des neuen Ereignisses speichern
        conn.execute("""
            INSERT INTO notes
            (event_key, title, note)
            VALUES (?, ?, ?)
        """, (new_key, title.strip(), ""))

        # Bilder in das neue Ereignis verschieben
        conn.executemany("""
            INSERT INTO photo_moves
            (source_file, from_key, to_key)
            VALUES (?, ?, ?)
        """, [
            (path, keys[eid], new_key)
            for path in to_move
        ])

        return new_id, len(to_move)

def merge_events(df, db_path, source_id, target_id):

    with closing(sqlite3.connect(db_path)) as conn, conn:

        conn.execute("BEGIN IMMEDIATE")

        _, groups, keys, notes = load_state(df, conn)

        if source_id == target_id or 0 in (source_id, target_id):
            raise ValueError(
                "Bitte zwei verschiedene Ereignisse auswählen."
            )

        if source_id not in groups or target_id not in groups:
            raise ValueError("Ereignis nicht gefunden.")

        if groups[source_id].empty or groups[target_id].empty:
            raise ValueError("Eines der Ereignisse ist bereits leer.")

        source_key = keys[source_id]
        target_key = keys[target_id]

        # Bisherige Namen und Notizen laden
        source_title, source_note = notes.get(
            source_key, ("", "")
        )

        target_title, target_note = notes.get(
            target_key, ("", "")
        )

        source_title = source_title or ""
        source_note = source_note or ""
        target_title = target_title or ""
        target_note = target_note or ""

        # Namen des Zielereignisses bevorzugen
        title = target_title or source_title

        # Unterschiedliche Notizen zusammenführen
        if (
            (source_title and source_title != title)
            or (source_note and source_note != target_note)
        ):
            addition = (
                f"Übernommen aus: "
                f"{source_title or f'Ereignis {source_id}'}"
            )

            if source_note:
                addition += "\n" + source_note

            if addition not in target_note:
                target_note = "\n\n".join(
                    filter(None, [target_note, addition])
                )

        conn.execute("""
            INSERT INTO notes (event_key, title, note)
            VALUES (?, ?, ?)
            ON CONFLICT(event_key) DO UPDATE SET
                title = excluded.title,
                note = excluded.note
        """, (target_key, title, target_note))

        # Sämtliche Fotos verschieben
        paths = groups[source_id]["SourceFile"].tolist()

        conn.executemany("""
            INSERT INTO photo_moves
            (source_file, from_key, to_key)
            VALUES (?, ?, ?)
        """, [
            (path, source_key, target_key)
            for path in paths
        ])

        # Verschmelzungen separat protokollieren
        conn.execute("""
            CREATE TABLE IF NOT EXISTS event_merges (
                id INTEGER PRIMARY KEY,
                source_key TEXT NOT NULL,
                target_key TEXT NOT NULL,
                photo_count INTEGER NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.execute("""
            INSERT INTO event_merges
            (source_key, target_key, photo_count)
            VALUES (?, ?, ?)
        """, (source_key, target_key, len(paths)))

        return len(paths)
