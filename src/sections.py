"""Optional trip chapters, independent of photo-to-event assignments."""


def init_sections(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS trip_sections (
            section_id INTEGER PRIMARY KEY,
            title TEXT NOT NULL,
            note TEXT NOT NULL DEFAULT ''
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS trip_section_members (
            event_key TEXT PRIMARY KEY,
            section_id INTEGER NOT NULL REFERENCES trip_sections(section_id)
        )
    """)


def read_sections(conn):
    init_sections(conn)
    sections = {
        sid: (title, note)
        for sid, title, note in conn.execute(
            "SELECT section_id, title, note FROM trip_sections ORDER BY section_id"
        )
    }
    members = dict(conn.execute(
        "SELECT event_key, section_id FROM trip_section_members"
    ))
    return sections, members


def create_section(conn, title, note=''):
    init_sections(conn)
    title = title.strip()
    if not title:
        raise ValueError('Bitte einen Namen eingeben.')
    return conn.execute(
        'INSERT INTO trip_sections (title, note) VALUES (?, ?)',
        (title, note.strip())
    ).lastrowid


def save_section(conn, section_id, title, note, active_keys, selected_keys):
    """Update active members only; preserve archived membership history."""
    init_sections(conn)
    title = title.strip()
    active = set(active_keys)
    selected = set(selected_keys)
    if not title:
        raise ValueError('Bitte einen Namen eingeben.')
    if not selected <= active:
        raise ValueError('Die Ereignisliste hat sich geändert. Bitte neu laden.')
    updated = conn.execute(
        'UPDATE trip_sections SET title = ?, note = ? WHERE section_id = ?',
        (title, note.strip(), section_id)
    )
    if updated.rowcount != 1:
        raise ValueError('Reiseabschnitt nicht gefunden.')
    conn.executemany(
        'DELETE FROM trip_section_members WHERE event_key = ? AND section_id = ?',
        [(key, section_id) for key in active - selected]
    )
    conn.executemany("""
        INSERT INTO trip_section_members (event_key, section_id)
        VALUES (?, ?)
        ON CONFLICT(event_key) DO UPDATE SET section_id = excluded.section_id
    """, [(key, section_id) for key in selected])
