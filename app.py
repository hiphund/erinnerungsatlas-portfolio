import sqlite3
from pathlib import Path
from io import BytesIO
from contextlib import closing

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

import numpy as np
from src.visual_search import find_event_matches
from src.event_store import load_state


DATA = Path(__file__).resolve().parent / "data"
DB = DATA / "notes.sqlite3"
PAGE_SIZE = 24

st.set_page_config(
    page_title="Erinnerungsatlas",
    layout="wide",
)

# Daten laden
if not (DATA / "time_baseline.csv").is_file():
    st.info("Noch keine Reisedaten. Siehe README: Demo oder eigener Fotoimport.")
    st.stop()

df = pd.read_csv(
    DATA / "time_baseline.csv",
    dtype={"event_id": "Int64"},
)

# Ereignisse und manuelle Zuordnungen laden
with closing(sqlite3.connect(DB)) as conn, conn:
    df, groups, keys, notes = load_state(df, conn)


# Kleine Vorschaubilder erzeugen und zwischenspeichern
@st.cache_data(max_entries=512, show_spinner=False)
def thumbnail(path):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        image.thumbnail((400, 300))

        buffer = BytesIO()
        image.convert("RGB").save(buffer, format="JPEG")
        return buffer.getvalue()

# Beschriftung der Ereignisauswahl
def event_label(event_id):
    group = groups[event_id]

    if event_id == 0:
        return f"Nicht zugeordnet ({len(group)})"

    title = notes.get(keys[event_id], ("", ""))[0]
    title = title or f"Ereignis {event_id}"
    if group.empty:
        return f"{title} (leer)"
    date = str(group["DateTimeOriginal"].iloc[0])[:10]

    return f"{date} | {title} ({len(group)})"

# Seitenleiste
st.sidebar.header("Reisechronik")


def chronology_key(eid):
    times = groups[eid]["timestamp_utc"].dropna()

    return (
        eid == 0,
        times.empty,
        times.min() if not times.empty else "",
        eid
    )


ordered_ids = sorted(
    [
        eid for eid in groups
        if eid == 0 or not groups[eid].empty
    ],
    key=chronology_key
)

selected = st.sidebar.selectbox(
    "Ereignis auswählen",
    options=ordered_ids,
    format_func=event_label,
)

group = groups[selected]
key = keys[selected]

# Hauptbereich
st.title("Erinnerungsatlas")

col1, col2, col3 = st.columns(3)
col1.metric("Fotos insgesamt", len(df))
col2.metric(
    "Ereignisse",
    sum(
        1 for eid, photos in groups.items()
        if eid != 0 and not photos.empty
    )
)
col3.metric("Nicht zugeordnet", len(groups[0]))

st.divider()
st.subheader(event_label(selected))

# Namen und Notizen bearbeiten
if selected != 0:
    old_title, old_note = notes.get(key, ("", ""))
    if not group.empty:
        start = group["DateTimeOriginal"].iloc[0]
        end = group["DateTimeOriginal"].iloc[-1]

        st.caption(f"Aufnahmezeitraum (Kamera): {start} – {end}")

    with st.form(f"notes_{key}"):
        title = st.text_input(
            "Name des Ereignisses",
            value=old_title,
        )

        note = st.text_area(
            "Deine Erinnerungen",
            value=old_note,
            height=120,
        )

        submitted = st.form_submit_button("Speichern")

    if submitted:
        with closing(sqlite3.connect(DB)) as conn, conn:
            conn.execute("""
                INSERT INTO notes (event_key, title, note)
                VALUES (?, ?, ?)
                ON CONFLICT(event_key) DO UPDATE SET
                    title = excluded.title,
                    note = excluded.note
            """, (key, title, note))

        st.success("Erinnerung gespeichert.")

# Seitennavigation
st.divider()

page_count = max(
    1, (len(group) + PAGE_SIZE - 1) // PAGE_SIZE
)

page = 1
if page_count > 1:
    page = st.number_input(
        "Seite",
        min_value=1,
        max_value=page_count,
        step=1,
        key=f"page_{key}",
    )

start_index = (page - 1) * PAGE_SIZE
visible = group.iloc[start_index:start_index + PAGE_SIZE]

# Fotogalerie
selected_paths = []
for i in range(0, len(visible), 4):
    columns = st.columns(4)

    for column, (_, photo) in zip(
        columns, visible.iloc[i:i + 4].iterrows()
    ):
        with column:
            try:
                st.image(thumbnail(photo["SourceFile"]))

                timestamp = photo["DateTimeOriginal"]
                if pd.notna(timestamp):
                    st.caption(str(timestamp))
                else:
                    st.caption("Aufnahmezeit unbekannt")

            except (OSError, ValueError):
                st.warning("Bild konnte nicht geladen werden.")
            if st.checkbox(
                "Auswählen",
                key=f"pick_{key}_{photo['SourceFile']}"
            ):
                selected_paths.append(photo["SourceFile"])


st.divider()
st.subheader("Ereignis korrigieren")

move_all = st.checkbox(
    "Gesamte Ereignisgruppe verschieben",
    key=f"all_{key}"
)

target = st.selectbox(
    "Zielereignis",
    options=[eid for eid in groups if eid != selected],
    format_func=event_label,
    key=f"target_{key}"
)

paths = (
    group["SourceFile"].tolist()
    if move_all
    else selected_paths
)

if st.button(
    f"{len(paths)} Fotos verschieben",
    disabled=not paths
):
    with closing(sqlite3.connect(DB)) as conn, conn:
        conn.executemany("""
            INSERT INTO photo_moves (
                source_file, from_key, to_key
            )
            VALUES (?, ?, ?)
        """, [
            (path, key, keys[target])
            for path in paths
        ])

    st.rerun()



# KI-gestützte Ereignissuche

@st.cache_data(show_spinner=False)
def load_embeddings(filename):
    with np.load(filename, allow_pickle=False) as data:
        return data["embeddings"], data["paths"]


st.divider()
st.subheader("Visuelle Ereignissuche")

if st.checkbox("Ähnlichkeitssuche anzeigen"):

    V, embedding_paths = load_embeddings(
        str(DATA / "embeddings.npz")
    )

    available_paths = set(embedding_paths.tolist())

    # Aktuelle Zuordnungen einschließlich
    # manueller Korrekturen berücksichtigen
    path_to_event = {
        path: eid
        for eid, event_group in groups.items()
        if eid != 0
        for path in event_group["SourceFile"]
    }

    query_paths = [
        path
        for path in group["SourceFile"]
        if path in available_paths
    ]

    if not query_paths:
        st.info("Keine analysierten Fotos vorhanden.")

    else:
        query_path = st.selectbox(
            "Foto für die Ähnlichkeitssuche",
            options=query_paths,
            format_func=lambda path: Path(path).name,
            key=f"query_{key}"
        )

        st.image(
            thumbnail(query_path),
            width=300
        )

        position = group["SourceFile"].tolist().index(
            query_path
        )

        st.caption(
            f"Foto {position + 1}, "
            f"Galerieseite {position // PAGE_SIZE + 1}"
        )

        results = find_event_matches(
            query_path,
            V,
            embedding_paths,
            path_to_event
        )

        st.write("**Visuell passende Ereignisse**")

        if not results:
            st.info("Keine passenden Ereignisse gefunden.")

        for rank, (event_id, matches) in enumerate(
            results, start=1
        ):
            st.markdown(
                f"**{rank}. {event_label(event_id)}**"
            )

            st.caption(
                f"Beste Ähnlichkeit: {matches[0][1]:.3f}"
            )

            columns = st.columns(2)

            for column, (path, score) in zip(
                columns, matches
            ):
                with column:
                    st.image(thumbnail(path))
                    st.caption(f"Ähnlichkeit: {score:.3f}")

            st.divider()
