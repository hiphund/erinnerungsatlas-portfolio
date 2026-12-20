from pathlib import Path
from io import BytesIO
from contextlib import closing
import sqlite3

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from src.boundary_review import (
    MODES,
    load_reviews,
    rank_pending
)
from src.event_store import (
    load_state,
    plan_split,
    split_at_boundary,
    merge_events
)
DATA = Path(__file__).resolve().parents[1] / "data"

st.set_page_config(
    page_title="Szenenwechsel",
    layout="wide"
)

st.title("Visuelle Ereignisgrenzen")

df = pd.read_csv(
    DATA / "time_baseline.csv",
    dtype={"event_id": "Int64"}
)

candidates = pd.read_csv(
    DATA / "hybrid_candidates.csv"
)

if candidates.empty:
    st.info("Keine Kandidaten vorhanden.")
    st.stop()


@st.cache_data(max_entries=256, show_spinner=False)
def thumbnail(path):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        image.thumbnail((400, 300))

        buffer = BytesIO()
        image.convert("RGB").save(buffer, format="JPEG")
        return buffer.getvalue()


# ML-gestuetzte Kandidatenauswahl

review_mode = st.sidebar.selectbox(
    "Kandidatenauswahl",
    options=["Alle Kandidaten"] + MODES
)

if review_mode != "Alle Kandidaten":

    prediction_file = (
        DATA / "ml_boundary_predictions.csv"
    )

    if not prediction_file.exists():
        st.warning(
            "Bitte zuerst das ML-Modell trainieren."
        )
        st.stop()

    predictions = pd.read_csv(prediction_file)

    reviews = load_reviews(
        DATA / "notes.sqlite3"
    )

    candidates = rank_pending(
        candidates,
        predictions,
        reviews,
        review_mode
    )

    st.sidebar.metric(
        "Offene Kandidaten",
        len(candidates)
    )

    if candidates.empty:
        st.info(
            "Keine weiteren Kandidaten "
            "in diesem Modus vorhanden."
        )
        st.stop()



def candidate_label(i):
    row = candidates.iloc[i]

    return (
        f"Ereignis {int(row['event_id'])} | "
        f"Foto {int(row['cut_before_photo'])} | "
        f"{row['source']} | "
        f"{row['gap_seconds'] / 60:.1f} min | "
        f"Score: {row['score']:.3f}"
    )


selected = st.selectbox(
    "Mögliche Ereignisgrenze",
    options=range(len(candidates)),
    format_func=candidate_label
)

row = candidates.iloc[selected]

event_id = int(row["event_id"])
cut = int(row["cut_before_photo"]) - 1

group = df[
    df["event_id"] == event_id
].reset_index(drop=True)

if (
    not 0 < cut < len(group)
    or group.iloc[cut - 1]["SourceFile"] != row["left_file"]
    or group.iloc[cut]["SourceFile"] != row["right_file"]
):
    st.error("Kandidat passt nicht zur ursprünglichen Gruppe.")
    st.stop()

st.metric("Change-Point-Score", f"{row['score']:.3f}")

st.caption(
    f"Ereignis {event_id} mit {len(group)} Fotos. "
    f"Mögliche Trennung vor Foto {cut + 1}."
)

times = pd.to_datetime(
    group["timestamp_utc"],
    utc=True,
    errors="coerce"
)

gap = (
    times.iloc[cut] - times.iloc[cut - 1]
).total_seconds()

left_span = (
    times.iloc[cut - 1]
    - times.iloc[max(0, cut - 12)]
).total_seconds()

right_span = (
    times.iloc[min(len(group) - 1, cut + 11)]
    - times.iloc[cut]
).total_seconds()

col1, col2, col3 = st.columns(3)

col1.metric(
    "Zeitabstand",
    f"{gap:.1f} s"
)

col2.metric(
    "Dauer linkes Fenster",
    f"{left_span / 60:.1f} min"
)

col3.metric(
    "Dauer rechtes Fenster",
    f"{right_span / 60:.1f} min"
)

def show_photos(photos):
    for i in range(0, len(photos), 4):
        columns = st.columns(4)

        for column, (_, photo) in zip(
            columns,
            photos.iloc[i:i + 4].iterrows()
        ):
            with column:
                try:
                    st.image(thumbnail(photo["SourceFile"]))
                    st.caption(photo["DateTimeOriginal"])
                except (OSError, ValueError):
                    st.warning("Bild nicht verfügbar")


view_cut = st.number_input(
    "Trennung vor Foto",
    min_value=2,
    max_value=len(group),
    value=cut + 1,
    step=1,
    key=f"position_{row['left_file']}"
) - 1

st.caption(
    f"Ursprünglicher Vorschlag: vor Foto {cut + 1}. "
    f"Aktuelle Vorschau: vor Foto {view_cut + 1}."
)

st.subheader("Vor dem möglichen Szenenwechsel")
show_photos(
    group.iloc[max(0, view_cut - 8):view_cut]
)

st.divider()

st.subheader("Nach dem möglichen Szenenwechsel")
show_photos(
    group.iloc[view_cut:view_cut + 8]
)
st.divider()

# Bewertungen dauerhaft speichern
with closing(sqlite3.connect(DATA / "notes.sqlite3")) as conn, conn:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS boundary_reviews (
            left_file TEXT NOT NULL,
            right_file TEXT NOT NULL,
            event_id INTEGER,
            score REAL,
            rating TEXT,
            PRIMARY KEY (left_file, right_file)
        )
    """)

    previous = conn.execute("""
        SELECT rating FROM boundary_reviews
        WHERE left_file = ? AND right_file = ?
    """, (row["left_file"], row["right_file"])).fetchone()

options = [
    "Noch nicht bewertet",
    "Sinnvolle Ereignisgrenze",
    "Ereigniswechsel, aber falsche Position",
    "Kein Ereigniswechsel",
    "Unsicher"
]

rating = st.radio(
    "Wie beurteilst du diese Grenze?",
    options,
    index=options.index(previous[0]) if previous else 0,
    key=f"rating_{row['left_file']}_{row['right_file']}",
    disabled=view_cut != cut
)

if view_cut != cut:
    st.info("Die Vorschau ist verschoben. Stelle sie fuer die Bewertung "
            "des Originalvorschlags auf die urspruengliche Position zurueck. "
            "Eine korrigierte Position kannst du separat speichern.")

if st.button(
    "Bewertung speichern",
    disabled=rating == options[0] or view_cut != cut
):
    with closing(sqlite3.connect(DATA / "notes.sqlite3")) as conn, conn:
        conn.execute("""
            INSERT INTO boundary_reviews
            (left_file, right_file, event_id, score, rating)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(left_file, right_file) DO UPDATE SET
                rating = excluded.rating,
                score = excluded.score
        """, (
            row["left_file"],
            row["right_file"],
            event_id,
            float(row["score"]),
            rating
        ))

    st.success("Bewertung gespeichert.")



if view_cut != cut:

    st.caption(
        "Speichere hier die korrigierte Position. "
        "Die bisherige Bewertung bezieht sich "
        "weiterhin auf den ursprünglichen Vorschlag."
    )

    if st.button("Korrigierte Grenze speichern"):

        corrected_left = group.iloc[
            view_cut - 1
        ]["SourceFile"]

        corrected_right = group.iloc[
            view_cut
        ]["SourceFile"]

        with closing(sqlite3.connect(
            DATA / "notes.sqlite3"
        )) as conn, conn:

            conn.execute("""
                CREATE TABLE IF NOT EXISTS
                boundary_corrections (
                    original_left TEXT NOT NULL,
                    original_right TEXT NOT NULL,
                    corrected_left TEXT NOT NULL,
                    corrected_right TEXT NOT NULL,
                    event_id INTEGER,
                    PRIMARY KEY (
                        original_left,
                        original_right
                    )
                )
            """)

            conn.execute("""
                INSERT OR REPLACE INTO
                boundary_corrections
                VALUES (?, ?, ?, ?, ?)
            """, (
                row["left_file"],
                row["right_file"],
                corrected_left,
                corrected_right,
                event_id
            ))

        st.success("Korrigierte Position gespeichert.")

st.divider()
st.subheader("Ereignis tatsächlich aufteilen")

# Aktuell ausgewählte Trennposition
left = group.iloc[view_cut - 1]["SourceFile"]
right = group.iloc[view_cut]["SourceFile"]

try:
    with closing(sqlite3.connect(
        DATA / "notes.sqlite3"
    )) as conn, conn:

        current, current_groups, current_keys, current_notes = (
            load_state(df, conn)
        )

        source_id, to_move = plan_split(
            current,
            current_groups,
            left,
            right
        )

    st.write(
        f"Aktuelles Ereignis: {source_id}"
    )

    st.write(
        f"{len(to_move)} Fotos werden "
        "in ein neues Ereignis verschoben."
    )

    new_title = st.text_input(
        "Name des neuen Ereignisses",
        key=f"split_title_{right}"
    )

    if st.button(
        "Ereignis an dieser Stelle aufteilen",
        key=f"split_{right}"
    ):
        new_id, count = split_at_boundary(
            df,
            DATA / "notes.sqlite3",
            left,
            right,
            new_title
        )

        st.success(
            f"Ereignis {new_id} mit "
            f"{count} Fotos erstellt."
        )

except ValueError as error:
    st.info(str(error))


st.divider()
st.subheader("Ereignisse verschmelzen")

if "merge_message" in st.session_state:
    st.success(st.session_state.pop("merge_message"))

# Aktuellen Stand aller Ereignisse laden
with closing(sqlite3.connect(
    DATA / "notes.sqlite3"
)) as conn, conn:

    merge_df, merge_groups, merge_keys, merge_notes = (
        load_state(df, conn)
    )


def merge_chronology(eid):
    times = merge_groups[eid]["timestamp_utc"].dropna()

    return (
        times.empty,
        times.min() if not times.empty else "",
        eid
    )


# Nur nichtleere, zugeordnete Ereignisse anbieten
active_ids = sorted(
    [
        eid for eid, photos in merge_groups.items()
        if eid != 0 and not photos.empty
    ],
    key=merge_chronology
)


def merge_label(eid):

    if eid is None:
        return "Bitte Ereignis auswählen"

    photos = merge_groups[eid]

    title = merge_notes.get(
        merge_keys[eid], ("", "")
    )[0]

    title = title or f"Ereignis {eid}"

    times = photos["DateTimeOriginal"].dropna()

    date = (
        str(times.iloc[0])[:16]
        if not times.empty
        else "Zeit unbekannt"
    )

    return f"{date} | {title} ({len(photos)} Fotos)"


if len(active_ids) < 2:

    st.info("Nicht genügend Ereignisse vorhanden.")

else:

    assignments = merge_df.set_index(
        "SourceFile"
    )["current_event_id"]

    left_id = int(assignments[left])
    right_id = int(assignments[right])

    default_source = (
        right_id if right_id in active_ids
        else left_id if left_id in active_ids
        else active_ids[0]
    )

    if left_id == right_id:
        st.info(
            "Die Fotos an dieser Grenze gehören "
            "bereits zum selben Ereignis. "
            "Du kannst es mit einem anderen "
            "Ereignis verschmelzen."
        )

    merge_source = st.selectbox(
        "Dieses Ereignis verschieben",
        options=active_ids,
        index=active_ids.index(default_source),
        format_func=merge_label,
        key=f"merge_source_{left}_{right}"
    )

    target_options = [None] + [
        eid for eid in active_ids
        if eid != merge_source
    ]

    default_target = None

    if left_id != right_id:
        if merge_source == right_id:
            if left_id in target_options:
                default_target = left_id
        elif merge_source == left_id:
            if right_id in target_options:
                default_target = right_id

    merge_target = st.selectbox(
        "In dieses Ereignis integrieren",
        options=target_options,
        index=target_options.index(default_target),
        format_func=merge_label,
        key=f"merge_target_{left}_{right}_{merge_source}"
    )

    if merge_target is not None:

        source_count = len(merge_groups[merge_source])
        target_count = len(merge_groups[merge_target])

        st.write(
            f"{source_count} + {target_count} Fotos"
            f" = {source_count + target_count} Fotos"
        )

        st.caption(
            "Der Name des Zielereignisses bleibt "
            "erhalten, sofern vorhanden. "
            "Die Notizen werden zusammengeführt."
        )

        if st.button(
            "Ereignisse tatsächlich verschmelzen",
            key=f"merge_button_{merge_source}_{merge_target}"
        ):
            try:
                count = merge_events(
                    df,
                    DATA / "notes.sqlite3",
                    merge_source,
                    merge_target
                )

                st.session_state["merge_message"] = (
                    f"{count} Fotos erfolgreich in "
                    f"Ereignis {merge_target} integriert."
                )

                st.rerun()

            except ValueError as error:
                st.error(str(error))

