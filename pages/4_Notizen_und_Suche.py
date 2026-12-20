"""Local semantic note search and experimental section classification."""
import sqlite3
from contextlib import closing
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from src.event_store import load_state
from src.sections import read_sections
from src.semantic_notes import (
    MODEL_NAME, description, text_index, search, unit, event_features,
    rank_sections, assign_unassigned,
)

DATA = Path(__file__).resolve().parents[1] / 'data'
DB = DATA / 'notes.sqlite3'
st.set_page_config(page_title='Notizen und Suche', layout='wide')
st.title('Notizen und Suche')
st.caption('Lokale Textsuche und experimentelle Zuordnung zu Reiseabschnitten. Keine automatische Verschiebung von Fotos.')
if 'semantic_message' in st.session_state:
    st.success(st.session_state.pop('semantic_message'))

baseline = pd.read_csv(DATA / 'time_baseline.csv', dtype={'event_id': 'Int64'})
with closing(sqlite3.connect(DB)) as conn, conn:
    _, groups, keys, notes = load_state(baseline, conn)
    sections, memberships = read_sections(conn)

active = [eid for eid in groups if eid != 0 and not groups[eid].empty]
event_memberships = {eid: memberships[keys[eid]] for eid in active
                     if memberships.get(keys[eid]) in sections}
event_texts = {eid: description(*notes.get(keys[eid], ('', ''))) for eid in active}
section_texts = {sid: description(*value) for sid, value in sections.items()}


def event_label(eid):
    title = notes.get(keys[eid], ('', ''))[0] or f'Ereignis {eid}'
    times = groups[eid]['DateTimeOriginal'].dropna()
    date = str(times.iloc[0])[:16] if not times.empty else 'Zeit unbekannt'
    return f'{date} | {title} (E{eid}, {len(groups[eid])} Fotos)'


def chronology(eid):
    t = pd.to_datetime(groups[eid]['timestamp_utc'], format='mixed', utc=True,
                       errors='coerce').min()
    return (pd.isna(t), 0 if pd.isna(t) else t.value, eid)


active.sort(key=chronology)


@st.cache_resource(show_spinner='Lade lokales Textmodell ...')
def load_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME, device='cpu')


@st.cache_data(show_spinner=False, max_entries=16)
def encode_texts(texts):
    return load_model().encode(list(texts), normalize_embeddings=True,
                               convert_to_numpy=True, show_progress_bar=False)


def encode(texts):
    return encode_texts(tuple(texts))


@st.cache_data(show_spinner=False, max_entries=256)
def thumbnail(path):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        image.thumbnail((360, 240))
        buffer = BytesIO()
        image.convert('RGB').save(buffer, format='JPEG')
        return buffer.getvalue()


def preview(eid):
    paths = groups[eid]['SourceFile'].tolist()
    positions = sorted({0, len(paths) // 2, len(paths) - 1})
    for col, pos in zip(st.columns(len(positions)), positions):
        with col:
            try:
                st.image(thumbnail(paths[pos]))
            except (OSError, ValueError):
                st.caption('Bild nicht verfügbar')


c1, c2, c3 = st.columns(3)
c1.metric('Beschriebene Ereignisse', sum(bool(t) for t in event_texts.values()))
c2.metric('Reiseabschnitte', len(sections))
c3.metric('Ohne Reiseabschnitt', len(active) - len(event_memberships))

mode = st.radio('Funktion', ['Erinnerungen suchen', 'Reiseabschnitt finden'], horizontal=True)
if mode == 'Erinnerungen suchen':
    st.caption('Durchsucht Namen und Notizen, nicht den Bildinhalt.')
    query = st.text_input('Wonach suchst du?', placeholder='z. B. Fahrt in die Berge')
    if not query.strip():
        st.stop()
    if not any(event_texts.values()) and not any(section_texts.values()):
        st.info('Bitte zuerst Ereignisse oder Abschnitte beschreiben.')
        st.stop()
    try:
        q = unit(encode([query.strip()])[0])
        event_hits = search(q, text_index(event_texts, encode))
        section_hits = search(q, text_index(section_texts, encode))
    except ImportError as exc:
        st.error(f'Textbibliothek fehlt oder ist inkompatibel: {exc}')
        st.stop()
    st.subheader('Passende Ereignisse')
    if not event_hits:
        st.info('Noch keine Ereignisnotizen vorhanden.')
    for eid, score in event_hits[:5]:
        with st.expander(f'{event_label(eid)} | Ähnlichkeit: {score:.3f}'):
            st.text(event_texts[eid])
            preview(eid)
    st.subheader('Passende Reiseabschnitte')
    for sid, score in section_hits[:5]:
        with st.expander(f'{sections[sid][0]} | Ähnlichkeit: {score:.3f}'):
            st.text(section_texts[sid])
    st.caption('Eine hohe Textähnlichkeit garantiert keinen tatsächlichen Zusammenhang.')
    st.stop()

if not sections or not active:
    st.info('Bitte zuerst Reiseabschnitte und Ereignisse anlegen.')
    st.stop()

include_assigned = st.checkbox('Bereits zugeordnete Ereignisse zum Testen anzeigen')
options = active if include_assigned else [eid for eid in active if eid not in event_memberships]
if not options:
    st.info('Keine Ereignisse ohne Abschnitt. Aktiviere den Testmodus.')
    st.stop()

eid = st.selectbox('Ereignis', options=options, format_func=event_label)
if eid in event_memberships:
    st.caption(f'Bisherige Zuordnung: {sections[event_memberships[eid]][0]} (Testmodus)')
st.text(event_texts[eid] or 'Keine Notiz vorhanden.')
preview(eid)

# Missing notes do not trigger a model download; image and time can still be used.
try:
    event_vectors = text_index({eid: event_texts[eid]}, encode)
    section_vectors = text_index(section_texts, encode) if event_vectors else {}
except ImportError as exc:
    st.error(f'Textbibliothek fehlt oder ist inkompatibel: {exc}')
    st.stop()

@st.cache_data(show_spinner=False)
def load_image_vectors(filename, mtime_ns):
    with np.load(filename, allow_pickle=False) as data:
        return data['embeddings'], data['paths']


embedding_file = DATA / 'embeddings.npz'
if not embedding_file.exists():
    st.error('data/embeddings.npz fehlt. Bitte vorhandene Bild-Embeddings bereitstellen.')
    st.stop()
V, paths = load_image_vectors(str(embedding_file), embedding_file.stat().st_mtime_ns)
features = event_features(groups, V, paths)
rows, used = rank_sections(eid, features, event_vectors, section_vectors,
                           sections, event_memberships)

if not used:
    st.warning('Keine gemeinsame Merkmalsbasis für alle Abschnitte. '
               'Ergänze eine Ereignisnotiz oder ordne jedem Abschnitt mindestens ein anderes Ereignis zu.')
else:
    labels = {'text': 'Text', 'image': 'Bild', 'time': 'Zeit'}
    st.caption('Für den kombinierten Score verwendet: ' + ', '.join(labels[x] for x in used) +
               '. Fehlende Merkmale werden nicht als 0 gewertet.')

st.subheader('Vergleich der Reiseabschnitte')
table = pd.DataFrame([{
    'Abschnitt': sections[row['section_id']][0],
    'Score': row['score'], 'Text': row['text'], 'Bild': row['image'],
    'Zeitabstand (h)': row['gap_hours'], 'Referenzereignisse': row['reference_events'],
} for row in rows])
st.dataframe(table.round(3), hide_index=True)
st.caption('Experimentelle Rangfolge, keine Wahrscheinlichkeiten. Bei bereits zugeordneten Ereignissen wird das ausgewählte Ereignis aus den Bild- und Zeitreferenzen entfernt.')
if eid not in event_memberships and used:
    target = st.selectbox('Reiseabschnitt selbst auswählen', options=[None] + [r['section_id'] for r in rows],
                          format_func=lambda sid: 'Bitte auswählen' if sid is None else sections[sid][0],
                          key=f'semantic_target_{keys[eid]}')
    if st.button('Zuordnung bestaetigen', disabled=target is None):
        try:
            assign_unassigned(baseline, DB, keys[eid], target,
                              groups[eid]['SourceFile'].astype(str).tolist())
            st.session_state['semantic_message'] = 'Reiseabschnitt zugeordnet. Fotos und Notizen sind unverändert.'
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))
elif eid in event_memberships:
    st.caption('Testmodus: Deine gespeicherte Zuordnung bleibt unverändert.')
