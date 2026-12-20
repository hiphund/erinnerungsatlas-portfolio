from pathlib import Path
from io import BytesIO
from contextlib import closing
import sqlite3

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from src.event_store import load_state, merge_events
from src.merge_candidates import rank_candidates, load_reviews, save_review

DATA = Path(__file__).resolve().parents[1] / 'data'
DB = DATA / 'notes.sqlite3'

st.set_page_config(page_title='Ereignisse verbinden', layout='wide')
st.title('Ereignisse verbinden')
st.caption('Benachbarte Ereignisse vergleichen und gemeinsam entscheiden, ob sie zusammengehören.')

if 'merge_suggestion_message' in st.session_state:
    st.success(st.session_state.pop('merge_suggestion_message'))

baseline = pd.read_csv(DATA / 'time_baseline.csv', dtype={'event_id': 'Int64'})
with closing(sqlite3.connect(DB)) as conn, conn:
    current, groups, keys, notes = load_state(baseline, conn)


@st.cache_data(show_spinner=False)
def load_embeddings(filename, modified_ns):
    with np.load(filename, allow_pickle=False) as data:
        return data['embeddings'], data['paths']


@st.cache_data(max_entries=256, show_spinner=False)
def thumbnail(path):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        image.thumbnail((500, 350))
        buffer = BytesIO()
        image.convert('RGB').save(buffer, format='JPEG')
        return buffer.getvalue()


embedding_file = DATA / 'embeddings.npz'
if not embedding_file.exists():
    st.error('data/embeddings.npz fehlt.')
    st.stop()

V, paths = load_embeddings(str(embedding_file), embedding_file.stat().st_mtime_ns)
max_hours = st.slider('Maximaler Zeitabstand (Stunden)', 1, 48, 16)
show_reviewed = st.checkbox('Bereits bewertete Paare anzeigen')

try:
    candidates, stats = rank_candidates(groups, keys, V, paths, max_hours=max_hours)
except ValueError as error:
    st.error(str(error))
    st.stop()

reviews = load_reviews(DB)
labels = {'same': 'Zusammengehörig', 'different': 'Getrennt lassen', 'unsure': 'Unsicher'}
visible = [c for c in candidates if show_reviewed or c['pair_id'] not in reviews]

col1, col2, col3 = st.columns(3)
col1.metric('Mögliche Paare', len(candidates))
col2.metric('Noch offen', sum(c['pair_id'] not in reviews for c in candidates))
col3.metric('Bewertungen insgesamt', len(reviews))

st.caption(
    f"Nicht berücksichtigt: {stats['too_far']} Paare mit zu großer Zeitlücke, "
    f"{stats['overlap']} überlappende Paare, "
    f"{stats['without_embeddings']} Paare ohne brauchbare Embeddings, "
    f"{stats['without_time']} Ereignisse ohne Aufnahmezeit."
)

if not visible:
    st.info('Keine offenen Kandidaten. Ändere bei Bedarf den Zeitabstand oder zeige bewertete Paare an.')
    st.stop()


def title(eid):
    return notes.get(keys[eid], ('', ''))[0] or f'Ereignis {eid}'


by_id = {c['pair_id']: c for c in visible}


def candidate_label(pair_id):
    c = by_id[pair_id]
    reviewed = labels.get(reviews.get(pair_id), '')
    status = f' | {reviewed}' if reviewed else ''
    return (
        f"{title(c['left_id'])} + {title(c['right_id'])} | "
        f"Score {c['score']:.3f} | {c['gap_hours']:.2f} Std.{status}"
    )


selected = st.selectbox('Ereignispaar', options=list(by_id), format_func=candidate_label)
c = by_id[selected]

col1, col2, col3, col4 = st.columns(4)
col1.metric('Score', f"{c['score']:.3f}")
col2.metric('Global', f"{c['global_similarity']:.3f}")
col3.metric('Lokal', f"{c['local_similarity']:.3f}")
col4.metric('Zeitlücke', f"{c['gap_hours']:.2f} Std.")
st.caption('Der Score dient nur der Sortierung, nicht als Wahrscheinlichkeit.')


def show_event(eid, photo_paths, edge):
    st.subheader(title(eid))
    st.caption(f'{len(groups[eid])} Fotos · {edge}')
    note = notes.get(keys[eid], ('', ''))[1]
    if note:
        st.text(note)
    columns = st.columns(2)
    for i, path in enumerate(photo_paths):
        with columns[i % 2]:
            try:
                st.image(thumbnail(path))
            except (OSError, ValueError):
                st.warning('Bild nicht verfügbar.')


left_col, right_col = st.columns(2)
with left_col:
    show_event(c['left_id'], c['left_preview'], 'letzte Fotos')
with right_col:
    show_event(c['right_id'], c['right_preview'], 'erste Fotos')

st.divider()
st.caption(f"Bei einer Verschmelzung bleiben {c['left_count'] + c['right_count']} Fotos im früheren Ereignis; die Notizen werden zusammengeführt.")
if selected in reviews:
    st.write('Bisherige Bewertung: ' + labels[reviews[selected]])

left, middle, right = st.columns(3)
with left:
    if st.button('Zusammengehörig – verschmelzen', key=f'merge_{selected}'):
        try:
            # Bewertung ist eine separate menschliche Entscheidung.
            # Sie bleibt auch erhalten, wenn die Verschmelzung scheitert.
            save_review(DB, c, 'same')
            count = merge_events(baseline, DB, c['right_id'], c['left_id'])
            st.session_state['merge_suggestion_message'] = f'{count} Fotos erfolgreich integriert.'
            st.rerun()
        except (ValueError, sqlite3.Error) as error:
            st.error(f'Verschmelzung oder Speicherung fehlgeschlagen: {error}. Prüfe den aktuellen Zustand vor einem erneuten Versuch.')
with middle:
    if st.button('Getrennt lassen', key=f'different_{selected}'):
        save_review(DB, c, 'different')
        st.session_state['merge_suggestion_message'] = 'Als getrennte Erlebnisse gespeichert.'
        st.rerun()
with right:
    if st.button('Unsicher', key=f'unsure_{selected}'):
        save_review(DB, c, 'unsure')
        st.session_state['merge_suggestion_message'] = 'Als unsicher gespeichert.'
        st.rerun()
