from pathlib import Path
from contextlib import closing
from io import BytesIO
import sqlite3

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from src.event_store import load_state
from src.sections import read_sections, create_section, save_section

DATA = Path(__file__).resolve().parents[1] / 'data'
DB = DATA / 'notes.sqlite3'

st.set_page_config(page_title='Reisechronik', layout='wide')
st.title('Reisechronik')
st.caption('Reiseabschnitte verbinden Ereignisse, ohne Fotos zu verschieben.')

if 'section_message' in st.session_state:
    st.success(st.session_state.pop('section_message'))

baseline = pd.read_csv(DATA / 'time_baseline.csv', dtype={'event_id': 'Int64'})
with closing(sqlite3.connect(DB)) as conn, conn:
    df, groups, keys, notes = load_state(baseline, conn)
    sections, memberships = read_sections(conn)


def first_time(eid):
    return pd.to_datetime(
        groups[eid]['timestamp_utc'], utc=True, errors='coerce'
    ).min()


def chronology(eid):
    t = first_time(eid)
    return (pd.isna(t), 0 if pd.isna(t) else t.value, eid)


active = sorted(
    (eid for eid in groups if eid != 0 and not groups[eid].empty),
    key=chronology
)
active_keys = [keys[eid] for eid in active]


def event_title(eid):
    title, _ = notes.get(keys[eid], ('', ''))
    return title or f'Ereignis {eid}'


def event_label(eid):
    times = groups[eid]['DateTimeOriginal'].dropna()
    date = str(times.iloc[0])[:16] if not times.empty else 'Zeit unbekannt'
    return f'{date} | {event_title(eid)} (E{eid}, {len(groups[eid])} Fotos)'


section_events = {
    sid: [eid for eid in active if memberships.get(keys[eid]) == sid]
    for sid in sections
}
unassigned = [eid for eid in active if memberships.get(keys[eid]) not in sections]

c1, c2, c3 = st.columns(3)
c1.metric('Reiseabschnitte', len(sections))
c2.metric('Aktive Ereignisse', len(active))
c3.metric('Ohne Reiseabschnitt', len(unassigned))
st.caption(f'{len(groups.get(0, []))} Fotos ohne Ereignis bleiben separat in der Hauptanwendung.')

with st.expander('Neuen Reiseabschnitt anlegen', expanded=not sections):
    with st.form('create_section', clear_on_submit=True):
        title = st.text_input('Name', placeholder='z. B. Ausflug in die Natur')
        note = st.text_area('Erinnerungen zum gesamten Abschnitt')
        submitted = st.form_submit_button('Abschnitt anlegen')
    if submitted:
        try:
            with closing(sqlite3.connect(DB)) as conn, conn:
                create_section(conn, title, note)
            st.session_state['section_message'] = 'Reiseabschnitt angelegt.'
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))

if sections:
    st.subheader('Reiseabschnitt bearbeiten')
    sid = st.selectbox(
        'Abschnitt', options=list(sections),
        format_func=lambda x: f'{sections[x][0]} ({len(section_events[x])} Ereignisse)'
    )
    with st.form(f'edit_section_{sid}'):
        title = st.text_input('Name des Reiseabschnitts', value=sections[sid][0])
        note = st.text_area('Erinnerungen', value=sections[sid][1])
        selected = st.multiselect(
            'Zugehörige Ereignisse', options=active,
            default=section_events[sid], format_func=event_label
        )
        st.caption('Ein Ereignis gehört höchstens zu einem Abschnitt. '
                   'Ist es bereits einem anderen zugeordnet, wird es beim Speichern umgehängt. '
                   'Entfernte Ereignisse bleiben als eigenstaendige Ereignisse erhalten.')
        saved = st.form_submit_button('Abschnitt speichern')
    if saved:
        try:
            with closing(sqlite3.connect(DB)) as conn, conn:
                # Validate against current event state, not just the rendered page.
                conn.execute('BEGIN IMMEDIATE')
                _, fresh_groups, fresh_keys, _ = load_state(baseline, conn)
                fresh_active = {fresh_keys[eid] for eid in fresh_groups
                                if eid != 0 and not fresh_groups[eid].empty}
                if fresh_active != set(active_keys):
                    raise ValueError('Die Ereignisse haben sich geändert. Bitte Seite neu laden.')
                save_section(conn, sid, title, note, fresh_active,
                             [keys[eid] for eid in selected])
            st.session_state['section_message'] = 'Reiseabschnitt gespeichert.'
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))

st.divider()
st.subheader('Deine Reise im Überblick')
st.caption('Abschnitte sind nach ihrem ersten Ereignis sortiert. Innerhalb eines Abschnitts erscheinen die Ereignisse chronologisch.')

@st.cache_data(max_entries=256, show_spinner=False)
def thumbnail(path):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        image.thumbnail((360, 240))
        buffer = BytesIO()
        image.convert('RGB').save(buffer, format='JPEG')
        return buffer.getvalue()

# Only load pictures for one selected section (not for every collapsed expander).
preview_options = [None] + [sid for sid in sections if section_events[sid]] + [0]
preview = st.selectbox(
    'Vorschaubilder anzeigen für', options=preview_options,
    format_func=lambda x: 'Keine' if x is None else (
        'Ereignisse ohne Abschnitt' if x == 0 else sections[x][0]
    )
)


def show_events(ids, show_images=False):
    if not ids:
        st.caption('Noch keine Ereignisse zugeordnet.')
    for eid in ids:
        st.markdown(f'**{event_label(eid)}**')
        _, note = notes.get(keys[eid], ('', ''))
        if note:
            st.text(note)
        if show_images:
            paths = groups[eid]['SourceFile'].tolist()
            positions = sorted({0, len(paths) // 2, len(paths) - 1})
            for col, pos in zip(st.columns(len(positions)), positions):
                with col:
                    try:
                        st.image(thumbnail(paths[pos]))
                    except (OSError, ValueError):
                        st.caption('Bild nicht verfügbar')


def section_order(sid):
    ids = section_events[sid]
    return (not ids, chronology(ids[0]) if ids else (True, 0, 0), sid)


for sid in sorted(sections, key=section_order):
    ids = section_events[sid]
    title, note = sections[sid]
    count = sum(len(groups[eid]) for eid in ids)
    with st.expander(f'{title} | {len(ids)} Ereignisse | {count} Fotos', expanded=preview == sid):
        if note:
            st.text(note)
        show_events(ids, show_images=preview == sid)

with st.expander(f'Ohne Reiseabschnitt ({len(unassigned)} Ereignisse)', expanded=not sections or preview == 0):
    show_events(unassigned, show_images=preview == 0)

st.caption('Neue Ereignisse nach einer Aufteilung müssen einem Abschnitt bei Bedarf manuell zugeordnet werden. '
           'Bei einer Verschmelzung bleibt der Abschnitt des Zielereignisses erhalten; leere Ereignisse werden ausgeblendet.')
