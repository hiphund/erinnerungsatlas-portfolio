"""Streamlit page: build an independent photobook from the existing Atlas."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
import sqlite3

import streamlit as st
from PIL import Image, ImageOps

from src.photobook import (read_atlas, load_book, save_book, import_new,
                           add_chapter, move_entry, shift, update_selection,
                           add_current_photos, book_stats, included_chapters,
                           export_zip)

DATA = Path(__file__).resolve().parents[1] / 'data'
DRAFT = DATA / 'photobook.json'
PAGE_SIZE = 24

st.set_page_config(page_title='Fotobuch-Werkstatt', layout='wide')
st.title('Fotobuch-Werkstatt')
st.caption('Deine Reise erzählen: Kapitel, Ereignisse, persönliche Texte und selbst ausgewählte Fotos. Der Entwurf ist unabhängig von der Reisechronik.')


def revision(*values):
    return sha256(json.dumps(values, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]


def persist(message):
    try:
        save_book(book, DRAFT)
    except (OSError, ValueError) as exc:
        st.error(f'Entwurf konnte nicht gespeichert werden: {exc}')
        st.stop()
    st.session_state['book_message'] = message
    st.rerun()


@st.cache_data(show_spinner=False, max_entries=256)
def thumbnail(path, modified):
    with Image.open(path) as original:
        im = ImageOps.exif_transpose(original)
        im.thumbnail((520, 360))
        buf = BytesIO()
        im.convert('RGB').save(buf, format='JPEG', quality=83)
        return buf.getvalue()


def picture(path):
    try:
        st.image(thumbnail(path, Path(path).stat().st_mtime_ns), use_container_width=True)
    except (OSError, ValueError):
        st.warning('Foto nicht lesbar: ' + Path(path).name)


try:
    book = load_book(DRAFT)
except (OSError, ValueError) as exc:
    st.error(f'Buchentwurf konnte nicht gelesen werden: {exc}. Bitte die Datei sichern und prüfen.')
    st.stop()

# A missing atlas does not prevent editing an existing book.
source_error = None
try:
    records = read_atlas(DATA)
except (OSError, ValueError, KeyError, sqlite3.Error) as exc:
    source_error = str(exc)
    records = []
source = {r['event_key']: r for r in records}
known = {e['event_key'] for c in book['chapters'] for e in c['entries']}
new_count = sum(r['event_key'] not in known for r in records)

if 'book_message' in st.session_state:
    st.success(st.session_state.pop('book_message'))

with st.expander('Atlas → Buchentwurf', expanded=not book['chapters']):
    if source_error:
        st.warning('Atlas konnte nicht gelesen werden: ' + source_error)
    else:
        st.write(f'{len(records)} aktive Ereignisse im Atlas · {new_count} noch nicht im Buchentwurf.')
    st.caption('Reiseabschnitte werden zu Kapiteln. Ereignisse ohne Abschnitt werden nach ihrem Starttag gruppiert. Leere und noch nicht zugeordnete Ereignisgruppen werden nicht übernommen. Es werden keine Bilder automatisch ausgewählt.')
    st.caption('Der Import ergänzt nur neue Ereignisse. Bereits bearbeitete Texte, Kapitelreihenfolge und Fotoauswahl bleiben erhalten.')
    if st.button('Buchentwurf aus Atlas anlegen' if not book['chapters'] else 'Neue Ereignisse aus Atlas ergänzen',
                 disabled=not new_count, key='book_import'):
        n = import_new(book, records)
        persist(f'{n} Ereignisse in den Buchentwurf übernommen.')

stats = book_stats(book)
a, b, c = st.columns(3)
a.metric('Kapitel im Buch', stats['chapters'])
b.metric('Eingebundene Ereignisse', stats['entries'])
c.metric('Ausgewählte Fotos', stats['photos'])
if stats['duplicates']:
    st.caption(f'{stats["duplicates"]} zusätzliche Bildverwendung(en) im Buch. Ein Foto kann bewusst mehrfach vorkommen, etwa nach einer Aufteilung im Atlas.')

mode = st.sidebar.radio('Arbeitsbereich', ['Kapitel und Ereignisse', 'Buchvorschau und Export'], key='book_mode')

if mode == 'Kapitel und Ereignisse':
    with st.expander('Buchtitel bearbeiten'):
        with st.form('book_title_' + revision(book['title'], book['subtitle'])):
            title = st.text_input('Buchtitel', value=book['title'])
            subtitle = st.text_area('Untertitel oder Widmung', value=book['subtitle'])
            saved = st.form_submit_button('Buchtitel speichern')
        if saved:
            book['title'] = title.strip() or 'Unsere Reise'
            book['subtitle'] = subtitle
            persist('Buchtitel gespeichert.')
    with st.expander('Eigenes Kapitel anlegen'):
        with st.form('book_new_chapter', clear_on_submit=True):
            title = st.text_input('Kapitelname')
            note = st.text_area('Einleitung zum Kapitel')
            submitted = st.form_submit_button('Kapitel hinzufügen')
        if submitted:
            if not title.strip():
                st.warning('Bitte gib einen Kapitelnamen ein.')
            else:
                add_chapter(book, title, note)
                persist('Kapitel angelegt.')
    if not book['chapters']:
        st.info('Übernimm zuerst Ereignisse aus dem Atlas oder lege ein Kapitel an.')
        st.stop()
    st.subheader('Kapitel bearbeiten')
    chapters = {c['id']: c for c in book['chapters']}
    chapter_ids = list(chapters)
    st.caption('Änderungen in Formularen mit dem jeweiligen Speicherbutton bestätigen, bevor du zu einem anderen Ereignis oder einer anderen Fotoseite wechselst.')
    cid = st.selectbox('Kapitel auswählen', chapter_ids, key='book_chapter',
                       format_func=lambda k: f'{chapter_ids.index(k)+1}. {chapters[k]["title"]} ({len(chapters[k]["entries"])} Ereignisse)')
    chapter = chapters[cid]
    pos = chapter_ids.index(cid)
    a, b = st.columns(2)
    if a.button('Kapitel nach oben', disabled=pos == 0, key=f'book_c_up_{cid}'):
        shift(book['chapters'], cid, -1)
        persist('Kapitelreihenfolge geändert.')
    if b.button('Kapitel nach unten', disabled=pos == len(chapter_ids)-1, key=f'book_c_down_{cid}'):
        shift(book['chapters'], cid, 1)
        persist('Kapitelreihenfolge geändert.')
    with st.expander('Kapitelüberschrift und Einleitung'):
        with st.form('book_chapter_text_' + revision(cid, chapter['title'], chapter['note'])):
            title = st.text_input('Kapitelname', value=chapter['title'])
            note = st.text_area('Kapiteleinleitung', value=chapter['note'], height=150)
            saved = st.form_submit_button('Kapiteltexte speichern')
        if saved:
            if not title.strip():
                st.warning('Bitte gib einen Kapitelnamen ein.')
            else:
                chapter['title'], chapter['note'] = title.strip(), note
                persist('Kapiteltexte gespeichert.')
    if not chapter['entries']:
        st.info('Dieses Kapitel ist noch leer. Du kannst ihm Ereignisse aus anderen Kapiteln zuordnen.')
        st.stop()

    st.subheader('Ereignis bearbeiten')
    entries = {e['id']: e for e in chapter['entries']}
    ids = list(entries)
    eid = st.selectbox('Ereignis im Kapitel', ids, key=f'book_entry_{cid}',
                       format_func=lambda k: (f'{ids.index(k)+1}. {entries[k]["title"]} · '
                                              f'{len(entries[k]["selected"])} Fotos ausgewählt'
                                              + (' · ausgeblendet' if not entries[k]['included'] else '')))
    entry = entries[eid]
    idx = ids.index(eid)
    st.caption(f'Ereignis E{entry["event_id"]} beim Import · {entry["when"]}')
    a, b = st.columns(2)
    if a.button('Ereignis nach oben', disabled=idx == 0, key=f'book_e_up_{eid}'):
        shift(chapter['entries'], eid, -1)
        persist('Ereignisreihenfolge geändert.')
    if b.button('Ereignis nach unten', disabled=idx == len(ids)-1, key=f'book_e_down_{eid}'):
        shift(chapter['entries'], eid, 1)
        persist('Ereignisreihenfolge geändert.')
    with st.expander('Ereignis in ein anderes Kapitel verschieben'):
        others = [k for k in chapter_ids if k != cid]
        if others:
            target = st.selectbox('Zielkapitel', others, format_func=lambda k: chapters[k]['title'], key=f'book_move_{eid}')
            if st.button('Im Buch verschieben', key=f'book_move_button_{eid}'):
                move_entry(book, eid, target)
                persist('Ereignis im Buch verschoben. Der Atlas bleibt unverändert.')
        else:
            st.caption('Lege dazu ein weiteres Kapitel an.')

    current = source.get(entry['event_key'])
    if not source_error:
        if current is None:
            st.info('Dieses Ereignis ist im aktuellen Atlas nicht mehr aktiv. Der Buchentwurf bleibt als eigenständige Fassung erhalten.')
        else:
            old, now = set(entry['paths']), set(current['paths'])
            if old != now or entry['when'] != current['when']:
                st.info(f'Die Ereignisstruktur im Atlas hat sich geändert. {len(now-old)} neue Fotos · {len(old-now)} Fotos nicht mehr in diesem Atlas-Ereignis. Im Buch bleibt die bisherige Fassung erhalten.')
            if old != now or entry['title'] != current['title'] or entry['note'] != current['note'] or entry['when'] != current['when']:
                with st.expander('Bei Bedarf Informationen aus dem Atlas übernehmen'):
                    st.write('Aktueller Atlas-Titel: ' + current['title'])
                    st.text(current['note'] or 'Keine Notiz im Atlas.')
                    st.caption('Nur ausdrücklich übernehmen: Eigene Buchtexte können dabei ersetzt werden. Die Fotoauswahl wird nicht gelöscht.')
                    if st.button('Atlas-Titel, Notiz und Zeitangabe übernehmen', key=f'book_copy_text_{eid}'):
                        entry.update(title=current['title'], note=current['note'], when=current['when'])
                        persist('Texte und Zeitangabe aus dem Atlas übernommen.')
                    if st.button('Neue Atlas-Fotos zur Auswahl ergänzen', disabled=not now-old, key=f'book_add_photos_{eid}'):
                        add_current_photos(entry, current)
                        persist('Neue Fotos ergänzt. Bisherige Auswahl und Bilder bleiben erhalten.')

    with st.form('book_entry_text_' + revision(eid, entry['title'], entry['note'], entry['when'], entry['included'])):
        title = st.text_input('Überschrift im Buch', value=entry['title'])
        when = st.text_input('Zeitangabe (optional)', value=entry['when'])
        note = st.text_area('Begleittext im Buch', value=entry['note'], height=190)
        included = st.checkbox('Dieses Ereignis ins Fotobuch aufnehmen', value=entry['included'])
        saved = st.form_submit_button('Ereignistext und Sichtbarkeit speichern')
    if saved:
        entry.update(title=title.strip() or f'Ereignis {entry["event_id"]}', when=when, note=note, included=included)
        persist('Buchtext und Sichtbarkeit gespeichert.')

    st.subheader('Fotos selbst auswählen')
    st.caption('Die Fotos werden in der übernommenen Reihenfolge angezeigt. Es gibt keine automatische Qualitätsbewertung. Nur angekreuzte und gespeicherte Bilder kommen in den Export.')
    selected = set(entry['selected'])
    st.write(f'**{len(selected)} von {len(entry["paths"])} Fotos ausgewählt**')
    selected_only = st.checkbox('Nur ausgewählte Fotos anzeigen', key=f'book_only_selected_{eid}')
    paths = [p for p in entry['paths'] if p in selected] if selected_only else entry['paths']
    if not paths:
        st.info('Keine Fotos in dieser Ansicht.')
    else:
        pages = (len(paths)+PAGE_SIZE-1)//PAGE_SIZE
        # A change in the filtered list resets page state, avoiding out-of-range values.
        page = st.number_input('Fotoseite', min_value=1, max_value=pages, value=1, step=1,
                               key='book_page_' + revision(eid, selected_only, paths))
        visible = paths[(int(page)-1)*PAGE_SIZE:int(page)*PAGE_SIZE]
        checked = []
        with st.form('book_photos_' + revision(eid, visible, sorted(selected))):
            cols = st.columns(4)
            for i, p in enumerate(visible):
                with cols[i % 4]:
                    picture(p)
                    st.caption(f'Foto {(int(page)-1)*PAGE_SIZE+i+1}')
                    if st.checkbox('Ins Buch', value=p in selected, key='book_pick_' + revision(eid, p, p in selected)):
                        checked.append(p)
            saved = st.form_submit_button('Fotoauswahl dieser Seite speichern')
        if saved:
            update_selection(entry, visible, checked)
            persist('Fotoauswahl gespeichert.')
        if st.button('Alle Fotos dieser Seite abwählen', key='book_clear_' + revision(eid, visible)):
            update_selection(entry, visible, [])
            persist('Auswahl auf dieser Seite entfernt.')

else:
    st.header(book['title'])
    if book['subtitle']:
        st.text(book['subtitle'])
    scope = st.radio('Umfang von Vorschau und Export',
                     ['Alle eingebundenen Ereignisse', 'Nur Ereignisse mit ausgewählten Fotos'],
                     key='book_export_scope')
    export_book = book
    if scope == 'Nur Ereignisse mit ausgewählten Fotos':
        export_book = {**book, 'chapters': [
            {**c, 'entries': [e for e in c['entries'] if e['selected']]}
            for c in book['chapters']
        ]}
    chapters = included_chapters(export_book)
    export_stats = book_stats(export_book)
    if not chapters:
        st.info('Noch keine Ereignisse im gewählten Umfang. Wähle Fotos aus oder ändere den Umfang.')
        st.stop()
    st.caption('Nur eingebundene Ereignisse werden exportiert. Kapitel ohne eingebundene Ereignisse werden ausgelassen.')
    if export_stats['text_only']:
        st.info(f'{export_stats["text_only"]} eingebundene Ereignisse haben noch keine ausgewählten Fotos. Sie erscheinen als Text; du kannst sie im Arbeitsbereich ausblenden oder Bilder auswählen.')
    with st.expander('Inhaltsverzeichnis', expanded=True):
        for i, (c, es) in enumerate(chapters, 1):
            st.write(f'**{i}. {c["title"]}**')
            for e in es:
                st.text(f'    {e["title"]} ({len(e["selected"])} Fotos)')
    st.subheader('Vorschau eines Kapitels')
    by_id = {c['id']: (c, es) for c, es in chapters}
    cid = st.selectbox('Kapitel in der Vorschau', list(by_id), key='book_preview_chapter',
                       format_func=lambda k: by_id[k][0]['title'])
    c, es = by_id[cid]
    st.header(c['title'])
    if c['note']:
        st.text(c['note'])
    by_entry = {e['id']: e for e in es}
    eid = st.selectbox('Ereignis in der Vorschau', list(by_entry), key=f'book_preview_entry_{cid}',
                       format_func=lambda k: by_entry[k]['title'])
    e = by_entry[eid]
    st.subheader(e['title'])
    st.caption(e['when'])
    if e['note']:
        st.text(e['note'])
    if e['selected']:
        pages = (len(e['selected'])+PAGE_SIZE-1)//PAGE_SIZE
        page = st.number_input('Vorschaubilder: Seite', min_value=1, max_value=pages, value=1, step=1,
                               key='book_preview_page_' + revision(eid, e['selected']))
        cols = st.columns(3)
        for i, p in enumerate(e['selected'][(int(page)-1)*PAGE_SIZE:int(page)*PAGE_SIZE]):
            with cols[i % 3]:
                picture(p)
    else:
        st.caption('Text ohne Fotos.')
    st.divider()
    st.subheader('Buchentwurf exportieren')
    st.caption('Der Export enthält eine offline lesbare HTML-Datei und nur die ausgewählten Bilder als JPEG-Kopien ohne EXIF/GPS. Originale, Notizen und Zuordnungen im Atlas bleiben unverändert. Kein fertiges Drucklayout eines Fotobuchanbieters.')
    size = st.selectbox('Maximale Bildkante', [1600, 3000, 5000], index=1,
                        format_func=lambda n: f'{n} Pixel' + (' (Entwurf)' if n == 1600 else ' (Standard)' if n == 3000 else ' (größere Bildkopien)'))
    if st.button('HTML-Fotobuch als ZIP erstellen', key='book_export'):
        try:
            with st.spinner('Ausgewählte Bildkopien und Buchentwurf werden exportiert ...'):
                path = export_zip(export_book, DATA / 'photobook_exports', max_edge=size)
            st.session_state['book_export_path'] = str(path)
            st.session_state['book_export_revision'] = revision(export_book, size)
        except (OSError, ValueError) as exc:
            st.error(str(exc))
    if st.session_state.get('book_export_path'):
        path = Path(st.session_state['book_export_path'])
        if path.is_file():
            if st.session_state.get('book_export_revision') != revision(export_book, size):
                st.warning('Der letzte Export entspricht einem früheren Entwurf oder einer anderen Bildgröße. Für die aktuelle Fassung bitte neu exportieren.')
            else:
                st.success('Fotobuch exportiert.')
            st.code(str(path), language=None)
            st.caption('ZIP vollständig entpacken und index.html im Browser öffnen. Du kannst die Datei auch direkt in deinem Dateimanager finden.')
            # Keep large archives on disk rather than loading them into server RAM.
            if path.stat().st_size <= 80 * 1024**2:
                st.download_button('ZIP herunterladen', data=path.read_bytes(), file_name=path.name, mime='application/zip')
            else:
                st.info('Das ZIP ist größer als 80 MB. Bitte direkt aus dem angezeigten lokalen Ordner öffnen.')
