"""Independent, local photobook draft and offline HTML export.

Atlas state is imported explicitly; this module never updates notes.sqlite3.
"""
from contextlib import closing
from datetime import datetime
from html import escape
from io import BytesIO
from pathlib import Path
from uuid import uuid4
import json
import os
import sqlite3
import tempfile
import zipfile

import pandas as pd
from PIL import Image, ImageOps


def clean(value):
    return '' if value is None or pd.isna(value) else str(value).strip()


def new_book():
    return {'version': 1, 'title': 'Unsere Reise', 'subtitle': '', 'chapters': []}


def load_book(path):
    path = Path(path)
    if not path.exists():
        return new_book()
    with path.open(encoding='utf-8') as f:
        book = json.load(f)
    if book.get('version') != 1 or not isinstance(book.get('chapters'), list):
        raise ValueError('Unbekanntes Fotobuch-Dateiformat.')
    return book


def save_book(book, path):
    """Atomic replacement: a failed write leaves the previous draft intact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8',
                                         dir=path.parent, delete=False) as f:
            temp = Path(f.name)
            json.dump(book, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def read_atlas(data):
    """Use exactly the existing Atlas helpers on an in-memory DB snapshot."""
    from src.event_store import load_state
    from src.sections import read_sections

    data = Path(data)
    df = pd.read_csv(data / 'time_baseline.csv', dtype={'event_id': 'Int64'})
    uri = (data / 'notes.sqlite3').resolve().as_uri() + '?mode=ro'
    with closing(sqlite3.connect(uri, uri=True)) as source:
        with closing(sqlite3.connect(':memory:')) as snapshot:
            source.backup(snapshot)
            _, groups, keys, notes = load_state(df, snapshot)
            sections, members = read_sections(snapshot)
    return build_source(groups, keys, notes, sections, members)


def build_source(groups, keys, notes, sections, members):
    """Chronological event snapshots, without unassigned or empty events."""
    records = []
    for eid, photos in groups.items():
        if eid == 0 or photos.empty:
            continue
        g = photos.copy()
        g['_utc'] = pd.to_datetime(g['timestamp_utc'], format='mixed', utc=True, errors='coerce')
        g['_local'] = pd.to_datetime(g['DateTimeOriginal'].astype('string').str.slice(0, 19),
                                     format='%Y:%m:%d %H:%M:%S', errors='coerce')
        g = g.sort_values(['_utc', 'SourceFile'], na_position='last', kind='stable')
        timed = g[g['_utc'].notna()]
        if timed.empty:
            start, day, when = None, 'unknown', 'Aufnahmezeit unbekannt'
        else:
            start = timed.iloc[0]['_utc']
            def label(row):
                return (row['_local'].strftime('%d.%m.%Y %H:%M') if pd.notna(row['_local'])
                        else row['_utc'].strftime('%d.%m.%Y %H:%M UTC'))
            first = timed.iloc[0]
            day = (first['_local'].date().isoformat() if pd.notna(first['_local'])
                   else first['_utc'].date().isoformat() + ' UTC')
            when = label(first) if len(timed) == 1 else label(first) + ' – ' + label(timed.iloc[-1])
        key = keys[eid]
        sid = members.get(key)
        if sid in sections:
            chapter_key = f'section:{sid}'
            chapter_title, chapter_note = map(clean, sections[sid])
        else:
            chapter_key = f'day:{day}'
            if day == 'unknown':
                chapter_title = 'Ohne gesicherte Aufnahmezeit'
            else:
                chapter_title = pd.Timestamp(day[:10]).strftime('%d.%m.%Y') + (' (UTC)' if day.endswith('UTC') else '')
            chapter_note = ''
        title, note = map(clean, notes.get(key, ('', '')))
        records.append(dict(event_key=key, event_id=int(eid), title=title or f'Ereignis {eid}',
                            note=note, when=when, paths=list(dict.fromkeys(g['SourceFile'].astype(str))),
                            chapter_key=chapter_key, chapter_title=chapter_title or 'Reiseabschnitt',
                            chapter_note=chapter_note, start=start))
    records.sort(key=lambda r: (r['start'] is None, 0 if r['start'] is None else r['start'].value, r['event_id']))
    return records


def add_chapter(book, title, note='', source_key=None):
    if not title.strip():
        raise ValueError('Bitte einen Kapitelnamen eingeben.')
    chapter = dict(id=uuid4().hex, source_key=source_key, title=title.strip(),
                   note=note, entries=[])
    book['chapters'].append(chapter)
    return chapter


def import_new(book, records):
    """Add only previously unseen event keys, never overwrite book edits."""
    known = {e['event_key'] for c in book['chapters'] for e in c['entries']}
    chapters = {c['source_key']: c for c in book['chapters'] if c['source_key'] is not None}
    n = 0
    for r in records:
        if r['event_key'] in known:
            continue
        chapter = chapters.get(r['chapter_key'])
        if chapter is None:
            chapter = add_chapter(book, r['chapter_title'], r['chapter_note'], r['chapter_key'])
            chapters[r['chapter_key']] = chapter
        chapter['entries'].append(dict(id=uuid4().hex, event_key=r['event_key'],
            event_id=r['event_id'], title=r['title'], note=r['note'], when=r['when'],
            included=True, paths=list(r['paths']), selected=[]))
        known.add(r['event_key'])
        n += 1
    return n


def shift(items, item_id, delta):
    pos = next(i for i, x in enumerate(items) if x['id'] == item_id)
    new = max(0, min(len(items)-1, pos+delta))
    items.insert(new, items.pop(pos))


def move_entry(book, entry_id, target_id):
    target = next(c for c in book['chapters'] if c['id'] == target_id)
    for c in book['chapters']:
        for i, entry in enumerate(c['entries']):
            if entry['id'] == entry_id:
                if c['id'] != target_id:
                    target['entries'].append(c['entries'].pop(i))
                return
    raise ValueError('Ereignis nicht im Entwurf gefunden.')


def update_selection(entry, visible, checked):
    """Save this page's checkboxes only; preserve selections on other pages."""
    visible, checked = set(visible), set(checked)
    if not checked <= visible <= set(entry['paths']):
        raise ValueError('Die Fotoauswahl stimmt nicht mit dem Entwurf überein.')
    selected = (set(entry['selected']) - visible) | checked
    entry['selected'] = [p for p in entry['paths'] if p in selected]


def add_current_photos(entry, record):
    known = set(entry['paths'])
    entry['paths'].extend(p for p in record['paths'] if p not in known)


def included_chapters(book):
    return [(c, [e for e in c['entries'] if e['included']]) for c in book['chapters']
            if any(e['included'] for e in c['entries'])]


def book_stats(book):
    entries = [e for _, es in included_chapters(book) for e in es]
    photos = [p for e in entries for p in e['selected']]
    return dict(chapters=len(included_chapters(book)), entries=len(entries),
                photos=len(photos), text_only=sum(not e['selected'] for e in entries),
                duplicates=len(photos)-len(set(photos)))


def jpeg_bytes(path, max_edge=3000):
    """Orient, convert and downscale a COPY; never write to the original.

    Use a fresh image to omit EXIF/GPS and other source metadata.
    """
    with Image.open(path) as original:
        im = ImageOps.exif_transpose(original)
        if im.mode in ('RGBA', 'LA') or 'transparency' in im.info:
            rgba = im.convert('RGBA')
            rgb = Image.new('RGB', rgba.size, 'white')
            rgb.paste(rgba, mask=rgba.getchannel('A'))
        else:
            rgb = im.convert('RGB')
        rgb.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
        # Explicitly drop metadata inherited by Pillow conversions.
        rgb.info.clear()
        buf = BytesIO()
        rgb.save(buf, format='JPEG', quality=94, subsampling=0, optimize=True)
        return buf.getvalue()


def _paragraph(text, css='note'):
    return f'<p class="{css}">{escape(text)}</p>' if text else ''


def render_html(book, images):
    """images maps selected source paths to internal, relative ZIP filenames."""
    title = escape(book['title'] or 'Unsere Reise')
    out = [f'''<!doctype html>
<html lang="de"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>
:root {{color-scheme:light; --ink:#282b2a; --muted:#656861; --accent:#566b5d;}}
* {{box-sizing:border-box;}} body {{margin:0 auto; max-width:1100px; padding:24px; background:#f4f2ee; color:var(--ink); font:17px/1.6 system-ui,sans-serif;}}
.cover {{min-height:45vh; display:flex; flex-direction:column; justify-content:center; padding:52px 7%; border-top:6px solid var(--accent); background:white;}}
h1,h2,h3 {{font-family:Georgia,serif; line-height:1.2; margin:.4em 0;}} h1 {{font-size:clamp(2.5rem,6vw,4.7rem);}} h2 {{font-size:2rem;}} h3 {{font-size:1.45rem;}} .subtitle,.date,.kicker {{color:var(--muted);}} .kicker {{text-transform:uppercase; font-size:.8rem; letter-spacing:.13em;}} .note,.subtitle {{white-space:pre-wrap; overflow-wrap:anywhere;}}
.chapter {{background:white; margin:32px 0; padding:32px 5%; border-top:4px solid var(--accent);}} article {{margin:24px 0 42px;}} .photos {{display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:12px; align-items:start;}} figure {{margin:0; break-inside:avoid;}} img {{display:block; width:100%; height:auto; max-height:620px; object-fit:contain;}} nav {{margin:24px 0;}} nav a {{color:var(--accent);}} .missing {{color:var(--muted); font-style:italic;}}
@media (max-width:620px) {{body {{padding:12px;}} .chapter {{padding:24px 16px;}} .photos {{grid-template-columns:1fr;}}}}
@media print {{@page {{size:A4; margin:14mm;}} body {{max-width:none; padding:0; background:white; font-size:11pt;}} .cover {{min-height:220mm; break-after:page;}} nav {{display:none;}} .chapter {{margin:0; padding:0; break-before:page;}} .chapter:first-of-type {{break-before:auto;}} h2,h3,.date {{break-after:avoid;}} p {{orphans:3; widows:3;}} .photos {{display:block;}} figure {{display:inline-block; vertical-align:top; width:48%; margin:0 1% 3mm 0;}} img {{max-height:105mm;}}}}
</style></head><body><header class="cover"><div class="kicker">Erinnerungsatlas</div><h1>{title}</h1>{_paragraph(book['subtitle'], 'subtitle')}</header>''']
    chapters = included_chapters(book)
    out.append('<nav aria-label="Inhaltsverzeichnis"><h2>Inhalt</h2><ol>')
    for c, _ in chapters:
        out.append(f'<li><a href="#c-{escape(c["id"], quote=True)}">{escape(c["title"])}</a></li>')
    out.append('</ol></nav>')
    for i, (c, entries) in enumerate(chapters, 1):
        out.append(f'<section class="chapter" id="c-{escape(c["id"], quote=True)}"><div class="kicker">Kapitel {i}</div><h2>{escape(c["title"])}</h2>{_paragraph(c["note"])}')
        for e in entries:
            out.append(f'<article><h3>{escape(e["title"])}</h3>{_paragraph(e["when"], "date")}{_paragraph(e["note"])}')
            if e['selected']:
                out.append('<div class="photos">')
                for p in e['selected']:
                    out.append(f'<figure><img src="{escape(images[p], quote=True)}" alt="Foto zu {escape(e["title"], quote=True)}" loading="lazy"></figure>')
                out.append('</div>')
            out.append('</article>')
        out.append('</section>')
    out.append('</body></html>')
    return '\n'.join(out)


def export_zip(book, directory, max_edge=3000):
    """Self-contained HTML and selected JPEG copies. Fail atomically on bad images."""
    if not included_chapters(book):
        raise ValueError('Es gibt noch keine eingebundenen Ereignisse.')
    if not 600 <= max_edge <= 8000:
        raise ValueError('Ungültige Bildgröße.')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / ('Fotobuch-' + datetime.now().strftime('%Y%m%d-%H%M%S') + '-' + uuid4().hex[:8] + '.zip')
    images = {}
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, suffix='.tmp', delete=False) as f:
            temp = Path(f.name)
        with zipfile.ZipFile(temp, 'w', compression=zipfile.ZIP_DEFLATED) as z:
            for _, entries in included_chapters(book):
                for e in entries:
                    for p in e['selected']:
                        if p in images:
                            continue
                        name = f'images/foto_{len(images)+1:04d}.jpg'
                        try:
                            image = jpeg_bytes(p, max_edge)
                        except (OSError, ValueError) as exc:
                            raise ValueError(f'Foto aus „{e["title"]}“ konnte nicht exportiert werden: {Path(p).name}. Bitte Foto prüfen oder abwählen.') from exc
                        z.writestr(name, image, compress_type=zipfile.ZIP_STORED)
                        images[p] = name
            z.writestr('index.html', render_html(book, images))
            z.writestr('LIESMICH.txt', 'ZIP vollständig entpacken und index.html im Browser öffnen.\n'
                      'Die Bilder sind verkleinerte, gedrehte JPEG-Kopien ohne EXIF/GPS.\n'
                      'Die Texte wurden aus dem Buchentwurf übernommen.\n'
                      'Es handelt sich um einen Entwurf, nicht um eine druckfertige Datei eines Fotobuchanbieters.\n')
        os.replace(temp, target)
        return target
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
