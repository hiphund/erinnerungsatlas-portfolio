"""Chronological gallery and human-confirmed editing of the current events.

Replace pages/6_Zeitleiste.py. No new dependencies are required.
Uses saved round-2 predictions; never retrains or edits evaluation files.
Optional text-guided splitting uses src/text_guided.py.
"""
from contextlib import closing
from io import BytesIO
from pathlib import Path
import sqlite3
import math
import hashlib
import json

import pandas as pd
from PIL import Image, ImageOps


DATA = Path(__file__).resolve().parents[1] / 'data'
PAGE_SIZE = 24
UNKNOWN_DAY = 'Ohne gesicherte Aufnahmezeit'


def clean_text(value):
    return '' if pd.isna(value) else str(value).strip()


def sorted_photos(photos):
    result = photos.copy()
    result['_utc'] = pd.to_datetime(
        result['timestamp_utc'], format='mixed', utc=True, errors='coerce'
    )
    # Camera-local wall-clock time, not the computer's time zone.
    result['_local'] = pd.to_datetime(
        result['DateTimeOriginal'].astype('string').str.slice(0, 19),
        format='%Y:%m:%d %H:%M:%S', errors='coerce'
    )
    return result.sort_values(
        ['_utc', 'SourceFile'], na_position='last', kind='stable'
    ).reset_index(drop=True)


def local_label(row):
    if pd.isna(row['_utc']):
        return 'Zeit nicht sicher zuordenbar'
    if pd.notna(row['_local']):
        return row['_local'].strftime('%d.%m.%Y %H:%M:%S')
    return row['_utc'].strftime('%d.%m.%Y %H:%M:%S UTC')


def build_timeline(groups, keys, notes, sections, members):
    rows = []
    ordered_photos = {}
    for eid, photos in groups.items():
        if eid == 0 or photos.empty:
            continue
        g = sorted_photos(photos)
        ordered_photos[eid] = g
        timed = g[g['_utc'].notna()]
        start = timed['_utc'].min()
        if timed.empty:
            day = UNKNOWN_DAY
            span = 'Zeit unbekannt'
        else:
            first = timed.iloc[0]
            last = timed.iloc[-1]
            # Keep event intact even if it spans multiple calendar dates.
            # UTC date is explicitly marked if the local timestamp is absent.
            day = (first['_local'].date().isoformat()
                   if pd.notna(first['_local']) else
                   first['_utc'].date().isoformat() + ' (UTC)')
            span = f'{local_label(first)} – {local_label(last)}'
        title, note = notes.get(keys[eid], ('', ''))
        sid = members.get(keys[eid])
        if sid not in sections:
            sid = None
        rows.append(dict(
            eid=eid, start=start, day=day, span=span,
            title=clean_text(title) or f'Ereignis {eid}',
            note=clean_text(note), section_id=sid,
            section=clean_text(sections[sid][0]) if sid is not None else 'Ohne Reiseabschnitt',
            count=len(g), unknown=int(g['_utc'].isna().sum())
        ))
    rows.sort(key=lambda row: (
        pd.isna(row['start']),
        0 if pd.isna(row['start']) else row['start'].value,
        row['eid']
    ))
    return rows, ordered_photos


PAIR = ['left_file', 'right_file']
YES = 'Sinnvolle Ereignisgrenze'
NO = 'Kein Ereigniswechsel'
WRONG = 'Ereigniswechsel, aber falsche Position'
UNSURE = 'Unsicher'


def optional_rows(conn, table, columns):
    if not conn.execute(
        'SELECT 1 FROM sqlite_master WHERE type = ? AND name = ?',
        ('table', table)
    ).fetchone():
        return []
    return list(conn.execute(f'SELECT {columns} FROM {table}'))


def read_state(data):
    from src.event_store import load_state
    from src.sections import read_sections

    baseline = pd.read_csv(data / 'time_baseline.csv', dtype={'event_id': 'Int64'})
    db_path = (data / 'notes.sqlite3').resolve()
    # Run table-initializing helpers on a read-only snapshot of the real DB.
    with closing(sqlite3.connect(db_path.as_uri() + '?mode=ro', uri=True)) as source:
        with closing(sqlite3.connect(':memory:')) as snapshot:
            source.backup(snapshot)
            _, groups, keys, notes = load_state(baseline, snapshot)
            sections, members = read_sections(snapshot)
            reviews = {(a, b): r for a, b, r in optional_rows(
                snapshot, 'boundary_reviews', 'left_file, right_file, rating')}
            corrections = optional_rows(snapshot, 'boundary_corrections',
                'original_left, original_right, corrected_left, corrected_right')
            history = optional_rows(snapshot, 'timeline_note_history',
                'event_key, title, note, created_at')
            dismissed = set(optional_rows(snapshot, 'timeline_dismissed',
                'event_key, membership, left_file, right_file'))
            completed = set(optional_rows(snapshot, 'timeline_completed', 'event_key, membership'))
    return baseline, groups, keys, notes, sections, members, reviews, corrections, history, dismissed, completed


def read_candidates(data):
    candidates = data / 'hybrid_candidates.csv'
    predictions = data / 'ml_boundary_predictions.csv'
    pairs = pd.read_csv(candidates, usecols=PAIR) if candidates.exists() else pd.DataFrame(columns=PAIR)
    scores = (pd.read_csv(predictions, usecols=PAIR + ['ml_score_3'])
              if predictions.exists() else pd.DataFrame(columns=PAIR + ['ml_score_3']))
    return pairs, scores


def membership_signature(photos):
    return hashlib.sha256(json.dumps(sorted(photos['SourceFile'].astype(str))).encode('utf-8')).hexdigest()


def current_suggestions(galleries, candidates, predictions, reviews, corrections):
    """Use only photo pairs still adjacent within a current, dated event.

    A corrected pair never receives the original pair's score. Scores are frozen
    from the previous training round, not recomputed on the new photo windows.
    """
    positions = {}
    result = {eid: [] for eid in galleries}
    for eid, photos in galleries.items():
        timed = photos.loc[photos['_utc'].notna()].reset_index(drop=True)
        for cut in range(1, len(timed)):
            a, b = timed.iloc[cut - 1], timed.iloc[cut]
            positions[(a['SourceFile'], b['SourceFile'])] = (
                eid, cut, (b['_utc'] - a['_utc']).total_seconds()
            )
    score_map = {}
    for a, b, value in predictions[PAIR + ['ml_score_3']].itertuples(index=False, name=None):
        try:
            value = float(value)
        except (ValueError, TypeError):
            continue
        if math.isfinite(value) and 0 <= value <= 1:
            score_map[(a, b)] = value
    corrected_pairs = set()
    superseded = set()
    for a, b, c, d in corrections:
        old, new = (a, b), (c, d)
        if reviews.get(old) in (NO, UNSURE):
            continue
        if old != new:
            superseded.add(old)
            corrected_pairs.add(new)
    all_pairs = set(candidates[PAIR].itertuples(index=False, name=None))
    all_pairs.update(reviews)
    all_pairs.update(corrected_pairs)
    for pair in all_pairs:
        if pair not in positions:
            continue
        rating = reviews.get(pair)
        corrected = pair in corrected_pairs
        if rating == NO and not corrected:
            continue
        if pair in superseded and not corrected:
            continue
        eid, cut, gap = positions[pair]
        score = score_map.get(pair)
        if corrected and rating in (NO, UNSURE, WRONG):
            priority, status = 1, 'Korrektur widerspricht Bewertung - prüfen'
        elif rating == YES:
            priority, status = 0, 'Bereits bestätigt'
        elif corrected:
            priority, status = 1, 'Manuell korrigierte Position'
        elif rating == WRONG:
            priority, status = 2, 'Position noch zu korrigieren'
        elif rating == UNSURE:
            priority, status = 4, 'Als unsicher bewertet'
        elif score is not None and score >= .5:
            priority, status = 2, 'ML empfiehlt Prüfung'
        else:
            priority, status = 3, 'Weiterer Kandidat'
        result[eid].append(dict(pair=pair, cut=cut, gap=gap, score=score,
                                priority=priority, status=status))
    for rows in result.values():
        rows.sort(key=lambda r: (r['priority'], -(r['score'] if r['score'] is not None else -1), r['cut']))
    return result


def save_event_note(baseline, db, eid, expected_key, expected_note, title, note):
    """Archive changed text and update the note in one transaction."""
    from src.event_store import load_state
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute('BEGIN IMMEDIATE')
        _, groups, keys, notes = load_state(baseline, conn)
        if keys.get(eid) != expected_key or groups[eid].empty:
            raise ValueError('Das Ereignis hat sich geändert. Bitte neu laden.')
        old = tuple(clean_text(x) for x in notes.get(expected_key, ('', '')))
        if old != tuple(expected_note):
            raise ValueError('Die Notiz wurde inzwischen geändert. Bitte neu laden.')
        new = (title.strip(), note.strip())
        if old == new:
            return False
        conn.execute("""
            CREATE TABLE IF NOT EXISTS timeline_note_history (
                id INTEGER PRIMARY KEY, event_key TEXT NOT NULL,
                title TEXT NOT NULL, note TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        if any(old):
            conn.execute('INSERT INTO timeline_note_history (event_key,title,note) VALUES (?,?,?)',
                         (expected_key, *old))
        conn.execute("""
            INSERT INTO notes (event_key,title,note) VALUES (?,?,?)
            ON CONFLICT(event_key) DO UPDATE SET title=excluded.title,note=excluded.note
        """, (expected_key, *new))
        return True


def dismiss_suggestion(baseline, db, eid, key, membership, pair):
    from src.event_store import load_state, plan_split
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute('BEGIN IMMEDIATE')
        current, groups, keys, _ = load_state(baseline, conn)
        if keys.get(eid) != key or membership_signature(groups[eid]) != membership:
            raise ValueError('Das Ereignis wurde inzwischen verändert. Bitte neu laden.')
        current_id, _ = plan_split(current, groups, *pair)
        if current_id != eid:
            raise ValueError('Die Grenze gehört nicht mehr zum Ereignis.')
        conn.execute("""
            CREATE TABLE IF NOT EXISTS timeline_dismissed (
                event_key TEXT NOT NULL, membership TEXT NOT NULL,
                left_file TEXT NOT NULL, right_file TEXT NOT NULL,
                PRIMARY KEY(event_key,membership,left_file,right_file)
            )
        """)
        conn.execute('INSERT OR IGNORE INTO timeline_dismissed VALUES (?,?,?,?)', (key,membership,*pair))


def set_completed(baseline, db, eid, key, membership, complete):
    from src.event_store import load_state
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute('BEGIN IMMEDIATE')
        _, groups, keys, _ = load_state(baseline, conn)
        if keys.get(eid) != key or membership_signature(groups[eid]) != membership:
            raise ValueError('Das Ereignis hat sich verändert. Bitte neu laden.')
        conn.execute("""
            CREATE TABLE IF NOT EXISTS timeline_completed (
                event_key TEXT NOT NULL, membership TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY(event_key, membership)
            )
        """)
        if complete:
            conn.execute('INSERT OR IGNORE INTO timeline_completed (event_key,membership) VALUES (?,?)', (key, membership))
        else:
            conn.execute('DELETE FROM timeline_completed WHERE event_key=? AND membership=?', (key, membership))


def text_suggestions(st, timed, key, membership):
    from src.text_guided import (load_clip, encode_prompts, read_embeddings,
                                photo_text_scores, ordered_segments)
    st.caption('Wähle anhand deiner Notiz 2–5 sichtbare Aktivitäten in zeitlicher Reihenfolge. Eine kurze englische Beschreibung pro Zeile. Nicht jede Aktivität muss fotografiert worden sein.')
    raw = st.text_area('Aktivitäten (Englisch, eine pro Zeile)', height=130,
                       placeholder='inside a passenger train\nBuddhist temple architecture\nfood on a restaurant table',
                       key=f'text_guided_prompts_{key}_{membership}')
    prompts = tuple(dict.fromkeys(x.strip() for x in raw.splitlines() if x.strip()))
    if not 2 <= len(prompts) <= 5:
        st.info('Bitte 2–5 verschiedene Aktivitäten eintragen.')
        return []
    if any(len(x) > 160 for x in prompts):
        st.info('Bitte kurze Bildbeschreibungen verwenden (maximal 160 Zeichen pro Zeile).')
        return []
    if len(timed) < 8:
        st.info('Mindestens acht zeitlich zuordenbare Fotos für diese experimentelle Methode erforderlich.')
        return []
    file = DATA / 'embeddings.npz'
    if not file.exists():
        st.warning('Die Datei data/embeddings.npz fehlt.')
        return []
    try:
        stat = file.stat()
    except OSError as exc:
        st.error(str(exc))
        return []
    signature = (key, membership, prompts, stat.st_mtime_ns, stat.st_size)
    @st.cache_resource(show_spinner='Lade vorhandenes CLIP-Modell auf der CPU ...')
    def clip_resource():
        return load_clip()
    @st.cache_data(show_spinner=False, max_entries=2)
    def clip_index(filename, mtime_ns, size):
        return read_embeddings(filename)
    if st.button('Aktivitäten mit Fotos vergleichen', key=f'text_guided_run_{key}_{membership}'):
        try:
            index, model_info = clip_index(str(file), stat.st_mtime_ns, stat.st_size)
            # The original compute_embeddings.py used these exact weights.
            # Fail closed if saved metadata suggests a different model.
            from src.text_guided import ARCH, PRETRAINED
            if model_info and not (ARCH in model_info and PRETRAINED in model_info):
                if model_info.strip() not in (ARCH, PRETRAINED):
                    raise ValueError(f'Embedding-Modell nicht eindeutig kompatibel: {model_info}. Bitte Modellangabe in compute_embeddings.py prüfen.')
            text_vectors = encode_prompts(clip_resource(), prompts)
            scores = photo_text_scores(index, timed['SourceFile'].astype(str).tolist(), text_vectors)
            result = ordered_segments(scores)
            st.session_state['text_guided_result'] = (signature, scores, result, model_info)
        except Exception as exc:
            st.session_state.pop('text_guided_result', None)
            st.error(f'Textanalyse konnte nicht ausgeführt werden: {exc}')
            return []
    stored = st.session_state.get('text_guided_result')
    if stored is None or stored[0] != signature:
        return []
    _, scores, result, model_info = stored
    st.caption('Verwendeter CLIP-Checkpoint: ViT-B-32 / laion2b_s34b_b79k. Gespeicherte Modellangabe: ' + (model_info or 'nicht vorhanden') + '. Bei unvollständiger Modellangabe wird die bisherige Projektkonfiguration vorausgesetzt.')
    curves = pd.DataFrame(scores, columns=list(prompts), index=pd.RangeIndex(1, len(timed)+1, name='Foto'))
    st.line_chart(curves.rolling(5, center=True, min_periods=1).mean())
    st.caption('Kosinusähnlichkeit pro Foto, zur Anzeige über fünf Bilder geglättet. Die Optimierung verwendet die unglätteten Werte, keine Wahrscheinlichkeiten.')
    if not result['cuts']:
        st.info('Keine ausreichend gestützte Trennung gefunden. Das Ereignis kann unverändert bleiben; dies ist keine Bestätigung, dass es tatsächlich ein einziges Ereignis ist.')
        st.caption(f"Bester Vorteil je Foto nach Trennstrafe: {result['best_gain']:.3f}. Mindestwert: 0.010 (experimentell).")
        return []
    st.dataframe(pd.DataFrame([{'Von Foto': a+1, 'Bis Foto': b, 'Aktivität': prompts[j], 'Fotos': b-a} for a,b,j in result['segments']]), hide_index=True)
    st.caption(f"Vorteil gegenüber der besten einzelnen Aktivität nach Trennstrafe: {result['gain']:.3f} je Foto. Die Zuordnung ist eine Hypothese; nicht fotografierte oder unpassende Aktivitäten können fehlen.")
    return [dict(pair=(str(timed.iloc[a-1]['SourceFile']), str(timed.iloc[a]['SourceFile'])),
                 cut=a, gap=(timed.iloc[a]['_utc']-timed.iloc[a-1]['_utc']).total_seconds(),
                 score=None, priority=2, status=f'Text: {prompts[j]}')
            for a, _, j in result['segments'][1:]]


def show_workshop(st, baseline, groups, keys, notes, sections, members, history,
                  eid, photos, suggestions, thumbnail, completed):
    from src.event_store import split_at_boundary, merge_events
    db = DATA / 'notes.sqlite3'
    key = keys[eid]
    title, note = (clean_text(x) for x in notes.get(key, ('', '')))

    note_version = hashlib.sha256(json.dumps([title, note]).encode('utf-8')).hexdigest()[:16]
    membership = membership_signature(photos)
    with st.expander('Name und Erinnerungen bearbeiten'):
        with st.form(f'timeline_note_form_{key}'):
            new_title = st.text_input('Ereignisname', value=title, key=f'timeline_title_{key}_{note_version}')
            new_note = st.text_area('Erinnerungen', value=note, key=f'timeline_note_{key}_{note_version}', height=180)
            if st.form_submit_button('Notiz speichern'):
                try:
                    save_event_note(baseline, db, eid, key, (title, note), new_title, new_note)
                    st.session_state['timeline_message'] = 'Notiz gespeichert. Vorherige Texte bleiben im Verlauf erhalten.'
                    st.rerun()
                except (ValueError, sqlite3.Error) as exc:
                    st.error(str(exc))
        older = [r for r in history if r[0] == key]
        if older:
            st.caption('Frühere Notizversionen aus dieser Zeitleiste')
            for _, old_title, old_note, date in reversed(older):
                st.caption(str(date))
                st.text(f'{old_title}\n{old_note}')

    st.subheader('Ereignis überarbeiten')
    is_complete = (key, membership) in completed
    if is_complete:
        st.success('Diese Fotozusammenstellung ist als stimmig markiert.')
    if st.button('Erneut zur Überarbeitung öffnen' if is_complete else 'Ereignis ist stimmig – so belassen', key=f'timeline_done_{key}_{membership}'):
        try:
            set_completed(baseline, db, eid, key, membership, not is_complete)
            st.session_state['timeline_message'] = 'Ereignis wieder geöffnet.' if is_complete else 'Ereignis als stimmig markiert. Keine Trainingslabels verändert.'
            st.rerun()
        except (ValueError, sqlite3.Error) as exc:
            st.error(str(exc))
    action = st.radio('Aktion', ['Aufteilen', 'Textgestützt aufteilen', 'Verschmelzen'], horizontal=True, key=f'timeline_action_v2_{key}')

    def show_paths(paths):
        for offset in range(0, len(paths), 2):
            for col, path in zip(st.columns(2), paths[offset:offset+2]):
                with col:
                    try:
                        st.image(thumbnail(path))
                    except (OSError, ValueError):
                        st.caption('Bild nicht verfügbar')
                    st.caption(Path(path).name)

    if action in ('Aufteilen', 'Textgestützt aufteilen'):
        timed = photos.loc[photos['_utc'].notna()].reset_index(drop=True)
        if len(timed) < 2:
            st.info('Mindestens zwei Fotos mit gesicherter Aufnahmezeit erforderlich.')
            return
        if action == 'Textgestützt aufteilen':
            suggestions = text_suggestions(st, timed, key, membership)
            if not suggestions:
                return
        else:
            st.caption('Die alten ML-Scores dienen nur zur Priorisierung. Die Vorschläge werden anhand der aktuellen Fotozuordnung gefiltert, nicht neu berechnet.')
            show_other = st.checkbox('Auch schwache oder unsichere Vorschläge anzeigen', key=f'timeline_weak_{key}_{membership}')
            suggestions = [r for r in suggestions if show_other or r['priority'] <= 2 or r.get('dismissed')]
        if not suggestions:
            st.info('Keine wichtigen Trennvorschläge. Du kannst das Ereignis so belassen oder bewusst eine manuelle Position wählen.')
        choices = {r['pair']: r for r in suggestions}
        def label(pair):
            if pair is None:
                return 'Trennposition manuell wählen'
            r = choices[pair]
            score = ' | ML ' + format(r['score'], '.3f') if r['score'] is not None else ''
            hidden = ' | Ausgeblendet' if r.get('dismissed') else ''
            return f"Vor Foto {r['cut']+1} | {r['status']} | {r['gap']/60:.1f} min{score}{hidden}"
        choice = st.selectbox('Trennvorschlag', list(choices), index=None,
                              placeholder='Keine Trennung ausgewählt', format_func=label,
                              key=f'timeline_suggestion_v2_{action}_{key}_{membership}_{hashlib.sha256(json.dumps(list(choices)).encode()).hexdigest()[:16]}')
        # None is both a valid option and Streamlit's empty selection; use a
        # separate explicit manual control instead of preselecting a midpoint.
        manual = st.checkbox('Trennposition manuell festlegen', key=f'timeline_manual_{action}_{key}_{membership}')
        if choice is None and not manual:
            return
        default = choices[choice]['cut']+1 if choice is not None and not manual else len(timed)//2+1
        cut = int(st.number_input('Trennung vor Foto (nur Fotos mit Aufnahmezeit)',
                    min_value=2, max_value=len(timed), value=default, step=1,
                    key=f'timeline_cut_{key}_{membership}_{default}')) - 1
        left, right = timed.iloc[cut-1], timed.iloc[cut]
        a, b = st.columns(2)
        with a:
            st.markdown('**Vor der Trennung**')
            show_paths(timed.iloc[max(0,cut-6):cut]['SourceFile'].tolist())
        with b:
            st.markdown('**Nach der Trennung**')
            show_paths(timed.iloc[cut:cut+6]['SourceFile'].tolist())
        gap = (right['_utc']-left['_utc']).total_seconds()/60
        st.caption(f'Fotopause: {gap:.1f} Minuten. {cut + len(photos)-len(timed)} Fotos bleiben im bisherigen Ereignis, {len(timed)-cut} kommen in ein neues Ereignis.')
        st.caption('Der bisherige Name und die vollständige Notiz bleiben im ersten Ereignis. Das zweite erhält zunächst nur den neuen Namen. Fotos ohne gesicherte Zeit bleiben im ersten Ereignis. Reiseabschnitt des neuen Ereignisses bitte anschließend in Reisechronik zuordnen.')
        title2 = st.text_input('Name des neuen Ereignisses (optional)', key=f'timeline_new_title_{key}_{right["SourceFile"]}')
        if st.button('An dieser Position aufteilen', key=f'timeline_split_{key}_{right["SourceFile"]}'):
            try:
                # The existing split helper validates adjacency and updates SQLite atomically.
                new_id, count = split_at_boundary(baseline, db, left['SourceFile'], right['SourceFile'], title2)
                st.session_state['timeline_message'] = f'Ereignis {new_id} mit {count} Fotos erstellt. Bisherige Notiz unverändert.'
                st.rerun()
            except (ValueError, sqlite3.Error) as exc:
                st.error(str(exc))
        if action == 'Aufteilen' and choice is not None and (left['SourceFile'], right['SourceFile']) == choice:
            if not choices[choice].get('dismissed', False):
                if st.button('Vorschlag für dieses Ereignis ausblenden', key=f'timeline_hide_{key}_{right["SourceFile"]}'):
                    try:
                        dismiss_suggestion(baseline, db, eid, key, membership, choice)
                        st.session_state['timeline_message'] = 'Vorschlag ausgeblendet. Die bisherigen ML-Bewertungen bleiben unverändert.'
                        st.rerun()
                    except (ValueError, sqlite3.Error) as exc:
                        st.error(str(exc))
        return

    # Merge into the selected event; existing merge helper combines notes.
    active = [x for x,g in groups.items() if x != 0 and x != eid and not g.empty]
    def start_time(x):
        t = pd.to_datetime(groups[x]['timestamp_utc'], format='mixed', utc=True, errors='coerce').min()
        return (pd.isna(t), 0 if pd.isna(t) else t.value, x)
    ordered = sorted(active + [eid], key=start_time)
    pos = ordered.index(eid)
    neighbors = ordered[max(0,pos-1):pos] + ordered[pos+1:pos+2]
    if not active:
        st.info('Kein weiteres Ereignis zum Verschmelzen vorhanden.')
        return
    def event_name(x):
        if x is None:
            return 'Bitte wählen'
        return f'E{x} | {clean_text(notes.get(keys[x], ("", ""))[0]) or "Unbenannt"} ({len(groups[x])} Fotos)'
    source = st.selectbox('Welches Ereignis soll in dieses integriert werden?',
                          [None] + neighbors + [x for x in ordered if x != eid and x not in neighbors],
                          format_func=event_name, key=f'timeline_merge_source_{key}')
    if source is None:
        return
    st.write(event_name(source))
    source_note = clean_text(notes.get(keys[source], ('', ''))[1])
    if source_note:
        st.text(source_note)
    other = sorted_photos(groups[source])
    st.caption('Erste Fotos des anderen Ereignisses')
    show_paths(other['SourceFile'].head(6).tolist())
    sid1, sid2 = members.get(key), members.get(keys[source])
    if sid1 != sid2 and (sid1 is not None or sid2 is not None):
        st.warning('Die Ereignisse haben unterschiedliche Reiseabschnitt-Zuordnungen. Das Zielereignis behält seine bisherige Zuordnung; bitte danach überprüfen.')
    st.caption(f'{len(photos)} + {len(other)} = {len(photos)+len(other)} Fotos. Der Name des ausgewählten Zielereignisses bleibt bevorzugt erhalten. Die bestehende Verschmelzungsfunktion führt die Notizen zusammen.')
    confirm = st.checkbox('Diese Ereignisse wirklich verschmelzen', key=f'timeline_confirm_{key}_{keys[source]}')
    if st.button('Verschmelzen', disabled=not confirm, key=f'timeline_merge_{key}_{keys[source]}'):
        try:
            count = merge_events(baseline, db, source, eid)
            st.session_state['timeline_message'] = f'{count} Fotos in Ereignis {eid} integriert.'
            st.rerun()
        except (ValueError, sqlite3.Error) as exc:
            st.error(str(exc))


def main():
    import streamlit as st

    st.set_page_config(page_title='Zeitleiste', layout='wide')
    st.title('Zeitleiste')
    st.caption('Reiseverlauf ansehen und einzelne Ereignisse gezielt überarbeiten. Änderungen werden nur durch deine Bestätigung gespeichert.')
    if 'timeline_message' in st.session_state:
        st.success(st.session_state.pop('timeline_message'))

    try:
        baseline, groups, keys, notes, sections, members, reviews, corrections, history, dismissed, completed = read_state(DATA)
        rows, galleries = build_timeline(groups, keys, notes, sections, members)
        candidate_pairs, predictions = read_candidates(DATA)
        suggestions = current_suggestions(galleries, candidate_pairs, predictions, reviews, corrections)
    except (OSError, sqlite3.Error, KeyError, ValueError) as exc:
        st.error(f'Reisedaten konnten nicht geladen werden: {exc}')
        st.stop()
        return

    a, b, c = st.columns(3)
    a.metric('Aktive Ereignisse', len(rows))
    b.metric('Zugeordnete Fotos', sum(r['count'] for r in rows))
    c.metric('Fotos ohne Ereignis', len(groups.get(0, [])))
    if not rows:
        st.info('Es gibt noch keine zugeordneten Ereignisse.')
        return

    day_options = list(dict.fromkeys(r['day'] for r in rows))
    if UNKNOWN_DAY in day_options:
        day_options.remove(UNKNOWN_DAY)
        day_options.append(UNKNOWN_DAY)
    day = st.sidebar.selectbox('Aufnahmetag (Ereignisbeginn)', [None] + day_options,
                              format_func=lambda d: 'Alle Tage' if d is None else d)
    available_sections = list(dict.fromkeys(r['section_id'] for r in rows))
    section_options = ['all'] + available_sections
    section = st.sidebar.selectbox(
        'Reiseabschnitt', section_options,
        format_func=lambda sid: 'Alle Reiseabschnitte' if sid == 'all' else (
            'Ohne Reiseabschnitt' if sid is None else f'{sections[sid][0]} (Abschnitt {sid})'
        )
    )
    filtered = [r for r in rows if (day is None or r['day'] == day)
                and (section == 'all' or r['section_id'] == section)]
    if not filtered:
        st.info('Keine Ereignisse passen zu diesen Filtern.')
        return

    show_hidden = st.sidebar.checkbox('Ausgeblendete Trennvorschläge anzeigen')
    for eid, options in suggestions.items():
        signature = membership_signature(galleries[eid])
        for item in options:
            item['dismissed'] = (keys[eid], signature, *item['pair']) in dismissed
        if not show_hidden:
            suggestions[eid] = [item for item in options if not item['dismissed']]
    def is_completed(eid):
        return (keys[eid], membership_signature(galleries[eid])) in completed
    st.sidebar.metric('Als stimmig markiert', sum(is_completed(r['eid']) for r in rows))
    review_only = st.sidebar.checkbox('Nur Ereignisse mit wichtigen Trennvorschlägen')
    if review_only:
        filtered = [r for r in filtered if not is_completed(r['eid']) and any(s['priority'] <= 2 for s in suggestions[r['eid']])]
    elif st.sidebar.checkbox('Abgeschlossene Ereignisse ausblenden'):
        filtered = [r for r in filtered if not is_completed(r['eid'])]
    if not filtered:
        st.info('Keine Ereignisse mit den gewählten Kriterien.')
        return
    st.subheader('Reiseverlauf')
    st.caption(f'{len(filtered)} Ereignisse · {sum(r["count"] for r in filtered)} Fotos. Sortiert nach dem ersten gesicherten UTC-Zeitpunkt; angezeigte Aufnahmezeiten sind kamera-lokal, soweit bekannt. Ereignisse ueber Mitternacht bleiben unter ihrem Starttag.')
    overview = pd.DataFrame([
        {'Tag': r['day'], 'ID': r['eid'], 'Ereignis': r['title'],
         'Reiseabschnitt': r['section'], 'Aufnahmezeitraum': r['span'],
         'Fotos': r['count'], 'Status': 'Stimmig' if is_completed(r['eid']) else 'Offen', 'Wichtige Trennvorschläge': sum(s['priority'] <= 2 for s in suggestions[r['eid']])} for r in filtered
    ])
    st.dataframe(overview, hide_index=True)

    by_id = {r['eid']: r for r in filtered}
    ids = list(by_id)
    eid = st.selectbox('Ereignis ansehen', ids,
                       format_func=lambda x: f'{by_id[x]["day"]} | {by_id[x]["title"]} (E{x}, {by_id[x]["count"]} Fotos)')
    info = by_id[eid]
    photos = galleries[eid]
    st.subheader(info['title'])
    st.caption(f'Ereignis {eid} · {info["section"]} · {info["span"]}')
    if info['section_id'] is not None:
        section_note = clean_text(sections[info['section_id']][1])
        if section_note:
            with st.expander('Erinnerungen zum Reiseabschnitt'):
                st.text(section_note)
    if info['note']:
        st.text(info['note'])
    if info['unknown']:
        st.caption(f'{info["unknown"]} Fotos ohne gesicherte Aufnahmezeit stehen am Ende dieses Ereignisses.')

    @st.cache_data(max_entries=256, show_spinner=False)
    def thumbnail(path):
        with Image.open(path) as image:
            image = ImageOps.exif_transpose(image)
            image.thumbnail((440, 330))
            buffer = BytesIO()
            image.convert('RGB').save(buffer, format='JPEG')
            return buffer.getvalue()

    mode = st.radio('Ansicht', ['Fotogalerie', 'Überarbeiten'], horizontal=True, key=f'timeline_mode_{keys[eid]}')
    if mode == 'Überarbeiten':
        show_workshop(st, baseline, groups, keys, notes, sections, members, history,
                      eid, photos, suggestions[eid], thumbnail, completed)
        return

    total_pages = (len(photos) + PAGE_SIZE - 1) // PAGE_SIZE
    page = st.selectbox('Fotoseite', list(range(1, total_pages + 1)),
                        key=f'timeline_page_{eid}_{total_pages}',
                        format_func=lambda p: f'{p} von {total_pages}')
    start = (page - 1) * PAGE_SIZE
    visible = photos.iloc[start:start + PAGE_SIZE]
    st.caption(f'Fotos {start + 1}–{start + len(visible)} von {len(photos)}')
    for offset in range(0, len(visible), 4):
        cols = st.columns(4)
        for col, (_, photo) in zip(cols, visible.iloc[offset:offset + 4].iterrows()):
            with col:
                path = str(photo['SourceFile'])
                try:
                    st.image(thumbnail(path))
                except (OSError, ValueError):
                    st.caption('Bild nicht verfuegbar')
                st.caption(local_label(photo))
                st.caption(Path(path).name)
    st.caption('Noch keinem Ereignis zugeordnete Fotos findest du weiterhin in der Hauptanwendung. Zum Bearbeiten der Reiseabschnitte nutze die Seite Reisechronik.')


if __name__ == '__main__':
    main()
