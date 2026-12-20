"""Geographical overview and day-by-day timeline; all estimates are read-only."""
from contextlib import closing
from io import BytesIO
from pathlib import Path
import sqlite3

from hashlib import sha256
from html import escape
import math

import plotly.graph_objects as go
from plotly.colors import qualitative
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from src.event_store import load_state
from src.geo_atlas import (OBSERVED, ESTIMATED, UNKNOWN, reconstruct_with_nearest,
                           summarize_event_locations, evaluate_nearest)
from src.sections import read_sections

DATA = Path(__file__).resolve().parents[1] / 'data'
DB = DATA / 'notes.sqlite3'
LABELS = {OBSERVED: 'EXIF-GPS', ESTIMATED: 'Geschätzt', UNKNOWN: 'Unbekannt'}

st.set_page_config(page_title='Reiseatlas', layout='wide')
st.title('Geografischer Reiseatlas')
st.caption('Entdecke deine Reise anhand von Ereignissen, Reiseabschnitten und Aufnahmeorten.')


def read_state():
    baseline = pd.read_csv(DATA / 'time_baseline.csv', dtype={'event_id': 'Int64'})
    # Existing helpers initialise tables; let them do this only on a snapshot.
    with closing(sqlite3.connect(DB.resolve().as_uri() + '?mode=ro', uri=True)) as source:
        with closing(sqlite3.connect(':memory:')) as snapshot:
            source.backup(snapshot)
            current, groups, keys, notes = load_state(baseline, snapshot)
            sections, members = read_sections(snapshot)
    return current, groups, keys, notes, sections, members


@st.cache_data(show_spinner=False, max_entries=4)
def calculate(photos):
    return reconstruct_with_nearest(photos)


@st.cache_data(show_spinner=False, max_entries=4)
def validate(photos):
    return {"Einzelne GPS-Zeitpunkte": evaluate_nearest(photos),
            "10-Minuten-Blöcke": evaluate_nearest(photos, by_block=True)}


@st.cache_data(show_spinner=False, max_entries=128)
def thumbnail(path):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        im.thumbnail((620, 420))
        buf = BytesIO()
        im.convert('RGB').save(buf, format='JPEG')
        return buf.getvalue()


def marker_rows(points, locations, event_mode, show_estimates):
    """Use measured/estimated locations only. Retain every event at shared coordinates."""
    records = []
    if event_mode:
        for row in locations.itertuples(index=False, name=None):
            record = dict(zip(locations.columns, row))
            if pd.isna(record['event_lat']):
                continue
            if not show_estimates and record['Standorttyp'] != 'EXIF-gestützt':
                continue
            eid = int(record['current_event_id'])
            records.append(dict(lat=float(record['event_lat']), lon=float(record['event_lon']),
                                eid=eid, sid=section_id(eid), kind=record['Standorttyp'],
                                description=f"Ereignisort · {record['Fotos']} Fotos im Ereignis", representative=True))
        # Distributed events have no single representative point. Show their
        # actual available photo locations instead, without inventing a route.
        distributed = locations.loc[locations['Standorttyp'].eq('Räumlich verteilt'), 'current_event_id']
        points = points[points['current_event_id'].isin(distributed)]
    for (eid, lat, lon, kind), group in points.groupby(
            ['current_event_id', 'geo_lat', 'geo_lon', 'location_label'], sort=False):
        eid = int(eid)
        records.append(dict(lat=float(lat), lon=float(lon), eid=eid, sid=section_id(eid),
                            kind=kind, description=f'{len(group)} Foto(s)' +
                            (' · räumlich verteiltes Ereignis' if event_mode else ''),
                            representative=False))
    return records


def aggregate_markers(records, color_mode):
    """Group exact coincident coordinates; no coordinate jitter or data loss."""
    by_position = {}
    for record in records:
        by_position.setdefault((record['lat'], record['lon']), []).append(record)
    palette = qualitative.Dark24
    result = []
    for (lat, lon), group in sorted(by_position.items()):
        eids = sorted({r['eid'] for r in group})
        sids = sorted({r['sid'] for r in group})
        kinds = sorted({r['kind'] for r in group})
        if color_mode == 'Reiseabschnitt':
            category = section_name(sids[0]) if len(sids) == 1 else 'Mehrere Reiseabschnitte'
            if len(sids) == 1 and sids[0] != 0:
                category = f'A{sids[0]} · {category}'
            color = palette[(sids[0]-1) % len(palette)] if len(sids) == 1 and sids[0] else '#777777'
        elif color_mode == 'Ereignis':
            category = event_label(eids[0]) if len(eids) == 1 else 'Mehrere Ereignisse'
            color = palette[(eids[0]-1) % len(palette)] if len(eids) == 1 and eids[0] else '#777777'
        else:
            category = kinds[0] if len(kinds) == 1 else 'Mehrere GPS-Herkünfte'
            color = {'EXIF-GPS': '#16805b', 'EXIF-gestützt': '#16805b',
                     'Interpolation': '#ce8929', 'Zeitnachbar': '#6855ad',
                     'Nur geschätzt': '#ce8929'}.get(category, '#777777')
        names = []
        for eid in eids:
            descriptions = sorted({f"{r['description']} ({r['kind']})" for r in group if r['eid'] == eid})
            names.append(f"<b>{escape(event_label(eid))}</b><br>"
                         f"{escape(section_name(section_id(eid)))}<br>"
                         + '<br>'.join(escape(d) for d in descriptions))
        # Keep the hover compact if many events share one exact position.
        hover = '<br><br>'.join(names[:6])
        if len(names) > 6:
            hover += f'<br>… und {len(names)-6} weitere Ereignisse (in der Auswahl unten)'
        label = (event_label(eids[0]) if len(eids) == 1 else f'{len(eids)} Ereignisse')
        if len(label) > 38:
            label = label[:35] + '…'
        result.append(dict(marker_id=len(result), lat=lat, lon=lon, eids=eids,
                           category=category, color=color, hover=hover, label=label,
                           representative=any(r['representative'] for r in group),
                           size=13 if any(r['representative'] for r in group) else 8))
    return result


def build_map(markers, online, show_labels, revision, active_id=None):
    """Keep the whole daily map visible; render the selected event on top."""
    fig = go.Figure()
    lat = [r['lat'] for r in markers]
    lon = [r['lon'] for r in markers]
    mid_lat = (min(lat)+max(lat))/2
    mid_lon = (min(lon)+max(lon))/2
    categories = sorted({r['category'] for r in markers})
    # Draw the inactive context first, the active event last. Shared positions
    # keep their complete event list and are highlighted if the active ID is in it.
    batches = []
    for category in categories:
        subset = [r for r in markers if r['category'] == category]
        if active_id is None:
            batches.append((False, category, subset))
        else:
            for focused in (False, True):
                batch = [r for r in subset if (active_id in r['eids']) == focused]
                if batch:
                    batches.append((focused, category, batch))
    seen = set()
    for focused, category, subset in sorted(batches, key=lambda item: item[0]):
        def map_label(r):
            if not show_labels or not r['representative']:
                return ''
            if focused and len(r['eids']) > 1:
                name = event_label(active_id)
                return escape(name[:32] + ('…' if len(name) > 32 else '') +
                              f" (+{len(r['eids'])-1})")
            return escape(r['label'])
        common = dict(name=escape(category), legendgroup=category,
                      showlegend=category not in seen,
                      customdata=[[r['marker_id']] for r in subset],
                      hovertext=[r['hover'] for r in subset],
                      hovertemplate='%{hovertext}<extra></extra>',
                      text=[map_label(r) for r in subset],
                      textposition='top center',
                      mode='markers+text' if show_labels else 'markers',
                      marker=dict(color=subset[0]['color'],
                                  size=[r['size'] + (8 if focused else 0) for r in subset],
                                  opacity=1.0 if focused else (.25 if active_id is not None else .85)))
        seen.add(category)
        if online:
            fig.add_trace(go.Scattermap(lat=[r['lat'] for r in subset],
                                        lon=[r['lon'] for r in subset], **common))
        else:
            fig.add_trace(go.Scatter(x=[r['lon'] for r in subset], y=[r['lat'] for r in subset],
                                     **common))
    if online:
        span = max(max(lon)-min(lon), (max(lat)-min(lat))/max(.1, math.cos(math.radians(mid_lat))), .001)
        zoom = min(16, max(0, math.log2(360/span)-1.5))
        fig.update_layout(map=dict(style='carto-positron', center=dict(lat=mid_lat, lon=mid_lon), zoom=zoom))
    else:
        fig.update_xaxes(title='Längengrad (°)', showgrid=True, zeroline=False)
        fig.update_yaxes(title='Breitengrad (°)', showgrid=True, zeroline=False,
                         scaleanchor='x', scaleratio=1/max(.1, math.cos(math.radians(mid_lat))))
    fig.update_layout(height=540, margin=dict(l=0, r=0, t=10, b=0),
                      clickmode='event+select', dragmode='pan', uirevision=revision,
                      legend=dict(title='Farbgebung', orientation='h', yanchor='top', y=-.13))
    return fig


def day_entries(photos):
    """One entry per assigned event present on this day, ordered by UTC."""
    entries = []
    valid = photos[photos['current_event_id'].ne(0) & photos['geo_time'].notna()]
    for eid, group in valid.groupby('current_event_id', sort=True):
        group = group.sort_values(['geo_time', 'SourceFile'], kind='stable')
        first, last = group.iloc[0], group.iloc[-1]
        def time_label(photo):
            local = photo['local_time']
            return local.strftime('%H:%M:%S') if pd.notna(local) else photo['geo_time'].strftime('%H:%M:%S UTC')
        entries.append(dict(eid=int(eid), start=first['geo_time'], end=last['geo_time'],
                            time=f"{time_label(first)} – {time_label(last)}", count=len(group)))
    return sorted(entries, key=lambda r: (r['start'], r['eid']))


def shifted_event(ids, current_id, delta):
    index = ids.index(current_id) if current_id in ids else 0
    return ids[max(0, min(len(ids)-1, index+delta))]


def step_event(key, ids, delta):
    # Streamlit executes button callbacks before the widgets are recreated.
    st.session_state[key] = shifted_event(ids, st.session_state.get(key), delta)


def overlaps_in_time(entries):
    """Event ranges can overlap after manual assignments; don't imply a strict partition."""
    latest_end = None
    for entry in entries:
        if latest_end is not None and entry['start'] < latest_end:
            return True
        latest_end = entry['end'] if latest_end is None else max(latest_end, entry['end'])
    return False


try:
    current, groups, keys, notes, sections, members = read_state()
    with st.spinner('GPS-Referenzen vergleichen ...'):
        geo = calculate(current)
except (ValueError, KeyError, OSError, sqlite3.Error) as exc:
    st.error(f'Reiseatlas konnte nicht geladen werden: {exc}')
    st.stop()


def title(eid):
    if eid == 0:
        return 'Nicht zugeordnete Fotos'
    return notes.get(keys[eid], ('', ''))[0] or f'Ereignis {eid}'


def section_id(eid):
    sid = members.get(keys.get(eid))
    return int(sid) if sid in sections else 0


def section_name(sid):
    return str(sections[sid][0]) if sid in sections else 'Ohne Reiseabschnitt'


def event_label(eid):
    return f'E{eid} – {title(eid)}' if eid else title(eid)


geo['event_title'] = geo['current_event_id'].map(title)
geo['section_id'] = geo['current_event_id'].map(section_id)
geo['section'] = geo['section_id'].map(section_name)
local_times = pd.to_datetime(geo['DateTimeOriginal'].astype('string').str.slice(0, 19),
                            format='%Y:%m:%d %H:%M:%S', errors='coerce')
geo['local_time'] = local_times
geo['day'] = local_times.dt.strftime('%Y-%m-%d').fillna('Unbekannt')
geo.loc[geo['geo_time'].isna(), 'day'] = 'Unbekannt'
geo['location_label'] = geo['geo_method'].replace({'EXIF': 'EXIF-GPS'})

st.sidebar.header('Kartenausschnitt')
timeline = st.sidebar.radio('Ansicht des Reiseatlas', ['Kartenübersicht', 'Tageschronik'],
                            key='geo_timeline_mode') == 'Tageschronik'
known_days = sorted(d for d in geo['day'].unique().tolist() if d != 'Unbekannt')
if timeline and not known_days:
    st.info('Keine Aufnahmetage mit gesicherter Zeit verfügbar.')
    st.stop()
days = known_days if timeline else ['Alle'] + sorted(geo['day'].unique().tolist())
day = st.sidebar.selectbox('Aufnahmetag', days, key='geo_timeline_day' if timeline else 'geo_overview_day')
view = geo if day == 'Alle' else geo[geo['day'].eq(day)]
sec = st.sidebar.selectbox(
    'Reiseabschnitt', [None] + sorted(view['section_id'].unique().tolist()),
    format_func=lambda s: 'Alle' if s is None else (f'A{s} · {section_name(s)}' if s else section_name(s)),
    key=f'geo_section_{timeline}_{day}')
if sec is not None:
    view = view[view['section_id'].eq(sec)]
active_id = None
entries = []
eid = None
if timeline:
    n_unassigned = int(view['current_event_id'].eq(0).sum())
    entries = day_entries(view)
    ids = [r['eid'] for r in entries]
    view = view[view['current_event_id'].isin(ids)]
    st.header(f'Tageschronik · {pd.Timestamp(day).strftime("%d.%m.%Y")}')
    st.caption('Reihenfolge nach dem ersten Foto des jeweiligen Ereignisses an diesem Tag (UTC); '
               'angezeigte Uhrzeiten stammen aus der Kamera. Notizen können das gesamte Ereignis beschreiben.')
    if n_unassigned:
        st.caption(f'{n_unassigned} noch nicht zugeordnete Fotos an diesem Tag findest du in der Kartenübersicht.')
    if ids:
        by_id = {r['eid']: r for r in entries}
        nav_revision = sha256(repr((day, sec, ids)).encode()).hexdigest()[:20]
        nav_key = f'geo_timeline_event_{nav_revision}'
        active_id = st.selectbox('Station der Tageschronik', ids,
                                 format_func=lambda e: f"{ids.index(e)+1}. {by_id[e]['time']} | {event_label(e)}",
                                 key=nav_key)
        pos = ids.index(active_id)
        prev, progress, nxt = st.columns([1, 2, 1])
        prev.button('← Zurück', disabled=pos == 0, on_click=step_event,
                    args=(nav_key, ids, -1), key=f'geo_prev_{nav_revision}')
        progress.write(f'**Station {pos+1} von {len(ids)}**')
        progress.progress((pos+1)/len(ids))
        nxt.button('Weiter →', disabled=pos == len(ids)-1, on_click=step_event,
                   args=(nav_key, ids, 1), key=f'geo_next_{nav_revision}')
        if overlaps_in_time(entries):
            st.caption('Einige Ereignis-Zeiträume überschneiden sich. Die Reihenfolge orientiert sich am jeweiligen ersten Foto, nicht an lückenlosen Zeitintervallen.')
        with st.expander('Alle Stationen dieses Tages'):
            st.dataframe(pd.DataFrame([{'Aktuell': '●' if r['eid'] == active_id else '',
                                        'Nr.': i+1, 'Uhrzeit': r['time'],
                                        'Ereignis': event_label(r['eid']),
                                        'Reiseabschnitt': section_name(section_id(r['eid'])),
                                        'Fotos': r['count']}
                                       for i, r in enumerate(entries)]), hide_index=True)
    else:
        st.info('Keine zugeordneten Ereignisse an diesem Tag bzw. in diesem Reiseabschnitt.')
else:
    ids = view.groupby('current_event_id')['geo_time'].min().sort_values(na_position='last').index.tolist()
    eid = st.sidebar.selectbox('Ereignis', [None] + ids,
                               format_func=lambda e: 'Alle Ereignisse' if e is None else f'{title(e)} (E{e})')
    if eid is not None:
        view = view[view['current_event_id'].eq(eid)]
        ids = [eid]

c1, c2, c3 = st.columns(3)
c1.metric('EXIF-GPS', int(view['geo_source'].eq(OBSERVED).sum()))
c2.metric('Geschätzt', int(view['geo_source'].eq(ESTIMATED).sum()))
c3.metric('Unbekannt', int(view['geo_source'].eq(UNKNOWN).sum()))
st.caption(f'{len(view)} Fotos im gewählten Ausschnitt. Interpolation: {int(view["geo_method"].eq("Interpolation").sum())} · Zeitnachbar: {int(view["geo_method"].eq("Zeitnachbar").sum())}.')
st.caption('Interpolation: 10 Minuten je Seite / 500 m zwischen GPS-Ankern. Falls nicht möglich: nächster originaler GPS-Punkt innerhalb von 120 Sekunden. Keine garantierte Ortsgenauigkeit.')
# In the overview keep the original full-event medoids. The timeline
# summarizes only the selected day's photographs, using unchanged photo estimates.
locations = summarize_event_locations(view if timeline else geo)
locations = locations[locations['current_event_id'].isin(view['current_event_id'])].copy()
locations['Ereignis'] = locations['current_event_id'].map(title)
locations['Reiseabschnitt'] = locations['current_event_id'].map(lambda e: section_name(section_id(e)))

st.subheader('Karte der Erinnerungen')
col_a, col_b = st.columns(2)
mode = col_a.radio('Ansicht', ['Ereigniskarte', 'Fotokarte'], horizontal=True)
color_mode = col_b.selectbox('Punkte einfärben nach', ['Reiseabschnitt', 'Ereignis', 'GPS-Herkunft'])
show_estimates = st.checkbox('Geschätzte Standorte einblenden', value=True)
show_labels = st.checkbox('Ereignisnamen auf der Karte anzeigen', value=True,
                          disabled=mode == 'Fotokarte')
online = st.checkbox('Online-Hintergrundkarte laden (optional)', value=False,
                     help='Kartendienste erhalten bei Abruf der Kartenkacheln Informationen über den betrachteten Kartenausschnitt. Fotos, Notizen und Dateipfade werden dafür nicht benötigt.')
points = view[view['geo_source'].isin([OBSERVED, ESTIMATED] if show_estimates else [OBSERVED])].copy()
records = marker_rows(points, locations, mode == 'Ereigniskarte', show_estimates)
markers = aggregate_markers(records, color_mode)
chosen_eids = []
if mode == 'Ereigniskarte':
    st.caption('Große Punkte: repräsentative Ereignisorte. Kleine Punkte: lokalisierte Fotos räumlich verteilter Ereignisse. ' +
               ('Ortsvorschläge nur aus Fotos dieses Tages.' if timeline else 'Ereignisorte beziehen sich auf das gesamte Ereignis, auch wenn ein Tag gefiltert wurde.'))
else:
    st.caption('Punkte an identischen Koordinaten sind zusammengefasst. Das Tooltip zeigt die Ereignisse und die Herkunft ihrer Positionen.')
if timeline and active_id is not None:
    if any(active_id in r['eids'] for r in markers):
        st.caption(f'Hervorgehoben: {event_label(active_id)}. Andere Stationen sind abgeblendet. Gemeinsame Standorte bleiben zusammengefasst.')
    else:
        st.info(f'Für {event_label(active_id)} ist im aktuellen Kartenfilter kein Standort sichtbar. Fotos und Notizen erscheinen trotzdem unten.')
if not markers:
    st.info('Keine darstellbaren Koordinaten im gewählten Ausschnitt. Unbekannte Standorte bleiben unbekannt.')
else:
    # Stable identity on reruns, but invalidate selection when marker content changes.
    revision = sha256(repr((timeline, day, sec, eid, mode, color_mode, show_estimates,
                            show_labels, online, markers)).encode()).hexdigest()[:20]
    chart = build_map(markers, online, show_labels and mode == 'Ereigniskarte', revision,
                      active_id=active_id)
    if timeline:
        # The daily map retains its extent on stepping. Navigation is deliberately
        # explicit (station selector/buttons), including for shared/unknown locations.
        st.plotly_chart(chart, key=f'geo_map_{revision}',
                        config={'scrollZoom': True, 'displaylogo': False}, theme=None)
        st.caption('Mit Zurück/Weiter oder der Stationsauswahl über der Karte navigieren. '
                   'Es werden nur vorhandene oder geschätzte Positionen gezeigt, keine erfundenen Wege.')
    else:
        selection = st.plotly_chart(chart, key=f'geo_map_{revision}', on_select='rerun',
                                    selection_mode='points', config={'scrollZoom': True, 'displaylogo': False},
                                    theme=None)
        for item in selection.selection.points:
            custom = item.get('customdata')
            if isinstance(custom, (list, tuple)) and custom:
                try:
                    idx = int(custom[0])
                    if 0 <= idx < len(markers):
                        chosen_eids.extend(markers[idx]['eids'])
                except (TypeError, ValueError):
                    pass
        chosen_eids = sorted(set(chosen_eids))
        st.caption('Mit der Maus über Punkte fahren oder sie anklicken. Bei überlappenden Punkten hilft auch die Ereignisauswahl unten.')
    st.caption('Online-Karte: externer Kartenhintergrund.' if online else 'Lokale Koordinatenansicht ohne externe Kartenkacheln.')
    if color_mode != 'GPS-Herkunft':
        st.caption('Grau: ohne Zuordnung oder mehrere Gruppen am selben Ort. Bei vielen Gruppen können Farben wiederverwendet werden.')

st.subheader('Erinnerungen zur aktuellen Station' if timeline else 'Erinnerungen zum Kartenpunkt')
if not ids:
    st.info('Keine Ereignisse im aktuellen Ausschnitt.')
else:
    if timeline:
        detail_id = active_id
        detail = view[view['current_event_id'].eq(detail_id)].sort_values(['geo_time', 'SourceFile'], na_position='last')
    else:
        if chosen_eids:
            st.write('Ausgewählter Kartenpunkt:', ' · '.join(event_label(e) for e in chosen_eids))
        # A click selects the relevant events. The dropdown also makes every
        # event accessible even when points overlap or no position is known.
        detail_ids = ([e for e in chosen_eids if e in ids] +
                      [e for e in ids if e not in chosen_eids])
        detail_revision = sha256(repr((day, sec, eid, chosen_eids, detail_ids)).encode()).hexdigest()[:16]
        detail_id = st.selectbox('Ereignis ansehen', detail_ids,
                                 format_func=lambda e: f'{event_label(e)} | {section_name(section_id(e))}',
                                 key=f'geo_details_{detail_revision}')
        detail = geo[geo['current_event_id'].eq(detail_id)].sort_values(['geo_time', 'SourceFile'], na_position='last')
    st.markdown(f'**{escape(event_label(detail_id))}**')
    if timeline:
        st.caption(f"{by_id[detail_id]['time']} · {section_name(section_id(detail_id))} · {len(detail)} Fotos an diesem Tag / {len(groups[detail_id])} im gesamten Ereignis")
    else:
        st.caption(f'{section_name(section_id(detail_id))} · {len(detail)} Fotos im gesamten Ereignis')
    note = notes.get(keys.get(detail_id), ('', ''))[1]
    if note:
        st.text(note)
    else:
        st.caption('Noch keine Ereignisnotiz vorhanden.')
    sid = section_id(detail_id)
    if sid in sections and sections[sid][1]:
        with st.expander('Notiz zum Reiseabschnitt'):
            st.text(sections[sid][1])
    location = locations[locations['current_event_id'].eq(detail_id)]
    if not location.empty:
        loc = location.iloc[0]
        st.caption(f"Standorttyp: {loc['Standorttyp']} · {loc['EXIF-GPS']} EXIF-Fotos · "
                   f"{loc['Interpolation'] + loc['Zeitnachbar']} geschätzte Fotostandorte · {loc['Unbekannt']} unbekannt")
    # Show up to six chronological samples, not a quality-based selection.
    if len(detail):
        n = min(6, len(detail))
        indexes = [round(i*(len(detail)-1)/max(1,n-1)) for i in range(n)]
        cols = st.columns(3)
        for i, index in enumerate(indexes):
            photo = detail.iloc[index]
            with cols[i % 3]:
                try:
                    st.image(thumbnail(str(photo['SourceFile'])))
                    st.caption(photo['location_label'])
                except (OSError, ValueError):
                    st.caption('Vorschaubild nicht verfügbar')
        st.caption('Chronologisch verteilte Bildvorschau, keine Bewertung der Fotoqualität.')
    if timeline and len(detail) > 6:
        with st.expander('Weitere Fotos dieser Station (chronologisch)'):
            if st.checkbox('Galerie laden', key=f'geo_gallery_on_{nav_revision}_{detail_id}'):
                page_size = 24
                n_pages = math.ceil(len(detail)/page_size)
                page = int(st.number_input('Fotoseite', min_value=1, max_value=n_pages, value=1,
                                           step=1, key=f'geo_gallery_page_{nav_revision}_{detail_id}_{len(detail)}'))
                gallery = detail.iloc[(page-1)*page_size:page*page_size]
                cols = st.columns(4)
                for i, photo in enumerate(gallery.itertuples(index=False)):
                    with cols[i % 4]:
                        try:
                            st.image(thumbnail(str(photo.SourceFile)))
                            st.caption(f"{(page-1)*page_size+i+1}. {photo.location_label}")
                        except (OSError, ValueError):
                            st.caption('Vorschaubild nicht verfügbar')


st.subheader('Geografische Abdeckung der Ereignisse')
if view.empty:
    st.info('Keine Fotos in diesem Filter.')
else:
    summary = (view.groupby(['current_event_id', 'event_title'], sort=False)['geo_source']
               .value_counts().unstack(fill_value=0).reindex(columns=[OBSERVED, ESTIMATED, UNKNOWN], fill_value=0))
    summary = summary.rename(columns=LABELS).reset_index().rename(columns={'current_event_id': 'ID', 'event_title': 'Ereignis'})
    summary['Fotos'] = summary[['EXIF-GPS', 'Geschätzt', 'Unbekannt']].sum(axis=1)
    st.dataframe(summary, hide_index=True)

st.subheader('Orte auf Ereignisebene')
st.caption(('Die Ortszusammenfassung berücksichtigt nur Fotos des ausgewählten Tages.' if timeline else 'Die Tages- und Abschnittsfilter wählen die Ereignisse aus. Die Ortszusammenfassung berücksichtigt jeweils alle Fotos des gesamten Ereignisses, auch außerhalb des gewählten Tages.') + ' Es werden keine unbekannten Fotostandorte ergänzt.')
if locations.empty:
    st.info('Keine zugeordneten Ereignisse im Ausschnitt.')
else:
    a, b, c = st.columns(3)
    a.metric('Mit Ortsvorschlag', int(locations['event_lat'].notna().sum()))
    b.metric('Räumlich verteilt', int(locations['Standorttyp'].eq('Räumlich verteilt').sum()))
    c.metric('Ohne Ortsinformation', int(locations['Standorttyp'].eq('Unbekannt').sum()))
    st.dataframe(locations.rename(columns={'current_event_id': 'ID', 'Radius_m': 'Max. Abstand (m)', 'event_lat': 'Breite', 'event_lon': 'Länge'})[
        ['ID', 'Ereignis', 'Reiseabschnitt', 'Fotos', 'EXIF-GPS', 'Interpolation', 'Zeitnachbar', 'Unbekannt',
         'Standorttyp', 'Max. Abstand (m)', 'Breite', 'Länge']], hide_index=True)
    st.caption('Der repräsentative Punkt ist ein Medoid verschiedener vorhandener Koordinaten, bevorzugt EXIF. Bei mehr als 500 m maximalem Abstand der lokalisierten Fotos wird kein Einzelort angegeben. Ein einzelner GPS-Punkt kann nur ein Hinweis sein; der Radius ist kein Unsicherheitsintervall.')

if ids:
    with st.expander('Einzelnes Foto und Herkunft seiner Position ansehen'):
        details = view[view['current_event_id'].eq(detail_id)].sort_values(['geo_time', 'SourceFile'], na_position='last').reset_index(drop=True)
        idx = st.selectbox('Foto', options=list(details.index),
                           format_func=lambda i: f"{i+1}: {Path(details.iloc[i]['SourceFile']).name} | {details.iloc[i]['location_label']}",
                           key=f'geo_photo_{timeline}_{detail_id}_{day}_{sec}')
        row = details.iloc[idx]
        try:
            st.image(thumbnail(str(row['SourceFile'])))
        except (OSError, ValueError) as exc:
            st.warning(f'Vorschaubild nicht verfügbar: {exc}')
        st.write('Standort:', row['location_label'])
        if row['geo_source'] != UNKNOWN:
            st.write(f"Breite {row['geo_lat']:.5f}°, Länge {row['geo_lon']:.5f}°")
        if row['geo_method'] == 'Zeitnachbar':
            st.write('Referenzfoto:', Path(row['geo_neighbor']).name)
            delta = row['geo_neighbor_delta_seconds']
            st.caption(f'Zeitdifferenz zum originalen GPS-Referenzfoto: {delta:+.0f} Sekunden (negativ = davor).')
        elif row['geo_method'] == 'Interpolation':
            st.caption(f"Abstand der GPS-Anker: {row['geo_anchor_distance_m']:.0f} m · "
                       f"zeitlich davor: {row['geo_anchor_before_min']:.1f} min · "
                       f"danach: {row['geo_anchor_after_min']:.1f} min")
            st.write('Referenzfotos:', Path(row['geo_anchor_before']).name, ' / ', Path(row['geo_anchor_after']).name)
            st.caption('Der Ankerabstand ist keine Fehlergrenze für den geschätzten Standort.')

with st.expander('Optional: GPS-Schätzungen automatisch testen'):
    st.write('Wir blenden 20 % der GPS-Zeitpunkte bzw. der belegten 10-Minuten-Blöcke aus und testen die Interpolation mit Zeitnachbar-Fallback. Keine Fotos oder Metadaten werden verändert.')
    if st.button('GPS-Test durchführen'):
        st.session_state['geo_validation_v2'] = validate(current)
    if 'geo_validation_v2' in st.session_state:
        for name, result in st.session_state['geo_validation_v2'].items():
            st.markdown(f'**{name}**')
            if result is None:
                st.info('Nicht genügend GPS-Referenzen für den Test.')
                continue
            n, m = result['test_count'], result['estimated_count']
            st.write(f'{m} von {n} ausgeblendeten GPS-Punkten geschätzt ({m/n:.1%}).')
            st.write(f"Innerhalb 50 m: {result['within_50m_count']} von {n} Testpunkten")
            if m:
                st.write(f"Median der Abweichung: {result['median_error_m']:.1f} m · 90%-Quantil: {result['p90_error_m']:.1f} m")
            else:
                st.info('Keine Schätzungen, daher kein Fehlerwert berechenbar.')
        st.caption('Fehler nur für geschätzte Punkte. Keine Validierung der zweiten Kamera oder des Ereignis-Medoids.')

st.caption('Alle Daten werden für diese Seite nur gelesen. Keine Koordinaten werden in Fotos, CSV-Dateien oder SQLite geschrieben.')
