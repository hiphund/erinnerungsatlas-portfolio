"""Paired, read-only evaluation of section ranking on existing trip data."""
from pathlib import Path
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd

from src.semantic_notes import (
    MODEL_NAME, description, text_index, event_features, rank_sections,
)


def complete(feature):
    return feature['image'] is not None and feature['interval'] is not None


def prepare(features, event_texts, section_texts, memberships):
    """Use a fixed pool of sections with >=2 complete reference events."""
    usable = {eid: f for eid, f in features.items() if complete(f)}
    eligible = []
    diagnostics = []
    for sid, text in section_texts.items():
        members = [eid for eid in features if memberships.get(eid) == sid]
        good = [eid for eid in members if eid in usable]
        ok = len(good) >= 2 and bool(text.strip())
        diagnostics.append({
            'section_id': sid,
            'Aktive Ereignisse': len(members),
            'Mit Bild und Zeit': len(good),
            'Davon mit Text': sum(bool(event_texts.get(eid, '').strip()) for eid in good),
            'Teil des Vergleichs': ok,
        })
        if ok:
            eligible.append(sid)
    queries = [eid for eid in usable if memberships.get(eid) in eligible
               and event_texts.get(eid, '').strip()]
    return usable, eligible, queries, diagnostics


def verdict(rows, field, truth):
    """Do not turn arbitrary ordering of tied or absent scores into a hit."""
    if not rows or any(r[field] is None or not np.isfinite(r[field]) for r in rows):
        return None, 'Nicht auswertbar'
    best = max(r[field] for r in rows)
    leaders = [r['section_id'] for r in rows
               if np.isclose(r[field], best, rtol=0, atol=1e-8)]
    if len(leaders) != 1:
        return None, 'Gleichstand'
    pred = leaders[0]
    return pred, 'Richtig' if pred == truth else 'Falsch'


def evaluate(features, eligible, queries, memberships, event_vectors, section_vectors):
    records = []
    for eid in queries:
        truth = memberships[eid]
        plain, plain_used = rank_sections(eid, features, {}, {}, eligible, memberships)
        full, full_used = rank_sections(eid, features, event_vectors, section_vectors,
                                       eligible, memberships)
        # Both variants must have the intended evidence. Never compare a
        # text-only fallback with a score that uses no text by accident.
        valid = (set(plain_used) == {'image', 'time'}
                 and set(full_used) == {'image', 'time', 'text'})
        record = {'event_id': eid, 'truth': truth, 'valid': valid}
        for name, rows, field in [
            ('Zeit', plain, 'time'), ('Bild', plain, 'image'),
            ('Bild + Zeit', plain, 'score'), ('Bild + Zeit + Text', full, 'score'),
        ]:
            pred, result = verdict(rows, field, truth) if valid else (None, 'Nicht auswertbar')
            record[name + '_prediction'] = pred
            record[name] = result
        records.append(record)
    return records


def main():
    import streamlit as st
    from src.event_store import load_state
    from src.sections import read_sections

    data = Path(__file__).resolve().parents[1] / 'data'
    db = data / 'notes.sqlite3'
    st.set_page_config(page_title='Evaluation', layout='wide')
    st.title('Evaluation der Reiseabschnitte')
    st.caption('Gleiche Ereignisse, gleiche Kandidaten, mit und ohne Text. Keine gespeicherten Zuordnungen werden geaendert.')
    baseline = pd.read_csv(data / 'time_baseline.csv', dtype={'event_id': 'Int64'})
    if not db.exists() or not (data / 'embeddings.npz').exists():
        st.error('Notizdatenbank oder Bild-Embeddings fehlen.')
        st.stop()
    with closing(sqlite3.connect(db)) as conn, conn:
        _, groups, keys, notes = load_state(baseline, conn)
        sections, memberships_by_key = read_sections(conn)
    with np.load(data / 'embeddings.npz', allow_pickle=False) as archive:
        features = event_features(groups, archive['embeddings'], archive['paths'])
    memberships = {eid: memberships_by_key[keys[eid]] for eid in features
                   if memberships_by_key.get(keys[eid]) in sections}
    event_texts = {eid: description(*notes.get(keys[eid], ('', ''))) for eid in features}
    section_texts = {sid: description(*value) for sid, value in sections.items()}
    usable, eligible, queries, diagnostics = prepare(features, event_texts, section_texts, memberships)

    def section_label(sid):
        return f'{sections[sid][0]} (#{sid})'

    st.subheader('1. Datenbasis')
    if diagnostics:
        st.dataframe(pd.DataFrame([
            {'Abschnitt': section_label(r['section_id']),
             **{k: v for k, v in r.items() if k != 'section_id'}}
            for r in diagnostics]), hide_index=True)
    st.write(f'{len(eligible)} geeignete Abschnitte; {len(queries)} beschriebene Testereignisse.')
    st.caption('Nur Abschnitte mit mindestens zwei aktiven Ereignissen mit Bildvektoren und Zeitstempeln sowie Abschnittstext nehmen teil. Alle anderen bleiben unveraendert und werden nicht als Fehler gezaehlt.')
    if len(eligible) < 2 or not queries:
        st.info('Noch keine ausreichende Datenbasis: mindestens zwei geeignete Abschnitte und ein beschriebenes Testereignis erforderlich. Keine kuenstlichen Ereignisse anlegen; der Test kann warten.')
        st.stop()

    @st.cache_resource(show_spinner='Lade lokales Textmodell ...')
    def model():
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(MODEL_NAME, device='cpu')

    @st.cache_data(show_spinner=False, max_entries=16)
    def encode_cached(texts):
        return model().encode(list(texts), normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=False)

    if not st.button('Gepaarten Test starten'):
        st.stop()
    with st.spinner('Berechne Text-Embeddings und Zuordnungen ...'):
        event_vectors = text_index({eid: event_texts[eid] for eid in queries},
                                   lambda texts: encode_cached(tuple(texts)))
        section_vectors = text_index({sid: section_texts[sid] for sid in eligible},
                                     lambda texts: encode_cached(tuple(texts)))
        records = evaluate(usable, eligible, queries, memberships, event_vectors, section_vectors)

    st.subheader('2. Ergebnisse')
    valid = [r for r in records if r['valid']]
    methods = ['Zeit', 'Bild', 'Bild + Zeit', 'Bild + Zeit + Text']
    summary = []
    for name in methods:
        correct = sum(r[name] == 'Richtig' for r in valid)
        wrong = sum(r[name] == 'Falsch' for r in valid)
        ties = sum(r[name] == 'Gleichstand' for r in valid)
        summary.append({'Methode': name, 'Richtig': correct, 'Falsch': wrong,
                        'Gleichstand': ties, 'Top-1 (%)': round(100 * correct / len(valid), 1) if valid else None})
    st.dataframe(pd.DataFrame(summary), hide_index=True)
    st.caption(f'{len(valid)} gepaarte Testfaelle; {len(records) - len(valid)} nicht auswertbar. Gleichstaende sind keine eindeutigen Treffer und bleiben im Nenner.')
    a, b = 'Bild + Zeit', 'Bild + Zeit + Text'
    improved = sum(r[a] != 'Richtig' and r[b] == 'Richtig' for r in valid)
    degraded = sum(r[a] == 'Richtig' and r[b] != 'Richtig' for r in valid)
    st.write(f'Durch Text neu richtig: {improved}; durch Text nicht mehr richtig: {degraded}.')
    st.subheader('3. Einzelne Testereignisse')
    details = []
    for r in records:
        eid = r['event_id']
        item = {'Ereignis': eid, 'Name': notes.get(keys[eid], ('', ''))[0] or '',
                'Richtiger Abschnitt': section_label(r['truth'])}
        for method in methods:
            pred = r[method + '_prediction']
            item[method] = section_label(pred) if pred is not None else r[method]
        item['Auswertbar'] = r['valid']
        details.append(item)
    st.dataframe(pd.DataFrame(details), hide_index=True)
    st.caption('Explorativer Test innerhalb derselben Reise. Abschnittsbeschreibungen bleiben bekannte Hinweise und koennen das Testereignis bereits erwaehnen. Kein unabhängiger Test an neuen Reisen.')


if __name__ == '__main__':
    main()
