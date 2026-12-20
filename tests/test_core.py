"""Regression tests using synthetic data only.

Run from the repository root:
    python -m unittest discover -s tests -v
"""
import itertools
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src import boundary_review, geo_atlas, merge_candidates, photobook
from src import sections, semantic_notes, text_guided, train_boundary_model


def photos(seconds, latitudes, longitudes):
    n = len(seconds)
    t0 = pd.Timestamp('2025-01-01T10:00:00Z')
    return pd.DataFrame({
        'SourceFile': [f'photo_{i}.jpg' for i in range(n)],
        'timestamp_utc': [t0 + pd.Timedelta(seconds=s) if s is not None else pd.NaT
                          for s in seconds],
        'GPSLatitude': latitudes,
        'GPSLongitude': longitudes,
    })


class GeoTests(unittest.TestCase):
    def test_interpolation_preserves_exif(self):
        df = photos([0, 60, 120], [48.0, np.nan, 48.002], [11., np.nan, 11.])
        original = df.copy(deep=True)
        result = geo_atlas.reconstruct_locations(df)
        self.assertAlmostEqual(result.loc[1, 'geo_lat'], 48.001)
        self.assertEqual(result.loc[1, 'geo_source'], geo_atlas.ESTIMATED)
        pd.testing.assert_frame_equal(df, original)
        pd.testing.assert_series_equal(result['GPSLatitude'], original['GPSLatitude'])

    def test_nearest_does_not_chain_or_invent_undated_location(self):
        df = photos([0, 110, 220, None], [48., np.nan, np.nan, np.nan],
                    [11., np.nan, np.nan, np.nan])
        result = geo_atlas.reconstruct_with_nearest(df)
        self.assertEqual(result['geo_method'].tolist(),
                         ['EXIF', 'Zeitnachbar', 'Unbekannt', 'Unbekannt'])
        self.assertEqual(result.loc[1, 'geo_neighbor'], 'photo_0.jpg')

    def test_conflicting_equal_time_anchors_are_not_guessed(self):
        df = photos([0, 0, 0], [48., 49., np.nan], [11., 11., np.nan])
        result = geo_atlas.reconstruct_with_nearest(df)
        self.assertEqual(result.loc[2, 'geo_source'], geo_atlas.UNKNOWN)

    def test_distributed_event_has_no_single_pin(self):
        df = photos([0, 120], [48., 49.], [11., 11.])
        df['current_event_id'] = 1
        row = geo_atlas.summarize_event_locations(
            geo_atlas.reconstruct_with_nearest(df)).iloc[0]
        self.assertEqual(row['Standorttyp'], 'Räumlich verteilt')
        self.assertTrue(pd.isna(row['event_lat']))


class SegmentationTests(unittest.TestCase):
    def test_can_abstain_from_split(self):
        scores = np.tile([0.6, 0.1, 0.0], (12, 1))
        result = text_guided.ordered_segments(scores)
        self.assertEqual(result['cuts'], [])

    def test_can_skip_an_unphotographed_activity(self):
        scores = np.array([[.9, .1, .0]] * 4 + [[.0, .1, .9]] * 4)
        result = text_guided.ordered_segments(scores, min_length=4)
        self.assertEqual(result['segments'], [(0, 4, 0), (4, 8, 2)])

    def test_dp_matches_small_exhaustive_search(self):
        rng = np.random.default_rng(42)
        for _ in range(12):
            s = rng.uniform(-.2, .8, size=(6, 3))
            penalty = .12
            # Exhaustive monotone label paths, with a minimum run length of 2.
            values = []
            for labels in itertools.combinations_with_replacement(range(3), len(s)):
                runs = [len(list(g)) for _, g in itertools.groupby(labels)]
                if min(runs) >= 2:
                    values.append(s[np.arange(len(s)), labels].sum()
                                  - penalty * (len(runs) - 1))
            result = text_guided.ordered_segments(s, min_length=2,
                                                   penalty=penalty, min_gain=0)
            value = sum(s[a:b, j].sum() for a, b, j in result['segments'])
            value -= penalty * len(result['cuts'])
            self.assertAlmostEqual(value, max(values))


class RankingTests(unittest.TestCase):
    def test_merge_prefers_similar_neighbor(self):
        base = photos([0, 60, 120, 180, 240, 300], [np.nan] * 6, [np.nan] * 6)
        groups = {i+1: base.iloc[2*i:2*i+2] for i in range(3)}
        vec = np.array([[1., 0.]] * 4 + [[0., 1.]] * 2)
        rows, _ = merge_candidates.rank_candidates(
            groups, {1:'a', 2:'b', 3:'c'}, vec, base['SourceFile'].tolist())
        self.assertEqual([(r['left_id'], r['right_id']) for r in rows], [(1, 2), (2, 3)])
        self.assertGreater(rows[0]['score'], rows[1]['score'])

    def test_section_ranking_excludes_query_from_references(self):
        t = pd.Timestamp('2025-01-01T10:00:00Z')
        features = {1: {'image': np.array([1., 0.]), 'interval': (t,t)},
                    2: {'image': np.array([0., 1.]), 'interval': (t,t)},
                    3: {'image': np.array([1., 0.]), 'interval': (t,t)}}
        rows, used = semantic_notes.rank_sections(1, features, {}, {}, [10, 20],
                                                   {1:10, 2:10, 3:20})
        self.assertEqual(set(used), {'image', 'time'})
        self.assertEqual(rows[0]['section_id'], 20)
        self.assertEqual(rows[1]['reference_events'], 1)
        self.assertAlmostEqual(rows[1]['image'], 0.)


class PersistenceTests(unittest.TestCase):
    def test_section_move_has_unique_membership(self):
        with closing(sqlite3.connect(':memory:')) as conn, conn:
            a = sections.create_section(conn, 'A')
            b = sections.create_section(conn, 'B')
            sections.save_section(conn, a, 'A', '', ['event'], ['event'])
            sections.save_section(conn, b, 'B', '', ['event'], ['event'])
            _, members = sections.read_sections(conn)
            self.assertEqual(members, {'event': b})

    def test_book_reimport_preserves_edits_and_selection(self):
        record = dict(event_key='a', event_id=1, title='Original', note='Note', when='Today',
                      paths=['a.jpg','b.jpg'], chapter_key='day:1', chapter_title='Day 1', chapter_note='')
        book = photobook.new_book()
        self.assertEqual(photobook.import_new(book, [record]), 1)
        entry = book['chapters'][0]['entries'][0]
        entry['title'] = 'Edited'
        photobook.update_selection(entry, ['a.jpg'], ['a.jpg'])
        photobook.update_selection(entry, ['b.jpg'], ['b.jpg'])
        self.assertEqual(photobook.import_new(book, [dict(record, title='Changed')]), 0)
        self.assertEqual(entry['title'], 'Edited')
        self.assertEqual(entry['selected'], ['a.jpg','b.jpg'])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'book.json'
            photobook.save_book(book, path)
            self.assertEqual(photobook.load_book(path), book)

    def test_exported_image_omits_exif(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'test.jpg'
            exif = Image.Exif()
            exif[0x010F] = 'Synthetic camera'
            Image.new('RGB', (32, 24), 'white').save(path, exif=exif)
            with Image.open(BytesIO(photobook.jpeg_bytes(path))) as exported:
                self.assertEqual(len(exported.getexif()), 0)
            with Image.open(path) as original:
                self.assertEqual(original.getexif()[0x010F], 'Synthetic camera')


class ModelTests(unittest.TestCase):
    def test_uncertain_labels_are_not_negatives_and_training_preserves_db(self):
        with tempfile.TemporaryDirectory() as d:
            data = Path(d)
            rows = []
            ratings = []
            for i, rating in enumerate(['Kein Ereigniswechsel']*3 + ['Sinnvolle Ereignisgrenze']*3 + ['Unsicher', None]):
                pair = (f'l{i}.jpg', f'r{i}.jpg')
                rows.append(dict(left_file=pair[0], right_file=pair[1], event_id=i+1,
                                 cut_before_photo=2, gap_seconds=20 if i<3 else 900,
                                 score=.1 if i<3 else .6))
                if rating is not None:
                    ratings.append((*pair, rating))
            pd.DataFrame(rows).to_csv(data/'hybrid_candidates.csv', index=False)
            db = data/'notes.sqlite3'
            with closing(sqlite3.connect(db)) as conn, conn:
                conn.execute('CREATE TABLE boundary_reviews (left_file TEXT, right_file TEXT, rating TEXT, PRIMARY KEY(left_file,right_file))')
                conn.executemany('INSERT INTO boundary_reviews VALUES (?,?,?)', ratings)
            before = db.read_bytes()
            with redirect_stdout(StringIO()):
                train_boundary_model.main(data)
            self.assertEqual(db.read_bytes(), before)
            self.assertEqual(len(pd.read_csv(data/'ml_boundary_cv.csv')), 6)
            pending = pd.read_csv(data/'ml_boundary_predictions.csv')
            self.assertEqual(pending['left_file'].tolist(), ['l7.jpg'])

    def test_pending_filters_already_reviewed_candidates(self):
        candidates = pd.DataFrame({'left_file':['a','b'], 'right_file':['x','y'],
                                   'gap_seconds':[800,800]})
        predictions = candidates.assign(ml_score_1=.8, ml_score_2=.2, ml_score_3=.3)
        reviews = pd.DataFrame({'left_file':['a'], 'right_file':['x'], 'rating':['Unsicher']})
        rows = boundary_review.rank_pending(candidates, predictions, reviews, boundary_review.MODES[0])
        self.assertEqual(rows['left_file'].tolist(), ['b'])


if __name__ == '__main__':
    unittest.main()
