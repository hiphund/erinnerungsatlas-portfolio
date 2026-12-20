"""Regression tests for the original-event identity and persisted changes."""
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from io import StringIO
from pathlib import Path

import pandas as pd

from src import event_store, segment_time


def baseline():
    return pd.DataFrame({
        'SourceFile': ['a.jpg', 'b.jpg', 'c.jpg', 'd.jpg', 'unknown.jpg'],
        'event_id': pd.Series([1, 1, 1, 2, pd.NA], dtype='Int64'),
        'timestamp_utc': ['2025-01-01T10:00:00Z', '2025-01-01T10:01:00Z',
                          '2025-01-01T10:02:00Z', '2025-01-01T11:00:00Z', None],
    })


class EventStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.db = Path(self.temp.name) / 'notes.sqlite3'
        self.df = baseline()
        with closing(sqlite3.connect(self.db)) as conn, conn:
            _, _, self.keys, _ = event_store.load_state(self.df, conn)
            conn.execute('INSERT INTO notes VALUES (?,?,?)', (self.keys[1], 'A', 'Original memory'))

    def state(self, df=None):
        with closing(sqlite3.connect(self.db)) as conn, conn:
            return event_store.load_state(self.df if df is None else df, conn)

    def test_split_merge_preserves_notes_and_all_photos(self):
        new_id, count = event_store.split_at_boundary(self.df, self.db, 'a.jpg', 'b.jpg', 'B')
        self.assertEqual(count, 2)
        current, groups, keys, notes = self.state()
        self.assertEqual(keys[1], self.keys[1])
        self.assertEqual(notes[keys[1]], ('A', 'Original memory'))
        self.assertEqual(groups[new_id]['SourceFile'].tolist(), ['b.jpg', 'c.jpg'])
        self.assertEqual(groups[0]['SourceFile'].tolist(), ['unknown.jpg'])
        with self.assertRaises(ValueError):
            event_store.split_at_boundary(self.df, self.db, 'a.jpg', 'b.jpg')
        self.assertEqual(event_store.merge_events(self.df, self.db, new_id, 1), 2)
        _, groups, keys, notes = self.state()
        self.assertTrue(groups[new_id].empty)
        self.assertEqual(groups[1]['SourceFile'].tolist(), ['a.jpg', 'b.jpg', 'c.jpg'])
        self.assertIn('Original memory', notes[keys[1]][1])
        self.assertEqual(sum(map(len, groups.values())), len(self.df))

    def test_renamed_photo_does_not_silently_hide_notes(self):
        changed = self.df.copy()
        changed.loc[0, 'SourceFile'] = 'renamed.jpg'
        with self.assertRaisesRegex(ValueError, 'Baseline und Datenbank'):
            self.state(changed)
        self.assertEqual(self.state()[3][self.keys[1]][1], 'Original memory')

    def test_unknown_move_target_is_not_silently_ignored(self):
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute('INSERT INTO photo_moves (source_file,from_key,to_key) VALUES (?,?,?)',
                         ('a.jpg', self.keys[1], 'missing'))
        with self.assertRaisesRegex(ValueError, 'Baseline und Datenbank'):
            self.state()

    def test_split_uses_utc_order_and_ignores_invalid_times(self):
        shuffled = self.df.iloc[[2, 0, 1, 3, 4]].copy()
        current, groups, _, _ = self.state(shuffled)
        self.assertEqual(event_store.plan_split(current, groups, 'a.jpg', 'b.jpg'),
                         (1, ['b.jpg', 'c.jpg']))

    def test_undated_photo_can_move_but_stays_on_first_side(self):
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute('INSERT INTO photo_moves (source_file,from_key,to_key) VALUES (?,?,?)',
                         ('unknown.jpg', self.keys[0], self.keys[1]))
        new_id, count = event_store.split_at_boundary(self.df, self.db, 'a.jpg', 'b.jpg')
        self.assertEqual(count, 2)
        _, groups, _, _ = self.state()
        self.assertIn('unknown.jpg', groups[1]['SourceFile'].tolist())
        self.assertNotIn('unknown.jpg', groups[new_id]['SourceFile'].tolist())


class BaselineTests(unittest.TestCase):
    def test_create_once_and_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            data = Path(d)
            rows = [{'SourceFile': 'a.jpg', 'DateTimeOriginal': '2025:01:01 10:00:00',
                     'OffsetTimeOriginal': '+01:00'},
                    {'SourceFile': 'b.jpg', 'DateTimeOriginal': '2025:01:01 10:50:00',
                     'OffsetTimeOriginal': '+01:00'}]
            (data / 'exif.json').write_text(json.dumps(rows))
            with redirect_stdout(StringIO()):
                segment_time.main(data)
            out = data / 'time_baseline.csv'
            before = out.read_bytes()
            self.assertEqual(pd.read_csv(out)['event_id'].tolist(), [1, 2])
            with self.assertRaises(SystemExit):
                segment_time.main(data)
            self.assertEqual(out.read_bytes(), before)

    def test_existing_database_without_baseline_blocks_creation(self):
        with tempfile.TemporaryDirectory() as d:
            data = Path(d)
            (data / 'notes.sqlite3').touch()
            with self.assertRaises(SystemExit):
                segment_time.main(data)
            self.assertFalse((data / 'time_baseline.csv').exists())
