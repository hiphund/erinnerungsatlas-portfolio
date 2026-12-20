"""Frozen experiment snapshots must survive later model runs."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from src.train_boundary_model import ARTIFACTS, save_run


class ModelArtifactTests(unittest.TestCase):
    def test_runs_and_legacy_are_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            data = Path(d)
            (data / 'hybrid_candidates.csv').write_text('score\n0.1\n')
            (data / 'ml_boundary_random_test.csv').write_bytes(b'frozen')
            for name in ARTIFACTS:
                (data / name).write_bytes(b'old-artifact')
            a = save_run(data, pd.DataFrame({'label': [0]}), pd.DataFrame({'score': [.1]}), {}, [{'Accuracy': 1}])
            b = save_run(data, pd.DataFrame({'label': [1]}), pd.DataFrame({'score': [.9]}), {}, [{'Accuracy': .5}])
            self.assertNotEqual(a, b)
            self.assertEqual(pd.read_csv(a / ARTIFACTS[0])['label'].tolist(), [0])
            self.assertEqual(pd.read_csv(b / ARTIFACTS[0])['label'].tolist(), [1])
            self.assertEqual((data / ARTIFACTS[0]).read_bytes(), (b / ARTIFACTS[0]).read_bytes())
            for name in ARTIFACTS:
                self.assertEqual((data / 'ml_runs' / 'legacy-before-versioning' / name).read_bytes(), b'old-artifact')
            self.assertTrue((a / 'manifest.json').exists())
            self.assertTrue((b / 'metrics.csv').exists())
            self.assertEqual((data / 'ml_boundary_random_test.csv').read_bytes(), b'frozen')
