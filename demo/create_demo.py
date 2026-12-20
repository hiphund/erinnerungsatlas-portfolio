"""Generate private-data-free UI fixtures. Run from a fresh repository copy.

    python -m demo.create_demo

The image vectors and labels are intentionally synthetic, not CLIP inference
or empirical research results. Never run this against a populated data folder.
"""
from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from src.event_store import load_state
from src.sections import create_section, save_section
from src.segment_time import main as segment_time
from src.train_boundary_model import main as train


SCENARIOS = [
    ('Morning walk', 'Street', 'Garden', True),
    ('Museum', 'Gallery', 'Gallery', False),
    ('Afternoon trip', 'Train', 'Hill', True),
    ('Lake visit', 'Lake', 'Lake', False),
    ('City outing', 'Square', 'Cafe', True),
    ('Evening walk', 'Street', 'Street', False),
]
SCENES = sorted({scene for _, a, b, _ in SCENARIOS for scene in (a, b)})


def draw_fixture(path, scene, number):
    colors = [(104, 151, 185), (124, 167, 127), (189, 151, 110), (149, 139, 183)]
    idx = SCENES.index(scene)
    im = Image.new('RGB', (480, 320), '#f3eee5')
    d = ImageDraw.Draw(im)
    color = colors[idx % len(colors)]
    d.rectangle((15, 15, 465, 250), fill=color)
    d.ellipse((330, 32, 400, 102), fill='#f8e6ae')
    for j in range(4):
        x = 25 + j * 110
        h = 55 + (idx * 31 + j * 19 + number) % 115
        d.polygon([(x, 240), (x + 55, 240 - h), (x + 110, 240)], fill='#e0e6dc')
    d.text((24, 268), f'SYNTHETIC DEMO / {scene} / {number:02d}', fill='#222222')
    im.save(path, quality=90)


def main(root=None):
    root = Path(root or Path(__file__).resolve().parents[1]).resolve()
    data = root / 'data'
    if data.is_symlink() or (data.exists() and (not data.is_dir() or any(data.iterdir()))):
        raise SystemExit('Refusing to overwrite an existing data folder. Use a fresh project copy.')
    data.mkdir(exist_ok=True)
    images = data / 'demo_images'
    images.mkdir()
    (data / 'DEMO_DATA.txt').write_text('Synthetic illustrations, metadata, coordinates, vectors and labels. Not research data.\n')
    rng = np.random.default_rng(42)
    rows, vectors, paths, boundaries = [], [], [], []
    for eid, (title, first, second, change) in enumerate(SCENARIOS, start=1):
        start = datetime(2025, 1, 1 + (eid - 1) // 3, 9 + ((eid - 1) % 3) * 2, tzinfo=timezone.utc)
        event_paths = []
        for i in range(24):
            scene = first if i < 12 else second
            seconds = i * 12 if i < 12 else 11 * 12 + (900 if change else 480) + (i - 12) * 12
            when = start + timedelta(seconds=seconds)
            path = images / f'event_{eid:02d}_photo_{i:02d}.jpg'
            draw_fixture(path, scene, i)
            event_paths.append(str(path))
            paths.append(str(path))
            v = rng.normal(0, .008, 512)
            v[SCENES.index(scene)] += 1
            vectors.append(v / np.linalg.norm(v))
            row = dict(SourceFile=str(path), DateTimeOriginal=when.strftime('%Y:%m:%d %H:%M:%S'),
                       OffsetTimeOriginal='+00:00', ImageWidth=480, ImageHeight=320,
                       FileType='JPEG', Make='Synthetic', Model='Demo fixture')
            if i % 3 == 0:
                row.update(GPSLatitude=10 + eid * .01, GPSLongitude=20 + eid * .01)
            rows.append(row)
        boundaries.append((event_paths[11], event_paths[12], change))
    (data / 'exif.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    segment_time(data)
    np.savez_compressed(data / 'embeddings.npz', embeddings=np.asarray(vectors, dtype=np.float32),
                        paths=np.array(paths), model=np.array('synthetic-demo-vectors-not-CLIP'))
    for script in ('segment_visual.py', 'segment_hybrid.py'):
        subprocess.run([sys.executable, str(root / 'src' / script)], cwd=root, check=True)
    baseline = pd.read_csv(data / 'time_baseline.csv', dtype={'event_id': 'Int64'})
    candidates = pd.read_csv(data / 'hybrid_candidates.csv')
    with closing(sqlite3.connect(data / 'notes.sqlite3')) as conn, conn:
        _, _, keys, _ = load_state(baseline, conn)
        active = [keys[i] for i in range(1, len(SCENARIOS) + 1)]
        for eid, (title, first, second, _) in enumerate(SCENARIOS, start=1):
            conn.execute('INSERT INTO notes VALUES (?,?,?)', (keys[eid], 'DEMO: ' + title,
                         f'Fictional memory: {first} and {second}. Generated illustration fixtures.'))
        for index in range(2):
            title = f'DEMO: Day {index + 1}'
            sid = create_section(conn, title, 'Fictional itinerary.')
            save_section(conn, sid, title, 'Fictional itinerary.', active, active[index*3:index*3+3])
        conn.execute('CREATE TABLE boundary_reviews (left_file TEXT NOT NULL, right_file TEXT NOT NULL, event_id INTEGER, score REAL, rating TEXT, PRIMARY KEY(left_file,right_file))')
        for left, right, change in boundaries[:4]:
            row = candidates.loc[candidates['left_file'].eq(left) & candidates['right_file'].eq(right)].iloc[0]
            conn.execute('INSERT INTO boundary_reviews VALUES (?,?,?,?,?)', (left,right,int(row.event_id),float(row.score),
                         'Sinnvolle Ereignisgrenze' if change else 'Kein Ereigniswechsel'))
    print('\nSYNTHETIC DEMO TRAINING: results are not empirical performance evidence.')
    train(data)
    print('\nDemo created. Run streamlit from this project directory.')
    print('Text-guided CLIP matching is disabled for these synthetic vectors.')


if __name__ == '__main__':
    main()
