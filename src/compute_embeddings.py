import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import open_clip

from PIL import Image, ImageOps
from tqdm import tqdm


parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int)
args = parser.parse_args()

BATCH_SIZE = 16
DEVICE = "cpu"

# Modell laden
model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32",
    pretrained="laion2b_s34b_b79k"
)

model = model.to(DEVICE)
model.eval()

# Alle Fotos laden, auch die ohne Ereigniszuordnung
df = pd.read_csv("data/time_baseline.csv")

paths = (
    df["SourceFile"]
    .dropna()
    .drop_duplicates()
    .tolist()
)

# Optionaler Testlauf mit wenigen Bildern
if args.limit is not None:
    paths = paths[:args.limit]

all_embeddings = []
all_paths = []
failed = []

# Bilder in kleinen Batches verarbeiten
for start in tqdm(
    range(0, len(paths), BATCH_SIZE),
    desc="Berechne Embeddings"
):
    batch_paths = paths[start:start + BATCH_SIZE]

    images = []
    valid_paths = []

    for path in batch_paths:
        try:
            with Image.open(path) as image:
                image = ImageOps.exif_transpose(image)
                image = image.convert("RGB")
                images.append(preprocess(image))

            valid_paths.append(path)

        except (OSError, ValueError):
            failed.append(path)

    if not images:
        continue

    batch = torch.stack(images).to(DEVICE)

    # Nur Inferenz, kein Training
    with torch.inference_mode():
        features = model.encode_image(batch)

        # Vektoren auf Länge 1 normieren
        features = torch.nn.functional.normalize(
            features.float(),
            dim=-1
        )

    all_embeddings.append(features.cpu().numpy())
    all_paths.extend(valid_paths)

if not all_embeddings:
    raise SystemExit("Keine Bilder verarbeitet.")

embeddings = np.concatenate(all_embeddings, axis=0)

# Testlauf und vollständige Berechnung getrennt speichern
output = Path(
    "data/embeddings.npz"
    if args.limit is None
    else "data/embeddings_test.npz"
)

np.savez_compressed(
    output,
    embeddings=embeddings,
    paths=np.array(all_paths, dtype=str),
    model=np.array("ViT-B-32/laion2b_s34b_b79k")
)

print("\nVerarbeitete Fotos:", len(all_paths))
print("Fehlgeschlagene Fotos:", len(failed))
print("Dimension der Embeddings:", embeddings.shape)
print("Gespeichert unter:", output)
