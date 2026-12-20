import numpy as np
import pandas as pd

data = np.load(
    "data/embeddings.npz",
    allow_pickle=False
)

V = data["embeddings"]
paths = data["paths"]

print("Embedding-Matrix:", V.shape)

# Überprüfen, ob alle Vektoren normiert sind
norms = np.linalg.norm(V, axis=1)

print("\nVektornormen:")
print(pd.Series(norms).describe())

# Paarweise Kosinusähnlichkeit
similarity = V @ V.T

# Selbstähnlichkeit ausschließen
np.fill_diagonal(similarity, -np.inf)

# Ähnlichstes anderes Bild für jedes Foto
nearest = np.argmax(similarity, axis=1)

best_scores = similarity[
    np.arange(len(V)), nearest
]

print("\nÄhnlichkeit zum nächsten Nachbarn:")
print(pd.Series(best_scores).describe())

print("\nAnzahl Bilder mit sehr ähnlichem Nachbarn:")

for threshold in [0.8, 0.9, 0.95, 0.98]:
    count = (best_scores >= threshold).sum()
    print(f"Ab {threshold}: {count}")
