import numpy as np


def find_event_matches(
    query_path,
    embeddings,
    paths,
    path_to_event
):
    # Dateipfade auf Matrixindizes abbilden
    index = {
        str(path): i
        for i, path in enumerate(paths)
    }

    # Kosinusähnlichkeit zu allen Bildern
    query = embeddings[index[query_path]]
    scores = embeddings @ query

    # Absteigend nach Ähnlichkeit sortieren
    ranked = np.argsort(scores)[::-1]

    matches = {}

    for i in ranked:
        path = str(paths[i])

        # Nicht mit sich selbst vergleichen
        if path == query_path:
            continue

        event_id = path_to_event.get(path)

        # Nicht zugeordnete Bilder überspringen
        if event_id is None:
            continue

        if event_id not in matches:
            matches[event_id] = []

        # Maximal zwei Vergleichsbilder pro Ereignis
        if len(matches[event_id]) < 2:
            matches[event_id].append(
                (path, float(scores[i]))
            )

    # Die drei ähnlichsten Ereignisse zurückgeben
    return list(matches.items())[:3]
