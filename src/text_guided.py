"""Optional, ordered segmentation with the existing OpenCLIP embedding space.

No database writes. Activities may be skipped; a single segment is valid.
"""
from pathlib import Path
import numpy as np

ARCH = 'ViT-B-32'
PRETRAINED = 'laion2b_s34b_b79k'


def load_clip():
    import open_clip
    model, _, _ = open_clip.create_model_and_transforms(ARCH, pretrained=PRETRAINED)
    model = model.to('cpu').eval()
    return model, open_clip.get_tokenizer(ARCH)


def encode_prompts(model_and_tokenizer, prompts):
    import torch
    model, tokenizer = model_and_tokenizer
    with torch.inference_mode():
        vectors = model.encode_text(tokenizer(list(prompts)).to('cpu'))
    return unit_rows(vectors.float().cpu().numpy())


def unit_rows(vectors):
    a = np.asarray(vectors, dtype=np.float64)
    if a.ndim != 2 or not np.isfinite(a).all():
        raise ValueError('Embedding-Matrix ist ungueltig.')
    norms = np.linalg.norm(a, axis=1, keepdims=True)
    if (norms <= 1e-12).any():
        raise ValueError('Mindestens ein Embedding hat Norm null.')
    return a / norms


def read_embeddings(path):
    with np.load(Path(path), allow_pickle=False) as archive:
        paths = archive['paths'].astype(str).tolist()
        vectors = archive['embeddings']
        model_info = str(archive['model'].item()) if 'model' in archive and archive['model'].size == 1 else ''
    if len(paths) != len(vectors) or len(set(paths)) != len(paths):
        raise ValueError('Die Embedding-Datei enthaelt inkonsistente Fotopfade.')
    return {p: v for p, v in zip(paths, vectors)}, model_info


def photo_text_scores(index, paths, text_vectors):
    missing = [p for p in paths if p not in index]
    if missing:
        raise ValueError(f'Fuer {len(missing)} Fotos fehlen Embeddings. Keine textgestuetzte Trennempfehlung.')
    images = unit_rows(np.stack([index[p] for p in paths]))
    text = unit_rows(text_vectors)
    if images.shape[1] != text.shape[1]:
        raise ValueError('Bild- und Text-Embeddings haben verschiedene Dimensionen.')
    return images @ text.T


def ordered_segments(scores, min_length=4, penalty=0.30, min_gain=0.01):
    """Maximise sum of cosine scores minus penalty per boundary.

    At most one contiguous interval per prompt, in prompt order; prompts can be
    skipped. Compare against the best single prompt; abstain if improvement per
    photo, after penalties, is below min_gain. Cut indices are zero-based.
    O(k^2 n) time, O(kn) memory. All thresholds are exploratory, not learned.
    """
    s = np.asarray(scores, dtype=float)
    if s.ndim != 2 or not np.isfinite(s).all() or not s.shape[0] or not s.shape[1]:
        raise ValueError('Ungueltige Aehnlichkeitsmatrix.')
    if min_length < 1 or penalty < 0 or min_gain < 0:
        raise ValueError('Ungueltige Segmentierungsparameter.')
    n, k = s.shape
    prefix = np.vstack([np.zeros((1, k)), np.cumsum(s, axis=0)])
    single = int(np.argmax(prefix[n]))
    base = float(prefix[n, single])
    fallback = dict(segments=[(0, n, single)], cuts=[], gain=0.0,
                    best_gain=0.0, single_label=single)
    if n < 2 * min_length or k < 2:
        return fallback
    dp = np.full((k, n + 1), -np.inf)
    prev_j = np.full((k, n + 1), -1, dtype=int)
    prev_t = np.zeros((k, n + 1), dtype=int)
    # j increases monotonically across segments. Start anywhere in label order.
    for j in range(k):
        best, best_j, best_t = -np.inf, -1, 0
        for t in range(min_length, n + 1):
            start = t - min_length
            if j and start >= min_length:
                h = int(np.argmax(dp[:j, start]))
                candidate = dp[h, start] - prefix[start, j] - penalty
                if candidate > best:
                    best, best_j, best_t = candidate, h, start
            dp[j, t] = prefix[t, j]
            if best + prefix[t, j] > dp[j, t] + 1e-12:
                dp[j, t] = best + prefix[t, j]
                prev_j[j, t], prev_t[j, t] = best_j, best_t
    j = int(np.argmax(dp[:, n]))
    gain = max(0.0, float(dp[j, n] - base) / n)
    if gain <= 1e-12 or gain < min_gain:
        return dict(fallback, best_gain=gain)
    segments = []
    t = n
    while j >= 0:
        start = int(prev_t[j, t])
        segments.append((start, t, j))
        j, t = int(prev_j[j, t]), start
    segments.reverse()
    return dict(segments=segments, cuts=[a for a, _, _ in segments[1:]],
                gain=gain, best_gain=gain, single_label=single)
