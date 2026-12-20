"""Train and compare boundary classifiers without editing the Reisechronik.

Usage from the project directory: python src/train_boundary_model.py
Inputs: data/hybrid_candidates.csv, data/notes.sqlite3 (read-only).
Outputs: data/ml_boundary_cv.csv, data/ml_boundary_predictions.csv,
         data/ml_boundary_models.joblib, versioned data/ml_runs/ snapshots.
"""

import argparse
import hashlib
import json
import platform
import shutil
from datetime import datetime, timezone
from uuid import uuid4
import sqlite3
from contextlib import closing
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LABELS = {
    "Sinnvolle Ereignisgrenze": 1,
    "Kein Ereigniswechsel": 0,
}
PAIR = ["left_file", "right_file"]
RULE_SECONDS = 7 * 60
FEATURES = {
    "ML Zeit": ["log_gap"],
    "ML Bild": ["score"],
    "ML Zeit + Bild": ["log_gap", "score"],
}


def load_examples(data_dir):
    candidates = pd.read_csv(data_dir / "hybrid_candidates.csv")
    required = set(PAIR + ["event_id", "cut_before_photo", "gap_seconds", "score"])
    missing = required - set(candidates.columns)
    if missing:
        raise ValueError(f"Fehlende CSV-Spalten: {sorted(missing)}")
    if candidates[PAIR].isna().any().any():
        raise ValueError("Kandidat ohne vollstaendiges Fotopaar.")
    if candidates.duplicated(PAIR).any():
        raise ValueError("Doppelte Fotopaare in hybrid_candidates.csv.")

    db = (data_dir / "notes.sqlite3").resolve()
    if not db.is_file():
        raise FileNotFoundError(db)
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as conn:
        reviews = pd.read_sql_query(
            "SELECT left_file, right_file, rating FROM boundary_reviews", conn
        )

    df = candidates.merge(reviews, on=PAIR, how="left", validate="one_to_one")
    df["label"] = df["rating"].map(LABELS)
    for col in ["gap_seconds", "score", "event_id"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # Use the same complete cases for every model in the comparison.
    df["valid_features"] = (
        np.isfinite(df[["gap_seconds", "score", "event_id"]]).all(axis=1)
        & df["gap_seconds"].ge(0)
        & df["score"].between(0, 2)
    )
    df["log_gap"] = np.log1p(df["gap_seconds"].where(df["gap_seconds"].ge(0)))
    return df


def make_model():
    # Scaling and class weights are estimated only from each training fold.
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=1000),
    )


def metrics(name, y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "Methode": name,
        "Accuracy": accuracy_score(y, pred),
        "BalancedAcc": balanced_accuracy_score(y, pred),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
    }



ARTIFACTS = ("ml_boundary_cv.csv", "ml_boundary_predictions.csv", "ml_boundary_models.joblib")


def archive_previous(data_dir):
    """Preserve pre-versioning artifacts once, without touching frozen tests."""
    runs = data_dir / "ml_runs"
    existing = [name for name in ARTIFACTS if (data_dir / name).is_file()]
    if existing and not runs.exists():
        legacy = runs / "legacy-before-versioning"
        legacy.mkdir(parents=True, exist_ok=False)
        for name in existing:
            shutil.copy2(data_dir / name, legacy / name)


def save_run(data_dir, labeled, pending, payload, reports):
    archive_previous(data_dir)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run = data_dir / "ml_runs" / f"{stamp}-{uuid4().hex[:8]}"
    run.mkdir(parents=True, exist_ok=False)
    labeled.to_csv(run / ARTIFACTS[0], index=False)
    pending.to_csv(run / ARTIFACTS[1], index=False)
    joblib.dump(payload, run / ARTIFACTS[2])
    pd.DataFrame(reports).to_csv(run / "metrics.csv", index=False)
    manifest = {
        "created_utc": stamp,
        "python": platform.python_version(),
        "numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
        "candidate_sha256": hashlib.sha256((data_dir / "hybrid_candidates.csv").read_bytes()).hexdigest(),
        "cv_sha256": hashlib.sha256((run / ARTIFACTS[0]).read_bytes()).hexdigest(),
        "training_examples": len(labeled), "threshold": 0.5,
        "class_weight": "balanced", "validation": "LeaveOneGroupOut(event_id)",
        "rule_seconds": RULE_SECONDS,
    }
    (run / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    # The existing UI expects these filenames. Keep them as the latest run.
    for name in ARTIFACTS:
        temporary = data_dir / f".{name}.{uuid4().hex}.tmp"
        try:
            shutil.copy2(run / name, temporary)
            temporary.replace(data_dir / name)
        finally:
            temporary.unlink(missing_ok=True)
    return run


def main(data_dir):
    df = load_examples(data_dir)
    labeled = df[df["label"].notna() & df["valid_features"]].copy().reset_index(drop=True)
    y = labeled["label"].astype(int).to_numpy()
    groups = labeled["event_id"].to_numpy()

    print("Kandidaten insgesamt:", len(df))
    print("Bewertete Kandidaten:", int(df["rating"].notna().sum()))
    print("Ausgeschlossene bewertete Kandidaten:", int(df["rating"].notna().sum()) - len(labeled))
    print("Verwendbare Labels:", len(labeled))
    print("Echte Grenzen:", int((y == 1).sum()))
    print("Keine Grenzen:", int((y == 0).sum()))
    print("Urspruengliche Ereignisse:", labeled["event_id"].nunique())

    # Every class must occur in at least two groups so that each
    # leave-one-event-out training set contains both classes.
    class_groups = [len(np.unique(groups[y == c])) for c in (0, 1)]
    print("Ereignisse pro Klasse (0 / 1):", *class_groups)
    if min(class_groups) < 2:
        raise SystemExit(
            "Zu wenige unabhaengige Ereignisgruppen pro Klasse. "
            "Bitte weitere positive und negative Grenzen in anderen Ereignissen bewerten."
        )

    splits = list(LeaveOneGroupOut().split(labeled, y, groups))
    print("Kreuzvalidierungs-Folds:", len(splits))

    # Fixed heuristic: selected during earlier exploratory analysis,
    # so it is a descriptive benchmark, not an independently tuned baseline.
    rule = (labeled["gap_seconds"].to_numpy() >= RULE_SECONDS).astype(int)
    reports = [metrics("7-Minuten-Regel", y, rule)]
    labeled["pred_rule"] = rule
    models = {}

    for number, (name, columns) in enumerate(FEATURES.items(), start=1):
        X = labeled[columns].to_numpy(dtype=float)
        oof = np.full(len(y), np.nan)
        for train, test in splits:
            model = make_model()
            model.fit(X[train], y[train])
            oof[test] = model.predict_proba(X[test])[:, 1]
        if not np.isfinite(oof).all():
            raise RuntimeError("Unvollstaendige Kreuzvalidierung.")
        pred = (oof >= 0.5).astype(int)
        reports.append(metrics(name, y, pred))
        labeled[f"cv_score_{number}"] = oof
        labeled[f"cv_pred_{number}"] = pred

        # Fit final exploratory model on all reviewed complete cases.
        # Only the out-of-fold predictions above are used for evaluation.
        final = make_model().fit(X, y)
        models[name] = {"features": columns, "pipeline": final}

    print("\nVergleich (ML: Leave-One-Event-Out, Schwelle 0.5):")
    print(pd.DataFrame(reports).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nHinweis: Die 7-Minuten-Regel wurde anhand frueherer Bewertungen gewaehlt.")
    print("Keine unabhaengige externe Evaluation; nur die bisher bewerteten Kandidaten.")

    hybrid = models["ML Zeit + Bild"]["pipeline"]
    lr = hybrid.named_steps["logisticregression"]
    print("\nGelernte Koeffizienten (standardisierte Merkmale, gesamter Trainingssatz):")
    for feature, weight in zip(FEATURES["ML Zeit + Bild"], lr.coef_[0]):
        print(f"{feature:12s}: {weight:+.4f}")
    print(f"Intercept   : {lr.intercept_[0]:+.4f}")

    # Unreviewed means no review row / no rating; explicit uncertain
    # or wrongly positioned cases are not silently treated as negatives.
    pending = df[df["rating"].isna() & df["valid_features"]].copy()
    for number, (name, entry) in enumerate(models.items(), start=1):
        X_pending = pending[entry["features"]].to_numpy(dtype=float)
        pending[f"ml_score_{number}"] = (
            entry["pipeline"].predict_proba(X_pending)[:, 1]
            if len(pending) else np.array([], dtype=float)
        )
    pending = pending.sort_values("ml_score_3", ascending=False)

    run = save_run(data_dir, labeled, pending, {
        "models": models,
        "feature_transform": "log_gap = log1p(gap_seconds); score unchanged",
        "labels": LABELS,
        "threshold": 0.5,
        "class_weight": "balanced",
        "training_examples": len(labeled),
    }, reports)
    print("Versionierter Trainingslauf:", run)

    print("\nUnbewertete Kandidaten mit vollstaendigen Merkmalen:", len(pending))
    print("Die 10 hoechsten kombinierten Modell-Scores:")
    columns = ["event_id", "cut_before_photo", "gap_seconds", "score", "ml_score_3"]
    print(pending[columns].head(10).round(3).to_string(index=False))
    print("\nScores sind nicht kalibrierte Wahrscheinlichkeiten.")
    print("CSV-Dateien und Modell in data/ gespeichert. Keine Ereignisse veraendert.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    args = parser.parse_args()
    main(args.data_dir)
