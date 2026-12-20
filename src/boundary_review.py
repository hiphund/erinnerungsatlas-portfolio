"""Prioritize unreviewed boundaries and evaluate a frozen prediction round.

Usage: python src/boundary_review.py [--prepare-test | --evaluate-test]
Reads local CSVs and SQLite; writes only frozen test CSVs, never edits events or ratings.
"""
from contextlib import closing
from pathlib import Path
import argparse
import sqlite3

import numpy as np
import pandas as pd

PAIR = ["left_file", "right_file"]
SCORES = ["ml_score_1", "ml_score_2", "ml_score_3"]
LABELS = {"Sinnvolle Ereignisgrenze": 1, "Kein Ereigniswechsel": 0}
RANDOM_MODE = "Zufallstest (20 feste Kandidaten)"
MODES = ["ML widerspricht Zeitregel", "ML unsicher", "ML hohe Prioritaet", "Alle offenen ML-Kandidaten", RANDOM_MODE]
TEST_FILE = "ml_boundary_random_test.csv"
DATA = Path(__file__).resolve().parents[1] / "data"


def load_reviews(db_path):
    db_path = Path(db_path).resolve()
    if not db_path.is_file():
        raise FileNotFoundError(db_path)
    with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as conn:
        return pd.read_sql_query(
            "SELECT left_file, right_file, rating FROM boundary_reviews", conn
        )


def prediction_features(predictions):
    result = predictions[PAIR + ["gap_seconds"] + SCORES].copy()
    for col in ["gap_seconds"] + SCORES:
        result[col] = pd.to_numeric(result[col], errors="coerce")
    mask = np.isfinite(result[["gap_seconds"] + SCORES]).all(axis=1)
    mask &= result["gap_seconds"].ge(0)
    for col in SCORES:
        mask &= result[col].between(0, 1)
    result = result.loc[mask].copy()
    result["rule_positive"] = result["gap_seconds"] >= 420
    result["ml_positive"] = result["ml_score_3"] >= 0.5
    result["disagreement"] = result["rule_positive"] != result["ml_positive"]
    result["margin"] = (result["ml_score_3"] - 0.5).abs()
    return result


def rank_pending(candidates, predictions, reviews, mode, data_dir=DATA):
    if mode not in MODES:
        raise ValueError(f"Unbekannter Modus: {mode}")
    if mode == RANDOM_MODE:
        test_path = Path(data_dir) / TEST_FILE
        if not test_path.is_file():
            # The existing page already handles an empty selection.
            return candidates.iloc[:0].copy().reset_index(drop=True)
        frozen = pd.read_csv(test_path)
        p = prediction_features(frozen).drop(columns="gap_seconds")
        p = p.merge(frozen[PAIR + ["test_order"]], on=PAIR, validate="one_to_one")
    else:
        p = prediction_features(predictions).drop(columns="gap_seconds")
    # The existing page retains its original candidate fields and labels.
    result = candidates.merge(p, on=PAIR, how="inner", validate="one_to_one")
    reviewed = reviews.loc[reviews["rating"].notna(), PAIR].drop_duplicates()
    result = result.merge(reviewed, on=PAIR, how="left", indicator=True)
    result = result.loc[result["_merge"] == "left_only"].drop(columns="_merge")
    if mode == RANDOM_MODE:
        result = result.sort_values("test_order", kind="stable")
    elif mode == MODES[0]:
        result = result.loc[result["disagreement"]].sort_values("margin", ascending=False, kind="stable")
    elif mode == MODES[1]:
        result = result.sort_values("margin", kind="stable")
    else:
        result = result.sort_values("ml_score_3", ascending=False, kind="stable")
    return result.reset_index(drop=True)


def evaluate_round(predictions, reviews):
    rows = prediction_features(predictions).merge(reviews, on=PAIR, how="inner", validate="one_to_one")
    rows["label"] = rows["rating"].map(LABELS)
    valid = rows.loc[rows["label"].notna()].copy()
    print("Neu bewertete Kandidaten:", len(rows))
    print("Davon eindeutig auswertbar:", len(valid))
    print("Andere Bewertungen:", len(rows) - len(valid))
    if valid.empty:
        return valid
    y = valid["label"].astype(int).to_numpy()
    print("Echte Grenzen / keine Grenzen:", int(y.sum()), int((y == 0).sum()))
    print("Davon Zeitregel/Hybrid-Widersprueche:", int(valid["disagreement"].sum()))
    report = []
    for name, pred in [
        ("7-Minuten-Regel", valid["rule_positive"]),
        ("ML Zeit", valid["ml_score_1"] >= 0.5),
        ("ML Bild", valid["ml_score_2"] >= 0.5),
        ("ML Zeit + Bild", valid["ml_positive"]),
    ]:
        p = pred.astype(int).to_numpy()
        report.append({"Methode": name, "Richtig": int((y == p).sum()), "Accuracy": (y == p).mean(),
                       "TP": int(((y == 1) & (p == 1)).sum()), "FP": int(((y == 0) & (p == 1)).sum()),
                       "FN": int(((y == 1) & (p == 0)).sum()), "TN": int(((y == 0) & (p == 0)).sum())})
    print(pd.DataFrame(report).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("Explorative Auswertung gezielt ausgewaehlter neuer Kandidaten; nicht repraesentativ.")
    return valid



def prepare_test(data_dir):
    """Freeze a random sample from the common unreviewed prediction pool."""
    data_dir = Path(data_dir)
    target = data_dir / TEST_FILE
    if target.exists():
        print(f"Stichprobe existiert bereits: {target.name}")
        print("Sie bleibt unveraendert. Keine neue Stichprobe gezogen.")
        return pd.read_csv(target)

    old = prediction_features(pd.read_csv(data_dir / "ml_boundary_predictions_round1.csv"))
    new = prediction_features(pd.read_csv(data_dir / "ml_boundary_predictions.csv"))
    cols = PAIR + ["gap_seconds"] + SCORES
    old = old[cols].rename(columns={
        "gap_seconds": "gap_round1", **{c: c + "_round1" for c in SCORES}
    })
    pool = new[cols].merge(old, on=PAIR, how="inner", validate="one_to_one")
    if not np.allclose(pool["gap_seconds"], pool["gap_round1"], rtol=0, atol=1e-6):
        raise ValueError("Zeitabstaende der Modellgenerationen unterscheiden sich.")
    # Ensure only still-existing hybrid candidates can be selected.
    candidates = pd.read_csv(data_dir / "hybrid_candidates.csv")
    pool = pool.merge(candidates[PAIR], on=PAIR, how="inner", validate="one_to_one")
    reviews = load_reviews(data_dir / "notes.sqlite3")
    reviewed = reviews.loc[reviews["rating"].notna(), PAIR].drop_duplicates()
    pool = pool.merge(reviewed, on=PAIR, how="left", indicator=True)
    pool = pool.loc[pool["_merge"] == "left_only"].drop(columns="_merge")
    if pool.empty:
        raise ValueError("Keine gemeinsamen unbewerteten Kandidaten vorhanden.")
    pool = pool.sort_values(PAIR).reset_index(drop=True)
    test = pool.sample(n=min(20, len(pool)), random_state=42).reset_index(drop=True)
    test.insert(0, "test_order", np.arange(1, len(test) + 1))
    # Exclusive creation prevents accidentally replacing a frozen sample.
    test.to_csv(target, index=False, mode="x")
    print("Gemeinsame unbewertete Kandidaten:", len(pool))
    print("Zufaellig ausgewaehlt:", len(test))
    print("Stichprobe und beide Modellvorhersagen gespeichert:", target.name)
    print("Jetzt in Szenenwechsel den Zufallstest waehlen.")
    print("Bitte bis zur Auswertung nicht erneut trainieren.")
    return test


def evaluate_test(data_dir):
    """Compare both frozen model generations on exactly the same new labels."""
    data_dir = Path(data_dir)
    frozen = pd.read_csv(data_dir / TEST_FILE)
    reviews = load_reviews(data_dir / "notes.sqlite3")
    rows = frozen.merge(reviews, on=PAIR, how="left", validate="one_to_one")
    rows["label"] = rows["rating"].map(LABELS)
    valid = rows.loc[rows["label"].notna()].copy()
    print("Feste Zufallsstichprobe:", len(rows))
    print("Noch offen:", int(rows["rating"].isna().sum()))
    print("Andere Bewertungen:", int(rows["rating"].notna().sum()) - len(valid))
    print("Eindeutig auswertbar:", len(valid))
    if rows["rating"].isna().any():
        print("Hinweis: Vorlaeufige Auswertung; bitte restliche Kandidaten bewerten.")
    if valid.empty:
        return valid
    y = valid["label"].astype(int).to_numpy()
    print("Echte Grenzen / keine Grenzen:", int(y.sum()), int((y == 0).sum()))
    rule = valid["gap_seconds"] >= 420
    a = valid["ml_score_3_round1"] >= 0.5
    b = valid["ml_score_3"] >= 0.5
    report = []
    for name, pred in [("7-Minuten-Regel", rule), ("Hybrid Runde 1", a),
                       ("Hybrid Runde 2", b), ("ML Zeit Runde 2", valid["ml_score_1"] >= 0.5),
                       ("ML Bild Runde 2", valid["ml_score_2"] >= 0.5)]:
        p = pred.astype(int).to_numpy()
        tp = int(((y == 1) & (p == 1)).sum())
        fp = int(((y == 0) & (p == 1)).sum())
        fn = int(((y == 1) & (p == 0)).sum())
        tn = int(((y == 0) & (p == 0)).sum())
        recall = tp / (tp + fn) if tp + fn else np.nan
        specificity = tn / (tn + fp) if tn + fp else np.nan
        report.append({"Methode": name, "Richtig": tp + tn,
                       "Accuracy": (tp + tn) / len(y),
                       "BalancedAcc": (recall + specificity) / 2,
                       "Precision": tp / (tp + fp) if tp + fp else np.nan,
                       "Recall": recall, "TP": tp, "FP": fp, "FN": fn, "TN": tn})
    print(pd.DataFrame(report).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    correct_a = a.to_numpy() == y
    correct_b = b.to_numpy() == y
    print("Nur Runde 1 richtig:", int((correct_a & ~correct_b).sum()))
    print("Nur Runde 2 richtig:", int((~correct_a & correct_b).sum()))
    print("Beide richtig:", int((correct_a & correct_b).sum()))
    print("Beide falsch:", int((~correct_a & ~correct_b).sum()))
    print("Zufallstest auf bisher unbewerteten Hybridkandidaten derselben Reise.")
    print("Kein unabhaengiger Test auf anderen Reisen oder allen Fotouebergaengen.")
    return valid

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--snapshot", default="ml_boundary_predictions_round1.csv")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--prepare-test", action="store_true", help="Feste Zufallsstichprobe erstellen")
    actions.add_argument("--evaluate-test", action="store_true", help="Feste Zufallsstichprobe auswerten")
    args = parser.parse_args()
    if args.prepare_test:
        prepare_test(args.data_dir)
    elif args.evaluate_test:
        evaluate_test(args.data_dir)
    else:
        evaluate_round(pd.read_csv(args.data_dir / args.snapshot), load_reviews(args.data_dir / "notes.sqlite3"))


if __name__ == "__main__":
    main()
