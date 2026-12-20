import argparse
import json
from pathlib import Path
import pandas as pd

TIME_THRESHOLD = 30  # Minuten

def main(data_dir):
    """Create a new baseline only; never replace the identity of an existing atlas."""
    data_dir = Path(data_dir)
    protected = [name for name in ("time_baseline.csv", "events.csv", "notes.sqlite3")
                 if (data_dir / name).exists()]
    if protected:
        raise SystemExit(
            "Abbruch: Bereits vorhandene Atlas-Dateien: " + ", ".join(protected)
            + ". Die Baseline ist unveraenderlich. Bitte einen neuen Datenordner verwenden."
        )

    with (data_dir / "exif.json").open(encoding="utf-8") as file:
        df = pd.DataFrame(json.load(file))
    if "SourceFile" not in df or df["SourceFile"].isna().any() or df["SourceFile"].duplicated().any():
        raise ValueError("Die EXIF-Datei braucht eindeutige Fotopfade.")
    # ExifTool omits tags entirely if no image has the corresponding metadata.
    for name in ("DateTimeOriginal", "OffsetTimeOriginal", "GPSLatitude", "GPSLongitude",
                 "ImageWidth", "ImageHeight", "FileType", "Make", "Model"):
        if name not in df:
            df[name] = pd.NA

    # Aufnahmezeit und Zeitzonenoffset kombinieren
    df["timestamp_utc"] = pd.to_datetime(
        df["DateTimeOriginal"].astype("string")
        + " "
        + df["OffsetTimeOriginal"].astype("string"),
        format="%Y:%m:%d %H:%M:%S %z",
        errors="coerce",
        utc=True,
    )

    # Chronologische Sortierung
    df = df.sort_values(
        ["timestamp_utc", "SourceFile"]
    ).reset_index(drop=True)

    valid = df["timestamp_utc"].notna()

    if not valid.any():
        raise SystemExit("Keine gültigen Zeitstempel gefunden.")

    # Zeitabstände zwischen aufeinanderfolgenden Bildern
    df["gap_minutes"] = (
        df["timestamp_utc"].diff().dt.total_seconds() / 60
    )

    # Ereignis-ID vergeben
    df["event_id"] = pd.Series(
        pd.NA, index=df.index, dtype="Int64"
    )

    df.loc[valid, "event_id"] = (
        (df.loc[valid, "gap_minutes"] > TIME_THRESHOLD)
        .cumsum() + 1
    )

    # Ereignisse zusammenfassen
    events = df.groupby("event_id").agg(
        start=("timestamp_utc", "min"),
        end=("timestamp_utc", "max"),
        photo_count=("SourceFile", "size"),
    )

    events["duration_minutes"] = (
        (events["end"] - events["start"])
        .dt.total_seconds() / 60
    )

    print("Erkannte Ereignisse:", len(events))
    print("Nicht zugeordnete Bilder:", (~valid).sum())

    print("\nFotos pro Ereignis:")
    print(events["photo_count"].describe())

    print("\nVergleich verschiedener Schwellenwerte:")
    for threshold in [5, 15, 30, 60]:
        count = (df["gap_minutes"] > threshold).sum() + 1
        print(f"{threshold} Minuten: {count} Ereignisse")

    # Ergebnisse lokal speichern
    df.to_csv(data_dir / "time_baseline.csv", index=False, mode="x")
    events.to_csv(data_dir / "events.csv", mode="x")

    print("\nErgebnisse gespeichert.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    main(parser.parse_args().data_dir)
