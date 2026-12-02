import ast
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class DataBundle:
    tracks: pd.DataFrame
    artists: pd.DataFrame
    genres: pd.DataFrame
    root: Path


def clean_text(frame, columns):
    for column in columns:
        if column in frame:
            frame[column] = frame[column].astype("string").str.strip()
            frame.loc[frame[column].eq(""), column] = pd.NA


def parse_artist_lists(values):
    out = []
    for value in values:
        try:
            parsed = ast.literal_eval(str(value)) if pd.notna(value) else []
            out.append(parsed if isinstance(parsed, list) else [])
        except (ValueError, SyntaxError):
            out.append([])
    return out


def run_etl(root=ROOT):
    root = Path(root)
    raw = root / "data" / "raw"
    processed = root / "data" / "processed"
    quarantine_dir = root / "data" / "quarantine"
    reports = root / "reports"

    for directory in (
        processed,
        quarantine_dir,
        reports / "data_quality",
        reports / "data_dictionary",
        reports / "cleaning_logs",
    ):
        directory.mkdir(parents=True, exist_ok=True)

    artists = pd.read_csv(raw / "artists.csv", low_memory=False)
    tracks = pd.read_csv(raw / "tracks.csv", low_memory=False)
    artists_before = artists.copy()
    tracks_before = tracks.copy()
    log = []

    clean_text(artists, ["id", "genres", "name"])
    clean_text(tracks, ["id", "name", "artists", "id_artists", "release_date"])
    log.append("Trimmed whitespace and standardized empty text as missing.")

    tracks["popularity"] = pd.to_numeric(tracks["popularity"], errors="coerce")
    tracks["duration_ms"] = pd.to_numeric(tracks["duration_ms"], errors="coerce")
    tracks["explicit"] = pd.to_numeric(tracks["explicit"], errors="coerce").fillna(0).astype("Int64")
    tracks["release_date"] = pd.to_datetime(tracks["release_date"], format="mixed", errors="coerce")
    tracks["release_year"] = tracks["release_date"].dt.year
    tracks["duration_min"] = tracks["duration_ms"] / 60000
    tracks["artist_id_list"] = parse_artist_lists(tracks["id_artists"])
    log.append(
        "Converted popularity, duration, explicit status, and release dates; "
        "created release_year and duration_min."
    )

    invalid = pd.DataFrame(
        False,
        index=tracks.index,
        columns=[
            "invalid_id",
            "missing_name",
            "invalid_popularity",
            "invalid_duration",
            "invalid_explicit",
            "invalid_audio",
        ],
    )
    invalid["invalid_id"] = tracks["id"].isna() | ~tracks["id"].astype("string").str.match(
        r"^[A-Za-z0-9]+$"
    )
    invalid["missing_name"] = tracks["name"].isna()
    invalid["invalid_popularity"] = ~tracks["popularity"].between(0, 100)
    invalid["invalid_duration"] = (tracks["duration_ms"] <= 0) | tracks["duration_ms"].isna()
    invalid["invalid_explicit"] = ~tracks["explicit"].isin([0, 1])

    audio_features = [
        "danceability",
        "energy",
        "speechiness",
        "acousticness",
        "instrumentalness",
        "liveness",
        "valence",
    ]
    for feature in audio_features:
        tracks[feature] = pd.to_numeric(tracks[feature], errors="coerce")
    invalid["invalid_audio"] = tracks[audio_features].apply(
        lambda row: any(pd.notna(value) and not (0 <= value <= 1) for value in row),
        axis=1,
    )

    quarantine_mask = invalid.any(axis=1)
    quarantine = tracks.loc[quarantine_mask].copy()
    quarantine["quarantine_reason"] = invalid.loc[quarantine_mask].apply(
        lambda row: ",".join(row.index[row.astype(bool)].tolist()), axis=1
    )
    tracks_clean = tracks.loc[~quarantine_mask].copy()

    artists["followers"] = pd.to_numeric(artists["followers"], errors="coerce")
    artists["popularity"] = pd.to_numeric(artists["popularity"], errors="coerce")
    artists_clean = artists.drop_duplicates(subset=["id"], keep="first").copy()

    clean_genres = artists_clean.loc[artists_clean["genres"].notna(), ["id", "genres", "name"]].copy()
    clean_genres["genre_list"] = clean_genres["genres"].map(
        lambda value: ast.literal_eval(value) if str(value).startswith("[") else [value]
    )

    artist_id_to_genres = {}
    for row in clean_genres.itertuples(index=False):
        for genre in row.genre_list:
            artist_id_to_genres.setdefault(row.id, []).append(str(genre).strip())

    track_genre_rows = []
    for row in tracks_clean.itertuples(index=False):
        for artist_id in getattr(row, "artist_id_list", []):
            for genre in artist_id_to_genres.get(artist_id, []):
                if genre:
                    track_genre_rows.append({"track_id": row.id, "genre": genre})
    track_genres = pd.DataFrame(track_genre_rows, columns=["track_id", "genre"]).drop_duplicates()

    tracks_clean.to_csv(processed / "tracks_clean.csv", index=False)
    tracks_clean.to_parquet(processed / "tracks_clean.parquet", index=False)
    artists_clean.to_csv(processed / "artists_clean.csv", index=False)
    artists_clean.to_parquet(processed / "artists_clean.parquet", index=False)
    track_genres.to_csv(processed / "track_genres.csv", index=False)
    track_genres.to_parquet(processed / "track_genres.parquet", index=False)
    quarantine.to_csv(quarantine_dir / "rejected_tracks.csv", index=False)

    quality = {
        "artists": {
            "raw_records": len(artists_before),
            "clean_records": len(artists_clean),
            "missing_cells_before": int(artists_before.isna().sum().sum()),
            "exact_duplicates_before": int(artists_before.duplicated().sum()),
        },
        "tracks": {
            "raw_records": len(tracks_before),
            "clean_records": len(tracks_clean),
            "quarantined_records": len(quarantine),
            "missing_cells_before": int(tracks_before.isna().sum().sum()),
            "exact_duplicates_before": int(tracks_before.duplicated().sum()),
        },
        "missing_by_track_column": tracks_before.isna().sum().astype(int).to_dict(),
        "missing_by_artist_column": artists_before.isna().sum().astype(int).to_dict(),
    }
    (reports / "data_quality" / "quality.json").write_text(
        json.dumps(quality, indent=2), encoding="utf-8"
    )

    quality_rows = []
    for table_name, frame_before, frame_clean in (
        ("artists", artists_before, artists_clean),
        ("tracks", tracks_before, tracks_clean),
    ):
        for column in frame_before.columns:
            quality_rows.append(
                {
                    "table": table_name,
                    "column": column,
                    "missing_before": int(frame_before[column].isna().sum()),
                    "missing_after": (
                        int(frame_clean[column].isna().sum()) if column in frame_clean else None
                    ),
                    "dtype": str(frame_before[column].dtype),
                }
            )
    pd.DataFrame(quality_rows).to_csv(
        reports / "data_quality" / "column_quality.csv", index=False
    )

    dictionary = []
    for table_name, frame in (
        ("artists", artists_clean),
        ("tracks", tracks_clean),
        ("track_genres", track_genres),
    ):
        for column in frame.columns:
            try:
                unique_count = int(frame[column].nunique(dropna=True))
            except TypeError:
                unique_count = int(frame[column].astype("string").nunique(dropna=True))
            dictionary.append(
                {
                    "table": table_name,
                    "column": column,
                    "dtype": str(frame[column].dtype),
                    "non_null": int(frame[column].notna().sum()),
                    "unique": unique_count,
                }
            )
    pd.DataFrame(dictionary).to_csv(
        reports / "data_dictionary" / "data_dictionary.csv", index=False
    )

    (reports / "cleaning_logs" / "cleaning_log.txt").write_text(
        "\n".join(
            log
            + [
                f"Quarantined {len(quarantine)} tracks.",
                "Quarantine contains missing names, invalid identifiers, invalid popularity/duration/explicit/audio values.",
                "No rows were dropped solely for a missing optional field.",
            ]
        ),
        encoding="utf-8",
    )
    return quality


def load_data(root=ROOT, rebuild=False):
    root = Path(root)
    processed = root / "data" / "processed"
    required_outputs = [
        processed / "tracks_clean.csv",
        processed / "artists_clean.csv",
        processed / "track_genres.csv",
        root / "reports" / "data_quality" / "quality.json",
    ]
    if rebuild or not all(path.exists() for path in required_outputs):
        raw_tracks = root / "data" / "raw" / "tracks.csv"
        raw_artists = root / "data" / "raw" / "artists.csv"
        if not raw_tracks.exists() or not raw_artists.exists():
            raise FileNotFoundError(
                "Processed Spotify data is missing and data/raw/tracks.csv or "
                "data/raw/artists.csv is unavailable."
            )
        print("Preparing the processed Spotify data...")
        run_etl(root)

    return DataBundle(
        tracks=pd.read_csv(processed / "tracks_clean.csv", low_memory=False),
        artists=pd.read_csv(processed / "artists_clean.csv", low_memory=False),
        genres=pd.read_csv(processed / "track_genres.csv", low_memory=False),
        root=root,
    )
