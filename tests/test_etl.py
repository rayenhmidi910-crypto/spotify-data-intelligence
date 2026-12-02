from pathlib import Path
import pandas as pd

import data_manager as etl


def test_cleaned_outputs_exist():
    quality = etl.run_etl()
    processed = Path("data/processed")
    assert (processed / "tracks_clean.csv").exists()
    assert (processed / "artists_clean.csv").exists()
    assert quality["tracks"]["raw_records"] == 586672
    assert quality["tracks"]["clean_records"] <= quality["tracks"]["raw_records"]


def test_audio_feature_ranges_and_duplicate_ids():
    tracks = pd.read_parquet("data/processed/tracks_clean.parquet")
    assert tracks["id"].is_unique
    for column in ["danceability", "energy", "speechiness", "acousticness",
                   "instrumentalness", "liveness", "valence"]:
        valid = tracks[column].dropna()
        assert valid.between(0, 1).all()
