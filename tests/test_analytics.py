import pandas as pd
import pytest

from analytics import CatalogAnalytics


@pytest.fixture
def catalog(tmp_path):
    tracks = pd.DataFrame(
        [
            {
                "id": "t1",
                "name": "Alpha",
                "artists": "['Artist One']",
                "id_artists": "['a1']",
                "popularity": 90,
                "duration_min": 3.0,
                "explicit": 0,
                "release_year": 2020,
                "release_date": "2020-01-01",
                "danceability": 0.7,
                "energy": 0.8,
                "speechiness": 0.1,
                "acousticness": 0.2,
                "instrumentalness": 0.0,
                "liveness": 0.2,
                "valence": 0.7,
                "tempo": 120.0,
            },
            {
                "id": "t2",
                "name": "Beta",
                "artists": "['Artist Two']",
                "id_artists": "['a2']",
                "popularity": 50,
                "duration_min": 4.0,
                "explicit": 1,
                "release_year": 2019,
                "release_date": "2019-01-01",
                "danceability": 0.5,
                "energy": 0.4,
                "speechiness": 0.2,
                "acousticness": 0.4,
                "instrumentalness": 0.0,
                "liveness": 0.3,
                "valence": 0.4,
                "tempo": 100.0,
            },
            {
                "id": "t3",
                "name": "Gamma",
                "artists": "['Artist Three']",
                "id_artists": "['a3']",
                "popularity": 20,
                "duration_min": 5.0,
                "explicit": 0,
                "release_year": 2018,
                "release_date": "2018-01-01",
                "danceability": 0.3,
                "energy": 0.2,
                "speechiness": 0.05,
                "acousticness": 0.7,
                "instrumentalness": 0.1,
                "liveness": 0.1,
                "valence": 0.2,
                "tempo": 90.0,
            },
        ]
    )
    artists = pd.DataFrame(
        [
            {"id": "a1", "name": "Artist One"},
            {"id": "a2", "name": "Artist Two"},
            {"id": "a3", "name": "Artist Three"},
        ]
    )
    genres = pd.DataFrame(
        [
            {"track_id": "t1", "genre": "rock"},
            {"track_id": "t2", "genre": "rock"},
            {"track_id": "t3", "genre": "jazz"},
        ]
    )
    return CatalogAnalytics(tracks, artists, genres, tmp_path)


def test_filters_combine_search_genre_and_explicit_status(catalog):
    params = {
        "search": ["artist"],
        "genre": ["rock"],
        "explicit": ["non-explicit"],
    }

    assert catalog.filtered_tracks(params)["id"].tolist() == ["t1"]


def test_artist_summary_and_scatter_validation(catalog):
    assert catalog.artists_summary({})[0]["artist"] == "Artist One"
    with pytest.raises(ValueError, match="Unsupported audio feature"):
        catalog.scatter({"feature": ["untrusted-column"]})


def test_empty_selection_returns_valid_summary(catalog):
    result = catalog.summary({"search": ["no matching track"]})

    assert result["tracks"] == 0
    assert result["averagePopularity"] == 0
    assert result["topTracks"] == []
