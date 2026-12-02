import json
import threading
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import urlopen

import pandas as pd
import pytest

from analytics import CatalogAnalytics
from app import create_handler


@pytest.fixture
def server(tmp_path):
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
        ]
    )
    artists = pd.DataFrame(
        [{"id": "a1", "name": "Artist One"}, {"id": "a2", "name": "Artist Two"}]
    )
    genres = pd.DataFrame([{"track_id": "t1", "genre": "rock"}])
    quality_dir = tmp_path / "reports" / "data_quality"
    cleaning_dir = tmp_path / "reports" / "cleaning_logs"
    quality_dir.mkdir(parents=True)
    cleaning_dir.mkdir(parents=True)
    (quality_dir / "quality.json").write_text(
        json.dumps({"tracks": {"raw_records": 2}}), encoding="utf-8"
    )
    (cleaning_dir / "cleaning_log.txt").write_text("ETL complete", encoding="utf-8")
    analytics = CatalogAnalytics(tracks, artists, genres, tmp_path)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), create_handler(analytics))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join()


def test_dashboard_routes_and_downloads(server):
    with urlopen(server + "/") as response:
        assert response.status == 200
        assert b"Spotify Data Intelligence" in response.read()

    with urlopen(server + "/api/tracks?search=Alpha") as response:
        result = json.loads(response.read())
    assert result["total"] == 1
    assert result["rows"][0]["id"] == "t1"

    for path in (
        "/api/options",
        "/api/summary",
        "/api/track?id=t1",
        "/api/insights",
        "/api/evolution",
        "/api/genres",
        "/api/artists",
        "/api/audio",
        "/api/scatter?feature=danceability",
        "/api/quality",
    ):
        with urlopen(server + path) as response:
            assert response.status == 200
            json.loads(response.read())

    with urlopen(server + "/api/export?explicit=explicit") as response:
        assert response.headers["Content-Disposition"].endswith(
            'filename="spotify_filtered.csv"'
        )
        exported = pd.read_csv(response)
    assert exported["id"].tolist() == ["t2"]

    with urlopen(server + "/api/export-all") as response:
        exported_all = pd.read_csv(response)
    assert exported_all["id"].tolist() == ["t1", "t2"]

    with pytest.raises(HTTPError) as error:
        urlopen(server + "/api/export?popMin=invalid")
    assert error.value.code == 400

    with pytest.raises(HTTPError) as error:
        urlopen(server + "/api/scatter?feature=invalid")
    assert error.value.code == 400
