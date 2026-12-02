import ast
import json
from functools import lru_cache

import pandas as pd


AUDIO_FEATURES = [
    "danceability",
    "energy",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
]


def _value(params, key, default):
    value = params.get(key, default)
    return value[0] if isinstance(value, (list, tuple)) else value


def parse_string_list(value):
    try:
        parsed = ast.literal_eval(value) if isinstance(value, str) else []
    except (ValueError, SyntaxError):
        return []
    return parsed if isinstance(parsed, list) else []


def format_artists(value):
    artists = parse_string_list(value)
    return ", ".join(str(artist) for artist in artists) if artists else "Unknown artist"


class CatalogAnalytics:
    def __init__(self, tracks, artists, genres, root):
        self.tracks = tracks
        self.artists = artists
        self.genres = genres
        self.root = root
        self._artist_summary = lru_cache(maxsize=12)(self._make_artist_summary)

    def filtered_tracks(self, params):
        frame = self.tracks
        pop_min = int(_value(params, "popMin", "0"))
        pop_max = int(_value(params, "popMax", "100"))
        year_min = int(_value(params, "yearMin", str(int(frame["release_year"].min()))))
        year_max = int(_value(params, "yearMax", str(int(frame["release_year"].max()))))
        explicit = _value(params, "explicit", "both")
        search = str(_value(params, "search", "")).strip().lower()
        genre = str(_value(params, "genre", "")).strip()
        duration_min = float(_value(params, "durationMin", "0"))
        duration_max = float(
            _value(params, "durationMax", str(float(frame["duration_min"].max())))
        )
        energy_min = float(_value(params, "energyMin", "0"))
        energy_max = float(_value(params, "energyMax", "1"))

        mask = frame["popularity"].between(pop_min, pop_max)
        mask &= frame["release_year"].between(year_min, year_max)
        mask &= frame["duration_min"].between(duration_min, duration_max)
        mask &= frame["energy"].between(energy_min, energy_max)
        if explicit == "explicit":
            mask &= frame["explicit"] == 1
        elif explicit == "non-explicit":
            mask &= frame["explicit"] == 0
        if search:
            matches_name = frame["name"].fillna("").str.lower().str.contains(
                search, regex=False
            )
            matches_artist = frame["artists"].fillna("").str.lower().str.contains(
                search, regex=False
            )
            mask &= matches_name | matches_artist
        if genre:
            ids = set(self.genres.loc[self.genres["genre"].eq(genre), "track_id"])
            mask &= frame["id"].isin(ids)
        return frame.loc[mask]

    def options(self):
        genre_counts = self.genres.groupby("genre")["track_id"].nunique().nlargest(500)
        return {
            "yearMin": int(self.tracks["release_year"].min()),
            "yearMax": int(self.tracks["release_year"].max()),
            "durationMax": float(self.tracks["duration_min"].max()),
            "genres": genre_counts.index.tolist(),
        }

    def summary(self, params):
        frame = self.filtered_tracks(params)
        bins = pd.cut(
            frame["popularity"], bins=list(range(0, 91, 10)) + [101], right=False
        ).value_counts(sort=False).tolist()
        artist_credits = (
            frame["id_artists"].fillna("[]").str.count(",")
            + frame["id_artists"].fillna("[]").ne("[]").astype(int)
        ).sum()
        top_tracks = frame.nlargest(12, "popularity")[
            ["id", "name", "artists", "popularity"]
        ].copy()
        top_tracks["artists"] = top_tracks["artists"].map(format_artists)
        return {
            "tracks": int(len(frame)),
            "artistCredits": int(artist_credits),
            "averagePopularity": (
                round(float(frame["popularity"].mean()), 1) if len(frame) else 0
            ),
            "explicitShare": (
                round(float(frame["explicit"].mean() * 100), 1) if len(frame) else 0
            ),
            "popularityBins": bins,
            "topTracks": top_tracks.fillna("").to_dict("records"),
        }

    def track(self, params):
        track_id = _value(params, "id", "")
        frame = self.filtered_tracks(params)
        selected = frame.loc[frame["id"].eq(track_id)]
        if selected.empty:
            return None
        track = selected.iloc[0]
        details = {
            "Popularity": int(track["popularity"]),
            "Duration": f"{track['duration_min']:.2f} min",
            "Explicit": "Yes" if track["explicit"] else "No",
            "Release date": str(track["release_date"]),
            "Danceability": f"{track['danceability']:.2f}",
            "Energy": f"{track['energy']:.2f}",
            "Valence": f"{track['valence']:.2f}",
            "Acousticness": f"{track['acousticness']:.2f}",
            "Tempo": f"{track['tempo']:.1f} BPM",
        }
        return {
            "name": track["name"],
            "artists": format_artists(track["artists"]),
            "details": details,
        }

    def insights(self, params):
        frame = self.filtered_tracks(params)
        low_cut, high_cut = (
            frame["popularity"].quantile([0.25, 0.75]).tolist() if len(frame) else (0, 0)
        )
        low = frame[frame["popularity"] <= low_cut]
        high = frame[frame["popularity"] >= high_cut]
        genre_data = self.genres[self.genres["track_id"].isin(set(frame["id"]))]
        genre_summary = genre_data.groupby("genre")["track_id"].nunique().nlargest(1)
        explicit_tracks = frame[frame["explicit"] == 1]
        non_explicit_tracks = frame[frame["explicit"] == 0]

        def means(part):
            return {
                feature: round(float(part[feature].mean()), 3) if len(part) else 0
                for feature in AUDIO_FEATURES
            }

        return {
            "trackCount": int(len(frame)),
            "meanPopularity": round(float(frame["popularity"].mean()), 1) if len(frame) else 0,
            "highSegmentPopularity": (
                round(float(high["popularity"].mean()), 1) if len(high) else 0
            ),
            "lowSegmentPopularity": (
                round(float(low["popularity"].mean()), 1) if len(low) else 0
            ),
            "segmentFeatures": {"high": means(high), "low": means(low)},
            "explicitCount": int(len(explicit_tracks)),
            "nonExplicitCount": int(len(non_explicit_tracks)),
            "explicitPopularity": (
                round(float(explicit_tracks["popularity"].mean()), 1)
                if len(explicit_tracks)
                else 0
            ),
            "nonExplicitPopularity": (
                round(float(non_explicit_tracks["popularity"].mean()), 1)
                if len(non_explicit_tracks)
                else 0
            ),
            "topGenre": (
                {
                    "genre": str(genre_summary.index[0]),
                    "trackCount": int(genre_summary.iloc[0]),
                }
                if len(genre_summary)
                else None
            ),
        }

    def evolution(self, params):
        frame = self.filtered_tracks(params)
        evolution = (
            frame.dropna(subset=["release_year"])
            .groupby("release_year")
            .agg(tracks=("id", "nunique"), averagePopularity=("popularity", "mean"))
            .reset_index()
        )
        evolution["averagePopularity"] = evolution["averagePopularity"].round(2)
        return evolution.rename(columns={"release_year": "year"}).to_dict("records")

    def genres_summary(self, params):
        frame = self.filtered_tracks(params)
        genre_frame = self.genres[self.genres["track_id"].isin(set(frame["id"]))].merge(
            frame[["id", "popularity", "duration_min"]],
            left_on="track_id",
            right_on="id",
            how="inner",
        )
        data = (
            genre_frame.groupby("genre")
            .agg(
                trackCount=("track_id", "nunique"),
                averagePopularity=("popularity", "mean"),
                averageDuration=("duration_min", "mean"),
            )
            .reset_index()
            .nlargest(30, "trackCount")
            .sort_values("trackCount")
        )
        data["averagePopularity"] = data["averagePopularity"].round(1)
        data["averageDuration"] = data["averageDuration"].round(2)
        return data.to_dict("records")

    def _make_artist_summary(self, query):
        frame = self.filtered_tracks(json.loads(query))
        pairs = frame[["id", "id_artists", "popularity"]].copy()
        pairs["artist_id"] = pairs["id_artists"].map(parse_string_list)
        pairs = pairs.explode("artist_id").dropna(subset=["artist_id"])
        summary = pairs.groupby("artist_id", as_index=False).agg(
            tracks=("id", "nunique"), averagePopularity=("popularity", "mean")
        )
        artist_names = self.artists[["id", "name"]].rename(
            columns={"id": "artist_id", "name": "artist"}
        )
        summary = summary.merge(artist_names, on="artist_id", how="left")
        summary["artist"] = summary["artist"].fillna(summary["artist_id"])
        summary["averagePopularity"] = summary["averagePopularity"].round(1)
        return (
            summary.nlargest(30, "tracks")[
                ["artist", "tracks", "averagePopularity"]
            ].to_dict("records")
        )

    def artists_summary(self, params):
        query = json.dumps(
            {key: _value(params, key, "") for key in sorted(params)},
            sort_keys=True,
            separators=(",", ":"),
        )
        return self._artist_summary(query)

    def audio(self, params):
        frame = self.filtered_tracks(params)
        means = {
            feature: round(float(frame[feature].mean()), 3) if len(frame) else 0
            for feature in AUDIO_FEATURES
        }
        correlations = {}
        for feature in AUDIO_FEATURES:
            value = (
                frame[[feature, "popularity"]].corr().iloc[0, 1]
                if len(frame) > 1
                else 0
            )
            correlations[feature] = round(float(value), 3) if pd.notna(value) else 0
        return {"means": means, "correlations": correlations}

    def scatter(self, params):
        feature = _value(params, "feature", "danceability")
        if feature not in AUDIO_FEATURES:
            raise ValueError("Unsupported audio feature")
        sample = self.filtered_tracks(params)[[feature, "popularity"]].dropna()
        if len(sample) > 1800:
            sample = sample.sample(1800, random_state=17)
        points = [
            {"x": round(float(row[feature]), 3), "y": int(row["popularity"])}
            for _, row in sample.iterrows()
        ]
        return {"points": points}

    def tracks_page(self, params):
        frame = self.filtered_tracks(params)
        page = max(1, int(_value(params, "page", "1")))
        limit = min(100, max(10, int(_value(params, "limit", "25"))))
        sort_column = _value(params, "sort", "popularity")
        direction = _value(params, "direction", "desc")
        columns = [
            "id",
            "name",
            "artists",
            "popularity",
            "duration_min",
            "explicit",
            "release_year",
        ]
        table = frame[columns].copy()
        if sort_column in table:
            table = table.sort_values(
                sort_column, ascending=direction == "asc", kind="stable"
            )
        total = len(table)
        table = table.iloc[(page - 1) * limit : page * limit].copy()
        table["artists"] = table["artists"].map(format_artists)
        table = table.fillna("")
        return {
            "total": int(total),
            "page": page,
            "limit": limit,
            "rows": table.to_dict("records"),
        }

    def quality(self):
        quality_path = self.root / "reports" / "data_quality" / "quality.json"
        log_path = self.root / "reports" / "cleaning_logs" / "cleaning_log.txt"
        return {
            "quality": json.loads(quality_path.read_text(encoding="utf-8")),
            "cleaningLog": log_path.read_text(encoding="utf-8"),
        }
