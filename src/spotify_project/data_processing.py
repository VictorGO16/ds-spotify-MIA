from __future__ import annotations

import numpy as np
import pandas as pd


POPULARITY_LABELS = ["baja", "media", "alta"]


def parse_release_date(value: object) -> pd.Timestamp:
    if pd.isna(value):
        return pd.NaT
    text = str(value)
    if len(text) == 4:
        text = f"{text}-01-01"
    elif len(text) == 7:
        text = f"{text}-01"
    return pd.to_datetime(text, errors="coerce")


def build_model_dataset(raw_tracks: pd.DataFrame) -> pd.DataFrame:
    if raw_tracks.empty:
        raise ValueError("El archivo raw no contiene canciones.")

    df = raw_tracks.copy()
    df["playlist_count"] = df.groupby("track_id")["playlist_id"].transform("nunique")
    df["best_playlist_position"] = df.groupby("track_id")["playlist_position"].transform("min")
    df = df.sort_values(["track_id", "playlist_position"]).drop_duplicates("track_id").copy()
    df["playlist_position"] = df["best_playlist_position"]
    df = df.drop(columns=["best_playlist_position"])

    df["release_date"] = df["release_date"].map(parse_release_date)
    today = pd.Timestamp.today().normalize()
    df["release_year"] = df["release_date"].dt.year
    df["release_month"] = df["release_date"].dt.month
    df["track_age_days"] = (today - df["release_date"]).dt.days

    df["primary_genre"] = (
        df["artist_genres"]
        .fillna("")
        .astype(str)
        .str.split("|")
        .str[0]
        .replace("", "sin_genero")
    )

    numeric_columns = [
        "track_popularity",
        "duration_ms",
        "album_total_tracks",
        "playlist_track_count",
        "playlist_position",
        "playlist_count",
        "artists_count",
        "artist_popularity",
        "artist_followers",
        "release_year",
        "release_month",
        "track_age_days",
    ]
    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    df["explicit"] = df["explicit"].fillna(False).astype(bool)
    df["album_type"] = df["album_type"].fillna("desconocido")
    df["track_popularity"] = df["track_popularity"].clip(0, 100)

    bins = [-np.inf, 39, 69, np.inf]
    df["popularity_class"] = pd.cut(df["track_popularity"], bins=bins, labels=POPULARITY_LABELS)
    df["popularity_class"] = df["popularity_class"].astype(str)

    preferred_order = [
        "track_id",
        "track_name",
        "track_popularity",
        "popularity_class",
        "primary_artist_id",
        "primary_artist_name",
        "artist_names",
        "artist_popularity",
        "artist_followers",
        "artist_genres",
        "primary_genre",
        "artists_count",
        "album_id",
        "album_name",
        "album_type",
        "album_total_tracks",
        "release_date",
        "release_year",
        "release_month",
        "track_age_days",
        "duration_ms",
        "explicit",
        "playlist_id",
        "playlist_name",
        "playlist_owner",
        "playlist_track_count",
        "playlist_position",
        "playlist_count",
        "added_at",
    ]
    existing = [column for column in preferred_order if column in df.columns]
    remaining = [column for column in df.columns if column not in existing]
    return df[existing + remaining].reset_index(drop=True)
