from __future__ import annotations

from collections.abc import Iterable

import pandas as pd
import spotipy
from spotipy.oauth2 import SpotifyClientCredentials

from spotify_project.config import SpotifyCredentials


def create_spotify_client(credentials: SpotifyCredentials) -> spotipy.Spotify:
    auth_manager = SpotifyClientCredentials(
        client_id=credentials.client_id,
        client_secret=credentials.client_secret,
    )
    return spotipy.Spotify(auth_manager=auth_manager, requests_timeout=20, retries=3)


def chunked(values: Iterable[str], size: int) -> Iterable[list[str]]:
    batch: list[str] = []
    for value in values:
        if not value:
            continue
        batch.append(value)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def fetch_playlist_tracks(sp: spotipy.Spotify, playlist_id: str, playlist_label: str) -> list[dict]:
    playlist = sp.playlist(playlist_id, fields="id,name,tracks.total,owner.display_name")
    playlist_name = playlist.get("name") or playlist_label
    playlist_track_count = playlist.get("tracks", {}).get("total")
    owner_name = playlist.get("owner", {}).get("display_name")

    rows: list[dict] = []
    offset = 0
    limit = 100
    while True:
        response = sp.playlist_items(
            playlist_id,
            fields=(
                "items(added_at,track(id,name,popularity,duration_ms,explicit,"
                "album(id,name,album_type,total_tracks,release_date,release_date_precision),"
                "artists(id,name))),next"
            ),
            additional_types=("track",),
            limit=limit,
            offset=offset,
        )
        items = response.get("items", [])
        for idx, item in enumerate(items, start=offset + 1):
            track = item.get("track") or {}
            if not track.get("id"):
                continue
            album = track.get("album") or {}
            artists = track.get("artists") or []
            primary_artist = artists[0] if artists else {}
            rows.append(
                {
                    "playlist_id": playlist_id,
                    "playlist_name": playlist_name,
                    "playlist_label": playlist_label,
                    "playlist_owner": owner_name,
                    "playlist_track_count": playlist_track_count,
                    "playlist_position": idx,
                    "added_at": item.get("added_at"),
                    "track_id": track.get("id"),
                    "track_name": track.get("name"),
                    "track_popularity": track.get("popularity"),
                    "duration_ms": track.get("duration_ms"),
                    "explicit": track.get("explicit"),
                    "album_id": album.get("id"),
                    "album_name": album.get("name"),
                    "album_type": album.get("album_type"),
                    "album_total_tracks": album.get("total_tracks"),
                    "release_date": album.get("release_date"),
                    "release_date_precision": album.get("release_date_precision"),
                    "artist_ids": "|".join([artist.get("id", "") for artist in artists if artist.get("id")]),
                    "artist_names": "|".join([artist.get("name", "") for artist in artists if artist.get("name")]),
                    "artists_count": len(artists),
                    "primary_artist_id": primary_artist.get("id"),
                    "primary_artist_name": primary_artist.get("name"),
                }
            )
        if not response.get("next"):
            break
        offset += limit
    return rows


def fetch_artists(sp: spotipy.Spotify, artist_ids: Iterable[str]) -> pd.DataFrame:
    unique_ids = sorted({artist_id for artist_id in artist_ids if artist_id})
    rows: list[dict] = []
    for batch in chunked(unique_ids, 50):
        response = sp.artists(batch)
        for artist in response.get("artists", []):
            if not artist:
                continue
            rows.append(
                {
                    "primary_artist_id": artist.get("id"),
                    "artist_popularity": artist.get("popularity"),
                    "artist_followers": (artist.get("followers") or {}).get("total"),
                    "artist_genres": "|".join(artist.get("genres") or []),
                }
            )
    return pd.DataFrame(rows)
