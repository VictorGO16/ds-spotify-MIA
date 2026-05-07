import os
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from spotify_project.paths import CONFIG_DIR


@dataclass(frozen=True)
class SpotifyCredentials:
    client_id: str
    client_secret: str
    redirect_uri: str | None = None


def load_spotify_credentials() -> SpotifyCredentials:
    load_dotenv()
    client_id = os.getenv("SPOTIFY_CLIENT_ID")
    client_secret = os.getenv("SPOTIFY_CLIENT_SECRET")
    redirect_uri = os.getenv("SPOTIFY_REDIRECT_URI")
    missing = [
        name
        for name, value in {
            "SPOTIFY_CLIENT_ID": client_id,
            "SPOTIFY_CLIENT_SECRET": client_secret,
        }.items()
        if not value
    ]
    if missing:
        joined = ", ".join(missing)
        raise RuntimeError(
            f"Faltan credenciales de Spotify: {joined}. "
            "Copia .env.example a .env y completa los valores antes de extraer datos."
        )
    return SpotifyCredentials(client_id=client_id, client_secret=client_secret, redirect_uri=redirect_uri)


def parse_playlist_id(value: str) -> str:
    value = str(value).strip()
    if not value:
        raise ValueError("Playlist vacia en config/playlists.csv")

    uri_match = re.search(r"spotify:playlist:([A-Za-z0-9]+)", value)
    if uri_match:
        return uri_match.group(1)

    url_match = re.search(r"/playlist/([A-Za-z0-9]+)", value)
    if url_match:
        return url_match.group(1)

    return value.split("?")[0].strip()


def load_playlists(path: Path | None = None) -> pd.DataFrame:
    path = path or CONFIG_DIR / "playlists.csv"
    if not path.exists():
        raise FileNotFoundError(f"No existe el archivo de playlists: {path}")
    playlists = pd.read_csv(path)
    required = {"playlist_name", "playlist_url_or_id"}
    missing = required.difference(playlists.columns)
    if missing:
        raise ValueError(f"Faltan columnas en {path}: {', '.join(sorted(missing))}")
    playlists = playlists.dropna(subset=["playlist_url_or_id"]).copy()
    playlists["playlist_id"] = playlists["playlist_url_or_id"].map(parse_playlist_id)
    return playlists
