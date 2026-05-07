from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from spotify_project.config import load_playlists, load_spotify_credentials
from spotify_project.paths import RAW_DIR, ensure_directories
from spotify_project.spotify_api import create_spotify_client, fetch_artists, fetch_playlist_tracks


def main() -> None:
    ensure_directories()
    credentials = load_spotify_credentials()
    playlists = load_playlists()
    sp = create_spotify_client(credentials)

    all_rows = []
    for row in playlists.itertuples(index=False):
        print(f"Extrayendo playlist: {row.playlist_name} ({row.playlist_id})")
        all_rows.extend(fetch_playlist_tracks(sp, row.playlist_id, row.playlist_name))

    tracks = pd.DataFrame(all_rows)
    if tracks.empty:
        raise RuntimeError("No se extrajeron canciones. Revisa las playlists configuradas.")

    artists = fetch_artists(sp, tracks["primary_artist_id"].dropna().unique())
    tracks = tracks.merge(artists, on="primary_artist_id", how="left")

    output_path = RAW_DIR / "playlist_tracks_raw.csv"
    tracks.to_csv(output_path, index=False, encoding="utf-8")
    print(f"Datos crudos guardados en {output_path} ({len(tracks):,} filas)")


if __name__ == "__main__":
    main()
