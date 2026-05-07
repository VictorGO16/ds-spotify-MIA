from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from spotify_project.data_processing import build_model_dataset
from spotify_project.paths import PROCESSED_DIR, RAW_DIR, ensure_directories


def main() -> None:
    ensure_directories()
    input_path = RAW_DIR / "playlist_tracks_raw.csv"
    if not input_path.exists():
        raise FileNotFoundError(
            f"No existe {input_path}. Ejecuta primero: python scripts/01_extract_spotify_data.py"
        )

    raw_tracks = pd.read_csv(input_path)
    dataset = build_model_dataset(raw_tracks)
    output_path = PROCESSED_DIR / "spotify_tracks_dataset.csv"
    dataset.to_csv(output_path, index=False, encoding="utf-8")
    print(f"Dataset procesado guardado en {output_path} ({len(dataset):,} canciones unicas)")


if __name__ == "__main__":
    main()
