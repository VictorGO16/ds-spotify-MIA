from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from spotify_project.modeling import train_all_models
from spotify_project.paths import MODELS_DIR, PROCESSED_DIR, REPORTS_DIR, ensure_directories


def main() -> None:
    ensure_directories()
    input_path = PROCESSED_DIR / "spotify_tracks_dataset.csv"
    if not input_path.exists():
        raise FileNotFoundError(f"No existe {input_path}. Ejecuta primero: python scripts/02_build_dataset.py")

    dataset = pd.read_csv(input_path)
    metrics = train_all_models(dataset, MODELS_DIR, REPORTS_DIR)
    print(f"Modelos guardados en {MODELS_DIR}")
    print(f"Metricas guardadas en {REPORTS_DIR / 'metrics.json'}")
    print(f"Modelos de clasificacion evaluados: {len(metrics['classification'])}")
    print(f"Modelos de regresion evaluados: {len(metrics['regression'])}")


if __name__ == "__main__":
    main()
