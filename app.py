from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "spotify_tracks_dataset.csv"
METRICS_PATH = PROJECT_ROOT / "reports" / "metrics.json"
MODELS_DIR = PROJECT_ROOT / "models"


@st.cache_data
def load_dataset() -> pd.DataFrame:
    if not DATASET_PATH.exists():
        return pd.DataFrame()
    df = pd.read_csv(DATASET_PATH)
    if "release_year" in df.columns:
        df["release_year"] = pd.to_numeric(df["release_year"], errors="coerce")
    return df


@st.cache_data
def load_metrics() -> dict:
    if not METRICS_PATH.exists():
        return {}
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_resource
def load_model(path: Path):
    if not path.exists():
        return None
    return joblib.load(path)


def metric_row(metrics: dict, keys: list[str]) -> None:
    columns = st.columns(len(keys))
    for column, key in zip(columns, keys):
        value = metrics.get(key)
        label = key.replace("_", " ").title()
        column.metric(label, f"{value:.3f}" if isinstance(value, (int, float)) else "-")


def filtered_dataset(df: pd.DataFrame) -> pd.DataFrame:
    with st.sidebar:
        st.header("Filtros")
        genres = sorted(df["primary_genre"].dropna().unique()) if "primary_genre" in df else []
        classes = sorted(df["popularity_class"].dropna().unique()) if "popularity_class" in df else []
        artists = sorted(df["primary_artist_name"].dropna().unique()) if "primary_artist_name" in df else []

        selected_genres = st.multiselect("Genero", genres)
        selected_classes = st.multiselect("Popularidad", classes)
        selected_artists = st.multiselect("Artista", artists[:500])

        min_year = int(df["release_year"].min()) if "release_year" in df and df["release_year"].notna().any() else 1950
        max_year = int(df["release_year"].max()) if "release_year" in df and df["release_year"].notna().any() else 2026
        years = st.slider("Ano de lanzamiento", min_year, max_year, (min_year, max_year))

    filtered = df.copy()
    if selected_genres:
        filtered = filtered[filtered["primary_genre"].isin(selected_genres)]
    if selected_classes:
        filtered = filtered[filtered["popularity_class"].isin(selected_classes)]
    if selected_artists:
        filtered = filtered[filtered["primary_artist_name"].isin(selected_artists)]
    if "release_year" in filtered:
        filtered = filtered[filtered["release_year"].between(years[0], years[1], inclusive="both")]
    return filtered


def show_overview(df: pd.DataFrame) -> None:
    st.title("DS Spotify")
    st.write("Proyecto docente para predecir popularidad de canciones usando metadata de artistas, lanzamientos y presencia en playlists publicas.")
    st.subheader("Pregunta de investigacion")
    st.write("¿Podemos predecir la popularidad de una cancion en Spotify usando informacion del artista, del lanzamiento y de su presencia en playlists publicas?")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Canciones", f"{len(df):,}")
    col2.metric("Artistas", f"{df['primary_artist_id'].nunique():,}")
    col3.metric("Playlists", f"{df['playlist_id'].nunique():,}")
    col4.metric("Popularidad media", f"{df['track_popularity'].mean():.1f}")


def show_dataset(df: pd.DataFrame) -> None:
    st.subheader("Dataset")
    filtered = filtered_dataset(df)
    st.write(f"{len(filtered):,} canciones filtradas")
    columns = [
        "track_name",
        "primary_artist_name",
        "track_popularity",
        "popularity_class",
        "primary_genre",
        "release_year",
        "playlist_name",
        "artist_popularity",
        "artist_followers",
    ]
    st.dataframe(filtered[[column for column in columns if column in filtered.columns]], use_container_width=True)


def show_eda(df: pd.DataFrame) -> None:
    st.subheader("EDA")
    col1, col2 = st.columns(2)
    col1.plotly_chart(px.histogram(df, x="track_popularity", color="popularity_class", nbins=25), use_container_width=True)
    col2.plotly_chart(px.box(df, x="album_type", y="track_popularity", color="album_type"), use_container_width=True)

    top_artists = (
        df.groupby("primary_artist_name", dropna=False)
        .agg(canciones=("track_id", "count"), popularidad_media=("track_popularity", "mean"))
        .sort_values(["canciones", "popularidad_media"], ascending=False)
        .head(20)
        .reset_index()
    )
    st.plotly_chart(px.bar(top_artists, x="canciones", y="primary_artist_name", orientation="h", color="popularidad_media"), use_container_width=True)

    scatter_columns = {"artist_popularity", "track_popularity", "artist_followers"}.issubset(df.columns)
    if scatter_columns:
        st.plotly_chart(
            px.scatter(
                df,
                x="artist_popularity",
                y="track_popularity",
                size="playlist_count",
                color="popularity_class",
                hover_data=["track_name", "primary_artist_name"],
            ),
            use_container_width=True,
        )


def show_models(metrics: dict) -> None:
    st.subheader("Modelos")
    if not metrics:
        st.info("Aun no hay metricas. Ejecuta python scripts/03_train_models.py.")
        return

    st.write("Clasificacion")
    for name, values in metrics.get("classification", {}).items():
        with st.expander(name, expanded=name.endswith("random_forest")):
            metric_row(values, ["accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro"])
            matrix = pd.DataFrame(values["confusion_matrix"], index=values["labels"], columns=values["labels"])
            st.dataframe(matrix, use_container_width=True)

    st.write("Regresion")
    for name, values in metrics.get("regression", {}).items():
        with st.expander(name, expanded=name.endswith("random_forest")):
            metric_row(values, ["mae", "rmse", "r2"])

    importance = metrics.get("feature_importance", {})
    selected = st.selectbox("Importancia de variables", list(importance.keys())) if importance else None
    if selected:
        data = pd.DataFrame(importance[selected])
        st.plotly_chart(px.bar(data, x="importance", y="feature", orientation="h"), use_container_width=True)


def show_prediction(df: pd.DataFrame) -> None:
    st.subheader("Prediccion simulada")
    classifier = load_model(MODELS_DIR / "classification_with_artist_features_random_forest.joblib")
    regressor = load_model(MODELS_DIR / "regression_with_artist_features_random_forest.joblib")
    if classifier is None or regressor is None:
        st.info("Entrena los modelos antes de usar esta vista.")
        return

    genres = sorted(df["primary_genre"].dropna().unique())
    album_types = sorted(df["album_type"].dropna().unique())

    col1, col2 = st.columns(2)
    sample = {
        "duration_ms": col1.number_input("Duracion ms", min_value=30_000, max_value=900_000, value=210_000, step=10_000),
        "explicit": col2.checkbox("Explicita", value=False),
        "album_type": col1.selectbox("Tipo de album", album_types),
        "album_total_tracks": col2.number_input("Tracks del album", min_value=1, max_value=80, value=12),
        "release_year": col1.number_input("Ano lanzamiento", min_value=1950, max_value=2026, value=2024),
        "release_month": col2.number_input("Mes lanzamiento", min_value=1, max_value=12, value=5),
        "track_age_days": col1.number_input("Antiguedad dias", min_value=0, max_value=30000, value=365),
        "artists_count": col2.number_input("Numero de artistas", min_value=1, max_value=10, value=1),
        "playlist_track_count": col1.number_input("Tracks en playlist", min_value=1, max_value=10000, value=100),
        "playlist_position": col2.number_input("Posicion en playlist", min_value=1, max_value=10000, value=20),
        "playlist_count": col1.number_input("Numero de playlists observadas", min_value=1, max_value=100, value=1),
        "primary_genre": col2.selectbox("Genero principal", genres),
        "artist_popularity": col1.slider("Popularidad artista", 0, 100, 60),
        "artist_followers": col2.number_input("Seguidores artista", min_value=0, max_value=500_000_000, value=100_000, step=10_000),
    }
    if st.button("Predecir"):
        X = pd.DataFrame([sample])
        predicted_class = classifier.predict(X)[0]
        predicted_score = float(regressor.predict(X)[0])
        predicted_score = max(0.0, min(100.0, predicted_score))
        col1, col2 = st.columns(2)
        col1.metric("Clase estimada", predicted_class)
        col2.metric("Popularidad estimada", f"{predicted_score:.1f}")


def show_notes() -> None:
    st.subheader("Nota metodologica")
    st.write(
        "Este proyecto es academico. El muestreo por playlists publicas no representa todo Spotify y puede sobrerrepresentar artistas populares. "
        "La popularidad del artista es una variable predictiva potente, pero debe discutirse criticamente porque puede capturar efectos de arrastre, sesgo de exposicion y circularidad conceptual."
    )


def main() -> None:
    st.set_page_config(page_title="DS Spotify", layout="wide")
    df = load_dataset()
    if df.empty:
        st.title("DS Spotify")
        st.warning("No se encontro el dataset procesado. Ejecuta los scripts de extraccion y preparacion antes de abrir la app.")
        st.code("python scripts/01_extract_spotify_data.py\npython scripts/02_build_dataset.py\npython scripts/03_train_models.py")
        return

    metrics = load_metrics()
    page = st.sidebar.radio("Vista", ["Resumen", "Dataset", "EDA", "Modelos", "Prediccion", "Notas"])
    if page == "Resumen":
        show_overview(df)
    elif page == "Dataset":
        show_dataset(df)
    elif page == "EDA":
        show_eda(df)
    elif page == "Modelos":
        show_models(metrics)
    elif page == "Prediccion":
        show_prediction(df)
    else:
        show_notes()


if __name__ == "__main__":
    main()
