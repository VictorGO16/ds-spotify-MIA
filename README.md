# DS Spotify

Proyecto docente de ciencia de datos con Spotify API, Python, scikit-learn y Streamlit.

Pregunta central:

**¿Podemos predecir la popularidad de una canción en Spotify usando información del artista, del lanzamiento y de su presencia en playlists públicas?**

## Estructura

```text
config/                 Playlists públicas a extraer
data/raw/               Datos crudos extraídos desde Spotify
data/processed/         Dataset final modelable
docs/                   Plan docente del proyecto
models/                 Modelos entrenados
reports/                Métricas y reportes
scripts/                Scripts reproducibles del pipeline
src/spotify_project/    Código reutilizable
app.py                  App Streamlit
```

## Instalación

```powershell
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edita `.env` con tus credenciales de Spotify:

```text
SPOTIFY_CLIENT_ID=...
SPOTIFY_CLIENT_SECRET=...
SPOTIFY_REDIRECT_URI=http://127.0.0.1:8888/callback
```

Para este proyecto se usa Client Credentials Flow, suficiente para playlists públicas.

## Ejecución

```powershell
python scripts/01_extract_spotify_data.py
python scripts/02_build_dataset.py
python scripts/03_train_models.py
streamlit run app.py
```

## Configurar playlists

Edita `config/playlists.csv`. La columna `playlist_url_or_id` acepta URL de Spotify, URI `spotify:playlist:...` o ID directo.

## Salidas

- `data/raw/playlist_tracks_raw.csv`
- `data/processed/spotify_tracks_dataset.csv`
- `models/classification_with_artist_features_logistic.joblib`
- `models/classification_with_artist_features_random_forest.joblib`
- `models/classification_without_artist_features_logistic.joblib`
- `models/classification_without_artist_features_random_forest.joblib`
- `models/regression_with_artist_features_ridge.joblib`
- `models/regression_with_artist_features_random_forest.joblib`
- `models/regression_without_artist_features_ridge.joblib`
- `models/regression_without_artist_features_random_forest.joblib`
- `reports/metrics.json`

## Nota metodológica

El muestreo por playlists públicas introduce sesgos: canciones más visibles y artistas populares aparecen con mayor probabilidad. La comparación entre modelos con y sin variables de artista permite discutir si el modelo aprende señales generalizables o si se apoya en proxies muy cercanos a la popularidad.
