# Proyecto Data Science con Spotify API

## Pregunta de investigación

¿Podemos predecir la popularidad de una canción en Spotify usando información del artista, del lanzamiento y de su presencia en playlists públicas?

## Objetivo general

Construir un flujo completo de ciencia de datos con Python, Spotify API y Streamlit que permita extraer metadata de canciones desde playlists públicas, construir un dataset reproducible, explorar patrones y entrenar modelos de clasificación y regresión para estimar popularidad.

## Alcance docente

El proyecto está diseñado para un curso de magíster como caso end-to-end. Cubre formulación de problema, extracción por API, calidad de datos, feature engineering, modelamiento supervisado, evaluación, discusión metodológica y despliegue exploratorio en una app.

No se descargan archivos de audio, previews ni contenido protegido. El dataset usa metadata disponible vía API, con fines académicos.

## Datos

La fuente principal son playlists públicas de Spotify. Cada playlist se declara en `config/playlists.csv` usando un nombre legible y una URL o ID de playlist.

El pipeline recolecta:

- Información de playlist: nombre, ID, cantidad aproximada de canciones.
- Información de track: ID, nombre, popularidad, duración, explicitud, posición en playlist.
- Información de álbum: tipo, fecha de lanzamiento, cantidad de tracks.
- Información de artistas: artista principal, número de artistas, popularidad del artista, seguidores y géneros.

## Dataset modelable

El archivo final será `data/processed/spotify_tracks_dataset.csv`.

Columnas esperadas:

- Identificadores: `track_id`, `playlist_id`, `album_id`, `primary_artist_id`.
- Texto descriptivo: `track_name`, `primary_artist_name`, `album_name`, `playlist_name`.
- Variables Spotify: `track_popularity`, `duration_ms`, `explicit`, `album_type`, `album_total_tracks`.
- Variables de playlist: `playlist_position`, `playlist_track_count`, `playlist_count`.
- Variables de artista: `artist_popularity`, `artist_followers`, `artist_genres`, `primary_genre`.
- Variables temporales: `release_date`, `release_year`, `release_month`, `track_age_days`.
- Variables objetivo: `popularity_class`.

## Limpieza y feature engineering

El flujo elimina duplicados por `track_id`, preservando agregados de presencia en playlists. Convierte fechas de lanzamiento a formato fecha y crea variables temporales de año, mes y antiguedad en días.

La variable objetivo de clasificación se define así:

- `baja`: popularidad entre 0 y 39.
- `media`: popularidad entre 40 y 69.
- `alta`: popularidad entre 70 y 100.

Los géneros de Spotify se agregan en una columna textual y se deriva un `primary_genre` usando el primer género disponible del artista principal. Cuando no hay género, se usa `sin_genero`.

## Modelos

Se entrenan dos enfoques:

- Clasificación de popularidad (`baja`, `media`, `alta`).
- Regresión de popularidad continua (`0-100`).

Modelos base:

- `LogisticRegression` para clasificación.
- `Ridge` para regresión.

Modelos principales:

- `RandomForestClassifier`.
- `RandomForestRegressor`.

Cada enfoque se entrena en dos variantes:

- Con variables de artista (`artist_popularity`, `artist_followers`).
- Sin variables de artista.

Esta comparación permite discutir predictibilidad, sesgos, circularidad informacional y posibles formas de leakage conceptual: la popularidad del artista puede ser una señal muy fuerte, pero también puede ocultar el rol de variables más interpretables del lanzamiento o de presencia en playlists.

## Métricas

Clasificación:

- Accuracy.
- Balanced accuracy.
- Precision macro.
- Recall macro.
- F1 macro.
- Matriz de confusión.

Regresión:

- MAE.
- RMSE.
- R2.

También se guardan importancias de variables de los modelos Random Forest cuando están disponibles.

## App Streamlit

La app `app.py` incluye:

- Resumen del proyecto y pregunta de investigación.
- Exploración del dataset con filtros por género, año, artista y clase de popularidad.
- EDA con distribuciones, rankings y relaciones entre variables.
- Vista de modelos con métricas, matrices de confusión e importancia de variables.
- Vista de predicción para simular características de una canción y obtener clase estimada y popularidad estimada.
- Nota metodológica sobre muestreo, sesgos y límites de la API.

## Flujo reproducible

```powershell
pip install -r requirements.txt
Copy-Item .env.example .env
# Editar .env con credenciales reales de Spotify
python scripts/01_extract_spotify_data.py
python scripts/02_build_dataset.py
python scripts/03_train_models.py
streamlit run app.py
```

## Criterios de aceptación

- La extracción falla con un mensaje claro si faltan credenciales.
- El dataset procesado contiene columnas de track, artista, álbum, playlist, features y targets.
- Los scripts se ejecutan en orden sin intervención adicional salvo credenciales.
- Los modelos generan archivos `.joblib`.
- Las métricas quedan disponibles en `reports/metrics.json`.
- La app Streamlit inicia localmente y permite explorar datos, modelos y predicciones.

## Limitaciones

El dataset depende de las playlists elegidas, por lo que no representa a todo Spotify. Las playlists populares tienden a sobrerrepresentar canciones exitosas y artistas grandes. La popularidad de Spotify es una métrica propietaria y puede cambiar en el tiempo. Las conclusiones deben leerse como ejercicio docente y no como auditoría oficial de la plataforma.
