# Spotify Data Intelligence

The Python dashboard is organized into four functional source files:

- `data_manager.py` loads the cleaned tables and runs the existing ETL, validation, and report generation from `data/raw/`.
- `analytics.py` handles catalog filtering, KPIs, track/artist/genre analysis, audio statistics, insights, and export-ready data.
- `visualizations.py` contains the responsive dashboard page, navigation, filters, charts, and browser interactions.
- `app.py` connects the modules through the local HTTP API and starts the dashboard server.

## Run the dashboard

Install the requirements and start the local server:

```powershell
python -m pip install -r requirements.txt
python app.py
```

The app opens `http://127.0.0.1:8501`. Use `Ctrl+C` in the terminal to stop it. To rebuild processed files from the original CSVs before starting:

```powershell
python app.py --rebuild
```

You can suppress automatic browser opening with `python app.py --no-browser`.

The dashboard includes Executive Overview, Track Intelligence, Artist Intelligence, Genre Intelligence, Audio Features Lab, Music Evolution, Data Quality Center, and Insights. Filters update the KPIs and charts; the track table supports sorting, paging, row details, and filtered or full-catalog CSV downloads.

## Data files

The original dataset is intentionally kept out of source control. Place `tracks.csv` and `artists.csv` in `data/raw/`. The ETL writes cleaned CSV/Parquet tables under `data/processed/`, rejected rows under `data/quarantine/`, and quality, dictionary, and cleaning reports under `reports/`. Existing local data is preserved; none of these generated data files need to be uploaded to GitHub.

The previous standalone `spotify_data_intelligence.html` and its Windows launcher remain local for offline use. The HTML embeds the full catalog, so it is intentionally excluded from the source repository.

## Tests

Run the focused analytics, HTTP, and ETL regression tests with:

```powershell
python -m pytest -q
```
