# NYC Yellow Taxi Pickups by Zone and Hour

Group 13: Mourid Ibrahim and Ngoyi Ilunga Herve Emmanuel  
Student IDs: 20243120060 and 20243120090

This project analyses NYC yellow-taxi pickup demand by zone and hour during August and September 2026. It compares weekday and weekend demand and identifies the busiest locations and time periods.

## Analytical question

Which NYC taxi zones have the most yellow-taxi pickups, how does demand change by hour, and how do the busiest zones differ between weekdays and weekends?

## Tools

- Python 3.13.18
- Apache PySpark 4.0.5
- pandas 2.2.3
- NumPy 2.4.6
- Matplotlib 3.10.0
- Seaborn 0.13.2
- GeoPandas 1.2.0
- PyArrow 23.0.1
- Google Colab and Google Drive
- Streamlit 1.40 or later
- Folium and Streamlit-Folium for the interactive map

## Data

The data comes from the NYC Taxi & Limousine Commission (TLC) Trip Record Data:

<https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page>

The project uses:

- `yellow_tripdata_2026-08.parquet`
- `yellow_tripdata_2026-09.parquet`
- `taxi_zone_lookup.csv`
- `taxi_zones.zip` for the maps

The files should be placed in the following Google Drive folder:

```text
MyDrive/BigData_Final_Project/dataset/
```

The data was retrieved on 26 November 2026 and is used for academic analysis under the access and usage terms stated by the NYC TLC.

## Repository structure

```text
.
├── notebooks/
│   └── NYC_trips_20243120060_20243120090.ipynb
├── src/
│   └── nyc_trips_20243120060_20243120090.py
├── results/
│   ├── CSV analysis tables
│   ├── PNG charts and maps
│   └── model-results/      # ML metrics, predictions, and plots
├── app/
│   ├── app.py              # optional Streamlit dashboard
│   └── requirements.txt    # dashboard dependencies
├── models/                 # saved Spark MLlib models
├── dataset/       # local/runtime input data, not committed
│   └── split/      # optional split-data workspace
├── processed/     # generated Parquet output, not committed
├── requirements.txt
└── README.md
```

## How to run the notebook

1. Upload or open the notebook in Google Colab.
2. Place the required data files in `MyDrive/BigData_Final_Project/dataset/`.
3. Run the notebook from the first cell to the last cell.
4. Approve the Google Drive mount when prompted.
5. The notebook creates the processed data in `processed/` and exports tables, charts, and maps to `results/`.

The notebook starts Spark in local mode and installs the required PySpark and GeoPandas packages in Colab. The `.py` file in `src/` is the exported Python source code for the notebook, including the predictive-modeling code. The train/validation/test split is created by date inside the ML workflow; the `dataset/split/` folder is available as a workspace for any optional split-data files.

## Optional Streamlit dashboard

The `app/app.py` file provides an optional interactive dashboard for exploring the exported results. It is not required to reproduce the notebook analysis or the submitted report.

From the project root, install the dashboard dependencies and start the app:

```bash
pip install -r app/requirements.txt
streamlit run app/app.py
```

The dashboard includes:

- Streamlit-generated pickup-by-hour and busiest-zone charts.
- A zone explorer with weekday/weekend demand profiles.
- An interactive Folium taxi-zone map with metric selection, hover tooltips, and map-click information cards.
- A separate “Highlight a zone” control that only highlights a zone; it is independent of the map-click information card.
- Manual demand prediction for a selected date, zone, and hour.

The map metrics are based on August–September 2026. Map clicks update only the map fragment, so the rest of the page remains unchanged. The prediction model requires the saved directories in `models/`. If Spark cannot start in a local Windows environment, the dashboard displays a clearly labelled historical zone-hour estimate instead of presenting it as an ML prediction. Running Spark through Linux/WSL avoids the common Windows Hadoop native-library issue.

## Processing and analysis

The notebook:

1. Reads the two Parquet trip files and the taxi-zone lookup table.
2. Selects pickup time and pickup-zone columns.
3. Removes invalid records and keeps pickups from 1 August through 30 September 2026.
4. Extracts pickup hour, day of week, day type, and pickup date.
5. Joins trips to the official taxi-zone lookup.
6. Counts pickups by zone, hour, and day type.
7. Calculates average pickups per day for weekdays and weekends.
8. Produces charts, heatmaps, and taxi-zone maps.
9. Exports the aggregated results as CSV files.
10. Trains and evaluates a Linear Regression baseline and a Random Forest regression model using Spark MLlib.

## Predictive modeling

The notebook predicts the number of yellow-taxi pickups for a specific date, taxi zone, and hour. It creates a complete date-zone-hour table so that zero-pickup combinations are included.

The models use taxi zone, borough, day type, hour, day of week, month, day of month, and cyclical hour features. The data is split chronologically:

```text
Training:   1–31 August 2026
Validation: 1–14 September 2026
Testing:    15–30 September 2026
```

Two Spark MLlib regression models are compared:

- `LinearRegression` as the baseline.
- `RandomForestRegressor` as the main model.

The models are evaluated using RMSE, MAE, and R². The notebook also creates metric-comparison, actual-versus-predicted, and residual-distribution plots.

Generated ML outputs are saved in `results/model-results/`:

- `model_metrics.csv`
- `best_model_hourly_predictions.csv`
- `actual_vs_predicted_by_hour.png`
- `model_metrics_comparison.png`
- `actual_vs_predicted_scatter.png`
- `prediction_error_diagnostics.png`

Saved Spark MLlib model directories are stored in `models/`.

## Main results

- Raw records: **7,212,760**
- Cleaned records: **7,212,725**
- Weekday average: approximately **118,006 pickups per day**
- Weekend average: approximately **118,804 pickups per day**
- Busiest overall zone: **JFK Airport**
- Overall busiest hour: **18:00**, with **504,876 pickups**
- East Village demand is substantially higher on weekend days than on weekday days.

## Validation

The notebook includes three validation checks:

- The Parquet metadata row count is compared with the Spark row count.
- JFK Airport pickups in August are independently recalculated with pandas and compared with Spark.
- The sum of all zone-hour counts is compared with the final cleaned record count.

All three checks pass in the current notebook output.

## Limitations

- Only August and September 2026 are analysed.
- Labor Day is treated as a weekday.
- Only yellow taxis are included; green taxis and app-based services are excluded.
- The predictive model is exploratory and should not be treated as a production forecasting system.
- The model does not include weather, traffic conditions, public events, fares, holidays, or taxi availability.
- The model predicts pickup demand, not road traffic, travel time, fares, or total transportation demand.
- Predictions outside August–September 2026 are not validated because those months were not included in the training data.
- Duplicate trips are not removed because only pickup time and pickup location are used, so identical records may represent different trips.
