"""Draft Streamlit dashboard for the NYC taxi project.

Run from the repository root with:

    streamlit run app/app.py
"""

from datetime import date
from pathlib import Path
import glob
import tempfile
import zipfile

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODEL_RESULTS = RESULTS / "model-results"
MODELS = ROOT / "models"


st.set_page_config(
    page_title="NYC Taxi Demand Explorer",
    page_icon="🚕",
    layout="wide",
)


@st.cache_data
def load_csv(filename, folder=RESULTS):
    path = folder / filename
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


DISPLAY_COLUMN_NAMES = {
    "borough": "Borough",
    "zone": "Zone",
    "PULocationID": "Pickup location ID",
    "LocationID": "Location ID",
    "total_pickups": "Total pickups",
    "pickup_hour": "Pickup hour",
    "day_type": "Day type",
    "avg_per_day": "Average pickups per day",
    "count": "Total pickups",
    "n_days": "Number of days",
    "difference": "Weekend minus weekday",
    "pickups": "Total pickups",
    "Weekday": "Weekday pickups per day",
    "Weekend": "Weekend pickups per day",
    "split": "Split",
    "model": "Model",
    "MAE": "MAE",
    "RMSE": "RMSE",
    "R2": "R²",
}


def display_frame(frame):
    """Return a display-only copy with readable column headings."""
    return frame.rename(columns=DISPLAY_COLUMN_NAMES)


@st.cache_data
def load_map_data():
    """Load the TLC zone polygons and merge them with pickup results."""
    import geopandas as gpd

    zip_path = ROOT / "dataset" / "taxi_zones.zip"
    if not zip_path.exists():
        return None

    extract_dir = Path(tempfile.gettempdir()) / "nyc_taxi_zones_streamlit"
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(extract_dir)

    shapefiles = glob.glob(str(extract_dir / "**" / "*.shp"), recursive=True)
    if not shapefiles:
        return None

    zones = gpd.read_file(shapefiles[0])
    location_column = next(
        column for column in zones.columns if column.lower() == "locationid"
    )
    zones = zones.rename(columns={location_column: "LocationID"})
    zones["LocationID"] = zones["LocationID"].astype(int)
    zones = zones.dissolve(by="LocationID", aggfunc="first", as_index=False)
    zones = zones.to_crs(epsg=4326)

    values = zone_map.copy()
    values["LocationID"] = values["LocationID"].astype(int)
    # The shapefile also contains zone/borough labels. Keep the labels from
    # the exported analysis table so the merge produces one clear set of names.
    zones = zones.drop(columns=["zone", "borough"], errors="ignore")
    merged = zones.merge(values, on="LocationID", how="left")
    for column in ["pickups", "Weekday", "Weekend", "difference"]:
        merged[column] = merged[column].fillna(0)
    return merged


@st.cache_resource
def load_saved_spark_model(model_path):
    """Start Spark and load a saved PipelineModel once per app session."""
    from pyspark.ml import PipelineModel
    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder
        .master("local[*]")
        .appName("NYC_Taxi_Draft_App")
        .config("spark.hadoop.io.native.lib.available", "false")
        .config("spark.hadoop.native.lib", "false")
        .config("spark.hadoop.fs.file.impl", "org.apache.hadoop.fs.RawLocalFileSystem")
        .getOrCreate()
    )
    return spark, PipelineModel.load(model_path)


busiest_zones = load_csv("busiest_zones.csv")
busiest_hours = load_csv("busiest_hours.csv")
zone_avg = load_csv("weekday_weekend_avg_per_day_by_zone.csv")
hourly_avg = load_csv("weekday_weekend_avg_per_day_by_hour.csv")
zone_hour_avg = load_csv("zone_hour_avg_per_day.csv")
zone_map = load_csv("zone_map_data.csv")
model_metrics = load_csv("model_metrics.csv", MODEL_RESULTS)


def historical_prediction_fallback(zone_name, prediction_date, prediction_hour):
    """Return the historical zone-hour average when Spark cannot load locally."""
    if zone_hour_avg.empty:
        return None
    day_type = "Weekend" if prediction_date.weekday() >= 5 else "Weekday"
    rows = zone_hour_avg[
        (zone_hour_avg["zone"] == zone_name)
        & (zone_hour_avg["pickup_hour"] == prediction_hour)
        & (zone_hour_avg["day_type"] == day_type)
    ]
    if rows.empty:
        return None
    return float(rows.iloc[0]["avg_per_day"]), day_type


st.title("NYC Yellow Taxi Demand Explorer")
st.caption("Dashboard for the August–September period 2026 analysis")

if busiest_zones.empty:
    st.error("No exported results were found. Run the notebook first.")
    st.stop()


@getattr(st, "fragment", lambda function: function)
def render_interactive_zone_map():
    st.subheader("Interactive taxi-zone map")
    try:
        import folium
        from shapely.geometry import Point
        from streamlit_folium import st_folium

        interactive_map_data = load_map_data()
        if interactive_map_data is None:
            st.warning("Add dataset/taxi_zones.zip to enable the interactive map.")
            return

        map_left, map_right = st.columns([4, 1], gap="large")
        map_metric_options = {
            "Total pickups": "pickups",
            "Average weekday pickups per day": "Weekday",
            "Average weekend pickups per day": "Weekend",
            "Weekend minus weekday": "difference",
        }

        with map_right:
            map_metric_label = st.selectbox(
                "Map metric", list(map_metric_options), key="map_metric"
            )
            map_metric = map_metric_options[map_metric_label]
            map_zone_names = ["No zone selected"] + sorted(
                interactive_map_data["zone"].dropna().unique().tolist()
            )
            map_selected_zone = st.selectbox(
                "Highlight a zone", map_zone_names, key="map_selected_zone"
            )
            map_card = st.empty()

            selected_location_id = None
            clicked_row = None
            if map_selected_zone != "No zone selected":
                highlighted_row = interactive_map_data[
                    interactive_map_data["zone"] == map_selected_zone
                ].iloc[0]
                selected_location_id = int(highlighted_row["LocationID"])

            clicked_zone = st.session_state.get("map_clicked_zone")
            if clicked_zone:
                clicked_rows = interactive_map_data[
                    interactive_map_data["zone"] == clicked_zone
                ]
                if not clicked_rows.empty:
                    clicked_row = clicked_rows.iloc[0]

        with map_left:
            fmap = folium.Map(
                location=[40.73, -73.98],
                zoom_start=10,
                tiles="OpenStreetMap",
                control_scale=True,
            )
            geojson = interactive_map_data.to_json()
            folium.Choropleth(
                geo_data=geojson,
                data=interactive_map_data,
                columns=["LocationID", map_metric],
                key_on="feature.properties.LocationID",
                fill_color="RdYlGn" if map_metric == "difference" else "YlOrRd",
                fill_opacity=0.75,
                line_opacity=0.25,
                legend_name=map_metric_label,
                nan_fill_color="lightgray",
            ).add_to(fmap)

            def highlight_style(feature):
                location_id = feature["properties"].get("LocationID")
                if selected_location_id is not None and location_id == selected_location_id:
                    return {
                        "fillColor": "#00bfff",
                        "color": "#000000",
                        "weight": 3,
                        "fillOpacity": 0.85,
                    }
                return {
                    "fillColor": "transparent",
                    "color": "transparent",
                    "weight": 0,
                    "fillOpacity": 0,
                }

            folium.GeoJson(
                geojson,
                name="Taxi zones",
                style_function=highlight_style,
                highlight_function=lambda feature: {
                    "weight": 2,
                    "color": "#222222",
                },
                tooltip=folium.GeoJsonTooltip(
                    fields=["zone", "borough", map_metric],
                    aliases=["Zone", "Borough", map_metric_label],
                    localize=True,
                    sticky=False,
                    labels=True,
                ),
            ).add_to(fmap)
            folium.LayerControl().add_to(fmap)
            map_state = st_folium(
                fmap,
                width=1100,
                height=650,
                returned_objects=["last_object_clicked"],
            )

            if map_metric == "pickups":
                st.caption(
                    "Color guide — Total pickups: light yellow means fewer pickups; "
                    "dark red means more pickups during August-September 2026."
                )
            elif map_metric == "Weekday":
                st.caption(
                    "Color guide — Average weekday pickups per day: light yellow means "
                    "lower weekday demand; dark red means higher weekday demand."
                )
            elif map_metric == "Weekend":
                st.caption(
                    "Color guide — Average weekend pickups per day: light yellow means "
                    "lower weekend demand; dark red means higher weekend demand."
                )
            else:
                st.caption(
                    "Color guide — Weekend minus weekday: red means more weekday demand; "
                    "yellow means similar demand; green means more weekend demand."
                )

            last_click = map_state.get("last_object_clicked") if map_state else None
            if last_click and last_click.get("lat") is not None and last_click.get("lng") is not None:
                clicked_point = Point(last_click["lng"], last_click["lat"])
                clicked_matches = interactive_map_data[
                    interactive_map_data.geometry.intersects(clicked_point)
                ]
                if not clicked_matches.empty:
                    clicked_row = clicked_matches.iloc[0]
                    st.session_state["map_clicked_zone"] = clicked_row["zone"]

        if clicked_row is not None:
            with map_card.container(border=True):
                st.markdown(f"#### {clicked_row['zone']}")
                st.caption(f"{clicked_row['borough']} - Taxi zone")
                st.caption("Covered period: August-September 2026")
                card_left, card_right = st.columns(2)
                card_left.metric("Location ID", int(clicked_row["LocationID"]))
                selected_value = clicked_row.get(map_metric)
                if pd.isna(selected_value):
                    selected_value = "No data"
                else:
                    selected_value = f"{selected_value:,.0f}"
                card_right.metric(map_metric_label, selected_value)
    except ImportError:
        st.warning(
            "Install geopandas, folium, and streamlit-folium to enable the interactive map."
        )


tab_overview, tab_zone, tab_models = st.tabs(
    ["Overview", "Zone explorer", "Prediction models"]
)

with tab_overview:
    st.subheader("Project overview")
    c1, c2, c3 = st.columns(3)
    c1.metric("Top zone", busiest_zones.iloc[0]["zone"])
    c2.metric("Top hour", f"{int(busiest_hours.loc[busiest_hours['total_pickups'].idxmax(), 'pickup_hour']):02d}:00")
    c3.metric("Peak pickups", f"{int(busiest_hours['total_pickups'].max()):,}")

    st.write(
        "Use the tabs to explore the main descriptive results and the optional "
        "Spark MLlib prediction extension."
    )
    left, right = st.columns(2)
    with left:
        st.subheader("NYC taxi pickups by hour")
        hourly_chart = (
            busiest_hours.set_index("pickup_hour")[["total_pickups"]]
            .rename(columns={"total_pickups": "Total pickups"})
        )
        st.line_chart(
            hourly_chart,
            height=430,
            x_label="Hour of day",
            y_label="Number of pickups",
        )
        st.caption("Total pickups by hour")
    with right:
        st.subheader("Top 15 busiest taxi zones")
        zone_chart = (
            busiest_zones.head(15)
            .sort_values("total_pickups")
            .set_index("zone")[["total_pickups"]]
            .rename(columns={"total_pickups": "Total pickups"})
        )
        st.bar_chart(
            zone_chart,
            height=430,
            horizontal=True,
            x_label="Total pickups",
            y_label="Taxi zone",
        )
        st.caption("Busiest taxi zones")

    st.subheader("Top 10 zones")
    st.dataframe(
        display_frame(busiest_zones.head(10)),
        use_container_width=True,
        hide_index=True,
    )



with tab_zone:
    st.subheader("Explore a taxi zone")
    borough_names = sorted(zone_avg["borough"].dropna().unique().tolist())
    selected_borough = st.selectbox(
        "Borough",
        ["All boroughs"] + borough_names,
    )
    if selected_borough == "All boroughs":
        zone_options = zone_avg
    else:
        zone_options = zone_avg[zone_avg["borough"] == selected_borough]

    zone_names = sorted(zone_options["zone"].dropna().unique().tolist())
    selected_zone = st.selectbox("Taxi zone", zone_names)

    selected_zone_avg = zone_avg[zone_avg["zone"] == selected_zone].copy()
    if not selected_zone_avg.empty:
        st.dataframe(
            display_frame(selected_zone_avg),
            use_container_width=True,
            hide_index=True,
        )

    if not zone_hour_avg.empty:
        selected_profile = zone_hour_avg[zone_hour_avg["zone"] == selected_zone].copy()
        if not selected_profile.empty:
            profile = selected_profile.pivot_table(
                index="pickup_hour",
                columns="day_type",
                values="avg_per_day",
                aggfunc="first",
            ).reindex(range(24))
            st.line_chart(profile)
            st.caption("Average pickups per day by hour for the selected zone")

    render_interactive_zone_map()



with tab_models:
    st.subheader("Spark MLlib prediction models")

    if not model_metrics.empty:
        st.dataframe(
            display_frame(model_metrics),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("Run the notebook ML section first to create model results.")

    st.divider()
    st.subheader("Manual demand prediction")
    st.caption("Predicts yellow-taxi pickups, not road traffic or travel time.")

    if zone_map.empty:
        st.warning("Zone lookup results are not available.")
    else:
        location_column = "PULocationID" if "PULocationID" in zone_map.columns else "LocationID"
        zone_rows = (
            zone_map[[location_column, "borough", "zone"]]
            .rename(columns={location_column: "PULocationID"})
            .drop_duplicates()
        )
        with st.form("prediction_form"):
            prediction_zone = st.selectbox(
                "Prediction zone",
                zone_rows["zone"].sort_values().tolist(),
                key="prediction_zone",
            )
            prediction_date = st.date_input(
                "Prediction date",
                value=date(2026, 9, 20),
                min_value=date(2026, 8, 1),
                max_value=date(2026, 9, 30),
            )
            prediction_hour = st.slider("Pickup hour", 0, 23, 18)
            predict_submitted = st.form_submit_button("Predict pickups")

        if predict_submitted:
            try:
                from pyspark.sql import functions as F

                selected = zone_rows[zone_rows["zone"] == prediction_zone].iloc[0]
                best_model = "RandomForestRegressor"
                if not model_metrics.empty:
                    validation = model_metrics[model_metrics["split"] == "validation"]
                    if not validation.empty:
                        best_model = validation.loc[validation["RMSE"].idxmin(), "model"]

                model_path = MODELS / best_model
                if not model_path.exists():
                    fallback = historical_prediction_fallback(
                        prediction_zone, prediction_date, prediction_hour
                    )
                    st.warning("Saved Spark model not found; showing a historical estimate instead.")
                    if fallback is not None:
                        value, day_type = fallback
                        st.success(
                            f"Historical average estimate: {round(value):,} pickups "
                            f"({day_type}, {prediction_zone}, {prediction_hour:02d}:00)"
                        )
                else:
                    try:
                        spark, model = load_saved_spark_model(str(model_path))
                        input_df = spark.createDataFrame(
                            [(
                                prediction_date.isoformat(),
                                int(selected["PULocationID"]),
                                selected["borough"],
                                selected["zone"],
                                prediction_hour,
                            )],
                            ["pickup_date", "PULocationID", "borough", "zone", "pickup_hour"],
                        )
                        input_df = (
                            input_df
                            .withColumn("pickup_date", F.to_date("pickup_date"))
                            .withColumn("day_of_week", F.dayofweek("pickup_date"))
                            .withColumn(
                                "day_type",
                                F.when(F.col("day_of_week").isin(1, 7), "Weekend")
                                .otherwise("Weekday"),
                            )
                            .withColumn("month", F.month("pickup_date").cast("double"))
                            .withColumn("day_of_month", F.dayofmonth("pickup_date").cast("double"))
                            .withColumn("day_of_week_num", F.col("day_of_week").cast("double"))
                            .withColumn("hour_sin", F.sin(2 * F.pi() * F.col("pickup_hour") / 24.0))
                            .withColumn("hour_cos", F.cos(2 * F.pi() * F.col("pickup_hour") / 24.0))
                            .withColumn("pickup_hour_str", F.col("pickup_hour").cast("string"))
                            .withColumn("day_of_week_str", F.col("day_of_week").cast("string"))
                        )
                        prediction = model.transform(input_df).select("prediction").first()[0]
                        st.success(
                            f"Predicted demand: {round(prediction):,}"
                        )
                    except Exception as model_error:
                        fallback = historical_prediction_fallback(
                            prediction_zone, prediction_date, prediction_hour
                        )
                        st.warning(
                            "Spark could not load the saved model; "
                            "showing a historical estimate instead."
                        )
                        with st.expander("Show model-loading details"):
                            st.code(str(model_error))
                        if fallback is not None:
                            value, day_type = fallback
                            st.success(
                                f"Historical average estimate: {round(value):,} pickups "
                                f"({day_type}, {prediction_zone}, {prediction_hour:02d}:00)"
                            )
            except Exception as exc:
                st.error(f"Prediction could not be calculated: {exc}")

