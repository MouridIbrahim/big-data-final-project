# %% [markdown]
# # NYC Yellow Taxi Pickups by Zone and Hour: Weekdays vs Weekends
# **Group 13** | MOURID IBRAHIM, NGOYI ILUNGA HERVE EMMANUEL | Student IDs: 20243120060, 20243120090
# 
# **Tool:** PySpark (local mode) on Google Colab, with data and results stored on Google Drive.
# 
# ## Analytical question
# Which NYC taxi zones have the most yellow-taxi pickups, how does demand change by hour of the day, and how do the busiest zones differ between **weekdays and weekends** in August-September 2026?
# 
# ## 1. Data Source
# 
# | Item | Description |
# |---|---|
# | Source | NYC Taxi & Limousine Commission (TLC) Trip Record Data: [TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) |
# | Trip files | `yellow_tripdata_2026-08.parquet`, `yellow_tripdata_2026-09.parquet` |
# | Unit of observation | One row represents one yellow-taxi trip |
# | Zone lookup | `taxi_zone_lookup.csv`, mapping `LocationID` to borough and zone name |
# | Zone shapefile | `taxi_zones.zip`, used only for the maps in Section 6.2 |
# | Columns used | `tpep_pickup_datetime` and `PULocationID` |
# | Coverage | August and September 2026 |
# | Retrieval date | 26 November 2026 |
# | License / terms | Publicly available NYC TLC data, used for academic analysis under the access and usage terms stated on the TLC website |
# | Raw record count | 7,212,760 trips |
# | Cleaned record count | 7,212,725 trips |
# | Raw file size | Approximately 120.6 MiB total |

# %% [markdown]
# ## 2. Environment and project folders
# Mount Google Drive and define the folders for the data (`dataset`), notebooks and results.

# %%
from google.colab import drive
drive.mount('/content/drive')

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Project directory
PROJECT_PATH = "/content/drive/MyDrive/BigData_Final_Project"

# Important directories
DATA_PATH = os.path.join(PROJECT_PATH, "dataset")
NOTEBOOK_PATH = os.path.join(PROJECT_PATH, "notebooks")
RESULTS_PATH = os.path.join(PROJECT_PATH, "results")

# Create results folder if it doesn't exist
os.makedirs(RESULTS_PATH, exist_ok=True)

print("Environment ready!")
print("Project:", PROJECT_PATH)

# %%
# Check folders access
print("Project folder:", os.listdir(PROJECT_PATH))
print("Dataset folder:", os.listdir(DATA_PATH))

# %% [markdown]
# ## 3. Start Spark and load the data
# Spark is started in local mode. Each month is read separately and then combined, and only the two columns needed for the analysis are kept. The raw row count is recorded here.

# %%
#!pip install -q pyspark

from pyspark.sql import SparkSession, functions as F

spark = (SparkSession.builder
         .appName("NYC_Taxi_Pickups")
         .master("local[*]")
         .getOrCreate())
print(spark.version)

# %%
aug_path = os.path.join(DATA_PATH, "yellow_tripdata_2026-08.parquet")
sep_path = os.path.join(DATA_PATH, "yellow_tripdata_2026-09.parquet")
zone_path = os.path.join(DATA_PATH, "taxi_zone_lookup.csv")

cols = ["tpep_pickup_datetime", "PULocationID"]

# Read each month separately
aug = spark.read.parquet(aug_path).select(*cols)
sep = spark.read.parquet(sep_path).select(*cols)
trips = aug.unionByName(sep)

zones = spark.read.csv(zone_path, header=True, inferSchema=True)

print("Raw rows:", trips.count())
trips.printSchema()
zones.show(5)

# %% [markdown]
# ### Data inspection
# Check the schema, a few rows, the date coverage and missing values before cleaning.

# %%
from pyspark.sql import functions as F

# Inspect trip dataset
print("Total raw trips:", trips.count())

print("\nTrip dataset schema:")
trips.printSchema()

print("\nFirst 10 trips:")
trips.show(10, truncate=False)

# Inspect zone lookup
print("\nTaxi zone lookup:")
zones.printSchema()
zones.show(10, truncate=False)

# Check date coverage
trips.select(
    F.min("tpep_pickup_datetime").alias("first_pickup"),
    F.max("tpep_pickup_datetime").alias("last_pickup")
).show()

# Check missing values
trips.select(
    F.count("*").alias("total_rows"),
    F.sum(
        F.col("tpep_pickup_datetime").isNull().cast("int")
    ).alias("missing_pickup_datetime"),
    F.sum(
        F.col("PULocationID").isNull().cast("int")
    ).alias("missing_pickup_location")
).show()

# %% [markdown]
# ## 4. Cleaning
# - Rows with a missing pickup time or pickup zone are removed.
# - Only trips with a pickup between 2026-08-01 and 2026-09-30 are kept (the monthly files can contain a few stray timestamps).
# - Extracted features: pickup hour, day of week, **weekday/weekend** (Saturday and Sunday = weekend) and pickup date.
# - Trips are joined to the zone lookup. Unmatched zones: 0.
# - **Result:** 7,212,760 raw rows -> 7,212,725 cleaned rows (35 rows removed).
# - **Duplicates:** not removed. With only pickup time and zone, two different trips in the same zone in the same second look identical, so removing "duplicates" would delete real trips.
# - The cleaned, analysis-ready table is saved as Parquet in the `processed` folder.

# %%
# Select only the columns required for our analysis
cleaned_trips = trips.select(
    F.to_timestamp("tpep_pickup_datetime").alias("pickup_datetime"),
    F.col("PULocationID").cast("int").alias("PULocationID")
)

# Remove missing values
cleaned_trips = cleaned_trips.filter(
    F.col("pickup_datetime").isNotNull() &
    F.col("PULocationID").isNotNull()
)

# Keep August and September 2026
cleaned_trips = cleaned_trips.filter(
    (F.col("pickup_datetime") >= "2026-08-01") &
    (F.col("pickup_datetime") < "2026-10-01")
)

# Extract hour and day information
cleaned_trips = (
    cleaned_trips
    .withColumn("pickup_hour", F.hour("pickup_datetime"))
    .withColumn("day_of_week", F.dayofweek("pickup_datetime"))
    .withColumn(
        "day_type",
        F.when(
            F.col("day_of_week").isin(1, 7),
            "Weekend"
        ).otherwise("Weekday")
    )
    .withColumn("pickup_date", F.to_date("pickup_datetime"))
)

print("Cleaned trips:", cleaned_trips.count())

cleaned_trips.show(10, truncate=False)

# %%
# Prepare the zone lookup
zones_clean = zones.select(
    F.col("LocationID").cast("int").alias("PULocationID"),
    F.col("Borough").alias("borough"),
    F.col("Zone").alias("zone")
).dropDuplicates(["PULocationID"])

# Join trips and zones
trips_with_zones = cleaned_trips.join(
    zones_clean,
    on="PULocationID",
    how="left"
)

# Check unmatched records
unmatched = trips_with_zones.filter(
    F.col("zone").isNull()
)

print("Unmatched records:", unmatched.count())

# Keep records with valid zone information
final_trips = trips_with_zones.filter(
    F.col("zone").isNotNull()
)

print("Final analysis records:", final_trips.count())

final_trips.show(10, truncate=False)

# %%
PROCESSED_PATH = os.path.join(
    PROJECT_PATH,
    "processed",
    "cleaned_taxi_data"
)

os.makedirs(
    os.path.dirname(PROCESSED_PATH),
    exist_ok=True
)

final_trips.write \
    .mode("overwrite") \
    .parquet(PROCESSED_PATH)

print("Cleaned dataset saved successfully!")

# Verify saved dataset
verified_data = spark.read.parquet(PROCESSED_PATH)

print("Saved records:", verified_data.count())

# %% [markdown]
# ## 5. Analysis
# ### 5.1 Pickups by zone and hour, busiest zones and busiest hours
# Pickups are counted by zone and hour, then by zone only and by hour only.

# %%
pickups_by_zone_hour = (
    final_trips
    .groupBy(
        "borough",
        "zone",
        "PULocationID",
        "pickup_hour"
    )
    .agg(
        F.count("*").alias("pickup_count")
    )
    .orderBy(
        F.desc("pickup_count")
    )
)

print("Pickups by zone and hour:")

pickups_by_zone_hour.show(30, truncate=False)

# %%
busiest_zones = (
    final_trips
    .groupBy(
        "borough",
        "zone",
        "PULocationID"
    )
    .agg(
        F.count("*").alias("total_pickups")
    )
    .orderBy(
        F.desc("total_pickups")
    )
)

print("Top 20 busiest taxi zones:")

busiest_zones.show(20, truncate=False)

# %%
busiest_hours = (
    final_trips
    .groupBy("pickup_hour")
    .agg(
        F.count("*").alias("total_pickups")
    )
    .orderBy("pickup_hour")
)

print("Taxi pickups by hour:")

busiest_hours.show(24)

# %%
print("Top 20 busiest zone/hour combinations:")

pickups_by_zone_hour.orderBy(
    F.desc("pickup_count")
).show(20, truncate=False)

# %% [markdown]
# ### RDD cross-check (lecture Ch3)
# The analysis above uses the Spark **DataFrame** API, which is built on top of RDDs (lecture Ch4). The cell below repeats the "pickups by zone and hour" count with the **RDD** API to show the lecture concepts:
# - `map` and `reduceByKey` are **transformations**. They are lazy: nothing is computed when they are defined, Spark only extends the DAG.
# - `sum` and `takeOrdered` are **actions**. They trigger the computation.
# 
# Its results must match the DataFrame results. This cell is slower than the DataFrame version because Python functions run row by row.

# %%
# RDD version: count pickups by (zone, hour) with map + reduceByKey
rdd = final_trips.select("PULocationID", "pickup_hour").rdd

counts_rdd = (rdd
              .map(lambda r: ((r["PULocationID"], r["pickup_hour"]), 1))   # transformation
              .reduceByKey(lambda a, b: a + b))                            # transformation

total_rdd = counts_rdd.map(lambda kv: kv[1]).sum()                         # action
top5_rdd = counts_rdd.takeOrdered(5, key=lambda kv: -kv[1])                # action

print("Total pickups (RDD):", total_rdd)
print("Top 5 zone/hour combinations (RDD):")
for (zone_id, hour), n in top5_rdd:
    print(f"zone {zone_id}, hour {hour}: {n}")

# Compare with the DataFrame result
df_top5_counts = [r["pickup_count"] for r in pickups_by_zone_hour.take(5)]
print("\nSame total as the DataFrame:", total_rdd == final_trips.count())
print("Same top 5 counts as the DataFrame:", [n for _, n in top5_rdd] == df_top5_counts)

# %% [markdown]
# ### 5.2 Weekday vs weekend: why we use averages
# The study period has **43 weekdays and only 18 weekend days**. Comparing raw totals would make weekdays look busier simply because there are more of them. The next cells compare **average pickups per day** (total pickups divided by the number of days of that type). The raw totals below are kept only for reference.

# %%
day_type_analysis = (
    final_trips
    .groupBy("day_type")
    .agg(
        F.count("*").alias("total_pickups")
    )
)

print("Weekday vs Weekend:")

day_type_analysis.show()

# %%
zone_day_analysis = (
    final_trips
    .groupBy(
        "borough",
        "zone",
        "day_type"
    )
    .agg(
        F.count("*").alias("pickup_count")
    )
)

zone_day_analysis.show(30, truncate=False)

# %%
zone_comparison = (
    zone_day_analysis
    .groupBy("borough", "zone")
    .pivot("day_type", ["Weekday", "Weekend"])
    .agg(F.sum("pickup_count"))
    .fillna(0)
    .withColumn(
        "difference",
        F.col("Weekend") - F.col("Weekday")
    )
)

print("Weekday and weekend comparison:")

zone_comparison.orderBy(
    F.desc("Weekday")
).show(20, truncate=False)

# %%
hourly_comparison = (
    final_trips
    .groupBy(
        "day_type",
        "pickup_hour"
    )
    .agg(
        F.count("*").alias("pickup_count")
    )
    .orderBy(
        "pickup_hour"
    )
)

hourly_comparison.show(48)

# %% [markdown]
# ### 5.3 Average pickups per day (fair comparison)
# `n_days` should show 43 weekdays and 18 weekend days. The overall average is almost identical for the two day types (about 118,000 pickups per day), so the interesting differences are **which zones** and **which hours**.

# %%
# Number of calendar days of each type in the study period (Aug 1 - Sep 30, 2026)
n_days = (final_trips.select("pickup_date", "day_type").distinct()
          .groupBy("day_type").count()
          .withColumnRenamed("count", "n_days"))
n_days.show()   # expected: Weekday 43, Weekend 18

# Overall average pickups per day (the fair weekday vs weekend comparison)
overall_avg = (day_type_analysis
               .join(n_days, "day_type")
               .withColumn("avg_pickups_per_day", F.round(F.col("total_pickups") / F.col("n_days"), 0)))
overall_avg.show()

# Average pickups per day, by zone (total pickups divided by number of days of that type)
zone_avg = (zone_day_analysis
            .join(n_days, "day_type")
            .withColumn("avg_per_day", F.col("pickup_count") / F.col("n_days"))
            .groupBy("borough", "zone")
            .pivot("day_type", ["Weekday", "Weekend"])
            .agg(F.first("avg_per_day"))
            .fillna(0))

# Average pickups per day, by hour
hourly_avg = (hourly_comparison
              .join(n_days, "day_type")
              .withColumn("avg_per_day", F.col("pickup_count") / F.col("n_days")))

print("Top 10 zones by average weekday pickups per day:")
zone_avg.orderBy(F.desc("Weekday")).show(10, truncate=False)

print("Top 10 zones by average weekend pickups per day:")
zone_avg.orderBy(F.desc("Weekend")).show(10, truncate=False)

# %% [markdown]
# For reference: the next cell averages only over the days on which a zone had at least one pickup, so for very quiet zones it can be higher than `zone_avg`. For the busy zones used in this analysis the two methods agree.

# %%
daily_pickups = (
    final_trips
    .groupBy(
        "pickup_date",
        "borough",
        "zone",
        "day_type"
    )
    .agg(
        F.count("*").alias("daily_pickups")
    )
)

average_daily_pickups = (
    daily_pickups
    .groupBy(
        "borough",
        "zone",
        "day_type"
    )
    .agg(
        F.avg("daily_pickups").alias("average_daily_pickups"),
        F.countDistinct("pickup_date").alias("observed_days")
    )
)

average_daily_pickups.orderBy(
    F.desc("average_daily_pickups")
).show(30, truncate=False)

# %%
# Convert small aggregated datasets only
zones_pd = busiest_zones.limit(20).toPandas()

hours_pd = busiest_hours.toPandas()

zone_hour_pd = pickups_by_zone_hour.toPandas()

day_type_pd = day_type_analysis.toPandas()

hourly_comparison_pd = hourly_comparison.toPandas()

zone_comparison_pd = zone_comparison.toPandas()

# Per-day averages (fair weekday vs weekend comparison)
zone_avg_pd = zone_avg.toPandas()
hourly_avg_pd = hourly_avg.toPandas()

# %% [markdown]
# ## 6. Visualisation
# | Figure | Name | Type | Saved as |
# |---|---|---|---|
# | 1 | Taxi pickups by hour of day | Line chart | `pickups_by_hour.png` |
# | 2 | Top 15 busiest taxi zones | Horizontal bar chart | `top_taxi_zones.png` |
# | 3 | Average daily pickups by zone, weekday vs weekend | Grouped bar chart | `weekday_vs_weekend.png` |
# | 4 | Average hourly demand per day, weekdays vs weekends | Line chart | `hourly_weekday_weekend.png` |
# | 5 | Average daily pickups by zone and hour | Heatmap | `heatmap_zone_hour.png` |
# | 6 | Total pickups by zone | Choropleth map | `map_total_pickups.png` |
# | 7 | Average daily pickups by zone, weekday vs weekend | Choropleth maps | `map_weekday_vs_weekend.png` |
# | 8 | Weekend minus weekday pickups per day | Choropleth map | `map_difference.png` |

# %% [markdown]
# ### 6.1 Charts

# %%
import matplotlib.pyplot as plt

hours_pd = hours_pd.sort_values("pickup_hour")

plt.figure(figsize=(12, 6))

plt.plot(
    hours_pd["pickup_hour"],
    hours_pd["total_pickups"],
    marker="o"
)

plt.title("NYC Taxi Pickups by Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Number of Pickups")

plt.xticks(range(24))
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    os.path.join(RESULTS_PATH, "pickups_by_hour.png"),
    dpi=200
)

plt.show()

# %% [markdown]
# **Figure 1. Taxi pickups by hour of day (line chart).**
# 
# **Reading the chart:** demand is lowest around 04:00 (63,507 pickups) and rises through the day to a peak at **18:00 (504,876 pickups)**, with another high plateau from 19:00 to 22:00.

# %%
top_zones_pd = zones_pd.head(15).sort_values(
    "total_pickups",
    ascending=True
)

plt.figure(figsize=(12, 7))

plt.barh(
    top_zones_pd["zone"],
    top_zones_pd["total_pickups"]
)

plt.title("Top 15 Busiest NYC Taxi Zones")
plt.xlabel("Total Pickups")
plt.ylabel("Taxi Zone")

plt.tight_layout()

plt.savefig(
    os.path.join(RESULTS_PATH, "top_taxi_zones.png"),
    dpi=200
)

plt.show()

# %% [markdown]
# **Figure 2. Top 15 busiest taxi zones (horizontal bar chart).**
# 
# **Reading the chart:** the busiest zone overall is **JFK Airport (304,200 pickups)**, followed by Upper East Side South (300,972), Midtown Center (281,780), Upper East Side North (260,483) and Penn Station/Madison Sq West (236,286). Almost all other top zones are in Manhattan; the airports (JFK and LaGuardia) are the main exceptions.

# %%
import seaborn as sns

# Same colours for weekday / weekend in every chart
day_colors = {"Weekday": "#1f77b4", "Weekend": "#ff7f0e"}

# Average pickups per day for the 15 busiest zones overall (same zones as the "Top 15" chart)
top15_names = zones_pd.head(15)["zone"].tolist()

comparison_pd = (
    zone_avg_pd[zone_avg_pd["zone"].isin(top15_names)]
    .set_index("zone")
    .loc[top15_names]
    .reset_index()
)

comparison_plot = comparison_pd.melt(
    id_vars=["zone"],
    value_vars=["Weekday", "Weekend"],
    var_name="Day Type",
    value_name="Average Pickups per Day"
)

plt.figure(figsize=(14, 7))

sns.barplot(
    data=comparison_plot,
    x="zone",
    y="Average Pickups per Day",
    hue="Day Type",
    hue_order=["Weekday", "Weekend"],
    palette=day_colors
)

plt.title("Average Daily Taxi Pickups by Zone: Weekday vs Weekend")
plt.xlabel("Taxi Zone")
plt.ylabel("Average Pickups per Day")

plt.xticks(rotation=60, ha="right")

plt.tight_layout()

plt.savefig(
    os.path.join(RESULTS_PATH, "weekday_vs_weekend.png"),
    dpi=200
)

plt.show()

# %% [markdown]
# **Figure 3. Average daily pickups by zone, weekday vs weekend (grouped bar chart).**
# 
# **Reading the chart (average pickups per day, 15 busiest zones overall):**
# - Business and residential zones are much busier on weekdays: Upper East Side South ≈5,529 on weekdays vs ≈3,512 on weekends, and Midtown Center ≈5,246 vs ≈3,121.
# - **East Village is busier on weekends** (≈5,084 per weekend day vs ≈2,505 per weekday), which fits its nightlife.
# - JFK Airport (≈4,954 vs ≈5,065) and Penn Station (≈3,870 vs ≈3,883) are about the same on both day types.

# %%
plt.figure(figsize=(12, 6))

sns.lineplot(
    data=hourly_avg_pd.sort_values("pickup_hour"),
    x="pickup_hour",
    y="avg_per_day",
    hue="day_type",
    hue_order=["Weekday", "Weekend"],
    palette=day_colors,
    marker="o"
)

plt.title("Average Hourly Taxi Demand per Day: Weekdays vs Weekends")
plt.xlabel("Hour of Day")
plt.ylabel("Average Pickups per Day")

plt.xticks(range(24))
plt.grid(alpha=0.3)
plt.legend(title="Day Type")

plt.tight_layout()

plt.savefig(
    os.path.join(RESULTS_PATH, "hourly_weekday_weekend.png"),
    dpi=200
)

plt.show()

# %% [markdown]
# **Figure 4. Average hourly demand per day, weekdays vs weekends (line chart).**
# 
# **Reading the chart (average pickups per day):**
# - **Weekdays** have a strong morning rush (07:00-09:00: ≈4,130 pickups at 07:00 and ≈5,389 at 08:00, vs ≈1,736 and ≈2,344 on weekends) and an evening peak around 18:00 (≈8,710 vs ≈7,240).
# - **Weekends** are much busier late at night (00:00-03:00: ≈7,049 pickups at 00:00 vs ≈2,753 on weekdays; ≈3,057 at 03:00 vs ≈540), then start later in the morning.

# %%
# Average pickups per day by zone, hour and day type, for the 15 busiest zones
heat_sdf = (final_trips
            .filter(F.col("zone").isin(top15_names))
            .groupBy("zone", "pickup_hour", "day_type").count()
            .join(n_days, "day_type")
            .withColumn("avg_per_day", F.col("count") / F.col("n_days")))

heat_pd = heat_sdf.toPandas()

# Same colour scale for both panels
vmax = heat_pd["avg_per_day"].max()

fig, axes = plt.subplots(1, 2, figsize=(18, 8))

for ax, day in zip(axes, ["Weekday", "Weekend"]):
    table = (heat_pd[heat_pd["day_type"] == day]
             .pivot(index="zone", columns="pickup_hour", values="avg_per_day")
             .reindex(index=top15_names, columns=range(24))
             .fillna(0))

    sns.heatmap(
        table,
        cmap="YlOrRd",
        vmin=0,
        vmax=vmax,
        linewidths=0.2,
        linecolor="white",
        cbar_kws={"label": "Average pickups per day"},
        ax=ax
    )

    ax.set_title(day)
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Taxi Zone")

fig.suptitle("Average Daily Taxi Pickups by Zone and Hour (Heatmap): Weekday vs Weekend")

plt.tight_layout()

plt.savefig(
    os.path.join(RESULTS_PATH, "heatmap_zone_hour.png"),
    dpi=200
)

plt.show()

# %% [markdown]
# **Figure 5. Average daily pickups by zone and hour (heatmap).** Each cell is the average number of pickups per day for one zone (15 busiest zones overall) and one hour, with the same colour scale in both panels. On weekdays the brightest cells are in the late afternoon (17:00-18:00) for Midtown Center and the Upper East Side, which are also the busiest zone-hour combinations in Section 5.1, and the morning rush (07:00-09:00) is visible in the business zones. On weekends the late-night hours (00:00-03:00) are brighter than on weekdays and the morning starts later.

# %% [markdown]
# ### 6.2 Maps of taxi zones
# The maps use the official TLC taxi zone shapefile from the TLC page in Section 1, retrieved on 26 November 2026.

# %%
#!pip install -q geopandas
import geopandas as gpd, zipfile, glob

zip_path = os.path.join(DATA_PATH, "taxi_zones.zip")
with zipfile.ZipFile(zip_path) as z:
    z.extractall("/content/taxi_zones")

shp = glob.glob("/content/taxi_zones/**/*.shp", recursive=True)[0]
zones_gdf = gpd.read_file(shp)
print(zones_gdf.columns.tolist())

# One row per LocationID (a few zones are split into several polygons in the shapefile)
zones_gdf = zones_gdf.dissolve(by="LocationID", aggfunc="first", as_index=False)
zones_gdf["LocationID"] = zones_gdf["LocationID"].astype(int)
print("Zones with a shape:", len(zones_gdf))

# %%
# Total pickups per zone
total_id = (final_trips.groupBy("PULocationID").count()
            .withColumnRenamed("PULocationID", "LocationID")
            .withColumnRenamed("count", "pickups")
            .toPandas())

# Average pickups per day, weekday vs weekend, per zone
avg_id = (final_trips.groupBy("PULocationID", "day_type").count()
          .join(n_days, "day_type")
          .withColumn("avg_per_day", F.col("count") / F.col("n_days"))
          .groupBy("PULocationID")
          .pivot("day_type", ["Weekday", "Weekend"])
          .agg(F.first("avg_per_day"))
          .fillna(0)
          .withColumnRenamed("PULocationID", "LocationID")
          .toPandas())
avg_id["difference"] = avg_id["Weekend"] - avg_id["Weekday"]

map_df = (zones_gdf
          .merge(total_id, on="LocationID", how="left")
          .merge(avg_id, on="LocationID", how="left")
          .fillna({"pickups": 0, "Weekday": 0, "Weekend": 0, "difference": 0}))
map_df["log_pickups"] = np.log10(map_df["pickups"] + 1)

# Pickups in zones that have no shape on the map (IDs 264 and 265)
no_shape = total_id[~total_id["LocationID"].isin(zones_gdf["LocationID"])]
print("Pickups in zones without a shape:", int(no_shape["pickups"].sum()),
      "of", int(total_id["pickups"].sum()))
print(no_shape)

# %%
plt.figure(figsize=(10, 8))
ax = plt.gca()

map_df.plot(
    column="log_pickups",
    cmap="YlOrRd",
    edgecolor="grey",
    linewidth=0.2,
    legend=True,
    legend_kwds={"label": "log10(total pickups)", "shrink": 0.7},
    ax=ax
)

ax.set_title("Total Taxi Pickups by Zone: August-September 2026")
ax.axis("off")

plt.tight_layout()

plt.savefig(
    os.path.join(RESULTS_PATH, "map_total_pickups.png"),
    dpi=200
)

plt.show()

# %% [markdown]
# **Figure 6. Total pickups by zone (choropleth map).**
# 
# **Reading the map:** the colour scale is logarithmic (3 = 1,000 pickups, 4 = 10,000, 5 = 100,000), so each step is ten times more pickups. Demand is concentrated in **Manhattan** (darkest in Midtown, the Upper East Side and lower Manhattan) and at the two airports, **JFK** and **LaGuardia**. Most zones in the other boroughs are much lighter, and Staten Island has the fewest pickups.

# %%
# Colours are capped at the 99th percentile so that a few very busy zones do not hide the rest
vmax = np.percentile(map_df[["Weekday", "Weekend"]].values, 99)

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

for ax, col in zip(axes, ["Weekday", "Weekend"]):
    map_df.plot(
        column=col,
        cmap="YlOrRd",
        vmin=0,
        vmax=vmax,
        edgecolor="grey",
        linewidth=0.2,
        legend=True,
        legend_kwds={"label": "Average pickups per day", "shrink": 0.7},
        ax=ax
    )
    ax.set_title(col)
    ax.axis("off")

fig.suptitle("Average Daily Taxi Pickups by Zone (Map): Weekday vs Weekend")

plt.tight_layout()

plt.savefig(
    os.path.join(RESULTS_PATH, "map_weekday_vs_weekend.png"),
    dpi=200
)

plt.show()

# %% [markdown]
# **Figure 7. Average daily pickups by zone, weekday vs weekend (choropleth maps).**
# 
# **Reading the maps (same colour scale on both):** outside Manhattan only **JFK** (darkest on both maps) and **LaGuardia** stand out. In Manhattan the Upper East Side and Midtown are stronger on the weekday map, while the lower part of Manhattan (for example the East Village) is stronger on the weekend map. Zones above the 99th percentile are shown in the darkest colour.

# %%
# Colours are capped at the 99th percentile of the absolute difference
d = np.percentile(map_df["difference"].abs(), 99)

plt.figure(figsize=(10, 8))
ax = plt.gca()

map_df.plot(
    column="difference",
    cmap="coolwarm",
    vmin=-d,
    vmax=d,
    edgecolor="grey",
    linewidth=0.2,
    legend=True,
    legend_kwds={"label": "Weekend minus weekday (average pickups per day)", "shrink": 0.7},
    ax=ax
)

ax.set_title("Weekend vs Weekday Taxi Demand by Zone: Difference in Average Daily Pickups")
ax.axis("off")

plt.tight_layout()

plt.savefig(
    os.path.join(RESULTS_PATH, "map_difference.png"),
    dpi=200
)

plt.show()

# %% [markdown]
# **Figure 8. Difference between weekend and weekday pickups per day (choropleth map).**
# 
# **Reading the map:** **red** zones have more pickups per day on weekends and **blue** zones have more on weekdays (blue = weekday, as in the charts above). Blue areas are the business and residential zones of Midtown and the Upper East Side, and LaGuardia (weekday ≈3,283 vs weekend ≈2,595 per day). Red areas are in lower Manhattan, for example the East Village (≈5,084 per weekend day vs ≈2,505 per weekday). JFK and most zones in the outer boroughs are close to zero, which means their demand is similar on both day types.

# %% [markdown]
# ## 7. Validation
# The results are checked against independent sources, not only against themselves:
# 1. The raw row count from the **parquet file metadata** must equal the row count read by Spark.
# 2. One result (**JFK Airport pickups in August 2026**) is recomputed with **pandas** and compared with the Spark result.
# 3. The sum of all zone-hour counts must equal the number of cleaned records.

# %%
import pyarrow.parquet as pq

final_count = final_trips.count()

# --- Check 1: raw row count from the parquet file metadata (independent of Spark) ---
meta_rows = sum(pq.ParquetFile(p).metadata.num_rows for p in [aug_path, sep_path])
raw_spark = trips.count()
print("Raw rows (parquet metadata):", meta_rows)
print("Raw rows (Spark)           :", raw_spark)
print("Check 1:", "PASSED" if meta_rows == raw_spark else "FAILED")

# --- Check 2: one result recomputed independently with pandas (JFK Airport, August 2026) ---
# Both monthly files are read, because a trip with an August pickup time can be
# stored in the September file (e.g. a trip at 2026-08-31 23:59:32).
cols_check = ["tpep_pickup_datetime", "PULocationID"]
df_aug = pd.read_parquet(aug_path, columns=cols_check)
df_sep = pd.read_parquet(sep_path, columns=cols_check)

df = pd.concat([df_aug, df_sep], ignore_index=True)
df = df[(df["tpep_pickup_datetime"] >= "2026-08-01") &
        (df["tpep_pickup_datetime"] <  "2026-09-01")]
pandas_jfk = int((df["PULocationID"] == 132).sum())

spark_jfk = final_trips.filter(
    (F.col("PULocationID") == 132) & (F.month("pickup_datetime") == 8)
).count()

print("\nJFK Airport pickups, August 2026 (pandas):", pandas_jfk)
print("JFK Airport pickups, August 2026 (Spark) :", spark_jfk)
print("Check 2:", "PASSED" if pandas_jfk == spark_jfk else "FAILED")

# Extra information: August-dated JFK trips found inside the September file
stray_jfk = int(((df_sep["PULocationID"] == 132) &
                 (df_sep["tpep_pickup_datetime"] >= "2026-08-01") &
                 (df_sep["tpep_pickup_datetime"] <  "2026-09-01")).sum())
print("August-dated JFK trips found in the September file:", stray_jfk)

# --- Check 3: internal consistency of the aggregation ---
aggregated_count = pickups_by_zone_hour.agg(F.sum("pickup_count")).first()[0]
print("\nFinal records:", final_count, "| Sum of zone-hour counts:", aggregated_count)
print("Check 3:", "PASSED" if final_count == aggregated_count else "FAILED")

# %% [markdown]
# ## 8. Export of results
# Aggregated tables are exported as CSV files to the `results` folder, including the per-day averages used for the weekday vs weekend comparison.

# %%
# Create output directory
os.makedirs(RESULTS_PATH, exist_ok=True)

# Export aggregated results
zones_pd.to_csv(
    os.path.join(RESULTS_PATH, "busiest_zones.csv"),
    index=False
)

hours_pd.to_csv(
    os.path.join(RESULTS_PATH, "busiest_hours.csv"),
    index=False
)

zone_hour_pd.to_csv(
    os.path.join(RESULTS_PATH, "zone_hour_analysis.csv"),
    index=False
)

zone_comparison_pd.to_csv(
    os.path.join(RESULTS_PATH, "weekday_weekend_comparison.csv"),
    index=False
)

# Fair weekday vs weekend comparison (average pickups per day)
zone_avg_pd.to_csv(
    os.path.join(RESULTS_PATH, "weekday_weekend_avg_per_day_by_zone.csv"),
    index=False
)

hourly_avg_pd.to_csv(
    os.path.join(RESULTS_PATH, "weekday_weekend_avg_per_day_by_hour.csv"),
    index=False
)

# Table behind the heatmap
heat_pd.to_csv(
    os.path.join(RESULTS_PATH, "zone_hour_avg_per_day.csv"),
    index=False
)

# Table behind the maps (without the geometry column)
map_df.drop(columns="geometry").to_csv(
    os.path.join(RESULTS_PATH, "zone_map_data.csv"),
    index=False
)

print("All results exported successfully!")

# %%
print("=" * 50)
print("GROUP 13 - NYC TAXI BIG DATA PROJECT")
print("=" * 50)

print("Study period: August - September 2026")

print("Total raw records:", trips.count())

print("Records after cleaning:", cleaned_trips.count())

print("Records after zone mapping:", final_trips.count())

print("\nTop 5 busiest zones:")

busiest_zones.show(5, truncate=False)

print("\nBusiest hours:")

busiest_hours.orderBy(
    F.desc("total_pickups")
).show(5)

print("\nWeekday vs Weekend:")

day_type_analysis.show()

print("=" * 50)
print("PROJECT ANALYSIS COMPLETED")
print("=" * 50)

# %% [markdown]
# ## 9. Predictive Modeling with Spark MLlib
# 
# The descriptive analysis identifies where and when demand is highest. This extension uses supervised regression to predict daily pickup demand for each taxi zone and hour. The target is the number of pickups for one date, zone, and hour.
# 
# Two Spark MLlib models are compared: Linear Regression as a baseline and Random Forest Regression as the main model. A chronological train/validation/test split is used to avoid using future observations to predict earlier ones. The trained models are saved in `models/`, while metrics, predictions, and the comparison plot are saved in `results/model-results/`.
# 
# This is an exploratory model based on two months of taxi data. It does not include weather, traffic, events, or taxi availability, so it should not be treated as a production forecasting system.

# %%
import os
import matplotlib.pyplot as plt
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.ml.regression import LinearRegression, RandomForestRegressor
import seaborn as sns
from pyspark.sql import functions as F

# %%
ML_MODELS_PATH = os.path.join(PROJECT_PATH, "models")
ML_RESULTS_PATH = os.path.join(RESULTS_PATH, "model-results")
os.makedirs(ML_MODELS_PATH, exist_ok=True)
os.makedirs(ML_RESULTS_PATH, exist_ok=True)

# %% [markdown]
# ### 9.1 Dataset splitting

# %%
spark.conf.set("spark.sql.shuffle.partitions", "64")

# Build a complete date-zone-hour table so zero-pickup combinations are included.
calendar = final_trips.select("pickup_date", "day_of_week", "day_type").distinct()
zone_dimension = final_trips.select("PULocationID", "borough", "zone").distinct()
hours = spark.range(24).select(F.col("id").cast("int").alias("pickup_hour"))

observed = (final_trips.groupBy(
    "pickup_date", "PULocationID", "borough", "zone", "pickup_hour"
).agg(F.count("*").cast("double").alias("pickup_count")))

model_data = (calendar.crossJoin(zone_dimension).crossJoin(hours)
    .join(observed, ["pickup_date", "PULocationID", "borough", "zone", "pickup_hour"], "left")
    .withColumn("pickup_count", F.coalesce(F.col("pickup_count"), F.lit(0.0)))
    .withColumn("month", F.month("pickup_date").cast("double"))
    .withColumn("day_of_month", F.dayofmonth("pickup_date").cast("double"))
    .withColumn("day_of_week_num", F.col("day_of_week").cast("double"))
    .withColumn("hour_sin", F.sin(2 * F.pi() * F.col("pickup_hour") / 24.0))
    .withColumn("hour_cos", F.cos(2 * F.pi() * F.col("pickup_hour") / 24.0))
    .withColumn("pickup_hour_str", F.col("pickup_hour").cast("string"))
    .withColumn("day_of_week_str", F.col("day_of_week").cast("string"))
    .cache())

print("Model data rows:", model_data.count())

# %%
# Chronological split: August for training, early September for validation,
# and late September for testing.
train = model_data.filter(F.col("pickup_date") <= F.lit("2026-08-31")).cache()
validation = model_data.filter(
    (F.col("pickup_date") >= F.lit("2026-09-01"))
    & (F.col("pickup_date") <= F.lit("2026-09-14"))
).cache()
test = model_data.filter(F.col("pickup_date") >= F.lit("2026-09-15")).cache()

# Materialize the cached splits once.
print("Training rows:", train.count())
print("Validation rows:", validation.count())
print("Test rows:", test.count())

categorical_columns = ["borough", "zone", "day_type", "pickup_hour_str", "day_of_week_str"]
indexed_columns = [f"{c}_index" for c in categorical_columns]
encoded_columns = [f"{c}_encoded" for c in categorical_columns]
indexers = [StringIndexer(inputCol=c, outputCol=f"{c}_index", handleInvalid="keep") for c in categorical_columns]
encoder = OneHotEncoder(inputCols=indexed_columns, outputCols=encoded_columns)
assembler = VectorAssembler(
    inputCols=encoded_columns + ["month", "day_of_month", "day_of_week_num", "hour_sin", "hour_cos"],
    outputCol="features"
)

rmse = RegressionEvaluator(labelCol="pickup_count", predictionCol="prediction", metricName="rmse")
mae = RegressionEvaluator(labelCol="pickup_count", predictionCol="prediction", metricName="mae")
r2 = RegressionEvaluator(labelCol="pickup_count", predictionCol="prediction", metricName="r2")

# %% [markdown]
# ### 9.2 Model training

# %%
def make_pipeline(regressor):
    return Pipeline(stages=indexers + [encoder, assembler, regressor])

model_pipelines = {
    "LinearRegression": make_pipeline(
        LinearRegression(
            featuresCol="features", labelCol="pickup_count", predictionCol="prediction",
            maxIter=50, regParam=0.1
        )
    ),
    "RandomForestRegressor": make_pipeline(
        RandomForestRegressor(
            featuresCol="features", labelCol="pickup_count", predictionCol="prediction",
            numTrees=20, maxDepth=8, seed=42
        )
    ),
}

# %%
validation_metrics = []
test_metrics = []
test_predictions = {}

for name, pipeline in model_pipelines.items():
    print(f"Training {name}...")
    fitted = pipeline.fit(train)
    fitted.write().overwrite().save(os.path.join(ML_MODELS_PATH, name))

    validation_predictions = fitted.transform(validation).cache()
    test_predictions[name] = fitted.transform(test).cache()

    validation_metrics.append({
        "model": name, "split": "validation",
        "RMSE": rmse.evaluate(validation_predictions),
        "MAE": mae.evaluate(validation_predictions),
        "R2": r2.evaluate(validation_predictions)
    })
    test_metrics.append({
        "model": name, "split": "test",
        "RMSE": rmse.evaluate(test_predictions[name]),
        "MAE": mae.evaluate(test_predictions[name]),
        "R2": r2.evaluate(test_predictions[name])
    })
    validation_predictions.unpersist()

ml_metrics = pd.DataFrame(validation_metrics + test_metrics)
ml_metrics.to_csv(os.path.join(ML_RESULTS_PATH, "model_metrics.csv"), index=False)
best_model_name = min(validation_metrics, key=lambda row: row["RMSE"])["model"]

hourly_predictions = (test_predictions[best_model_name].groupBy("pickup_hour")
    .agg(
        F.avg("pickup_count").alias("actual_avg_pickups"),
        F.avg("prediction").alias("predicted_avg_pickups")
    )
    .orderBy("pickup_hour"))
hourly_pd = hourly_predictions.toPandas()
hourly_pd.to_csv(
    os.path.join(ML_RESULTS_PATH, "best_model_hourly_predictions.csv"), index=False
)

# %% [markdown]
# ### 9.3 Metrics evaluation plots

# %%
plt.figure(figsize=(12, 6))
plt.plot(hourly_pd["pickup_hour"], hourly_pd["actual_avg_pickups"], marker="o", label="Actual")
plt.plot(hourly_pd["pickup_hour"], hourly_pd["predicted_avg_pickups"], marker="o", label="Predicted")
plt.title(f"Actual vs Predicted Average Pickups by Hour ({best_model_name})")
plt.xlabel("Hour of Day")
plt.ylabel("Average Pickups per Zone-Day")
plt.xticks(range(24))
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(ML_RESULTS_PATH, "actual_vs_predicted_by_hour.png"), dpi=200)
plt.show()

# %%
metrics_plot = ml_metrics.melt(
    id_vars=["model", "split"],
    value_vars=["RMSE", "MAE", "R2"],
    var_name="metric",
    value_name="value"
)

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, metric in zip(axes, ["RMSE", "MAE", "R2"]):
    subset = metrics_plot[metrics_plot["metric"] == metric]
    sns.barplot(
        data=subset,
        x="model",
        y="value",
        hue="split",
        hue_order=["validation", "test"],
        ax=ax
    )
    ax.set_title(f"{metric} comparison")
    ax.set_xlabel("")
    ax.set_ylabel(metric)
    ax.tick_params(axis="x", rotation=20)
    ax.legend(title="Split")

fig.suptitle("Linear Regression vs Random Forest Regression")
plt.tight_layout()
plt.savefig(
    os.path.join(ML_RESULTS_PATH, "model_metrics_comparison.png"),
    dpi=200
)
plt.show()

# %%
plot_df = (test_predictions[best_model_name]
           .select("pickup_count", "prediction")
           .orderBy(F.rand(seed=42))
           .limit(10000)
           .toPandas())
plot_df["residual"] = plot_df["pickup_count"] - plot_df["prediction"]

# 2. Actual versus predicted pickup counts.
plt.figure(figsize=(8, 7))
sns.scatterplot(
    data=plot_df,
    x="pickup_count",
    y="prediction",
    alpha=0.25,
    s=18
)
axis_min = min(plot_df["pickup_count"].min(), plot_df["prediction"].min())
axis_max = max(plot_df["pickup_count"].max(), plot_df["prediction"].max())
plt.plot([axis_min, axis_max], [axis_min, axis_max], "r--", label="Perfect prediction")
plt.title(f"Actual vs Predicted Pickup Counts ({best_model_name})")
plt.xlabel("Actual pickups")
plt.ylabel("Predicted pickups")
plt.legend()
plt.tight_layout()
plt.savefig(
    os.path.join(ML_RESULTS_PATH, "actual_vs_predicted_scatter.png"),
    dpi=200
)
plt.show()

# %%
plt.figure(figsize=(8, 5))
sns.histplot(plot_df["residual"], bins=40, kde=True)
plt.axvline(0, color="red", linestyle="--", label="Zero error")
plt.title(f"Residual Distribution ({best_model_name})")
plt.xlabel("Actual - predicted pickups")
plt.ylabel("Count")
plt.legend()
plt.tight_layout()
plt.savefig(
    os.path.join(ML_RESULTS_PATH, "prediction_error_diagnostics.png"),
    dpi=200
)
plt.show()


# %%
train.unpersist()
validation.unpersist()
test.unpersist()
model_data.unpersist()

# %%
print("Best model by validation RMSE:", best_model_name)
print()
print(ml_metrics.to_string(index=False))

# %% [markdown]
# ### 9.4 Manual prediction test

# %%
from pyspark.ml import PipelineModel
from pyspark.sql import functions as F

# Load the selected trained model
loaded_model = PipelineModel.load(
    os.path.join(ML_MODELS_PATH, best_model_name)
)

# Example: predict demand at JFK Airport at 18:00 on 20 September 2026
manual_input = spark.createDataFrame(
    [
        ("2026-09-20", 132, "Queens", "JFK Airport", 18)
    ],
    ["pickup_date", "PULocationID", "borough", "zone", "pickup_hour"]
)

manual_input = (
    manual_input
    .withColumn("pickup_date", F.to_date("pickup_date"))
    .withColumn("day_of_week", F.dayofweek("pickup_date"))
    .withColumn(
        "day_type",
        F.when(F.col("day_of_week").isin(1, 7), "Weekend")
         .otherwise("Weekday")
    )
    .withColumn("month", F.month("pickup_date").cast("double"))
    .withColumn("day_of_month", F.dayofmonth("pickup_date").cast("double"))
    .withColumn("day_of_week_num", F.col("day_of_week").cast("double"))
    .withColumn(
        "hour_sin",
        F.sin(2 * F.pi() * F.col("pickup_hour") / 24.0)
    )
    .withColumn(
        "hour_cos",
        F.cos(2 * F.pi() * F.col("pickup_hour") / 24.0)
    )
    .withColumn("pickup_hour_str", F.col("pickup_hour").cast("string"))
    .withColumn("day_of_week_str", F.col("day_of_week").cast("string"))
)

manual_prediction = loaded_model.transform(manual_input)

manual_prediction.select(
    "pickup_date",
    "zone",
    "pickup_hour",
    F.round("prediction", 0).cast("int").alias("predicted_pickups")
).show()

row = manual_prediction.select(
    "pickup_date",
    "zone",
    "pickup_hour",
    F.round("prediction", 0)
     .cast("int")
     .alias("predicted_pickups")
).first()

print(
    f"Predicted pickups at {row['zone']} on "
    f"{row['pickup_date']} at {row['pickup_hour']}:00: "
    f"{row['predicted_pickups']}"
)

# %% [markdown]
# ## 10. Conclusion and limitations
# **Conclusion**
# - Between 1 August and 30 September 2026 there were 7,212,725 yellow-taxi pickups in the analysis: 5,074,248 on weekdays and 2,138,477 on weekends.
# - Per day, demand is almost the same on weekdays and weekends (about 118,000 pickups per day), so weekdays are not "busier" overall. What changes is **where and when**.
# - Busiest zones overall: JFK Airport, Upper East Side South, Midtown Center. Weekdays favour business and residential zones and a morning rush; weekends favour nightlife zones (for example East Village) and late-night hours.
# - Overall demand peaks at 18:00.
# - The maps show the same picture geographically: demand is concentrated in Manhattan and at JFK and LaGuardia, weekday-heavy zones are in Midtown and the Upper East Side, and weekend-heavy zones are in lower Manhattan (for example the East Village).
# 
# The project also applies Spark MLlib regression to predict the number of yellow-taxi pickups for a particular date, taxi zone, and hour. Linear Regression was used as a baseline and Random Forest Regression as the main model. The models were evaluated using a chronological training, validation, and test split.
# 
# The prediction plots show that the model captures general demand patterns but tends to overpredict low-demand observations and underpredict unusually high-demand observations. Therefore, the model is useful for estimating broad demand patterns, but it should not be treated as a precise production forecasting system.
# 
# **Limitations**
# - Labor Day (Monday 7 September 2026) is counted as a weekday although it behaves like a holiday; holidays are not treated separately.
# - Only two summer months are analysed, so seasonal patterns (winter, school terms) are not covered.
# - Only yellow taxis are included. Green taxis and app-based for-hire vehicles (Uber, Lyft) are not, so this is not total taxi/ride demand.
# - With only two columns, duplicate trips cannot be identified reliably (see Section 4).
# - The predictive model uses only two months of historical data.
# - The model does not include weather, traffic conditions, public events, taxi availability, fares, or holidays as features.
# - The model predicts pickup demand, not road traffic, travel time, fares, or total transportation demand.
# - The residual analysis shows that the model has difficulty predicting unusually high-demand zone-hour combinations.
# - The prediction results should be interpreted as exploratory estimates rather than operational forecasts.
# 
# 

# %% [markdown]
# ## 11. Reproducibility
# 1. Download the two yellow taxi files, the taxi zone lookup (CSV) and the taxi zone shapefile (ZIP) from the TLC page in Section 1 into the Drive folder `BigData_Final_Project/dataset`.
# 2. Open this notebook in Google Colab, then use **Runtime -> Run all**. The folders `processed`, `results`, `models`, and `results/model-results` are created automatically.
# 3. Software versions used (printed by the cell below).

# %%
import sys
import matplotlib
import pyarrow
import pyspark

print("Python       :", sys.version.split()[0])
print("PySpark      :", pyspark.__version__)
print("Spark        :", spark.version)
print("Spark MLlib  :", spark.version)
print("pandas       :", pd.__version__)
print("numpy        :", np.__version__)
print("matplotlib   :", matplotlib.__version__)
print("seaborn      :", sns.__version__)
print("geopandas    :", gpd.__version__)
print("pyarrow      :", pyarrow.__version__)

# %% [markdown]
# ## 12. Course Learning Outcomes (CLO) Coverage
# 
# ### CLO 1: Understanding Big Data
# 
# The analysis uses 7,212,760 raw NYC yellow-taxi trip records, reduced to 7,212,725 records after cleaning, from August and September 2026. The dataset is stored in Parquet, a columnar format, and processed with Apache Spark.
# 
# Although the dataset is a manageable sample of the larger TLC archive, it demonstrates important Big Data characteristics: high **volume**, structured records with many attributes (**variety**), and a heavy aggregation workload that can be distributed across Spark partitions. The data is processed in batch form; **velocity** would become important if the trips were received as a live stream.
# 
# Data cleaning, filtering, joining, grouping, aggregation, visualization, and predictive modeling are used to extract useful information from the data (Sections 3–9).
# 
# ### CLO 2: Spark, MapReduce and Big Data Processing Frameworks
# 
# The computing environment is a Google Colab virtual machine. PySpark is installed, Google Drive is mounted for data access, and Spark is started in local mode. The software versions are listed in Section 11.
# 
# Spark DataFrames are used for the main data transformations and aggregations. An RDD cross-check in Section 5.1 repeats the zone-and-hour calculation using `map()` and `reduceByKey()`. This follows the MapReduce model by transforming records into key-value pairs, grouping values by key, and reducing them into totals. The RDD results are compared with the DataFrame results.
# 
# Spark MLlib is also used for predictive modeling in Section 9. Linear Regression and Random Forest Regression are trained and evaluated using a chronological train/validation/test split.
# 
# The study processes historical data in batches, so Storm was not required because real-time stream processing was outside the scope of this project. A multi-node Hadoop cluster was also unnecessary because the dataset could be processed in Spark local mode. The same workflow could be adapted for a Hadoop or cloud-based Spark cluster if the data volume increased.
# 
# ### CLO 3: Organizing Big Data and Creating Business Insight
# 
# Raw taxi trips are organized by pickup date, hour, day type, borough, taxi zone, and location ID. The trip data is joined with the official NYC taxi-zone lookup table so that numerical location IDs can be interpreted using borough and zone names (Sections 4–5).
# 
# The main findings from the descriptive analysis are:
# 
# - **Overall demand per day is almost the same** on weekdays and weekends, at approximately 118,000 pickups per day.
# - The busiest zones are **JFK Airport, Upper East Side South, and Midtown Center**.
# - Midtown and the Upper East Side have stronger weekday demand, while the **East Village has approximately twice as many pickups on a weekend day** as on a weekday, with about 5,084 versus 2,505 pickups per day.
# - Overall demand reaches its highest point at **18:00**.
# - Late-night demand between 00:00 and 03:00 is substantially higher on weekends.
# 
# These findings could help taxi operators or city planners identify when additional vehicles may be needed, such as near business areas during weekday demand periods and near nightlife areas during weekend nights. These suggestions are based on two months of historical data and are not tested operational recommendations.
# 
# The predictive analysis extends the business value of the project by estimating the expected number of yellow-taxi pickups for a selected zone, date, and hour. Such estimates could help identify periods of potentially high demand, although they should be combined with additional information before being used for operational decisions.
# 
# ### CLO 4: Real-World Applications of Big Data
# 
# Real NYC taxi data is used to investigate a practical transportation problem: where and when taxi demand is highest. This type of analysis is relevant to taxi companies, ride-hailing services, urban mobility researchers, and city transportation planners.
# 
# The charts, heatmaps, maps, actual-versus-predicted plots, metric comparisons, and residual analysis in Sections 6 and 9 make the findings easier to understand for non-technical decision makers. The results demonstrate how Big Data can support transportation planning and demand analysis in a real urban environment.
# 
# ### CLO 5: Following Big Data Development Trends
# 
# Modern Big Data technologies used in this work include Apache Spark, PySpark, Spark MLlib, Parquet, Google Colab, and Google Drive. Parquet provides efficient columnar storage, while Spark supports scalable data processing through DataFrames and RDDs. Spark MLlib extends the workflow from descriptive analysis to predictive analytics.
# 
# Linear Regression is used as a baseline model, while Random Forest Regression is used as the main predictive model. Both models are evaluated using a chronological train/validation/test split and the RMSE, MAE, and R² metrics. The model outputs and evaluation plots are saved for further analysis.
# 
# The current workflow uses historical batch data. Future improvements could include real-time processing with Spark Streaming, distributed cloud clusters, additional machine-learning models, weather information, traffic conditions, public events, holiday indicators, and taxi availability data. These possible extensions demonstrate the importance of continuing to follow developments in distributed computing, cloud analytics, streaming systems, and predictive modeling.

# %% [markdown]
# ## 13. References
# - NYC Taxi & Limousine Commission, *TLC Trip Record Data* (trip files, taxi zone lookup table and taxi zone shapefile): https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
# - NYC Taxi & Limousine Commission, *Data Dictionary - Yellow Taxi Trip Records*: https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_yellow.pdf
# - Apache Spark documentation (PySpark and Spark SQL): https://spark.apache.org/docs/latest/
# - Course lecture slides: Ch3 Spark, Ch4 ML with Spark MLlib (Spark DataFrame), Ch8 Spark Streaming, Ch9 Visualization.


