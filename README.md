# Real-World Dataset Analysis: NYC Taxi Trips

A Python project that analyses a **real-world dataset**, 6,433 New York City taxi trips (Feb 28 to Mar 31, 2019), using **Pandas**, **NumPy** and **Matplotlib**.
It imports the data, checks its quality, handles missing values and duplicates, removes impossible records, builds new columns, then filters, sorts, groups and aggregates to answer questions about fares, speed and tipping.

## Dataset
- File: `taxis.csv` (14 columns: pickup/dropoff time, passengers, distance, fare, tip, tolls, total, cab colour, payment type, pickup/dropoff zone and borough).
- Source: the sample taxi dataset from the [seaborn-data](https://github.com/mwaskom/seaborn-data) repository, based on NYC Taxi & Limousine Commission trip records. If `taxis.csv` is missing, the script downloads it once.

## What the code does
1. **Import and inspect:** shape, data types, missing values per column.
2. **Clean:** checks for duplicates; labels blank text values as `Unknown` (the trip itself is still valid); removes trips with 0 passengers, 0 distance, zero or negative duration, or speeds above 80 mph. Every change is written to a cleaning log.
3. **New columns:** hour, weekday, time of day, trip-length band, trip duration, speed, fare per mile, tip percentage.
4. **Group and aggregate:** by hour, weekday, pickup zone, borough, cab colour, time of day and trip length.
5. **Relationships:** correlation between distance, duration, fare, tip, tolls and total.
6. **Eight charts** and a written **summary** in `output/`.

## Project structure
```
analysis.py          main program
taxis.csv            dataset
requirements.txt
output/
  1_trips_by_hour.png ... 8_fare_distribution.png
  taxis_cleaned.csv  cleaned data with the new columns
  summary.txt        cleaning log, key numbers, patterns, limitations
```

## How to run
**VS Code / terminal**
```bash
pip install -r requirements.txt
python analysis.py
```
**Google Colab:** upload `analysis.py` and `taxis.csv`, then run `!python analysis.py --show`.

## Findings
- **Cleaning:** 6,277 of 6,433 trips kept (97.6%). No duplicate rows; 156 impossible records removed; blank payment and zone values labelled `Unknown`.
- **Rush hour slows traffic:** average speed is about 10 mph from 8 am to 6 pm and peaks at 19 mph around 5 am. The busiest hour is 6 pm.
- **Fare follows distance:** distance and fare are almost perfectly linked (r = 0.96), roughly $2.81 per extra mile. A flat-fare band of about $52 is visible on the chart, probably airport trips.
- **Queens pickups cost more:** average fare $25.21, against $11.14 in Manhattan, because trips are longer.
- **Tipping:** card trips average a 23.8% tip; short trips are tipped a higher percentage (30%) than very long ones (16%). Tips are highest late in the evening (25.5%).
- **Cash tips are recorded as $0**, so tip analysis uses credit-card trips only.

## Limitations
One month, a sample of the trips, and correlations are not proof of cause. See `output/summary.txt`.

## Tools
Python 3, Pandas, NumPy, Matplotlib.
