"""Real-World Dataset Analysis: NYC Taxi Trips (March 2019 sample)
=================================================================
Imports a real dataset, checks its quality, handles missing values and duplicates,
removes impossible records, engineers new columns, then filters / sorts / groups /
aggregates to answer questions about fares, speed and tipping. Draws eight charts
and writes a plain-text summary.

Run (VS Code / terminal):  python analysis.py
Run (Google Colab):        upload taxis.csv, then  !python analysis.py
Options:                   --data taxis.csv  --out output  --show
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SOURCE_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/taxis.csv"
CAT_COLS = ["payment", "pickup_zone", "dropoff_zone", "pickup_borough", "dropoff_borough"]
TIME_ORDER = ["Night (0-5)", "Morning (6-11)", "Afternoon (12-16)", "Evening (17-20)", "Late evening (21-23)"]
LEN_ORDER = ["Short (<1 mi)", "Medium (1-3 mi)", "Long (3-6 mi)", "Very long (6+ mi)"]
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MAX_SPEED_MPH = 80          # faster than this is treated as a recording error
PURPLE, ORANGE = "#7451c4", "#ee8a3b"


# ---------- 1. import ----------
def load_data(path):
    p = Path(path)
    if p.exists():
        df = pd.read_csv(p)
    else:                                   # first run without the file: download it once
        print(f"{path} not found, downloading from {SOURCE_URL}")
        df = pd.read_csv(SOURCE_URL)
        df.to_csv(p, index=False)
    df["pickup"] = pd.to_datetime(df["pickup"])
    df["dropoff"] = pd.to_datetime(df["dropoff"])
    return df


def missing_report(df):
    n = df.isna().sum()
    rep = pd.DataFrame({"missing": n, "percent": (n / len(df) * 100).round(2)})
    return rep[rep["missing"] > 0].sort_values("missing", ascending=False)


# ---------- 2. clean ----------
def clean(df):
    """Return the cleaned frame and a log of every change (what, how many rows/cells)."""
    log = []
    df = df.copy()

    dups = int(df.duplicated().sum())
    df = df.drop_duplicates()
    log.append(("Exact duplicate rows removed", dups))

    for col in CAT_COLS:                    # blanks in text columns: keep the trip, label it Unknown
        k = int(df[col].isna().sum())
        df[col] = df[col].fillna("Unknown")
        if k:
            log.append((f"Blank '{col}' set to 'Unknown'", k))

    df["duration_min"] = (df["dropoff"] - df["pickup"]).dt.total_seconds() / 60
    df["speed_mph"] = df["distance"] / (df["duration_min"] / 60)

    rules = [                               # (description, mask of rows to DROP), applied in order
        ("Trips with 0 passengers", df["passengers"] <= 0),
        ("Trips with 0 distance", df["distance"] <= 0),
        ("Trips with zero or negative duration", df["duration_min"] <= 0),
        (f"Trips faster than {MAX_SPEED_MPH} mph", df["speed_mph"] > MAX_SPEED_MPH),
    ]
    for text, mask in rules:                # each rule is counted on the rows still left
        mask = mask.reindex(df.index, fill_value=False)
        k = int(mask.sum())
        df = df[~mask]
        log.append((f"{text} removed", k))
    return df.reset_index(drop=True), log


# ---------- 3. new columns ----------
def add_features(df):
    df = df.copy()
    h = df["pickup"].dt.hour
    df["hour"] = h
    df["weekday"] = pd.Categorical(df["pickup"].dt.day_name(), DAY_ORDER, ordered=True)
    df["time_of_day"] = np.select([h < 6, h < 12, h < 17, h < 21], TIME_ORDER[:4], default=TIME_ORDER[4])
    df["trip_length"] = pd.cut(df["distance"], [0, 1, 3, 6, np.inf], labels=LEN_ORDER)
    df["fare_per_mile"] = df["fare"] / df["distance"]
    card = df["payment"] == "credit card"   # cash tips are not recorded in this dataset
    df["tip_pct"] = np.where(card, df["tip"] / df["fare"] * 100, np.nan)
    return df


# ---------- 4. group / aggregate ----------
def analyse(df):
    r = {}
    r["by_hour"] = df.groupby("hour").agg(trips=("fare", "size"), avg_fare=("fare", "mean"), avg_speed=("speed_mph", "mean"))
    r["by_weekday"] = df.groupby("weekday", observed=True).agg(trips=("fare", "size"), avg_fare=("fare", "mean"))
    known = df[df["pickup_zone"] != "Unknown"]
    r["top_zones"] = (known.groupby("pickup_zone").agg(trips=("fare", "size"), avg_fare=("fare", "mean"), avg_distance=("distance", "mean"))
                      .sort_values("trips", ascending=False).head(10))
    r["by_borough"] = (df[df["pickup_borough"] != "Unknown"].groupby("pickup_borough")
                       .agg(trips=("fare", "size"), avg_fare=("fare", "mean"), avg_distance=("distance", "mean"))
                       .sort_values("trips", ascending=False))
    r["by_color"] = df.groupby("color").agg(trips=("fare", "size"), avg_fare=("fare", "mean"), avg_distance=("distance", "mean"))
    card = df[df["payment"] == "credit card"]
    r["tip_by_time"] = card.groupby("time_of_day")["tip_pct"].mean().reindex(TIME_ORDER)
    r["tip_by_length"] = card.groupby("trip_length", observed=True)["tip_pct"].mean()
    r["payment_share"] = df["payment"].value_counts(normalize=True).mul(100)
    r["corr"] = df[["distance", "duration_min", "fare", "tip", "tolls", "total", "passengers"]].corr()
    return r


# ---------- 5. charts ----------
def _finish(fig, path, show):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def make_charts(df, r, out, show):
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})

    h = r["by_hour"]                                                     # 1 trips by hour
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(h.index, h["trips"], color=[ORANGE if t == h["trips"].max() else PURPLE for t in h["trips"]])
    ax.set(title="Taxi trips by pickup hour (busiest hour in orange)", xlabel="Hour of day", ylabel="Trips", xticks=range(0, 24, 2))
    _finish(fig, out / "1_trips_by_hour.png", show)

    fig, ax = plt.subplots(figsize=(8, 4))                               # 2 speed by hour
    ax.plot(h.index, h["avg_speed"], color=PURPLE, marker="o")
    slow = h["avg_speed"].idxmin()
    ax.scatter([slow], [h.loc[slow, "avg_speed"]], color=ORANGE, zorder=3, s=70)
    ax.annotate(f"slowest: {slow}:00 ({h.loc[slow, 'avg_speed']:.1f} mph)", (slow, h.loc[slow, "avg_speed"]),
                textcoords="offset points", xytext=(10, 10), color=ORANGE)
    ax.set(title="Average trip speed by hour", xlabel="Hour of day", ylabel="Miles per hour", xticks=range(0, 24, 2))
    _finish(fig, out / "2_speed_by_hour.png", show)

    fig, ax = plt.subplots(figsize=(7, 4.5))                             # 3 distance vs fare
    slope, icpt = np.polyfit(df["distance"], df["fare"], 1)
    ax.scatter(df["distance"], df["fare"], s=8, alpha=.35, color=PURPLE)
    xs = np.linspace(0, df["distance"].max(), 50)
    ax.plot(xs, slope * xs + icpt, color=ORANGE, lw=2)
    ax.set(title=f"Distance vs fare (about ${slope:.2f} per extra mile)", xlabel="Distance (miles)", ylabel="Fare ($)")
    _finish(fig, out / "3_distance_vs_fare.png", show)

    z = r["top_zones"].iloc[::-1]                                        # 4 top pickup zones
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.barh(z.index, z["trips"], color=PURPLE)
    ax.bar_label(bars, padding=3)
    ax.set(title="Top 10 pickup zones", xlabel="Trips")
    _finish(fig, out / "4_top_pickup_zones.png", show)

    t = r["tip_by_time"]                                                 # 5 tip % by time of day
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(range(len(t)), t.values, color=[ORANGE if v == t.max() else PURPLE for v in t.values])
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set_xticks(range(len(t)), [s.replace(" (", "\n(") for s in t.index])
    ax.set(title="Average tip by time of day (card payments only)", ylabel="Tip as % of fare")
    _finish(fig, out / "5_tip_by_time_of_day.png", show)

    w = r["by_weekday"]                                                  # 6 weekday trips
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar([d[:3] for d in w.index.astype(str)], w["trips"], color=PURPLE)
    ax.bar_label(bars, padding=3)
    ax.set(title="Trips by day of the week", ylabel="Trips")
    _finish(fig, out / "6_trips_by_weekday.png", show)

    fig, ax = plt.subplots(figsize=(7.5, 6))                             # 7 correlation heatmap
    c = r["corr"]
    im = ax.imshow(c, cmap="Purples", vmin=0, vmax=1)
    ax.set_xticks(range(len(c)), c.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(c)), c.columns)
    for i in range(len(c)):
        for j in range(len(c)):
            ax.text(j, i, f"{c.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if c.iloc[i, j] > .6 else "black")
    ax.spines[:].set_visible(False)
    ax.set_title("How the numeric columns move together")
    fig.colorbar(im, ax=ax, shrink=.8)
    _finish(fig, out / "7_correlation_heatmap.png", show)

    cap = df["fare"].quantile(.99)                                       # 8 fare distribution
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(df.loc[df["fare"] <= cap, "fare"], bins=30, color=PURPLE, edgecolor="white")
    ax.axvline(df["fare"].median(), color=ORANGE, ls="--", label=f"Median ${df['fare'].median():.2f}")
    ax.set(title=f"Fare distribution (fares above ${cap:.0f} hidden for readability)", xlabel="Fare ($)", ylabel="Trips")
    ax.legend(frameon=False)
    _finish(fig, out / "8_fare_distribution.png", show)


# ---------- 6. written summary ----------
def build_summary(raw_shape, missing, log, df, r):
    L = []
    add = L.append
    h, c = r["by_hour"], r["corr"]
    z = r["top_zones"]
    card_n = int((df["payment"] == "credit card").sum())
    add("NYC TAXI TRIPS: DATA ANALYSIS SUMMARY")
    add("=" * 62)
    add(f"Data: {raw_shape[0]} trips, {raw_shape[1]} columns; pickups from {df['pickup'].min():%d %b %Y} to {df['pickup'].max():%d %b %Y}")
    add("")
    add("DATA CLEANING LOG")
    for text, k in log:
        add(f"  - {text}: {k}")
    add(f"  Rows kept for analysis: {len(df)} of {raw_shape[0]} ({len(df) / raw_shape[0] * 100:.1f}%)")
    add("")
    add("KEY NUMBERS")
    add(f"  Average fare ${df['fare'].mean():.2f} (median ${df['fare'].median():.2f}); average distance {df['distance'].mean():.2f} mi; "
        f"average duration {df['duration_min'].mean():.1f} min")
    add(f"  Payment: credit card {r['payment_share'].get('credit card', 0):.1f}%, cash {r['payment_share'].get('cash', 0):.1f}%, "
        f"unknown {r['payment_share'].get('Unknown', 0):.1f}%")
    add(f"  Yellow vs green cabs: " + "; ".join(f"{k} {int(v.trips)} trips, avg fare ${v.avg_fare:.2f}" for k, v in r["by_color"].iterrows()))
    add("")
    add("PATTERNS")
    add(f"  Busiest hour: {h['trips'].idxmax()}:00 ({int(h['trips'].max())} trips); quietest: {h['trips'].idxmin()}:00 ({int(h['trips'].min())} trips)")
    add(f"  Slowest hour: {h['avg_speed'].idxmin()}:00 ({h['avg_speed'].min():.1f} mph); fastest: {h['avg_speed'].idxmax()}:00 ({h['avg_speed'].max():.1f} mph)")
    add(f"  Busiest weekday: {r['by_weekday']['trips'].idxmax()}; quietest: {r['by_weekday']['trips'].idxmin()}")
    add(f"  Top pickup zone: {z.index[0]} ({int(z['trips'].iloc[0])} trips); top 10 zones cover {z['trips'].sum() / len(df) * 100:.1f}% of all trips")
    b = r["by_borough"]
    add("  Pickups by borough: " + ", ".join(f"{k} {int(v.trips)} (avg fare ${v.avg_fare:.2f})" for k, v in b.iterrows()))
    add("")
    add("RELATIONSHIPS")
    add(f"  distance vs fare r = {c.loc['distance', 'fare']:.2f};  duration vs fare r = {c.loc['duration_min', 'fare']:.2f};  fare vs tip r = {c.loc['fare', 'tip']:.2f}")
    t = r["tip_by_time"]
    add(f"  Tipping (credit-card trips only, n = {card_n}): average tip {df['tip_pct'].mean():.1f}% of fare; "
        f"highest in '{t.idxmax()}' ({t.max():.1f}%), lowest in '{t.idxmin()}' ({t.min():.1f}%)")
    add("  Tip by trip length: " + ", ".join(f"{k} {v:.1f}%" for k, v in r["tip_by_length"].items()))
    add("")
    add("LIMITATIONS")
    add("  - Cash tips are recorded as $0 in this data, so tip analysis uses credit-card trips only.")
    add("  - The file is a sample of 6,433 trips from one month, so patterns may not hold for the whole city or year.")
    add("  - Relationships found here are correlations, not proof of cause.")
    add("")
    add("TOP 10 PICKUP ZONES")
    add(z.round(2).to_string())
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description="NYC taxi real-world dataset analysis")
    ap.add_argument("--data", default="taxis.csv")
    ap.add_argument("--out", default="output")
    ap.add_argument("--show", action="store_true", help="also display the charts")
    args = ap.parse_args()

    raw = load_data(args.data)
    print(f"Loaded {args.data}: {raw.shape[0]} rows, {raw.shape[1]} columns\n")
    print(raw.dtypes.to_string(), "\n")
    missing = missing_report(raw)
    print("Missing values:\n" + (missing.to_string() if len(missing) else "none"), "\n")

    df, log = clean(raw)
    df = add_features(df)
    res = analyse(df)

    out = Path(args.out)
    make_charts(df, res, out, args.show)
    df.to_csv(out / "taxis_cleaned.csv", index=False)
    summary = build_summary(raw.shape, missing, log, df, res)
    (out / "summary.txt").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"\nSaved 8 charts, taxis_cleaned.csv and summary.txt in '{out}/'")


if __name__ == "__main__":
    main()
