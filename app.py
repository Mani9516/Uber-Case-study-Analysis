from pathlib import Path

import pandas as pd
from flask import Flask, render_template, request, send_from_directory

app = Flask(__name__)
DATA_PATH = Path(__file__).parent / "Uber Request Data.csv"


def load_and_prepare_data() -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(DATA_PATH, na_values=["NA", ""])
    initial_rows = len(df)

    df["Request timestamp"] = pd.to_datetime(
        df["Request timestamp"], format="mixed", dayfirst=True, errors="coerce"
    )
    df["Drop timestamp"] = pd.to_datetime(
        df["Drop timestamp"], format="mixed", dayfirst=True, errors="coerce"
    )

    df["Pickup point"] = df["Pickup point"].fillna("Unknown").str.strip()
    df["Status"] = df["Status"].fillna("Unknown").str.strip()

    df["RequestHour"] = df["Request timestamp"].dt.hour
    df["RequestDate"] = df["Request timestamp"].dt.date
    df["Weekday"] = df["Request timestamp"].dt.day_name()

    def bucket_hour(hour: float) -> str:
        if pd.isna(hour):
            return "Unknown"
        hour = int(hour)
        if hour <= 4:
            return "Dawn"
        if hour <= 9:
            return "Early Morning"
        if hour <= 16:
            return "Noon"
        if hour <= 21:
            return "Late Evening"
        return "Night"

    df["TimeSlot"] = df["RequestHour"].apply(bucket_hour)
    df["Cab Availability"] = df["Status"].apply(
        lambda x: "Available" if x == "Trip Completed" else "Not Available"
    )

    df["Route"] = df["Pickup point"].apply(
        lambda x: "Airport to City" if x == "Airport" else "City to Airport"
    )
    df["Demand"] = 1
    df["Supply"] = df["Status"].apply(lambda x: 1 if x == "Trip Completed" else 0)
    df["Gap"] = df["Demand"] - df["Supply"]
    df["Cancelled"] = df["Status"].eq("Cancelled")
    df["NoCars"] = df["Status"].eq("No Cars Available")

    quality = {
        "rows_before_cleaning": initial_rows,
        "rows_after_cleaning": len(df),
        "missing_request_ts": int(df["Request timestamp"].isna().sum()),
        "missing_drop_ts": int(df["Drop timestamp"].isna().sum()),
        "missing_driver_id": int(df["Driver id"].isna().sum()),
    }
    return df, quality


def compute_insights(df: pd.DataFrame) -> dict:
    demand_supply = (
        df.groupby("TimeSlot")
        .agg(demand=("Demand", "sum"), supply=("Supply", "sum"), gap=("Gap", "sum"))
        .sort_values("gap", ascending=False)
    )
    worst_slot = demand_supply.index[0] if not demand_supply.empty else "N/A"
    worst_slot_gap = int(demand_supply.iloc[0]["gap"]) if not demand_supply.empty else 0

    route_gap = (
        df.groupby("Route")
        .agg(demand=("Demand", "sum"), supply=("Supply", "sum"), gap=("Gap", "sum"))
        .sort_values("gap", ascending=False)
    )
    worst_route = route_gap.index[0] if not route_gap.empty else "N/A"
    worst_route_gap = int(route_gap.iloc[0]["gap"]) if not route_gap.empty else 0

    return {
        "total_requests": int(df["Demand"].sum()),
        "completed_requests": int(df["Supply"].sum()),
        "cancelled_requests": int(df["Cancelled"].sum()),
        "no_cars_requests": int(df["NoCars"].sum()),
        "total_gap": int(df["Gap"].sum()),
        "worst_slot": worst_slot,
        "worst_slot_gap": worst_slot_gap,
        "worst_route": worst_route,
        "worst_route_gap": worst_route_gap,
    }


@app.get("/favicon.ico")
def favicon():
    return send_from_directory(app.static_folder, "favicon.png", mimetype="image/png")


@app.get("/")
def index():
    df, quality = load_and_prepare_data()
    insights = compute_insights(df)
    records = (
        df[
            [
                "Request id",
                "Pickup point",
                "Driver id",
                "Status",
                "RequestHour",
                "TimeSlot",
                "Cab Availability",
                "Route",
                "Demand",
                "Supply",
                "Gap",
                "Weekday",
            ]
        ]
        .fillna("Unknown")
        .to_dict(orient="records")
    )

    unique_pickups = sorted(df["Pickup point"].dropna().unique().tolist())
    unique_status = sorted(df["Status"].dropna().unique().tolist())
    unique_slots = ["Dawn", "Early Morning", "Noon", "Late Evening", "Night", "Unknown"]
    unique_weekdays = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
        "Unknown",
    ]

    recommendations = [
        "Increase driver incentives during worst-gap time slots.",
        "Use dynamic rebalancing to move idle cabs toward high-demand pickup points.",
        "Apply stronger cancellation penalties and offer acceptance bonuses.",
        "Run pre-scheduled airport shifts for evening and early-morning peaks.",
    ]

    return render_template(
        "index.html",
        quality=quality,
        insights=insights,
        records=records,
        unique_pickups=unique_pickups,
        unique_status=unique_status,
        unique_slots=unique_slots,
        unique_weekdays=unique_weekdays,
        recommendations=recommendations,
    )


if __name__ == "__main__":
    app.run(debug=True)
