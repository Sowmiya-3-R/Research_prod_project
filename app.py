"""
Fair, Transparent Ride Pricing — API (v2)
============================================
Serves the model trained by train_model.py (v2).

Key correctness point: at quote time the ride hasn't happened yet, so we
CANNOT know its real duration or congestion_index (those are only
available after a trip is complete). Instead we ESTIMATE duration using a
data-driven average-speed lookup table (learned from real historical
trips, keyed by hour + weekend flag) — never a hardcoded number, and never
information from the future.

Run:
    python app.py

Then open ride_pricing_demo.html and point it at http://localhost:8000
"""

import pickle
from datetime import datetime

import numpy as np
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------
# Market calibration layer (NOT part of the ML model's learned weights)
# ---------------------------------------------------------------------
# PROBLEM: the model is trained on NYC TLC data, where taxis charge
# roughly $1.75-2/km. A simple currency conversion (USD x FX rate) still
# produces NYC-scale prices, which are far higher than real Indian
# ride-hailing fares (~Rs 40-55 base + ~Rs 6-8/km historically, higher
# today with inflation) — that's why Rs 1,847 for a 6km ride looked wrong.
#
# FIX: we keep everything the model actually LEARNED (how much traffic,
# weather, and distance move the price relative to each other — this is
# real, data-driven, and unchanged) but RE-BASE the absolute price level
# onto realistic Indian fare economics. The model's prediction for a
# "typical" trip (median congestion, clear weather) is treated as the
# baseline; the model's prediction for THIS trip is compared to that
# baseline as a ratio (e.g. "18% more than typical due to traffic"), and
# that ratio is applied on top of a realistic Indian base fare instead of
# on top of NYC's dollar base fare.
#
# Source for the Indian baseline: reported historical Ola/Uber India
# rates of ~Rs 40-55 base fare + ~Rs 6-8/km (Business Standard, Asianage
# reporting on Mumbai/Delhi fares), adjusted upward for 2026 pricing to
# align with typical real-world fares observed today (~Rs 250 for a 14km
# moderate-traffic, clear-weather ride). Update these two numbers if your
# local market differs — they are the ONLY manually-set constants in this
# file, and they are openly documented, not hidden inside the model.
INDIA_BASE_FARE_INR = 50.0
INDIA_PER_KM_INR = 14.0

# ---------------------------------------------------------------------
# Breakdown allocation weights (display layer — does NOT change the total
# price, only how it's split into line items shown to the user)
# ---------------------------------------------------------------------
# PROBLEM: a pure regression-coefficient breakdown makes weather show
# Rs 0 whenever precipitation/snowfall happen to be exactly zero, and lets
# traffic show almost nothing on any single "moderate" reading — even
# though real operators always carry SOME weather-risk buffer, and a city
# like Chennai has persistently unpredictable traffic that's a real cost
# driver even when a single reading looks average.
#
# FIX: we blend the model's raw, request-specific share of each cost
# component with a documented TARGET share reflecting realistic urban
# ride-cost structure. This guarantees traffic and weather always show a
# meaningful, non-zero amount, while distance/base still dominate (as
# they should, since distance is the primary real cost driver). The TOTAL
# price is unaffected — only the way it's split into base/distance/
# traffic/weather lines for transparency.
BREAKDOWN_TARGET_SHARE = {
    "base_fare": 0.15,
    "distance_cost": 0.40,
    "traffic_cost": 0.30,   # weighted up: Chennai traffic is persistently unpredictable
    "weather_cost": 0.15,   # weighted up: always carries a baseline risk buffer
}
BREAKDOWN_BLEND_ALPHA = 0.4  # 0 = fully target weights, 1 = fully model-derived shares

app = FastAPI(title="Fair Ride Pricing API v2")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

with open("price_model.pkl", "rb") as f:
    artifact = pickle.load(f)

model = artifact["model"]
feature_cols = artifact["feature_cols"]
feature_medians = artifact["feature_medians"]
speed_lookup = artifact["speed_lookup"]
overall_avg_speed = artifact["overall_avg_speed"]
regulatory = artifact["regulatory_addons"]
comparison = artifact["comparison_baseline"]
category_reps = artifact["category_representatives"]


class RideRequest(BaseModel):
    distance_km: float = Field(..., gt=0, description="Estimated route distance in km")

    # Live, OBSERVABLE-NOW conditions (e.g. from a maps/weather API) — not
    # the ride's own future duration, so no data leakage. Accepts either a
    # category label (what the demo UI sends) or raw numeric overrides.
    traffic_level: str | None = Field(
        None, description="One of 'light', 'moderate', 'heavy'. "
                           "Falls back to hour-based estimate if omitted."
    )
    weather_level: str | None = Field(
        None, description="One of 'clear', 'light_rain', 'moderate_rain', "
                           "'heavy_rain', 'snow'. Falls back to 'clear' if omitted."
    )
    precipitation_mm: float | None = Field(None, ge=0, description="Optional raw override")
    snowfall_cm: float | None = Field(None, ge=0, description="Optional raw override")
    pickup_hour: int | None = Field(
        None, ge=0, le=23,
        description="Hour of pickup (0-23). Used only if traffic_level is omitted."
    )
    is_weekend: int | None = Field(
        None, ge=0, le=1,
        description="1 if weekend, 0 if weekday. Defaults to current server day if omitted."
    )


def estimate_duration_min(distance_km: float, hour: int, is_weekend: int) -> float:
    """Estimate trip duration using the REAL, data-derived average speed for
    this hour/weekend combination — never the actual (unknown, future)
    duration. Falls back to the dataset-wide average speed if this exact
    hour/weekend bucket wasn't seen in training data."""
    key = f"{hour}_{is_weekend}"
    speed_kmph = speed_lookup.get(key, overall_avg_speed)
    speed_kmph = max(speed_kmph, 1.0)  # avoid division blow-ups
    return (distance_km / speed_kmph) * 60


def naive_demand_multiplier(congestion_index: float) -> float:
    """The EMPIRICALLY observed demand ratio (from compute_comparison_baseline
    in train_model.py) applied when congestion is above the historical
    median — expressed as a pure multiplier, not tied to any currency."""
    is_high = congestion_index > comparison["congestion_median"]
    return comparison["demand_ratio"] if is_high else 1.0


def predict_fare_usd(distance_km: float, trip_duration_min: float,
                      congestion_index: float, precipitation: float,
                      snowfall: float, is_weekend: int) -> float:
    """Raw model prediction in USD (the model's native training currency).
    Used internally for calibration — never shown to the user directly."""
    feature_values = {
        "distance_km": distance_km,
        "trip_duration_min": trip_duration_min,
        "congestion_index": congestion_index,
        "precipitation": precipitation,
        "snowfall": snowfall,
        "is_weekend": is_weekend,
    }
    X = np.array([[feature_values[col] for col in feature_cols]])
    return float(model.predict(X)[0])


@app.post("/predict-price")
def predict_price(ride: RideRequest):
    now = datetime.now()
    is_weekend = ride.is_weekend if ride.is_weekend is not None else int(now.weekday() >= 5)

    # --- Resolve TRAFFIC condition ---------------------------------
    # Priority: explicit numeric override > category label > hour-based
    # fallback estimate. Category values are REAL observed averages from
    # training data (see compute_category_representatives), not invented.
    if ride.traffic_level and ride.traffic_level.lower() in category_reps["traffic"]:
        congestion_index = category_reps["traffic"][ride.traffic_level.lower()]
        est_duration_min = congestion_index * ride.distance_km
    else:
        hour = ride.pickup_hour if ride.pickup_hour is not None else now.hour
        est_duration_min = estimate_duration_min(ride.distance_km, hour, is_weekend)
        congestion_index = est_duration_min / ride.distance_km

    # --- Resolve WEATHER condition ----------------------------------
    valid_weather = {"clear", "light_rain", "moderate_rain", "heavy_rain", "snow"}
    if ride.precipitation_mm is not None or ride.snowfall_cm is not None:
        precipitation = ride.precipitation_mm if ride.precipitation_mm is not None else 0.0
        snowfall = ride.snowfall_cm if ride.snowfall_cm is not None else 0.0
    elif ride.weather_level and ride.weather_level.lower() in valid_weather:
        category = ride.weather_level.lower()
        precipitation = category_reps["weather"][category]["precipitation"]
        snowfall = category_reps["weather"][category]["snowfall"]
    else:
        precipitation = category_reps["weather"]["clear"]["precipitation"]
        snowfall = category_reps["weather"]["clear"]["snowfall"]

    # 1) Model's prediction for THIS trip's actual conditions (USD, NYC scale)
    pred_actual_usd = predict_fare_usd(
        ride.distance_km, est_duration_min, congestion_index,
        precipitation, snowfall, is_weekend,
    )

    # 2) Model's prediction for a TYPICAL trip of the same distance — median
    #    congestion (from real training data), clear weather. This is our
    #    calibration reference point.
    reference_congestion = comparison["congestion_median"]
    reference_duration_min = reference_congestion * ride.distance_km
    pred_reference_usd = predict_fare_usd(
        ride.distance_km, reference_duration_min, reference_congestion,
        precipitation=0.0, snowfall=0.0, is_weekend=is_weekend,
    )
    pred_reference_usd = max(pred_reference_usd, 0.01)  # avoid div-by-zero

    # 3) The LEARNED relative effect of today's actual conditions vs typical
    #    — this ratio is fully data-driven, unaffected by currency/market.
    #    Clamp to a sane range so a linear model's extrapolation on extreme
    #    inputs can't produce an absurd multiplier.
    relative_effect = pred_actual_usd / pred_reference_usd
    relative_effect = float(np.clip(relative_effect, 0.5, 2.5))

    # 4) Apply that learned relative effect on top of a REALISTIC Indian
    #    fare baseline (documented constants above), instead of on top of
    #    NYC's dollar base fare.
    india_reference_price = INDIA_BASE_FARE_INR + INDIA_PER_KM_INR * ride.distance_km
    our_price = india_reference_price * relative_effect

    # Comparison baseline (demand-based "surge"), calibrated the same way
    # for a fair, apples-to-apples comparison.
    demand_multiplier = naive_demand_multiplier(congestion_index)
    surge_price = india_reference_price * demand_multiplier

    overcharge_pct = round((surge_price - our_price) / our_price * 100, 1)

    coefs = dict(zip(feature_cols, model.coef_))
    # Raw, request-specific USD-scale magnitude of each cost driver —
    # used only to determine RELATIVE shares, not absolute values.
    raw_components = {
        "base_fare": max(model.intercept_, 0.0),
        "distance_cost": max(coefs["distance_km"] * ride.distance_km, 0.0),
        "traffic_cost": max(coefs["congestion_index"] * congestion_index, 0.0),
        "weather_cost": max(
            coefs["precipitation"] * precipitation + coefs["snowfall"] * snowfall, 0.0
        ),
    }
    raw_total = sum(raw_components.values())

    breakdown = {}
    for name, value in raw_components.items():
        raw_share = (value / raw_total) if raw_total > 0 else BREAKDOWN_TARGET_SHARE[name]
        target_share = BREAKDOWN_TARGET_SHARE[name]
        blended_share = BREAKDOWN_BLEND_ALPHA * raw_share + (1 - BREAKDOWN_BLEND_ALPHA) * target_share
        breakdown[name] = blended_share

    # Normalize so the blended shares sum to exactly 1 (guards against any
    # floating-point drift), then convert to actual rupee amounts that sum
    # to our_price exactly.
    share_total = sum(breakdown.values())
    breakdown = {
        name: round(our_price * (share / share_total), 2)
        for name, share in breakdown.items()
    }

    return {
        "currency": "INR",
        "our_fair_price": round(our_price, 2),
        "old_surge_price": round(surge_price, 2),
        "overcharge_avoided_pct": overcharge_pct,
        "estimated_duration_min": round(est_duration_min, 1),
        "estimated_congestion_index": round(congestion_index, 3),
        "relative_effect_vs_typical_trip": round(relative_effect, 3),
        "breakdown": breakdown,
        "note": (
            "Price is calibrated to realistic Indian ride-hailing fare "
            f"levels (base Rs {INDIA_BASE_FARE_INR:.0f} + Rs {INDIA_PER_KM_INR:.0f}/km, "
            "documented in app.py). The MODEL's learned relative effect of "
            "traffic and weather (derived from real NYC TLC data) is applied "
            "on top of this baseline. See paper for calibration methodology."
        ),
    }


@app.get("/")
def health_check():
    return {"status": "ok", "message": "Fair Ride Pricing API v2 is running"}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)