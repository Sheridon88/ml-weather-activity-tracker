"""Domain scoring engine for outdoor sports and recreational activities.

Evaluates daily weather conditions against activity-specific comfort thresholds
(temperature, wind, and precipitation) to produce a normalized 0–100 suitability score.
"""

from dataclasses import dataclass
import pandas as pd


@dataclass(frozen=True)
class ActivityProfile:
    """Immutable weather preference profile for a specific outdoor activity."""
    name: str
    ideal_temp_c: float
    temp_tolerance_c: float
    max_comfortable_wind_kmh: float
    max_precip_mm: float
    description: str

# Activity thresholds tuned to how exposed each sport is to wind, cold, and wet surfaces.
ACTIVITY_PROFILES: dict[str, ActivityProfile] = {
    "Running": ActivityProfile(
        name="Running",
        ideal_temp_c=12.0,
        temp_tolerance_c=14.0,
        max_comfortable_wind_kmh=25.0,
        max_precip_mm=1.0,
        description="Prefers mild/cool temperatures, light wind, and dry pavement.",
    ),
    "Cycling": ActivityProfile(
        name="Cycling",
        ideal_temp_c=18.0,
        temp_tolerance_c=13.0,
        max_comfortable_wind_kmh=20.0,
        max_precip_mm=0.5,
        description="Sensitive to headwinds, wet roads, and cold gusts.",
    ),
    "Soccer / Field Sports": ActivityProfile(
        name="Soccer / Field Sports",
        ideal_temp_c=20.0,
        temp_tolerance_c=12.0,
        max_comfortable_wind_kmh=28.0,
        max_precip_mm=1.5,
        description="Favors comfortable warmth, manageable wind, and low rain.",
    ),
    "Hiking / Camping": ActivityProfile(
        name="Hiking / Camping",
        ideal_temp_c=17.0,
        temp_tolerance_c=15.0,
        max_comfortable_wind_kmh=30.0,
        max_precip_mm=2.0,
        description="Tolerates wider temperature swings as long as precipitation stays low.",
    ),
}


def score_day_for_activity(
    temp_max_c: float,
    wind_max_kmh: float,
    precip_mm: float,
    rain_prob_pct: float | None = None,
    profile: ActivityProfile = ACTIVITY_PROFILES["Running"],
) -> tuple[float, str]:
    """Return a 0-100 suitability score and a short reason for an activity.
    """
    # Penalize distance from ideal temperature proportionally to activity tolerance
    temp_diff = abs(temp_max_c - profile.ideal_temp_c)
    temp_penalty = min(45.0, (temp_diff / profile.temp_tolerance_c) * 45.0)

    excess_wind = max(0.0, wind_max_kmh - profile.max_comfortable_wind_kmh)
    wind_penalty = min(25.0, (excess_wind / 25.0) * 25.0)

# Apply both continuous precipitation penalty and a flat surcharge if surface becomes wet
    precip_penalty = 0.0
    if precip_mm > 0.0:
        precip_penalty += min(25.0, (precip_mm / max(profile.max_precip_mm, 0.5)) * 20.0)
        if precip_mm > profile.max_precip_mm:
            precip_penalty += 5.0

     # Add uncertainty penalty when forecast rain probability exceeds 40%       
    prob_penalty = 0.0
    if rain_prob_pct is not None and rain_prob_pct > 40.0:
        prob_penalty = min(10.0, ((rain_prob_pct - 40.0) / 60.0) * 10.0)

    score = max(0.0, min(100.0, 100.0 - temp_penalty - wind_penalty - precip_penalty - prob_penalty))
    score = round(score, 1)

# Build concise explanation tags for the UI table
    reasons: list[str] = []
    if temp_diff <= 4.0:
        reasons.append("ideal temperature")
    elif temp_max_c < profile.ideal_temp_c:
        reasons.append(f"cool high ({temp_max_c:.1f}°C)")
    else:
        reasons.append(f"warm high ({temp_max_c:.1f}°C)")

    if wind_max_kmh > profile.max_comfortable_wind_kmh:
        reasons.append(f"breezy/windy ({wind_max_kmh:.0f} km/h)")
    if precip_mm > profile.max_precip_mm:
        reasons.append(f"wet ({precip_mm:.1f} mm)")
    elif precip_mm == 0.0 and (rain_prob_pct is None or rain_prob_pct < 30.0):
        reasons.append("dry conditions")

    return score, ", ".join(reasons).capitalize()


def rank_optimal_days(
    forecast_df: pd.DataFrame,
    activity_name: str,
    top_n: int = 3,
) -> pd.DataFrame:
    """Rank forecast days by suitability score for the chosen activity."""
    profile = ACTIVITY_PROFILES.get(activity_name, ACTIVITY_PROFILES["Running"])
    rows = []

    for _, row in forecast_df.iterrows():
        prob = (
            row["rain_prob_pct"]
            if "rain_prob_pct" in forecast_df.columns and pd.notna(row["rain_prob_pct"])
            else None
        )
        score, summary = score_day_for_activity(
            temp_max_c=float(row["temp_max_c"]),
            wind_max_kmh=float(row["wind_max_kmh"]),
            precip_mm=float(row["precip_mm"]),
            rain_prob_pct=float(prob) if prob is not None else None,
            profile=profile,
        )
        rows.append(
            {
                "date": row["date"],
                "activity_score": score,
                "predicted_high_c": round(float(row["temp_max_c"]), 1),
                "precip_mm": round(float(row["precip_mm"]), 1),
                "wind_max_kmh": round(float(row["wind_max_kmh"]), 1),
                "notes": summary,
            }
        )

    ranked = pd.DataFrame(rows).sort_values(by="activity_score", ascending=False).reset_index(drop=True)
    return ranked.head(top_n)