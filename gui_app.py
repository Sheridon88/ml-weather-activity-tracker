"""Desktop GUI for AI-assisted weather forecasting and outdoor activity planning.

Combines pre-trained scikit-learn models with live Open-Meteo forecasts in a
non-blocking Tkinter interface to rank upcoming days for outdoor activities.
"""

from pathlib import Path
import threading    
import tkinter as tk
from tkinter import messagebox, ttk
import joblib
import pandas as pd
import requests
from activity_scorer import ACTIVITY_PROFILES, rank_optimal_days, score_day_for_activity

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
TEMP_MODEL_PATH = Path("artifacts/temp_model.joblib")
RAIN_MODEL_PATH = Path("artifacts/rain_model.joblib")

# Preset cities mapped to (latitude, longitude, IANA timezone)
PRESET_LOCATIONS = {
    "Kingston, ON": (44.2312, -76.4860, "America/Toronto"),
    "Toronto, ON": (43.6532, -79.3832, "America/Toronto"),
    "Ottawa, ON": (45.4215, -75.6972, "America/Toronto"),
    "Vancouver, BC": (49.2827, -123.1207, "America/Vancouver"),
}

# Centralized color tokens for consistent styling across widgets and table rows
PALETTE = {
    "bg": "#F4F6F9",
    "card": "#FFFFFF",
    "border": "#DCE2EC",
    "text": "#182230",
    "muted": "#5A6778",
    "accent": "#1D5FD6",
    "accent_hover": "#154BB0",
    "banner_bg": "#EBF2FF",
    "great_bg": "#E8F7EE",
    "great_fg": "#136F3B",
    "fair_bg": "#FFF8E6",
    "fair_fg": "#8A5A00",
    "poor_bg": "#FDECEC",
    "poor_fg": "#A61B1B",
}


def load_models():
    """Load serialized ML models if available; fall back gracefully if untrained."""
    if not TEMP_MODEL_PATH.exists() or not RAIN_MODEL_PATH.exists():
        return None, None
    return joblib.load(TEMP_MODEL_PATH), joblib.load(RAIN_MODEL_PATH)


def fetch_forecast(lat: float, lon: float, timezone: str) -> pd.DataFrame:
    """Fetch recent past days (for rolling features) plus a 7-day live forecast."""
    resp = requests.get(
        FORECAST_URL,
        params={
            "latitude": lat,
            "longitude": lon,
            "daily": (
                "temperature_2m_max,temperature_2m_min,precipitation_sum,"
                "precipitation_probability_max,wind_speed_10m_max"
            ),
            "past_days": 3,
            "forecast_days": 7,
            "timezone": timezone,
        },
        timeout=15,
    )
    resp.raise_for_status()
    df = pd.DataFrame(resp.json()["daily"])
    df["time"] = pd.to_datetime(df["time"])
    return df.sort_values("time").reset_index(drop=True)


def enrich_forecast(
    df: pd.DataFrame,
    temp_model,
    rain_model,
    activity_name: str,
    timezone: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate ML predictions, blend with API forecast, and score upcoming days."""
    out = df.copy()

    # Recompute the exact same feature set used during offline training
    out["day_of_year"] = out["time"].dt.dayofyear
    out["temp_range"] = out["temperature_2m_max"] - out["temperature_2m_min"]
    out["temp_3d_avg"] = out["temperature_2m_max"].rolling(3, min_periods=1).mean()
    out["precip_3d_sum"] = out["precipitation_sum"].rolling(3, min_periods=1).sum()
    out["wind_3d_avg"] = out["wind_speed_10m_max"].rolling(3, min_periods=1).mean()

    feature_cols = [
        "temperature_2m_max",
        "temperature_2m_min",
        "precipitation_sum",
        "wind_speed_10m_max",
        "day_of_year",
        "temp_range",
        "temp_3d_avg",
        "precip_3d_sum",
        "wind_3d_avg",
    ]

    if temp_model is not None and rain_model is not None:
        out["ml_next_day_high_c"] = temp_model.predict(out[feature_cols])
        out["ml_rain_prob_pct"] = rain_model.predict_proba(out[feature_cols])[:, 1] * 100.0
    else:
        out["ml_next_day_high_c"] = out["temperature_2m_max"]
        out["ml_rain_prob_pct"] = out["precipitation_probability_max"].fillna(0.0)

    # Each row predicts the NEXT day, so shift forward by 1 row to align with the target date
    out["blended_high_c"] = out["ml_next_day_high_c"].shift(1).combine_first(out["temperature_2m_max"])
    api_prob = out["precipitation_probability_max"].fillna(0.0)
    ml_prob = out["ml_rain_prob_pct"].shift(1).fillna(api_prob)
    out["combined_rain_prob_pct"] = (0.5 * api_prob + 0.5 * ml_prob).round(1)

    # Filter out historical past_days so only today and future dates are displayed
    today_ts = pd.Timestamp.now(tz=timezone).tz_localize(None).normalize()
    upcoming = out[out["time"] >= today_ts].copy()
    if upcoming.empty:
        upcoming = out.tail(7).copy()

    upcoming["date"] = upcoming["time"].dt.strftime("%a, %b %d")
    upcoming["temp_max_c"] = upcoming["blended_high_c"].round(1)
    upcoming["precip_mm"] = upcoming["precipitation_sum"].round(1)
    upcoming["wind_max_kmh"] = upcoming["wind_speed_10m_max"].round(1)
    upcoming["rain_prob_pct"] = upcoming["combined_rain_prob_pct"].round(0)

    # Score every upcoming day against the selected sport/activity profile
    profile = ACTIVITY_PROFILES[activity_name]
    scores_and_notes = [
        score_day_for_activity(
            temp_max_c=float(r["temp_max_c"]),
            wind_max_kmh=float(r["wind_max_kmh"]),
            precip_mm=float(r["precip_mm"]),
            rain_prob_pct=float(r["rain_prob_pct"]),
            profile=profile,
        )
        for _, r in upcoming.iterrows()
    ]
    upcoming["activity_score"] = [s for s, _ in scores_and_notes]
    upcoming["notes"] = [n for _, n in scores_and_notes]

    best_days = rank_optimal_days(upcoming, activity_name=activity_name, top_n=3)
    return upcoming, best_days


def score_tier(score: float) -> tuple[str, str]:
    """Map numeric suitability score to a human-readable tier and row color tag."""
    if score >= 75.0:
        return "Great", "great"
    if score >= 50.0:
        return "Fair", "fair"
    return "Poor", "poor"


class WeatherActivityGUI(tk.Tk):
    """Main Tkinter desktop window managing layout, styling, and async API updates."""

    def __init__(self):
        super().__init__()
        self.title("AI Weather & Outdoor Activity Planner")
        self.geometry("1080x740")
        self.minsize(900, 620)
        self.configure(bg=PALETTE["bg"])

        self.temp_model, self.rain_model = load_models()
        self._configure_styles()
        self._build_ui()
        self.refresh_data()

    def _configure_styles(self):
        """Configure custom ttk theme styles, typography, and table appearance."""
        style = ttk.Style(self)
        style.theme_use("clam")

        style.configure("App.TFrame", background=PALETTE["bg"])
        style.configure("Card.TFrame", background=PALETTE["card"], relief="solid", borderwidth=1)
        style.configure("Banner.TFrame", background=PALETTE["banner_bg"], relief="solid", borderwidth=1)

        style.configure("Title.TLabel", background=PALETTE["bg"], foreground=PALETTE["text"], font=("Segoe UI", 16, "bold"))
        style.configure("Subtitle.TLabel", background=PALETTE["bg"], foreground=PALETTE["muted"], font=("Segoe UI", 9))
        style.configure("Section.TLabel", background=PALETTE["bg"], foreground=PALETTE["text"], font=("Segoe UI", 11, "bold"))
        style.configure("Control.TLabel", background=PALETTE["card"], foreground=PALETTE["text"], font=("Segoe UI", 9, "bold"))
        style.configure("Status.TLabel", background=PALETTE["card"], foreground=PALETTE["muted"], font=("Segoe UI", 9))
        style.configure("BannerText.TLabel", background=PALETTE["banner_bg"], foreground=PALETTE["text"], font=("Segoe UI", 10, "bold"))

        style.configure("CardLabel.TLabel", background=PALETTE["card"], foreground=PALETTE["muted"], font=("Segoe UI", 9))
        style.configure("CardValue.TLabel", background=PALETTE["card"], foreground=PALETTE["text"], font=("Segoe UI", 15, "bold"))
        style.configure("CardSub.TLabel", background=PALETTE["card"], foreground=PALETTE["muted"], font=("Segoe UI", 8))

        style.configure("Accent.TButton", background=PALETTE["accent"], foreground="#FFFFFF", font=("Segoe UI", 9, "bold"), padding=(12, 6))
        style.map("Accent.TButton", background=[("active", PALETTE["accent_hover"]), ("disabled", "#9BB7EA")])

        style.configure(
            "Weather.Treeview",
            background=PALETTE["card"],
            foreground=PALETTE["text"],
            fieldbackground=PALETTE["card"],
            rowheight=28,
            font=("Segoe UI", 9),
            borderwidth=0,
        )
        style.configure(
            "Weather.Treeview.Heading",
            background="#EEF2F7",
            foreground=PALETTE["text"],
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            padding=(8, 6),
        )
        style.map("Weather.Treeview.Heading", background=[("active", "#E1E8F0")])

    def _build_ui(self):
        """Construct header, filter controls, summary KPI cards, and forecast tables."""
        root = ttk.Frame(self, style="App.TFrame", padding=16)
        root.pack(fill="both", expand=True)

        header = ttk.Frame(root, style="App.TFrame")
        header.pack(fill="x", pady=(0, 10))
        ttk.Label(header, text="AI Weather & Outdoor Activity Planner", style="Title.TLabel").pack(anchor="w")
        ml_badge = "ML Models Active (Random Forest + Live Forecast)" if self.temp_model else "Forecast Mode (Run train_model.py for ML blend)"
        ttk.Label(header, text=f"{ml_badge}  •  Free Open-Meteo Data", style="Subtitle.TLabel").pack(anchor="w", pady=(2, 0))

        # Location & activity selector bar
        controls = ttk.Frame(root, style="Card.TFrame", padding=12)
        controls.pack(fill="x", pady=(0, 12))

        ttk.Label(controls, text="City", style="Control.TLabel").pack(side="left", padx=(0, 6))
        self.city_var = tk.StringVar(value=list(PRESET_LOCATIONS.keys())[0])
        city_combo = ttk.Combobox(
            controls,
            textvariable=self.city_var,
            values=list(PRESET_LOCATIONS.keys()),
            state="readonly",
            width=16,
            font=("Segoe UI", 9),
        )
        city_combo.pack(side="left", padx=(0, 14))
        city_combo.bind("<<ComboboxSelected>>", lambda _e: self.refresh_data())

        ttk.Label(controls, text="Activity", style="Control.TLabel").pack(side="left", padx=(0, 6))
        self.activity_var = tk.StringVar(value=list(ACTIVITY_PROFILES.keys())[0])
        act_combo = ttk.Combobox(
            controls,
            textvariable=self.activity_var,
            values=list(ACTIVITY_PROFILES.keys()),
            state="readonly",
            width=22,
            font=("Segoe UI", 9),
        )
        act_combo.pack(side="left", padx=(0, 14))
        act_combo.bind("<<ComboboxSelected>>", lambda _e: self.refresh_data())

        self.refresh_btn = ttk.Button(controls, text="Refresh", style="Accent.TButton", command=self.refresh_data)
        self.refresh_btn.pack(side="left")

        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(controls, textvariable=self.status_var, style="Status.TLabel").pack(side="right")

        # Dynamic activity preference banner
        banner = ttk.Frame(root, style="Banner.TFrame", padding=(12, 8))
        banner.pack(fill="x", pady=(0, 12))
        self.tip_var = tk.StringVar(value="")
        ttk.Label(banner, textvariable=self.tip_var, style="BannerText.TLabel", wraplength=1000).pack(anchor="w")

        # Tomorrow's 3 KPI summary cards
        cards_row = ttk.Frame(root, style="App.TFrame")
        cards_row.pack(fill="x", pady=(0, 14))

        self.high_val = tk.StringVar(value="-- °C")
        self.high_sub = tk.StringVar(value="Tomorrow's forecast high")
        self.rain_val = tk.StringVar(value="--%")
        self.rain_sub = tk.StringVar(value="Chance of precipitation")
        self.score_val = tk.StringVar(value="-- / 100")
        self.score_sub = tk.StringVar(value="Suitability rating")

        card_specs = [
            ("TOMORROW'S HIGH", self.high_val, self.high_sub),
            ("RAIN LIKELIHOOD", self.rain_val, self.rain_sub),
            ("TOMORROW ACTIVITY FIT", self.score_val, self.score_sub),
        ]
        for idx, (label, val_var, sub_var) in enumerate(card_specs):
            card = ttk.Frame(cards_row, style="Card.TFrame", padding=14)
            card.pack(side="left", expand=True, fill="x", padx=(0 if idx == 0 else 10, 0))
            ttk.Label(card, text=label, style="CardLabel.TLabel").pack(anchor="w")
            ttk.Label(card, textvariable=val_var, style="CardValue.TLabel").pack(anchor="w", pady=(2, 2))
            ttk.Label(card, textvariable=sub_var, style="CardSub.TLabel").pack(anchor="w")

        # Top 3 optimal days table
        ttk.Label(root, text="Best Upcoming Days", style="Section.TLabel").pack(anchor="w", pady=(0, 6))
        best_cols = ("date", "fit", "score", "high", "rain_mm", "wind", "notes")
        best_headers = {
            "date": "Date",
            "fit": "Fit",
            "score": "Score (/100)",
            "high": "High (°C)",
            "rain_mm": "Rain (mm)",
            "wind": "Wind (km/h)",
            "notes": "Summary",
        }
        self.best_tree, _ = self._create_table(root, best_cols, best_headers, height=3)

        # Full 7-day forecast table
        ttk.Label(root, text="7-Day Forecast & Activity Breakdown", style="Section.TLabel").pack(anchor="w", pady=(12, 6))
        all_cols = ("date", "fit", "score", "high", "low", "rain_mm", "rain_pct", "wind", "notes")
        all_headers = {
            "date": "Date",
            "fit": "Fit",
            "score": "Score (/100)",
            "high": "High (°C)",
            "low": "Low (°C)",
            "rain_mm": "Rain (mm)",
            "rain_pct": "Rain %",
            "wind": "Wind (km/h)",
            "notes": "Conditions",
        }
        self.all_tree, _ = self._create_table(root, all_cols, all_headers, height=7)

    def _create_table(self, parent, cols: tuple[str, ...], headers: dict[str, str], height: int):
        """Build a scrollable Treeview table with color-coded suitability tags."""
        wrapper = ttk.Frame(parent, style="Card.TFrame", padding=4)
        wrapper.pack(fill="both" if height >= 7 else "x", expand=(height >= 7))

        tree = ttk.Treeview(wrapper, columns=cols, show="headings", height=height, style="Weather.Treeview")
        vsb = ttk.Scrollbar(wrapper, orient="vertical", command=tree.yview)
        hsb = ttk.Scrollbar(wrapper, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)

        widths = {
            "date": 125,
            "fit": 80,
            "score": 105,
            "high": 90,
            "low": 90,
            "rain_mm": 95,
            "rain_pct": 85,
            "wind": 105,
            "notes": 340,
        }
        for col in cols:
            tree.heading(col, text=headers[col], anchor="w")
            tree.column(col, width=widths.get(col, 110), minwidth=75, anchor="w", stretch=(col == "notes"))

        tree.tag_configure("great", background=PALETTE["great_bg"], foreground=PALETTE["great_fg"])
        tree.tag_configure("fair", background=PALETTE["fair_bg"], foreground=PALETTE["fair_fg"])
        tree.tag_configure("poor", background=PALETTE["poor_bg"], foreground=PALETTE["poor_fg"])

        tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        wrapper.grid_rowconfigure(0, weight=1)
        wrapper.grid_columnconfigure(0, weight=1)
        return tree, wrapper

    def refresh_data(self):
        """Fetch live weather in a background daemon thread so the UI never freezes."""
        city = self.city_var.get()
        activity = self.activity_var.get()
        lat, lon, timezone = PRESET_LOCATIONS[city]
        profile = ACTIVITY_PROFILES[activity]

        self.tip_var.set(
            f"{activity} Guide: {profile.description}  "
            f"(Ideal high: {profile.ideal_temp_c:.0f}°C, max wind: {profile.max_comfortable_wind_kmh:.0f} km/h)"
        )
        self.refresh_btn.config(state="disabled")
        self.status_var.set(f"Updating {city}...")

        def worker():
            try:
                raw_df = fetch_forecast(lat, lon, timezone)
                upcoming, best_days = enrich_forecast(
                    raw_df, self.temp_model, self.rain_model, activity, timezone
                )
                # Marshal UI updates back onto Tkinter's main event loop via self.after()
                self.after(0, lambda: self._render(upcoming, best_days, activity, city))
            except Exception as exc:
                self.after(0, lambda err=str(exc): self._on_error(err))

        threading.Thread(target=worker, daemon=True).start()

    def _render(self, upcoming: pd.DataFrame, best_days: pd.DataFrame, activity: str, city: str):
        """Populate summary KPI cards and both forecast tables with fresh predictions."""
        tomorrow = upcoming.iloc[1] if len(upcoming) > 1 else upcoming.iloc[0]
        t_score = float(tomorrow["activity_score"])
        t_tier, _ = score_tier(t_score)

        self.high_val.set(f"{tomorrow['temp_max_c']:.1f} °C")
        self.high_sub.set(f"Low {tomorrow['temperature_2m_min']:.1f} °C  •  {tomorrow['date']}")
        self.rain_val.set(f"{tomorrow['rain_prob_pct']:.0f}%")
        self.rain_sub.set(f"Estimated {tomorrow['precip_mm']:.1f} mm precipitation")
        self.score_val.set(f"{t_score:.1f} / 100")
        self.score_sub.set(f"{t_tier} day for {activity}")

        for tree in (self.best_tree, self.all_tree):
            for row_id in tree.get_children():
                tree.delete(row_id)

        for _, r in best_days.iterrows():
            s = float(r["activity_score"])
            tier, tag = score_tier(s)
            self.best_tree.insert(
                "",
                "end",
                tags=(tag,),
                values=(
                    r["date"],
                    tier,
                    f"{s:.1f}",
                    f"{r['predicted_high_c']:.1f}",
                    f"{r['precip_mm']:.1f}",
                    f"{r['wind_max_kmh']:.1f}",
                    r["notes"],
                ),
            )

        for _, r in upcoming.iterrows():
            s = float(r["activity_score"])
            tier, tag = score_tier(s)
            self.all_tree.insert(
                "",
                "end",
                tags=(tag,),
                values=(
                    r["date"],
                    tier,
                    f"{s:.1f}",
                    f"{r['temp_max_c']:.1f}",
                    f"{float(r['temperature_2m_min']):.1f}",
                    f"{r['precip_mm']:.1f}",
                    f"{r['rain_prob_pct']:.0f}%",
                    f"{r['wind_max_kmh']:.1f}",
                    r["notes"],
                ),
            )

        top_pick = best_days.iloc[0]
        self.status_var.set(f"Best pick: {top_pick['date']} ({top_pick['activity_score']:.1f}/100)  •  {city}")
        self.refresh_btn.config(state="normal")

    def _on_error(self, message: str):
        """Restore UI controls and show a modal dialog if network fetch fails."""
        self.status_var.set("Could not load forecast")
        self.refresh_btn.config(state="normal")
        messagebox.showerror("Forecast Error", message)


if __name__ == "__main__":
    WeatherActivityGUI().mainloop()