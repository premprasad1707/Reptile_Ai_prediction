"""
data_loader.py
Handles dataset generation and live API data fetching.
Simulates a reptile classification dataset and fetches live weather data.
"""

import pandas as pd
import numpy as np
import requests
import streamlit as st
from datetime import datetime, timedelta
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- Reptile species list (matches the project's confusion matrix) ---
SPECIES = [
    "Chameleon", "Crocodile_Alligator", "Frog", "Gecko",
    "Iguana", "Lizard", "Salamander", "Snake", "Toad", "Turtle_Tortoise"
]

SPECIES_COLORS = {
    "Chameleon": "#00FFB3",
    "Crocodile_Alligator": "#FF6B35",
    "Frog": "#7FFF00",
    "Gecko": "#FFD700",
    "Iguana": "#00BFFF",
    "Lizard": "#FF69B4",
    "Salamander": "#DA70D6",
    "Snake": "#FF4444",
    "Toad": "#FFA500",
    "Turtle_Tortoise": "#40E0D0"
}

# Confusion matrix data from the paper (Figure 6.1)
CONFUSION_DATA = {
    "Chameleon":          [74, 1, 0, 4, 3, 6, 0, 1, 0, 2],
    "Crocodile_Alligator":[0, 239, 0, 0, 0, 3, 0, 1, 3, 11],
    "Frog":               [0, 2, 137, 2, 0, 2, 0, 0, 41, 0],
    "Gecko":              [3, 3, 1, 94, 3, 11, 6, 1, 3, 5],
    "Iguana":             [3, 2, 0, 4, 161, 14, 0, 0, 0, 8],
    "Lizard":             [8, 7, 3, 15, 18, 142, 7, 8, 9, 7],
    "Salamander":         [0, 1, 0, 4, 0, 12, 173, 3, 1, 5],
    "Snake":              [0, 0, 0, 2, 0, 7, 1, 184, 0, 1],
    "Toad":               [2, 1, 29, 0, 3, 2, 0, 2, 149, 0],
    "Turtle_Tortoise":    [2, 11, 1, 1, 2, 2, 2, 0, 0, 729]
}


@st.cache_data(ttl=600)
def generate_reptile_dataset(n_samples: int = 2000, seed: int = 42) -> pd.DataFrame:
    """
    Generates a realistic synthetic reptile classification dataset.
    Features mirror real morphological & environmental attributes used in the project.
    """
    np.random.seed(seed)
    records = []

    species_params = {
        "Chameleon":          {"body_length": (15, 45), "weight": (0.05, 0.17), "habitat_temp": (24, 30)},
        "Crocodile_Alligator":{"body_length": (150, 500),"weight": (20, 450), "habitat_temp": (25, 35)},
        "Frog":               {"body_length": (3, 15),   "weight": (0.01, 0.08),"habitat_temp": (15, 25)},
        "Gecko":              {"body_length": (5, 35),   "weight": (0.02, 0.1), "habitat_temp": (26, 32)},
        "Iguana":             {"body_length": (50, 180),  "weight": (1, 8),     "habitat_temp": (28, 38)},
        "Lizard":             {"body_length": (10, 60),   "weight": (0.1, 1.5), "habitat_temp": (22, 35)},
        "Salamander":         {"body_length": (8, 30),    "weight": (0.01, 0.2),"habitat_temp": (10, 22)},
        "Snake":              {"body_length": (30, 300),  "weight": (0.1, 5),   "habitat_temp": (20, 38)},
        "Toad":               {"body_length": (5, 20),    "weight": (0.02, 0.2),"habitat_temp": (12, 28)},
        "Turtle_Tortoise":    {"body_length": (10, 150),  "weight": (0.5, 300), "habitat_temp": (18, 30)},
    }

    # Sample counts roughly matching the confusion matrix totals
    species_counts = {
        "Chameleon": 91, "Crocodile_Alligator": 257, "Frog": 184,
        "Gecko": 130, "Iguana": 192, "Lizard": 226, "Salamander": 199,
        "Snake": 195, "Toad": 188, "Turtle_Tortoise": 750
    }
    scale = n_samples / sum(species_counts.values())

    for species, params in species_params.items():
        count = max(10, int(species_counts[species] * scale))
        bl_min, bl_max = params["body_length"]
        wt_min, wt_max = params["weight"]
        tmp_min, tmp_max = params["habitat_temp"]

        for _ in range(count):
            body_length = np.random.uniform(bl_min, bl_max)
            weight = np.random.uniform(wt_min, wt_max)
            habitat_temp = np.random.uniform(tmp_min, tmp_max)
            records.append({
                "species": species,
                "body_length_cm": round(body_length, 2),
                "weight_kg": round(weight, 4),
                "habitat_temp_c": round(habitat_temp, 2),
                "scale_texture": np.random.choice(["smooth", "rough", "keeled", "granular"]),
                "color_pattern": np.random.choice(["uniform", "striped", "spotted", "banded", "mottled"]),
                "habitat_type": np.random.choice(["aquatic", "terrestrial", "arboreal", "fossorial", "semi-aquatic"]),
                "tail_ratio": round(np.random.uniform(0.3, 2.5), 2),
                "limb_presence": np.random.choice([0, 1], p=[0.2, 0.8]),
                "venomous": np.random.choice([0, 1], p=[0.85, 0.15]),
                "geographic_zone": np.random.choice(["tropical", "subtropical", "temperate", "arid", "mediterranean"]),
                "activity_pattern": np.random.choice(["diurnal", "nocturnal", "crepuscular"]),
                "humidity_pref": round(np.random.uniform(30, 95), 1),
                "confidence_score": round(np.random.uniform(0.65, 0.99), 3),
                "image_quality_score": round(np.random.uniform(0.5, 1.0), 3),
                "year_observed": np.random.randint(2018, 2025),
                "month_observed": np.random.randint(1, 13),
            })

    df = pd.DataFrame(records).sample(frac=1, random_state=seed).reset_index(drop=True)
    logger.info(f"Generated dataset: {len(df)} rows, {df['species'].nunique()} species")
    return df


def generate_time_series(species: str = "Snake", days: int = 365) -> pd.DataFrame:
    """
    Generates a synthetic time series of daily sighting counts for a given species.
    Adds seasonality, trend, and noise — realistic for wildlife monitoring.
    """
    np.random.seed(99)
    dates = [datetime(2023, 1, 1) + timedelta(days=i) for i in range(days)]
    t = np.arange(days)

    # Seasonal + trend + noise
    trend = 0.03 * t
    seasonal = 20 * np.sin(2 * np.pi * t / 365 - np.pi / 2)
    noise = np.random.normal(0, 5, days)
    base = {"Snake": 50, "Lizard": 40, "Turtle_Tortoise": 80, "Frog": 35}.get(species, 30)
    counts = base + trend + seasonal + noise
    counts = np.clip(counts, 1, None).astype(int)

    return pd.DataFrame({"ds": dates, "y": counts, "species": species})


@st.cache_data(ttl=300)
def fetch_live_weather(city: str = "Hyderabad", api_key: str = "demo") -> dict:
    """
    Fetches live weather data. Falls back to simulated data if API unavailable.
    Uses OpenWeatherMap API (free tier).
    """
    if api_key and api_key != "demo":
        try:
            url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric"
            resp = requests.get(url, timeout=5)
            if resp.status_code == 200:
                data = resp.json()
                return {
                    "city": data["name"],
                    "temp": data["main"]["temp"],
                    "feels_like": data["main"]["feels_like"],
                    "humidity": data["main"]["humidity"],
                    "condition": data["weather"][0]["description"].title(),
                    "icon": data["weather"][0]["icon"],
                    "wind_speed": data["wind"]["speed"],
                    "pressure": data["main"]["pressure"],
                    "source": "live"
                }
        except Exception as e:
            logger.warning(f"Weather API error: {e}")

    # Simulated fallback
    np.random.seed(int(datetime.now().minute))
    return {
        "city": city,
        "temp": round(np.random.uniform(22, 38), 1),
        "feels_like": round(np.random.uniform(20, 40), 1),
        "humidity": np.random.randint(40, 90),
        "condition": np.random.choice(["Partly Cloudy", "Clear Sky", "Light Rain", "Humid & Warm"]),
        "icon": "01d",
        "wind_speed": round(np.random.uniform(1, 15), 1),
        "pressure": np.random.randint(1005, 1025),
        "source": "simulated"
    }


def get_confusion_matrix_df() -> pd.DataFrame:
    """Returns the confusion matrix from the paper as a DataFrame."""
    return pd.DataFrame(CONFUSION_DATA, index=SPECIES)
