"""
analytics.py

RESPONSIBILITY:
  Reads crime data and computes statistics using Pandas and NumPy.
  Returns JSON-serializable dicts for the frontend charts.

  If crime_data.csv is not found, generates synthetic NCRB-style
  data automatically — so the dashboard works out of the box.

SKILLS DEMONSTRATED:
  - Pandas: read_csv, groupby, agg, sort_values, reset_index, rename
  - NumPy:  mean, std, round, sum for statistical computations
  - Data pipeline design: load → clean → aggregate → serialize

INTERVIEW TALKING POINT:
  "I used Pandas groupby to aggregate 10 states × 6 years × 6 crime
  types = 360 rows of crime data. I computed conviction rates and
  year-over-year trends, then served the results as JSON for
  Recharts visualizations."
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH: str = os.getenv(
    "DATA_PATH",
    str(Path(__file__).parent.parent / "data" / "crime_data.csv"),
)


# ── Data Loading ───────────────────────────────────────────────────────────────

def _generate_synthetic_data() -> pd.DataFrame:
    """
    Generates realistic NCRB-style crime data if the CSV is not available.
    Uses numpy.random with a fixed seed for reproducibility.

    WHY A FIXED SEED (42)?
      np.random.seed(42) means every run produces identical data.
      This makes the dashboard consistent — charts don't change on restart.
      In production, you'd use real NCRB data from data.gov.in.

    DATASET STRUCTURE:
      state × year × crime_type → (registered, chargesheeted, convicted)
      10 states × 6 years × 6 crime types = 360 rows
    """
    np.random.seed(42)

    states = [
        "Maharashtra", "Uttar Pradesh", "Rajasthan", "Delhi",
        "Karnataka",   "Tamil Nadu",    "Gujarat",   "Madhya Pradesh",
        "West Bengal", "Andhra Pradesh",
    ]
    crime_types = ["Theft", "Assault", "Fraud", "Robbery", "Kidnapping", "Murder"]
    years = list(range(2018, 2024))

    rows = []
    for state in states:
        base = np.random.randint(2000, 15000)
        for year in years:
            for crime in crime_types:
                registered    = int(base * np.random.uniform(0.5, 1.5))
                chargesheeted = int(registered * np.random.uniform(0.5, 0.9))
                convicted     = int(chargesheeted * np.random.uniform(0.3, 0.7))
                rows.append({
                    "state":              state,
                    "year":               year,
                    "crime_type":         crime,
                    "cases_registered":   registered,
                    "cases_chargesheeted": chargesheeted,
                    "cases_convicted":    convicted,
                })

    return pd.DataFrame(rows)


def _load_data() -> pd.DataFrame:
    """
    Loads from CSV if it exists, otherwise generates synthetic data.
    This fallback makes the analytics endpoint work with zero setup.
    """
    if Path(DATA_PATH).exists():
        return pd.read_csv(DATA_PATH)
    return _generate_synthetic_data()


# ── Analytics Computations ─────────────────────────────────────────────────────

def get_analytics() -> dict:
    """
    Computes 4 aggregations and a summary statistics block.
    All values are converted to Python native types (int/float)
    so FastAPI can serialize them to JSON without errors.

    WHY EXPLICIT TYPE CONVERSION?
      Pandas uses numpy dtypes (np.int64, np.float64).
      FastAPI's JSON serializer does not know how to handle numpy types.
      int() and float() convert to Python-native types that serialize cleanly.

    AGGREGATIONS:
      1. by_state  : total registered cases per state (top 10 bar chart)
      2. by_year   : total cases per year (line chart — trend over time)
      3. by_type   : total cases per crime type (pie chart)
      4. summary   : scalar statistics using NumPy
    """
    df = _load_data()

    # ── 1. Crimes by state (top 10) ────────────────────────────────────────────
    # groupby aggregates all rows for the same state.
    # sum() totals registered cases across all years and crime types.
    # sort_values puts the highest-crime states first.
    # reset_index turns the group labels back into a regular column.
    # rename gives frontend-friendly column names ('name', 'value').
    by_state = (
        df.groupby("state")["cases_registered"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
        .reset_index()
        .rename(columns={"state": "name", "cases_registered": "value"})
    )
    by_state["value"] = by_state["value"].astype(int)

    # ── 2. Year-over-year trend ────────────────────────────────────────────────
    # Groups by year and sums all cases across all states and crime types.
    # Produces a time series: [{name: 2018, value: 123456}, ...]
    by_year = (
        df.groupby("year")["cases_registered"]
        .sum()
        .reset_index()
        .rename(columns={"year": "name", "cases_registered": "value"})
    )
    by_year["value"] = by_year["value"].astype(int)

    # ── 3. Crime type distribution ─────────────────────────────────────────────
    by_type = (
        df.groupby("crime_type")["cases_registered"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
        .rename(columns={"crime_type": "name", "cases_registered": "value"})
    )
    by_type["value"] = by_type["value"].astype(int)

    # ── 4. Summary statistics (NumPy) ──────────────────────────────────────────
    total_registered = int(df["cases_registered"].sum())
    total_convicted  = int(df["cases_convicted"].sum())

    # np.round for consistent decimal places
    conviction_rate = float(np.round(
        (total_convicted / total_registered) * 100, 2
    ))

    # Mean cases per state (aggregate first, then compute mean)
    state_totals = df.groupby("state")["cases_registered"].sum()
    avg_per_state = float(np.round(state_totals.mean(), 0))

    # Standard deviation shows spread between high/low crime states
    std_per_state = float(np.round(state_totals.std(), 0))

    return {
        "by_state": by_state.to_dict("records"),
        "by_year":  by_year.to_dict("records"),
        "by_type":  by_type.to_dict("records"),
        "summary": {
            "total_cases_registered": total_registered,
            "total_convicted":        total_convicted,
            "conviction_rate_pct":    conviction_rate,
            "avg_cases_per_state":    avg_per_state,
            "std_cases_per_state":    std_per_state,
            "states_tracked":         int(df["state"].nunique()),
            "years_covered":          f"{int(df['year'].min())}–{int(df['year'].max())}",
            "crime_types_tracked":    int(df["crime_type"].nunique()),
        },
    }
