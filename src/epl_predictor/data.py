
from pathlib import Path
import re
import pandas as pd

REQUIRED_COLUMNS = {
    "date",
    "season",
    "game_week",
    "home_team",
    "away_team",
    "home_goals",
    "away_goals",
}


def parse_match_date(value):
    """Parse dates with mixed formats without changing their meaning."""

    if pd.isna(value):
        return pd.NaT

    value = str(value).strip()

    if not value:
        return pd.NaT

    try:
        # ISO format: YYYY-MM-DD or YYYY/MM/DD
        if re.match(r"^\d{4}[-/]", value):
            return pd.to_datetime(
                value,
                dayfirst=False,
                errors="coerce",
                utc=True,
            )

        # European format: DD/MM/YYYY or DD-MM-YYYY
        return pd.to_datetime(
            value,
            dayfirst=True,
            errors="coerce",
            utc=True,
        )

    except (ValueError, TypeError):
        return pd.NaT


def load_matches(path: str | Path) -> pd.DataFrame:
    """Load, validate and normalize historical match data."""

    df = pd.read_csv(path)

    # Validate required columns
    missing = REQUIRED_COLUMNS - set(df.columns)

    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {sorted(missing)}"
        )

    df = df.copy()

    # Parse mixed date formats safely
    df["date"] = df["date"].apply(parse_match_date)

    # Remove invalid records
    df = df.dropna(
        subset=[
            "date",
            "home_team",
            "away_team",
            "home_goals",
            "away_goals",
        ]
    )

    # Normalize season
    df["season"] = df["season"].map(str).astype(object)

    # Normalize game week
    df["game_week"] = (
        df["game_week"]
        .astype(str)
        .str.extract(r"(\d+)")[0]
    )

    df["game_week"] = pd.to_numeric(
        df["game_week"],
        errors="coerce",
    ).fillna(0)

    # Sort matches chronologically
    sort_columns = (
        ["date", "fixture_id"]
        if "fixture_id" in df.columns
        else ["date"]
    )

    df = df.sort_values(
        sort_columns,
        ascending=True,
    )

    return df.reset_index(drop=True)
