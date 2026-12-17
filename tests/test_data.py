import pandas as pd
import pytest
from epl_predictor.data import load_matches


def test_load_matches_sorts_and_normalizes(tmp_path):
    path = tmp_path / "matches.csv"
    pd.DataFrame([
        {"date": "19/05/2024", "season": 2023, "game_week": "Regular Season - 2", "home_team": "B", "away_team": "A", "home_goals": 0, "away_goals": 0},
        {"date": "2024-05-12", "season": 2023, "game_week": "Regular Season - 1", "home_team": "A", "away_team": "B", "home_goals": 1, "away_goals": 0},
    ]).to_csv(path, index=False)
    result = load_matches(path)
    assert result.iloc[0]["home_team"] == "A"
    assert result.iloc[0]["game_week"] == 1
    assert result["season"].dtype == object


def test_missing_columns_raise_error(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"date": ["2024-05-12"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        load_matches(path)
