import pandas as pd
from epl_predictor.features import add_pre_match_features


def sample_matches():
    return pd.DataFrame([
        {"date": "2024-01-01", "season": "2023", "game_week": 1, "home_team": "A", "away_team": "B", "home_goals": 2, "away_goals": 0},
        {"date": "2024-01-08", "season": "2023", "game_week": 2, "home_team": "B", "away_team": "A", "home_goals": 1, "away_goals": 1},
        {"date": "2024-01-15", "season": "2023", "game_week": 3, "home_team": "A", "away_team": "B", "home_goals": 0, "away_goals": 1},
    ])


def test_first_match_has_no_prior_form():
    result = add_pre_match_features(sample_matches())
    assert result.loc[0, "home_form_points"] == 0
    assert result.loc[0, "away_form_points"] == 0


def test_features_only_use_previous_matches():
    result = add_pre_match_features(sample_matches())
    # Before match 2, A has one win (3 pts, 2 goals scored); B has one loss.
    assert result.loc[1, "home_form_points"] == 0
    assert result.loc[1, "away_form_points"] == 3
    assert result.loc[1, "away_form_goals_for"] == 2


def test_outcome_labels_are_consistent():
    result = add_pre_match_features(sample_matches())
    assert result["result"].tolist() == [1, 0, -1]
