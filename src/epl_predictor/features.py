import pandas as pd

CATEGORICAL_FEATURES = ["home_team", "away_team", "season"]
NUMERIC_FEATURES = [
    "game_week", "home_form_points", "away_form_points",
    "home_form_goals_for", "home_form_goals_against",
    "away_form_goals_for", "away_form_goals_against",
]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
TARGET = "result"

def add_pre_match_features(matches: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """Create features using only matches played before each fixture."""
    if window < 1:
        raise ValueError("window must be >= 1")
    df = matches.copy().sort_values("date").reset_index(drop=True)
    history: dict[str, list[tuple[int, int, int]]] = {}
    rows = []
    for _, match in df.iterrows():
        home, away = str(match.home_team), str(match.away_team)
        def summary(team):
            previous = history.get(team, [])[-window:]
            if not previous:
                return (0.0, 0.0, 0.0)
            points = sum(item[0] for item in previous) / len(previous)
            gf = sum(item[1] for item in previous) / len(previous)
            ga = sum(item[2] for item in previous) / len(previous)
            return points, gf, ga
        hp, hgf, hga = summary(home)
        ap, agf, aga = summary(away)
        row = {
            "home_team": home, "away_team": away,
            "season": str(match.season),
            "game_week": float(match.game_week),
            "home_form_points": hp, "away_form_points": ap,
            "home_form_goals_for": hgf, "home_form_goals_against": hga,
            "away_form_goals_for": agf, "away_form_goals_against": aga,
            "result": 1 if match.home_goals > match.away_goals else (-1 if match.home_goals < match.away_goals else 0),
        }
        rows.append(row)
        hg, ag = int(match.home_goals), int(match.away_goals)
        history.setdefault(home, []).append((3 if hg > ag else 1 if hg == ag else 0, hg, ag))
        history.setdefault(away, []).append((3 if ag > hg else 1 if hg == ag else 0, ag, hg))
    return pd.DataFrame(rows)