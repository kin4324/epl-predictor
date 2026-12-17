from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from .features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, FEATURES, TARGET

def build_pipeline() -> Pipeline:
    preprocess = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ("numeric", "passthrough", NUMERIC_FEATURES),
    ])
    return Pipeline([
        ("preprocess", preprocess),
        ("classifier", RandomForestClassifier(
            n_estimators=400, min_samples_leaf=2, class_weight="balanced",
            random_state=42, n_jobs=-1
        )),
    ])

def train_model(dataset: pd.DataFrame) -> Pipeline:
    model = build_pipeline()
    model.fit(dataset[FEATURES], dataset[TARGET])
    return model

def save_model(model: Pipeline, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)

def load_model(path: str | Path) -> Pipeline:
    return joblib.load(path)

def predict_match(model: Pipeline, home_team: str, away_team: str,
                  season: str, game_week: int = 1,
                  home_form=(0.0, 0.0, 0.0), away_form=(0.0, 0.0, 0.0)) -> dict:
    row = pd.DataFrame([{
        "home_team": home_team, "away_team": away_team, "season": str(season),
        "game_week": float(game_week),
        "home_form_points": home_form[0], "home_form_goals_for": home_form[1],
        "home_form_goals_against": home_form[2],
        "away_form_points": away_form[0], "away_form_goals_for": away_form[1],
        "away_form_goals_against": away_form[2],
    }])
    probabilities = model.predict_proba(row[FEATURES])[0]
    classes = model.named_steps["classifier"].classes_
    labels = {-1: "away_win", 0: "draw", 1: "home_win"}
    return {labels[int(label)]: float(prob) for label, prob in zip(classes, probabilities)}