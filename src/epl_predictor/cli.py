import argparse
from pathlib import Path
from sklearn.metrics import accuracy_score, classification_report
from .data import load_matches
from .features import add_pre_match_features, FEATURES, TARGET
from .model import train_model, save_model, predict_match

ROOT = Path(__file__).resolve().parents[2]
def main():
    parser = argparse.ArgumentParser(description="Train and run the EPL match outcome model.")
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train", help="Train and evaluate the model")
    train.add_argument("--data", default=str(ROOT / "data/processed/matches.csv"))
    train.add_argument("--model", default=str(ROOT / "models/epl_random_forest.joblib"))
    pred = sub.add_parser("predict", help="Predict a fixture using the saved model")
    pred.add_argument("--model", default=str(ROOT / "models/epl_random_forest.joblib"))
    pred.add_argument("--home", required=True)
    pred.add_argument("--away", required=True)
    pred.add_argument("--season", default="2024")
    pred.add_argument("--game-week", type=int, default=1)
    args = parser.parse_args()
    if args.command == "train":
        raw = load_matches(args.data)
        data = add_pre_match_features(raw)
        # Chronological holdout: the latest 20% of fixtures are kept out of training.
        split = int(len(data) * .8)
        from .model import build_pipeline
        model = build_pipeline()
        model.fit(data.iloc[:split][FEATURES], data.iloc[:split][TARGET])
        pred_y = model.predict(data.iloc[split:][FEATURES])
        print(f"Holdout accuracy: {accuracy_score(data.iloc[split:][TARGET], pred_y):.4f}")
        print(classification_report(data.iloc[split:][TARGET], pred_y, target_names=["Away win", "Draw", "Home win"], zero_division=0))
        final_model = train_model(data)
        save_model(final_model, args.model)
        print(f"Saved model: {args.model}")
    else:
        from .model import load_model
        model = load_model(args.model)
        result = predict_match(model, args.home, args.away, args.season, args.game_week)
        for outcome, probability in result.items():
            print(f"{outcome}: {probability:.1%}")
if __name__ == "__main__":
    main()