# Quick test: XGBoost alone without ensemble
import joblib
import pandas as pd
import numpy as np

# Load model and data
model_data = joblib.load("models/production/nfl_ensemble_production_20251004_1909.pkl")
prediction_data = pd.read_csv("data/processed/week5_2025_prediction_data.csv")

# Get raw XGBoost model (before calibration)
xgb_calibrated = model_data['models']['xgboost']
raw_xgb = xgb_calibrated.calibrated_classifiers_[0]

# Test on NE @ BUF game
buf_ne_data = prediction_data[prediction_data['game_id'] == '2025_05_NE_BUF']
X = buf_ne_data[model_data['feature_names']]

# Raw XGBoost prediction
raw_pred = raw_xgb.predict_proba(X)[:, 1]
avg_pred = np.mean(raw_pred)

print(f"NE @ BUF - Raw XGBoost prediction: {avg_pred:.1%}")
print(f"This should show Buffalo heavily favored!")

# Test all games with raw XGBoost
print("\nAll Week 5 games - Raw XGBoost:")
for game_id in prediction_data['game_id'].unique():
    game_data = prediction_data[prediction_data['game_id'] == game_id]
    X_game = game_data[model_data['feature_names']]
    pred = np.mean(raw_xgb.predict_proba(X_game)[:, 1])
    
    game_info = game_data.iloc[0]
    home_win_prob = pred if game_info['is_team_a_home'] == 1 else (1 - pred)
    
    print(f"{game_info['away_team']} @ {game_info['home_team']}: {home_win_prob:.1%} ({'HOME' if home_win_prob > 0.5 else 'AWAY'} favored)")