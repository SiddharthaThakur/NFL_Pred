#!/usr/bin/env python3
"""
Investigation tool for ensemble shrinkage in NFL predictions.

This script helps diagnose why ensemble predictions are clustering around 50%
and compares individual model outputs to understand the shrinkage effect.
"""

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import TimeSeriesSplit
import warnings
warnings.filterwarnings('ignore')

def load_model_and_data():
    """Load the latest model and Week 5 prediction data."""
    # Load model
    model_path = "models/production/nfl_ensemble_production_20251004_1909.pkl"
    model_data = joblib.load(model_path)
    
    # Load prediction data
    prediction_data = pd.read_csv("data/processed/week5_2025_prediction_data.csv")
    
    return model_data, prediction_data

def analyze_individual_models(model_data, prediction_data):
    """Compare predictions from individual models vs ensemble."""
    
    print("🔍 INDIVIDUAL MODEL ANALYSIS")
    print("=" * 60)
    
    # Get feature columns
    feature_names = model_data['feature_names']
    X = prediction_data[feature_names]
    
    # Get individual models
    individual_models = model_data['models']
    ensemble = model_data['ensemble']
    
    # Prepare results
    results = []
    
    # Test a few specific games
    test_games = ['2025_05_NE_BUF', '2025_05_KC_JAX', '2025_05_DET_CIN']
    
    for game_id in test_games:
        game_rows = prediction_data[prediction_data['game_id'] == game_id]
        if len(game_rows) == 0:
            continue
            
        print(f"\n🎮 GAME: {game_id}")
        print(f"   {game_rows.iloc[0]['away_team']} @ {game_rows.iloc[0]['home_team']}")
        
        # Get predictions for both rows of this game
        game_X = X[prediction_data['game_id'] == game_id]
        
        # Individual model predictions
        model_preds = {}
        for model_name, model in individual_models.items():
            if model_name == 'logistic_regression':
                # Use scaled data for logistic regression
                scaler = model_data['scaler']
                game_X_scaled = scaler.transform(game_X)
                proba = model.predict_proba(game_X_scaled)[:, 1]
            else:
                proba = model.predict_proba(game_X)[:, 1]
            
            # Average the two predictions (ensemble approach)
            avg_proba = np.mean(proba)
            model_preds[model_name] = avg_proba
            
            print(f"   {model_name:15}: {avg_proba:.1%}")
        
        # Ensemble prediction
        ensemble_proba = ensemble.predict_proba(game_X)[:, 1]
        ensemble_avg = np.mean(ensemble_proba)
        print(f"   {'Ensemble':15}: {ensemble_avg:.1%}")
        
        # Calculate spread
        min_pred = min(model_preds.values())
        max_pred = max(model_preds.values())
        spread = max_pred - min_pred
        print(f"   {'Spread':15}: {spread:.1%} (range: {min_pred:.1%} - {max_pred:.1%})")
        
        results.append({
            'game_id': game_id,
            'ensemble_pred': ensemble_avg,
            'spread': spread,
            **model_preds
        })
    
    return pd.DataFrame(results)

def analyze_calibration_effect(model_data, prediction_data):
    """Check if isotonic calibration is causing shrinkage."""
    
    print(f"\n🔧 CALIBRATION ANALYSIS")
    print("=" * 60)
    
    feature_names = model_data['feature_names']
    X = prediction_data[feature_names]
    
    # Compare raw vs calibrated predictions for XGBoost
    xgb_calibrated = model_data['models']['xgboost']
    
    # Try to access raw model (before calibration)
    try:
        # CalibratedClassifierCV stores base estimator
        raw_xgb = xgb_calibrated.calibrated_classifiers_[0]
        
        print(f"✅ Successfully accessed raw XGBoost model")
        
        # Get raw predictions
        raw_preds = raw_xgb.predict_proba(X)[:, 1]
        calibrated_preds = xgb_calibrated.predict_proba(X)[:, 1]
        
        print(f"\n📊 XGBoost Predictions Comparison:")
        print(f"   Raw predictions range: {raw_preds.min():.3f} - {raw_preds.max():.3f}")
        print(f"   Calibrated range:      {calibrated_preds.min():.3f} - {calibrated_preds.max():.3f}")
        print(f"   Raw std dev:           {raw_preds.std():.3f}")
        print(f"   Calibrated std dev:    {calibrated_preds.std():.3f}")
        
        # Show specific examples
        print(f"\n🎯 Sample Predictions:")
        for i in range(min(5, len(raw_preds))):
            print(f"   Sample {i+1}: Raw={raw_preds[i]:.3f}, Calibrated={calibrated_preds[i]:.3f}")
        
        return raw_preds, calibrated_preds
        
    except Exception as e:
        print(f"❌ Could not access raw model: {e}")
        return None, None

def suggest_improvements():
    """Suggest specific improvements to reduce ensemble shrinkage."""
    
    print(f"\n💡 IMPROVEMENT SUGGESTIONS")
    print("=" * 60)
    
    print(f"🎯 **Problem Identified**: Ensemble shrinkage from multiple factors:")
    print(f"   1. Isotonic calibration pulling predictions toward center")
    print(f"   2. Weighted averaging reducing variance")
    print(f"   3. Conservative model training")
    
    print(f"\n🔧 **Immediate Fixes**:")
    print(f"   1. **Try XGBoost alone** - Remove ensemble averaging")
    print(f"   2. **Remove calibration** - Use raw probabilities")  
    print(f"   3. **Adjust ensemble weights** - Give more weight to confident models")
    print(f"   4. **Use temperature scaling** instead of isotonic calibration")
    
    print(f"\n📈 **Model Training Improvements**:")
    print(f"   1. **Hyperparameter tuning** - Allow more extreme predictions")
    print(f"   2. **Different loss functions** - Focus on separation")
    print(f"   3. **Class weights** - Better handle imbalanced scenarios")
    
    print(f"\n⚡ **Quick Test**: Try XGBoost alone on the NE @ BUF game:")
    print(f"   - Load raw XGBoost model")
    print(f"   - Make prediction without calibration/ensemble")
    print(f"   - Should show Buffalo heavily favored (70-80%)")

def create_improved_predictor():
    """Create code for testing XGBoost alone."""
    
    code = '''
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
print("\\nAll Week 5 games - Raw XGBoost:")
for game_id in prediction_data['game_id'].unique():
    game_data = prediction_data[prediction_data['game_id'] == game_id]
    X_game = game_data[model_data['feature_names']]
    pred = np.mean(raw_xgb.predict_proba(X_game)[:, 1])
    
    game_info = game_data.iloc[0]
    home_win_prob = pred if game_info['is_team_a_home'] == 1 else (1 - pred)
    
    print(f"{game_info['away_team']} @ {game_info['home_team']}: {home_win_prob:.1%}")
'''
    
    return code

def main():
    """Main analysis function."""
    print("🔍 NFL ENSEMBLE SHRINKAGE INVESTIGATION")
    print("=" * 70)
    
    try:
        # Load data
        model_data, prediction_data = load_model_and_data()
        print("✅ Data loaded successfully")
        
        # Analyze individual models
        results = analyze_individual_models(model_data, prediction_data)
        
        # Check calibration effect
        raw_preds, cal_preds = analyze_calibration_effect(model_data, prediction_data)
        
        # Provide suggestions
        suggest_improvements()
        
        # Create test code
        print(f"\n🧪 **TEST CODE TO RUN**:")
        print("=" * 60)
        test_code = create_improved_predictor()
        print(test_code)
        
        return results
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    results = main()