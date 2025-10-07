#!/usr/bin/env python3
"""
Check if XGBoost needs calibration by analyzing its raw probability quality.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
import xgboost as xgb
import sys
sys.path.insert(0, 'src')

def check_xgboost_calibration():
    """Check XGBoost calibration quality."""
    
    print("🔍 XGBOOST CALIBRATION ANALYSIS")
    print("=" * 50)
    
    # Load data
    df = pd.read_csv("data/processed/final_data_toTrain.csv")
    feature_cols = [
        'epa_offense_diff', 'epa_defense_diff', 'defensive_turnover_diff',
        'pressure_rate_diff', 'rest_advantage', 'is_early_season', 'is_team_a_home'
    ]
    
    X = df[feature_cols]
    y = df['team_a_win']
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"📊 Train: {len(X_train)}, Test: {len(X_test)}")
    
    # Train raw XGBoost
    print(f"\n🌳 Training raw XGBoost...")
    
    xgb_model = xgb.XGBClassifier(
        random_state=42,
        eval_metric='logloss',
        verbosity=0
    )
    
    xgb_model.fit(X_train, y_train)
    
    # Get predictions
    y_prob = xgb_model.predict_proba(X_test)[:, 1]
    y_pred = xgb_model.predict(X_test)
    
    # Basic metrics
    print(f"\n📈 Basic Metrics:")
    print(f"  ROC AUC: {roc_auc_score(y_test, y_prob):.3f}")
    print(f"  Brier Score: {brier_score_loss(y_test, y_prob):.3f}")
    print(f"  Log Loss: {log_loss(y_test, y_prob):.3f}")
    print(f"  Accuracy: {(y_pred == y_test).mean():.3f}")
    
    # Probability distribution
    print(f"\n📊 Probability Distribution:")
    print(f"  Range: {y_prob.min():.3f} - {y_prob.max():.3f}")
    print(f"  Mean: {y_prob.mean():.3f}")
    print(f"  Std: {y_prob.std():.3f}")
    print(f"  Extreme predictions (>90% or <10%): {np.mean((y_prob > 0.9) | (y_prob < 0.1)):.1%}")
    print(f"  High confidence (>70%): {np.mean(np.maximum(y_prob, 1-y_prob) > 0.7):.1%}")
    
    # Calibration analysis
    print(f"\n🎯 Calibration Quality:")
    
    # Expected vs actual rates in probability bins
    actual_rate = y_test.mean()
    predicted_rate = y_prob.mean()
    
    print(f"  Actual positive rate: {actual_rate:.3f}")
    print(f"  Predicted average prob: {predicted_rate:.3f}")
    print(f"  Difference: {abs(actual_rate - predicted_rate):.3f}")
    
    # Reliability analysis
    try:
        fraction_of_positives, mean_predicted_value = calibration_curve(
            y_test, y_prob, n_bins=10
        )
        
        # Calculate Expected Calibration Error (ECE)
        bin_weights = np.histogram(y_prob, bins=10)[0] / len(y_prob)
        ece = np.sum(bin_weights * np.abs(fraction_of_positives - mean_predicted_value))
        
        print(f"  Expected Calibration Error (ECE): {ece:.3f}")
        print(f"  ECE Interpretation:")
        if ece < 0.05:
            print(f"    ✅ Excellent calibration (ECE < 0.05)")
        elif ece < 0.10:
            print(f"    ✅ Good calibration (ECE < 0.10)")  
        elif ece < 0.15:
            print(f"    ⚠️ Fair calibration (ECE < 0.15)")
        else:
            print(f"    🚨 Poor calibration (ECE > 0.15)")
            
        # Show bin-by-bin analysis
        print(f"\n📋 Bin-by-Bin Analysis:")
        print(f"{'Predicted':<12} {'Actual':<12} {'Count':<8} {'Error':<8}")
        print("-" * 45)
        
        for i, (pred_prob, actual_prob) in enumerate(zip(mean_predicted_value, fraction_of_positives)):
            bin_count = np.histogram(y_prob, bins=10)[0][i]
            error = abs(pred_prob - actual_prob)
            print(f"{pred_prob:<12.3f} {actual_prob:<12.3f} {bin_count:<8} {error:<8.3f}")
            
    except Exception as e:
        print(f"  Could not calculate detailed calibration: {e}")
    
    # NFL-specific analysis
    print(f"\n🏈 NFL-Specific Analysis:")
    
    # Check if predictions make sense for NFL context
    very_confident = np.sum((y_prob > 0.8) | (y_prob < 0.2))
    coin_flips = np.sum((y_prob > 0.45) & (y_prob < 0.55))
    
    print(f"  Very confident predictions (>80% or <20%): {very_confident} ({very_confident/len(y_prob):.1%})")
    print(f"  Coin flip games (45-55%): {coin_flips} ({coin_flips/len(y_prob):.1%})")
    
    # Recommendation
    print(f"\n🎯 CALIBRATION RECOMMENDATION:")
    
    issues = []
    
    if ece > 0.10:
        issues.append(f"High calibration error: {ece:.3f}")
    
    if abs(actual_rate - predicted_rate) > 0.05:
        issues.append(f"Large bias: {abs(actual_rate - predicted_rate):.3f}")
        
    if np.mean((y_prob > 0.95) | (y_prob < 0.05)) > 0.10:
        issues.append(f"Too many extreme predictions: {np.mean((y_prob > 0.95) | (y_prob < 0.05)):.1%}")
    
    if len(issues) == 0:
        print("✅ XGBoost is well-calibrated - NO CALIBRATION NEEDED")
        print("Benefits of skipping calibration:")
        print("  • Preserves probability spreads")
        print("  • Faster training and prediction")
        print("  • Simpler pipeline")
        print("  • Raw XGBoost probabilities are trustworthy")
        
    elif len(issues) <= 1:
        print("⚠️ Minor calibration issues - CALIBRATION OPTIONAL")
        print("Issues found:")
        for issue in issues:
            print(f"  • {issue}")
        print("You can proceed without calibration for better spreads")
        
    else:
        print("🚨 Calibration issues found - RECOMMEND CALIBRATION")
        print("Issues found:")
        for issue in issues:
            print(f"  • {issue}")
    
    return y_prob, y_test, ece

if __name__ == "__main__":
    y_prob, y_test, ece = check_xgboost_calibration()