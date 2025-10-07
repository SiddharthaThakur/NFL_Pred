#!/usr/bin/env python3
"""
Quick calibration analysis - key issues only.
"""

import pandas as pd
import numpy as np
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
import sys
sys.path.insert(0, 'src')

from ensemble_trainer import NFLEnsembleTrainer

def quick_analysis():
    """Quick analysis of calibration vs no calibration."""
    
    print("🔍 QUICK CALIBRATION ANALYSIS")
    print("=" * 50)
    
    # Load data
    df = pd.read_csv("data/processed/final_data_toTrain.csv")
    feature_cols = [
        'epa_offense_diff', 'epa_defense_diff', 'defensive_turnover_diff',
        'pressure_rate_diff', 'rest_advantage', 'is_early_season', 'is_team_a_home'
    ]
    
    X = df[feature_cols]
    y = df['team_a_win']
    
    # Simple train/test split (80/20)
    split_idx = int(0.8 * len(df))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    print(f"📊 Train: {len(X_train)}, Test: {len(X_test)}")
    
    # Test both models (quick training)
    results = {}
    
    for cal_setting, cal_name in [(True, "With Calibration"), (False, "No Calibration")]:
        print(f"\n🤖 Testing: {cal_name}")
        
        trainer = NFLEnsembleTrainer(
            random_state=42, 
            use_calibration=cal_setting,
            calibration_method='sigmoid'
        )
        
        # Quick training (2 folds minimum)
        trainer.train_ensemble(X_train, y_train, cv_folds=2)
        
        # Get predictions
        y_prob = trainer.predict_proba(X_test)[:, 1]
        y_pred = trainer.predict(X_test)
        
        # Calculate metrics
        metrics = {
            'roc_auc': roc_auc_score(y_test, y_prob),
            'brier_score': brier_score_loss(y_test, y_prob),
            'log_loss': log_loss(y_test, y_prob),
            'accuracy': (y_pred == y_test).mean(),
            'prob_range': y_prob.max() - y_prob.min(),
            'prob_std': y_prob.std(),
            'avg_confidence': np.mean(np.maximum(y_prob, 1-y_prob)),
            'extreme_preds': np.mean((y_prob > 0.9) | (y_prob < 0.1)),
            'high_conf': np.mean(np.maximum(y_prob, 1-y_prob) > 0.7)
        }
        
        results[cal_name] = metrics
        
        print(f"  ROC AUC: {metrics['roc_auc']:.3f}")
        print(f"  Brier Score: {metrics['brier_score']:.3f}")
        print(f"  Probability Range: {metrics['prob_range']:.3f}")
        print(f"  High Confidence (>70%): {metrics['high_conf']:.1%}")
        print(f"  Extreme Predictions (>90% or <10%): {metrics['extreme_preds']:.1%}")
    
    # Compare results
    print(f"\n📊 COMPARISON:")
    print("-" * 50)
    
    cal = results["With Calibration"]
    no_cal = results["No Calibration"]
    
    print(f"{'Metric':<20} {'Calibrated':<12} {'No Calib.':<12} {'Winner'}")
    print("-" * 50)
    
    comparisons = [
        ('ROC AUC', 'roc_auc', 'higher'),
        ('Brier Score', 'brier_score', 'lower'),
        ('Prob Range', 'prob_range', 'higher'),
        ('High Confidence', 'high_conf', 'higher'),
        ('Extreme Preds', 'extreme_preds', 'context')
    ]
    
    for metric_name, metric_key, better in comparisons:
        cal_val = cal[metric_key]
        no_cal_val = no_cal[metric_key]
        
        if better == 'higher':
            winner = 'No Calib.' if no_cal_val > cal_val else 'Calibrated'
        elif better == 'lower':
            winner = 'No Calib.' if no_cal_val < cal_val else 'Calibrated'
        else:  # context dependent
            winner = 'Depends'
        
        print(f"{metric_name:<20} {cal_val:<12.3f} {no_cal_val:<12.3f} {winner}")
    
    # Analysis
    print(f"\n🎯 ANALYSIS:")
    
    # Check if no calibration is problematic
    issues = []
    
    # Issue 1: Too many extreme predictions
    if no_cal['extreme_preds'] > 0.2:  # >20% extreme predictions
        issues.append(f"High extreme predictions: {no_cal['extreme_preds']:.1%}")
    
    # Issue 2: Much worse Brier score
    if no_cal['brier_score'] > cal['brier_score'] * 1.1:  # >10% worse
        issues.append(f"Worse Brier score: {no_cal['brier_score']:.3f} vs {cal['brier_score']:.3f}")
    
    # Issue 3: Much worse log loss
    if no_cal['log_loss'] > cal['log_loss'] * 1.1:  # >10% worse
        issues.append(f"Worse log loss: {no_cal['log_loss']:.3f} vs {cal['log_loss']:.3f}")
    
    if len(issues) == 0:
        print("✅ NO MAJOR ISSUES - Safe to use no calibration")
        print("Benefits:")
        print(f"  • {no_cal['prob_range']:.0%} probability range vs {cal['prob_range']:.0%}")
        print(f"  • {no_cal['high_conf']:.0%} high confidence games vs {cal['high_conf']:.0%}")
        
    else:
        print("⚠️ POTENTIAL ISSUES FOUND:")
        for issue in issues:
            print(f"  • {issue}")
        
        if len(issues) <= 2:
            print("\n💡 RECOMMENDATION: Proceed with caution")
            print("  • Monitor predictions in production")
            print("  • Consider confidence thresholds")
        else:
            print("\n🚨 RECOMMENDATION: Keep calibration")
    
    return results

if __name__ == "__main__":
    results = quick_analysis()