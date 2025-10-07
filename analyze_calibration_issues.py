#!/usr/bin/env python3
"""
Analyze potential issues with removing calibration from the ensemble.

This script tests:
1. Calibration quality (reliability)
2. Brier score comparison
3. Log loss comparison  
4. Probability distribution analysis
5. Edge case scenarios
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
import sys
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.insert(0, 'src')

from ensemble_trainer import NFLEnsembleTrainer

def load_and_split_data():
    """Load data and create train/test split for calibration analysis."""
    print("📂 Loading and splitting data...")
    
    df = pd.read_csv("data/processed/final_data_toTrain.csv")
    
    feature_cols = [
        'epa_offense_diff', 'epa_defense_diff', 'defensive_turnover_diff',
        'pressure_rate_diff', 'rest_advantage', 'is_early_season', 'is_team_a_home'
    ]
    
    X = df[feature_cols]
    y = df['team_a_win']
    
    # Use temporal split (last 20% of data as test)
    split_idx = int(0.8 * len(df))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    print(f"✅ Train: {len(X_train)} samples")
    print(f"✅ Test: {len(X_test)} samples")
    
    return X_train, X_test, y_train, y_test

def train_and_compare_models(X_train, X_test, y_train, y_test):
    """Train models with and without calibration and compare."""
    
    print(f"\n🤖 TRAINING MODELS FOR COMPARISON")
    print("=" * 60)
    
    results = {}
    
    # Model 1: With calibration (sigmoid)
    print(f"\n1️⃣ Training with sigmoid calibration...")
    trainer_cal = NFLEnsembleTrainer(
        random_state=42, 
        use_calibration=True, 
        calibration_method='sigmoid'
    )
    trainer_cal.train_ensemble(X_train, y_train, cv_folds=3)
    
    # Predictions with calibration
    y_prob_cal = trainer_cal.predict_proba(X_test)[:, 1]
    y_pred_cal = trainer_cal.predict(X_test)
    
    results['calibrated'] = {
        'probabilities': y_prob_cal,
        'predictions': y_pred_cal,
        'trainer': trainer_cal
    }
    
    # Model 2: Without calibration  
    print(f"\n2️⃣ Training without calibration...")
    trainer_raw = NFLEnsembleTrainer(
        random_state=42, 
        use_calibration=False
    )
    trainer_raw.train_ensemble(X_train, y_train, cv_folds=3)
    
    # Predictions without calibration
    y_prob_raw = trainer_raw.predict_proba(X_test)[:, 1]
    y_pred_raw = trainer_raw.predict(X_test)
    
    results['raw'] = {
        'probabilities': y_prob_raw,
        'predictions': y_pred_raw, 
        'trainer': trainer_raw
    }
    
    return results, y_test

def analyze_calibration_quality(results, y_test):
    """Analyze calibration quality using reliability diagrams."""
    
    print(f"\n📊 CALIBRATION QUALITY ANALYSIS")
    print("=" * 60)
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    for idx, (name, data) in enumerate(results.items()):
        y_prob = data['probabilities']
        
        # Calculate calibration curve
        fraction_of_positives, mean_predicted_value = calibration_curve(
            y_test, y_prob, n_bins=10
        )
        
        # Plot reliability diagram
        ax = axes[idx]
        ax.plot(mean_predicted_value, fraction_of_positives, "s-", 
                label=f"{name.title()} Model", markersize=8)
        ax.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated")
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Fraction of Positives")
        ax.set_title(f"Reliability Diagram - {name.title()}")
        ax.legend()
        ax.grid(alpha=0.3)
        
        # Calculate calibration error (ECE - Expected Calibration Error)
        calibration_error = np.mean(np.abs(fraction_of_positives - mean_predicted_value))
        
        print(f"\n{name.title()} Model:")
        print(f"  • Calibration Error (ECE): {calibration_error:.3f}")
        print(f"  • Lower is better (perfect = 0.000)")
        
        # Additional statistics
        print(f"  • Probability range: {y_prob.min():.3f} - {y_prob.max():.3f}")
        print(f"  • Mean probability: {y_prob.mean():.3f}")
        print(f"  • Std deviation: {y_prob.std():.3f}")
    
    plt.tight_layout()
    plt.savefig('calibration_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()

def compare_performance_metrics(results, y_test):
    """Compare performance metrics between calibrated and raw models."""
    
    print(f"\n📈 PERFORMANCE METRICS COMPARISON")
    print("=" * 60)
    
    metrics_comparison = []
    
    for name, data in results.items():
        y_prob = data['probabilities']
        y_pred = data['predictions']
        
        metrics = {
            'Model': name.title(),
            'ROC AUC': roc_auc_score(y_test, y_prob),
            'Brier Score': brier_score_loss(y_test, y_prob),
            'Log Loss': log_loss(y_test, y_prob),
            'Accuracy': (y_pred == y_test).mean(),
            'Avg Confidence': np.mean(np.maximum(y_prob, 1-y_prob)),
            'High Confidence (>70%)': np.mean(np.maximum(y_prob, 1-y_prob) > 0.7),
            'Extreme Predictions (>90%)': np.mean(np.maximum(y_prob, 1-y_prob) > 0.9)
        }
        
        metrics_comparison.append(metrics)
    
    # Create comparison table
    df_metrics = pd.DataFrame(metrics_comparison)
    
    print(f"\n{'Metric':<25} {'Calibrated':<12} {'Raw':<12} {'Winner'}")
    print("-" * 60)
    
    for metric in ['ROC AUC', 'Brier Score', 'Log Loss', 'Accuracy']:
        cal_val = df_metrics[df_metrics['Model'] == 'Calibrated'][metric].iloc[0]
        raw_val = df_metrics[df_metrics['Model'] == 'Raw'][metric].iloc[0]
        
        # Determine winner (lower is better for Brier Score and Log Loss)
        if metric in ['Brier Score', 'Log Loss']:
            winner = 'Raw' if raw_val < cal_val else 'Calibrated'
        else:
            winner = 'Raw' if raw_val > cal_val else 'Calibrated'
        
        print(f"{metric:<25} {cal_val:<12.3f} {raw_val:<12.3f} {winner}")
    
    # Additional analysis
    print(f"\n📊 Prediction Characteristics:")
    for _, row in df_metrics.iterrows():
        print(f"\n{row['Model']} Model:")
        print(f"  • Average confidence: {row['Avg Confidence']:.1%}")
        print(f"  • High confidence games: {row['High Confidence (>70%)']:.1%}")
        print(f"  • Extreme predictions: {row['Extreme Predictions (>90%)']:.1%}")
    
    return df_metrics

def identify_potential_issues(results, y_test):
    """Identify potential issues with removing calibration."""
    
    print(f"\n⚠️ POTENTIAL ISSUES ANALYSIS")
    print("=" * 60)
    
    raw_probs = results['raw']['probabilities']
    cal_probs = results['calibrated']['probabilities']
    
    issues = []
    
    # 1. Check for extreme predictions
    extreme_raw = np.sum((raw_probs > 0.95) | (raw_probs < 0.05))
    extreme_cal = np.sum((cal_probs > 0.95) | (cal_probs < 0.05))
    
    print(f"1️⃣ Extreme Predictions (>95% or <5%):")
    print(f"  • Raw model: {extreme_raw}/{len(raw_probs)} ({extreme_raw/len(raw_probs):.1%})")
    print(f"  • Calibrated: {extreme_cal}/{len(cal_probs)} ({extreme_cal/len(cal_probs):.1%})")
    
    if extreme_raw > extreme_cal * 2:
        issues.append("Raw model produces many extreme predictions")
        print(f"  ⚠️ Raw model has {extreme_raw/extreme_cal:.1f}x more extreme predictions")
    
    # 2. Check overconfidence
    # For perfectly calibrated model, avg(prob) should ≈ mean(actual)
    actual_rate = y_test.mean()
    raw_avg_prob = raw_probs.mean()
    cal_avg_prob = cal_probs.mean()
    
    print(f"\n2️⃣ Overconfidence Check:")
    print(f"  • Actual positive rate: {actual_rate:.3f}")
    print(f"  • Raw model avg prob: {raw_avg_prob:.3f} (diff: {abs(raw_avg_prob - actual_rate):.3f})")
    print(f"  • Calibrated avg prob: {cal_avg_prob:.3f} (diff: {abs(cal_avg_prob - actual_rate):.3f})")
    
    if abs(raw_avg_prob - actual_rate) > abs(cal_avg_prob - actual_rate) * 2:
        issues.append("Raw model shows significant overconfidence")
        print(f"  ⚠️ Raw model has worse probability calibration")
    
    # 3. Check for betting/decision making impact
    print(f"\n3️⃣ Decision Making Impact:")
    
    # Simulate betting with Kelly criterion
    for name, probs in [('Raw', raw_probs), ('Calibrated', cal_probs)]:
        # Kelly fraction = (bp - q) / b, where b=1 (even odds), p=prob, q=1-p
        kelly_fractions = np.maximum(0, 2*probs - 1)  # Simplified for even odds
        avg_kelly = kelly_fractions.mean()
        high_kelly = (kelly_fractions > 0.1).sum()
        
        print(f"  • {name} model - Avg Kelly fraction: {avg_kelly:.3f}")
        print(f"  • {name} model - High conviction bets (>10%): {high_kelly}")
    
    # 4. Check stability across confidence levels
    print(f"\n4️⃣ Stability Analysis:")
    
    for name, probs in [('Raw', raw_probs), ('Calibrated', cal_probs)]:
        # Check how many predictions fall in each confidence bucket
        low_conf = ((probs > 0.4) & (probs < 0.6)).sum()
        med_conf = (((probs >= 0.6) & (probs < 0.8)) | ((probs > 0.2) & (probs <= 0.4))).sum()
        high_conf = ((probs >= 0.8) | (probs <= 0.2)).sum()
        
        print(f"  • {name} - Low confidence (40-60%): {low_conf} ({low_conf/len(probs):.1%})")
        print(f"  • {name} - Med confidence (20-40%, 60-80%): {med_conf} ({med_conf/len(probs):.1%})")
        print(f"  • {name} - High confidence (<20%, >80%): {high_conf} ({high_conf/len(probs):.1%})")
    
    return issues

def generate_recommendations(issues, metrics_df):
    """Generate final recommendations based on analysis."""
    
    print(f"\n🎯 FINAL RECOMMENDATIONS")
    print("=" * 60)
    
    if len(issues) == 0:
        print("✅ NO MAJOR ISSUES FOUND with removing calibration")
        print("\nRecommendation: Proceed with no calibration")
        print("Benefits:")
        print("  • Better probability spreads")
        print("  • More decisive predictions")
        print("  • Simpler model pipeline")
        
    elif len(issues) <= 2:
        print("⚠️ MINOR ISSUES FOUND but acceptable")
        print(f"\nIssues identified:")
        for issue in issues:
            print(f"  • {issue}")
        
        print(f"\nRecommendation: Use raw model with monitoring")
        print("Mitigation strategies:")
        print("  • Monitor extreme predictions in production")
        print("  • Consider confidence thresholds for decisions")
        print("  • Regular recalibration with new data")
        
    else:
        print("🚨 SIGNIFICANT ISSUES FOUND")
        print(f"\nIssues identified:")
        for issue in issues:
            print(f"  • {issue}")
        
        print(f"\nRecommendation: Keep sigmoid calibration")
        print("Reasons:")
        print("  • Better probability reliability")
        print("  • Safer for decision making")
        print("  • More consistent predictions")

def main():
    """Main analysis function."""
    print("🔍 CALIBRATION REMOVAL IMPACT ANALYSIS")
    print("=" * 70)
    
    try:
        # Load and split data
        X_train, X_test, y_train, y_test = load_and_split_data()
        
        # Train both models
        results, y_test = train_and_compare_models(X_train, X_test, y_train, y_test)
        
        # Analyze calibration quality
        analyze_calibration_quality(results, y_test)
        
        # Compare performance metrics
        metrics_df = compare_performance_metrics(results, y_test)
        
        # Identify potential issues
        issues = identify_potential_issues(results, y_test)
        
        # Generate recommendations
        generate_recommendations(issues, metrics_df)
        
        return results, issues
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return None, None

if __name__ == "__main__":
    results, issues = main()