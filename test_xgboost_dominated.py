#!/usr/bin/env python3
"""
Test XGBoost-dominated ensemble (99% weight) with and without calibration.

This tests:
1. XGBoost 99% + sigmoid calibration
2. XGBoost 99% + no calibration  
3. Comparison of probability spreads
"""

import pandas as pd
import numpy as np
import sys
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.insert(0, 'src')

from ensemble_trainer import NFLEnsembleTrainer
from prediction_utils import NFLPredictor

def load_data():
    """Load training and prediction data."""
    # Training data
    df = pd.read_csv("data/processed/final_data_toTrain.csv")
    feature_cols = [
        'epa_offense_diff', 'epa_defense_diff', 'defensive_turnover_diff',
        'pressure_rate_diff', 'rest_advantage', 'is_early_season', 'is_team_a_home'
    ]
    X = df[feature_cols]
    y = df['team_a_win']
    
    # Prediction data
    prediction_data = pd.read_csv("data/processed/week5_2025_prediction_data.csv")
    
    return X, y, prediction_data

def test_ensemble_config(X, y, prediction_data, use_calibration=True, calibration_method='sigmoid'):
    """Test a specific ensemble configuration."""
    
    config_name = f"{'No' if not use_calibration else calibration_method.title()} Calibration"
    print(f"\n🧪 TESTING: XGBoost 99% + {config_name}")
    print("=" * 60)
    
    # Create trainer
    trainer = NFLEnsembleTrainer(
        random_state=42, 
        use_calibration=use_calibration,
        calibration_method=calibration_method
    )
    
    # Train quickly (3 folds)
    validation_scores = trainer.train_ensemble(X, y, cv_folds=3)
    
    # Show weights
    print(f"\n⚖️ Ensemble Weights:")
    for model_name, weight in trainer.ensemble_weights.items():
        marker = " 🌳" if model_name == "xgboost" else ""
        print(f"  • {model_name}: {weight:.1%}{marker}")
    
    # Test on Week 5
    temp_model_path = f"temp_model_{config_name.lower().replace(' ', '_')}.pkl"
    trainer.save_model(temp_model_path)
    
    predictor = NFLPredictor(temp_model_path)
    predictions = predictor.predict_games(prediction_data, return_probabilities=True)
    
    # Show key results
    print(f"\n📊 Week 5 Results:")
    print(f"  • Range: {predictions['confidence'].min():.1%} - {predictions['confidence'].max():.1%}")
    print(f"  • Average: {predictions['confidence'].mean():.1%}")
    print(f"  • Std Dev: {predictions['confidence'].std():.1%}")
    print(f"  • >60% confidence: {(predictions['confidence'] > 0.6).sum()}/{len(predictions)}")
    print(f"  • >70% confidence: {(predictions['confidence'] > 0.7).sum()}/{len(predictions)}")
    
    # Show key games
    key_games = {
        '2025_05_NE_BUF': 'NE @ BUF',
        '2025_05_SF_LA': 'SF @ LA', 
        '2025_05_KC_JAX': 'KC @ JAX'
    }
    
    print(f"\n🎮 Key Games:")
    for game_id, game_name in key_games.items():
        game = predictions[predictions['game_id'] == game_id]
        if not game.empty:
            g = game.iloc[0]
            print(f"  • {game_name}: {g['predicted_winner']} ({g['confidence']:.1%})")
    
    # Clean up
    os.remove(temp_model_path)
    
    return predictions

def compare_results(results_with_cal, results_no_cal):
    """Compare the two approaches."""
    print(f"\n📈 COMPARISON SUMMARY")
    print("=" * 60)
    
    print(f"{'Metric':<20} {'With Sigmoid':<15} {'No Calibration':<15} {'Winner'}")
    print("-" * 60)
    
    # Range comparison
    range_with = results_with_cal['confidence'].max() - results_with_cal['confidence'].min()
    range_no = results_no_cal['confidence'].max() - results_no_cal['confidence'].min()
    
    print(f"{'Range':<20} {range_with:.1%}{'':>6} {range_no:.1%}{'':>6} {'No Cal' if range_no > range_with else 'Sigmoid'}")
    
    # Average comparison
    avg_with = results_with_cal['confidence'].mean()
    avg_no = results_no_cal['confidence'].mean()
    
    print(f"{'Average':<20} {avg_with:.1%}{'':>6} {avg_no:.1%}{'':>6} {'No Cal' if avg_no > 0.55 else 'Sigmoid'}")
    
    # Std dev comparison  
    std_with = results_with_cal['confidence'].std()
    std_no = results_no_cal['confidence'].std()
    
    print(f"{'Std Deviation':<20} {std_with:.1%}{'':>6} {std_no:.1%}{'':>6} {'No Cal' if std_no > std_with else 'Sigmoid'}")
    
    # High confidence games
    high_with = (results_with_cal['confidence'] > 0.7).sum()
    high_no = (results_no_cal['confidence'] > 0.7).sum()
    
    print(f"{'High Conf (>70%)':<20} {high_with:>6} {high_no:>12} {'No Cal' if high_no > high_with else 'Sigmoid'}")
    
    print(f"\n🎯 RECOMMENDATION:")
    if range_no > range_with and std_no > std_with:
        print("✅ Use NO CALIBRATION - Better probability spreads")
    elif range_with > range_no:
        print("✅ Use SIGMOID CALIBRATION - Better probability spreads") 
    else:
        print("🤔 Results are similar - either approach works")

def main():
    """Main test function."""
    print("🚀 XGBOOST-DOMINATED ENSEMBLE TEST")
    print("=" * 70)
    print(f"📅 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"🎯 Testing XGBoost 99% weight with different calibration options")
    
    try:
        # Load data
        print(f"\n📂 Loading data...")
        X, y, prediction_data = load_data()
        print(f"✅ Training samples: {len(X)}")
        print(f"✅ Week 5 games: {len(prediction_data['game_id'].unique())}")
        
        # Test with sigmoid calibration
        results_with_cal = test_ensemble_config(
            X, y, prediction_data, 
            use_calibration=True, 
            calibration_method='sigmoid'
        )
        
        # Test without calibration
        results_no_cal = test_ensemble_config(
            X, y, prediction_data, 
            use_calibration=False
        )
        
        # Compare results
        compare_results(results_with_cal, results_no_cal)
        
        return results_with_cal, results_no_cal
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return None, None

if __name__ == "__main__":
    results_with_cal, results_no_cal = main()