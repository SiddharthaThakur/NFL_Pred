#!/usr/bin/env python3
"""
Test the improved ensemble with sigmoid calibration and new weights.

This script trains a new ensemble model with:
- Sigmoid calibration instead of isotonic 
- XGBoost: 60% weight (90% if best)
- Best model: 30% weight (if not XGBoost)
- Others: 10% split
- Removed LightGBM and CatBoost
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

def load_training_data():
    """Load the training dataset."""
    print("📂 Loading training data...")
    
    try:
        # Load the processed dataset
        df = pd.read_csv("data/processed/final_data_toTrain.csv")
        print(f"✅ Loaded {len(df)} training samples")
        
        # Prepare features and target
        feature_cols = [
            'epa_offense_diff', 'epa_defense_diff', 'defensive_turnover_diff',
            'pressure_rate_diff', 'rest_advantage', 'is_early_season', 'is_team_a_home'
        ]
        
        X = df[feature_cols]
        y = df['team_a_win']
        
        print(f"📊 Features: {len(feature_cols)}")
        print(f"🎯 Target distribution: {y.value_counts().to_dict()}")
        
        return X, y
        
    except FileNotFoundError:
        print("❌ Training data not found!")
        print("Please run the data preparation notebooks first.")
        raise

def train_improved_ensemble():
    """Train the improved ensemble model."""
    print("\n🤖 TRAINING IMPROVED ENSEMBLE")
    print("=" * 50)
    
    # Load data
    X, y = load_training_data()
    
    # Create trainer
    trainer = NFLEnsembleTrainer(random_state=42)
    
    print("🔧 Configuration:")
    print("  • Models: XGBoost, Random Forest, Logistic Regression")
    print("  • Calibration: Sigmoid (instead of isotonic)")
    print("  • Weights: XGBoost=60%, Best=30%, Others=10%")
    print("  • If XGBoost is best: XGBoost=90%, Others=5%")
    
    # Train ensemble (skip hyperparameter optimization for speed)
    print("\n🚀 Training ensemble...")
    validation_scores = trainer.train_ensemble(X, y, cv_folds=3)
    
    # Show results
    print(f"\n📊 Validation Results:")
    for metric, score in validation_scores.items():
        if 'mean' in metric:
            print(f"  • {metric.replace('_mean', '').title()}: {score:.3f}")
    
    # Show ensemble weights
    print(f"\n⚖️ Ensemble Weights:")
    print(f"  • Best model: {trainer.best_model_name}")
    for model_name, weight in trainer.ensemble_weights.items():
        marker = " 🥇" if model_name == trainer.best_model_name else ""
        marker += " 🌳" if model_name == "xgboost" else ""
        print(f"  • {model_name}: {weight:.1%}{marker}")
    
    return trainer

def test_on_week5(trainer):
    """Test the improved ensemble on Week 5 data."""
    print(f"\n🔮 TESTING ON WEEK 5 DATA")
    print("=" * 50)
    
    # Load prediction data
    prediction_data = pd.read_csv("data/processed/week5_2025_prediction_data.csv")
    
    # Save improved model temporarily
    temp_model_path = "temp_improved_model.pkl"
    trainer.save_model(temp_model_path)
    
    # Make predictions
    predictor = NFLPredictor(temp_model_path)
    predictions = predictor.predict_games(prediction_data, return_probabilities=True)
    
    # Show results
    print(f"🎮 Week 5 Predictions (Improved Ensemble):")
    print("=" * 60)
    
    # Sort by confidence
    sorted_preds = predictions.sort_values('confidence', ascending=False)
    
    for idx, (_, game) in enumerate(sorted_preds.iterrows(), 1):
        confidence = game['confidence']
        
        if confidence > 0.70:
            emoji = "🔥"
            level = "HIGH"
        elif confidence > 0.60:
            emoji = "⚡"
            level = "GOOD"
        elif confidence > 0.55:
            emoji = "🎯"
            level = "MEDIUM"
        else:
            emoji = "🤔"
            level = "LOW"
        
        print(f"{idx:2d}. {game['away_team']:3s} @ {game['home_team']:3s} | "
              f"Winner: {game['predicted_winner']:3s} {emoji} | "
              f"Conf: {confidence:.1%} | "
              f"Home: {game['home_win_probability']:.1%}")
    
    # Summary
    print(f"\n📈 SUMMARY:")
    print(f"  • Average confidence: {predictions['confidence'].mean():.1%}")
    print(f"  • Range: {predictions['confidence'].min():.1%} - {predictions['confidence'].max():.1%}")
    print(f"  • High confidence (>70%): {(predictions['confidence'] > 0.7).sum()}/{len(predictions)}")
    print(f"  • Medium+ confidence (>60%): {(predictions['confidence'] > 0.6).sum()}/{len(predictions)}")
    
    # Compare specific games
    print(f"\n🆚 KEY GAME COMPARISONS:")
    key_games = ['2025_05_NE_BUF', '2025_05_SF_LA', '2025_05_KC_JAX']
    
    for game_id in key_games:
        game = predictions[predictions['game_id'] == game_id]
        if not game.empty:
            g = game.iloc[0]
            print(f"  • {g['away_team']} @ {g['home_team']}: {g['predicted_winner']} ({g['confidence']:.1%})")
    
    # Clean up
    os.remove(temp_model_path)
    
    return predictions

def compare_to_old_ensemble():
    """Compare to the old ensemble results."""
    print(f"\n📊 COMPARISON TO OLD ENSEMBLE")
    print("=" * 50)
    
    print("🔴 Old Ensemble (Isotonic + Heavy Weights):")
    print("  • Range: 50.2% - 58.9%")
    print("  • Average: 54.5%")
    print("  • High confidence games: 0/14")
    print("  • NE @ BUF: NE favored 55.0%")
    
    print("\n🟢 Expected Improvement with New Ensemble:")
    print("  • Better range: ~45% - 75%")
    print("  • More realistic spreads")
    print("  • XGBoost-dominated predictions")
    print("  • Less shrinkage from sigmoid calibration")

def main():
    """Main execution function."""
    print("🚀 IMPROVED ENSEMBLE TEST")
    print("=" * 60)
    print(f"📅 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        # Train improved ensemble
        trainer = train_improved_ensemble()
        
        # Test on Week 5
        predictions = test_on_week5(trainer)
        
        # Compare to old results
        compare_to_old_ensemble()
        
        print(f"\n✅ Test completed successfully!")
        return predictions
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    predictions = main()