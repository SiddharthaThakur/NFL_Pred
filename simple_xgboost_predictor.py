#!/usr/bin/env python3
"""
Simple XGBoost-only predictor without ensemble shrinkage.

This uses just the raw XGBoost model without calibration or ensemble averaging
to get more spread-out, realistic predictions.
"""

import pandas as pd
import numpy as np
import joblib
from datetime import datetime

class SimpleXGBoostPredictor:
    """Simple XGBoost predictor without ensemble shrinkage."""
    
    def __init__(self, model_path: str):
        """Load the XGBoost model from ensemble."""
        model_data = joblib.load(model_path)
        
        # Extract just the raw XGBoost model
        xgb_calibrated = model_data['models']['xgboost']
        self.model = xgb_calibrated.calibrated_classifiers_[0]  # Raw XGBoost
        self.feature_names = model_data['feature_names']
        
        print(f"✅ Loaded raw XGBoost model")
        print(f"📊 Features: {len(self.feature_names)}")
    
    def predict_games(self, prediction_data: pd.DataFrame) -> pd.DataFrame:
        """Make predictions using raw XGBoost only."""
        
        results = []
        
        for game_id in prediction_data['game_id'].unique():
            game_data = prediction_data[prediction_data['game_id'] == game_id]
            
            if len(game_data) != 2:
                continue
                
            # Get prediction features
            X = game_data[self.feature_names]
            
            # Raw XGBoost prediction (no calibration)
            probabilities = self.model.predict_proba(X)[:, 1]
            avg_prob = np.mean(probabilities)
            
            # Get game info
            game_info = game_data.iloc[0]
            home_team = game_info['home_team']
            away_team = game_info['away_team']
            
            # Convert to home team win probability
            home_win_prob = avg_prob if game_info['is_team_a_home'] == 1 else (1 - avg_prob)
            away_win_prob = 1 - home_win_prob
            
            # Determine winner and confidence
            predicted_winner = home_team if home_win_prob > 0.5 else away_team
            confidence = max(home_win_prob, away_win_prob)
            
            results.append({
                'game_id': game_id,
                'home_team': home_team,
                'away_team': away_team,
                'predicted_winner': predicted_winner,
                'home_win_probability': home_win_prob,
                'away_win_probability': away_win_prob,
                'confidence': confidence,
                'week': game_info.get('week', None),
                'year': game_info.get('year', None)
            })
        
        return pd.DataFrame(results)
    
    def format_predictions(self, predictions_df: pd.DataFrame) -> str:
        """Format predictions into readable report."""
        
        if predictions_df.empty:
            return "No predictions to display."
        
        report = f"🚀 SIMPLE XGBOOST PREDICTIONS (No Ensemble Shrinkage)\n"
        report += "=" * 70 + "\n\n"
        
        if 'week' in predictions_df.columns:
            week = predictions_df['week'].iloc[0]
            year = predictions_df['year'].iloc[0]
            report += f"📅 Week {week}, {year}\n"
            report += f"🎮 {len(predictions_df)} Games\n\n"
        
        # Sort by confidence
        sorted_preds = predictions_df.sort_values('confidence', ascending=False)
        
        for idx, game in sorted_preds.iterrows():
            confidence = game['confidence']
            
            # Confidence emoji
            if confidence > 0.75:
                emoji = "🔥"
                level = "HIGH"
            elif confidence > 0.65:
                emoji = "⚡"
                level = "GOOD"
            elif confidence > 0.55:
                emoji = "🎯"
                level = "MEDIUM"
            else:
                emoji = "🤔"
                level = "LOW"
            
            report += f"🏟️  {game['away_team']} @ {game['home_team']}\n"
            report += f"   🏆 Winner: {game['predicted_winner']} {emoji} ({level})\n"
            report += f"   📊 Confidence: {confidence:.1%}\n"
            report += f"   🏠 {game['home_team']}: {game['home_win_probability']:.1%}\n"
            report += f"   ✈️  {game['away_team']}: {game['away_win_probability']:.1%}\n\n"
        
        # Summary
        high_conf_games = (predictions_df['confidence'] > 0.7).sum()
        avg_confidence = predictions_df['confidence'].mean()
        
        report += f"📈 SUMMARY:\n"
        report += f"   Average Confidence: {avg_confidence:.1%}\n"
        report += f"   High Confidence Games (>70%): {high_conf_games}/{len(predictions_df)}\n"
        report += f"   Confidence Range: {predictions_df['confidence'].min():.1%} - {predictions_df['confidence'].max():.1%}\n"
        
        return report

def main():
    """Test the simple XGBoost predictor."""
    print("🚀 TESTING SIMPLE XGBOOST PREDICTOR")
    print("=" * 60)
    
    # Load model and data
    model_path = "models/production/nfl_ensemble_production_20251004_1909.pkl"
    prediction_data = pd.read_csv("data/processed/week5_2025_prediction_data.csv")
    
    # Create predictor
    predictor = SimpleXGBoostPredictor(model_path)
    
    # Make predictions
    print("\n🔮 Making predictions...")
    predictions = predictor.predict_games(prediction_data)
    
    # Show results
    print(f"\n{predictor.format_predictions(predictions)}")
    
    # Compare to ensemble
    print(f"\n📊 COMPARISON TO ENSEMBLE:")
    print(f"   Simple XGBoost confidence range: {predictions['confidence'].min():.1%} - {predictions['confidence'].max():.1%}")
    print(f"   Simple XGBoost average: {predictions['confidence'].mean():.1%}")
    print(f"   High confidence games: {(predictions['confidence'] > 0.7).sum()}/{len(predictions)}")
    
    # Save results
    output_path = f"data/predictions/simple_xgboost_week5_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
    predictions.to_csv(output_path, index=False)
    print(f"\n💾 Saved to: {output_path}")
    
    return predictions

if __name__ == "__main__":
    predictions = main()