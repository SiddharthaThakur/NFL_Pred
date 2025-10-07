"""
NFL Game Prediction Utilities

This module provides utilities for making predictions using trained ensemble models,
including the ensemble averaging approach for unbiased predictions.
"""

import pandas as pd
import numpy as np
import joblib
from typing import Dict, List, Tuple, Any
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class NFLPredictor:
    """
    NFL Game Prediction utility class for making predictions with trained ensemble models.
    
    Implements the ensemble averaging approach to reduce bias
    from random Team A/B assignment in training data.
    """
    
    def __init__(self, model_path: str = None):
        """
        Initialize the predictor.
        
        Args:
            model_path: Path to saved model (optional, can be loaded later)
        """
        self.model = None
        self.feature_names = None
        self.is_loaded = False
        
        if model_path:
            self.load_model(model_path)
    
    def load_model(self, model_path: str):
        """
        Load a trained ensemble model.
        
        Args:
            model_path: Path to the saved model file
        """
        try:
            model_data = joblib.load(model_path)
            self.model = model_data['ensemble']
            self.feature_names = model_data['feature_names']
            self.is_loaded = True
            logger.info(f"Model loaded successfully from {model_path}")
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def predict_games(self, prediction_data: pd.DataFrame, 
                     return_probabilities: bool = True) -> pd.DataFrame:
        """
        Make predictions for NFL games using the ensemble averaging approach.
        
        Args:
            prediction_data: DataFrame with prediction features (2 rows per game)
            return_probabilities: Whether to return win probabilities
            
        Returns:
            DataFrame with game predictions
        """
        if not self.is_loaded:
            raise ValueError("Model must be loaded before making predictions")
        
        # Validate input data
        if 'game_id' not in prediction_data.columns:
            raise ValueError("prediction_data must contain 'game_id' column")
        
        missing_features = [f for f in self.feature_names if f not in prediction_data.columns]
        if missing_features:
            raise ValueError(f"Missing required features: {missing_features}")
        
        # Get predictions for all rows
        X = prediction_data[self.feature_names]
        
        if return_probabilities:
            predictions = self.model.predict_proba(X)[:, 1]  # Probability of Team A win
        else:
            predictions = self.model.predict(X)
        
        # Group by game_id and average predictions (ensemble approach)
        game_predictions = []
        
        for game_id in prediction_data['game_id'].unique():
            game_rows = prediction_data[prediction_data['game_id'] == game_id]
            
            if len(game_rows) != 2:
                logger.warning(f"Game {game_id} has {len(game_rows)} rows, expected 2")
                continue
            
            # Get predictions for both versions of this game
            game_indices = game_rows.index
            game_preds = predictions[game_indices]
            
            # Average the predictions (ensemble approach)
            avg_prediction = np.mean(game_preds)
            
            # Get game metadata from first row
            game_info = game_rows.iloc[0]
            
            # Determine actual home/away teams and final prediction
            home_team = game_info['home_team']
            away_team = game_info['away_team']
            
            if return_probabilities:
                # avg_prediction is probability that Team A wins
                # We need to convert this to home team win probability
                home_win_prob = avg_prediction if game_info['is_team_a_home'] == 1 else (1 - avg_prediction)
                away_win_prob = 1 - home_win_prob
                
                predicted_winner = home_team if home_win_prob > 0.5 else away_team
                confidence = max(home_win_prob, away_win_prob)
                
                game_prediction = {
                    'game_id': game_id,
                    'home_team': home_team,
                    'away_team': away_team,
                    'predicted_winner': predicted_winner,
                    'home_win_probability': home_win_prob,
                    'away_win_probability': away_win_prob,
                    'confidence': confidence,
                    'week': game_info.get('week', None),
                    'year': game_info.get('year', None)
                }
            else:
                # avg_prediction is 0/1 prediction for Team A
                team_a_predicted_win = avg_prediction > 0.5
                
                if game_info['is_team_a_home'] == 1:
                    # Team A is home team
                    predicted_winner = home_team if team_a_predicted_win else away_team
                else:
                    # Team A is away team
                    predicted_winner = away_team if team_a_predicted_win else home_team
                
                game_prediction = {
                    'game_id': game_id,
                    'home_team': home_team,
                    'away_team': away_team,
                    'predicted_winner': predicted_winner,
                    'week': game_info.get('week', None),
                    'year': game_info.get('year', None)
                }
            
            game_predictions.append(game_prediction)
        
        return pd.DataFrame(game_predictions)
    
    def format_predictions(self, predictions_df: pd.DataFrame) -> str:
        """
        Format predictions into a readable report.
        
        Args:
            predictions_df: DataFrame with game predictions
            
        Returns:
            Formatted prediction report as string
        """
        if predictions_df.empty:
            return "No predictions to display."
        
        report = f"🏈 NFL GAME PREDICTIONS\n"
        report += "=" * 60 + "\n\n"
        
        # Group by week if available
        if 'week' in predictions_df.columns and predictions_df['week'].notna().any():
            week = predictions_df['week'].iloc[0]
            year = predictions_df['year'].iloc[0] if 'year' in predictions_df.columns else "Unknown"
            report += f"📅 Week {week}, {year}\n"
            report += f"🎮 {len(predictions_df)} Games\n\n"
        
        for idx, game in predictions_df.iterrows():
            report += f"🏟️  {game['away_team']} @ {game['home_team']}\n"
            report += f"   🏆 Predicted Winner: {game['predicted_winner']}\n"
            
            if 'confidence' in game:
                report += f"   📊 Confidence: {game['confidence']:.1%}\n"
            
            if 'home_win_probability' in game:
                report += f"   🏠 {game['home_team']}: {game['home_win_probability']:.1%}\n"
                report += f"   ✈️  {game['away_team']}: {game['away_win_probability']:.1%}\n"
            
            report += "\n"
        
        # Summary statistics
        if 'confidence' in predictions_df.columns:
            avg_confidence = predictions_df['confidence'].mean()
            high_confidence_games = (predictions_df['confidence'] > 0.7).sum()
            
            report += f"📈 SUMMARY:\n"
            report += f"   Average Confidence: {avg_confidence:.1%}\n"
            report += f"   High Confidence Games (>70%): {high_confidence_games}/{len(predictions_df)}\n"
        
        return report
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the loaded model.
        
        Returns:
            Dictionary with model information
        """
        if not self.is_loaded:
            return {"error": "No model loaded"}
        
        return {
            "is_loaded": self.is_loaded,
            "features": self.feature_names,
            "num_features": len(self.feature_names) if self.feature_names else 0,
            "model_type": type(self.model).__name__
        }


def quick_predict(model_path: str, prediction_data: pd.DataFrame) -> pd.DataFrame:
    """
    Quick utility function to make predictions with a saved model.
    
    Args:
        model_path: Path to saved model
        prediction_data: DataFrame with prediction features
        
    Returns:
        DataFrame with predictions
    """
    predictor = NFLPredictor(model_path)
    return predictor.predict_games(prediction_data)


def format_game_matchup(away_team: str, home_team: str, 
                       prediction: Dict[str, Any]) -> str:
    """
    Format a single game prediction for display.
    
    Args:
        away_team: Away team abbreviation
        home_team: Home team abbreviation
        prediction: Dictionary with prediction details
        
    Returns:
        Formatted string for the game
    """
    formatted = f"{away_team} @ {home_team}\n"
    
    if 'predicted_winner' in prediction:
        formatted += f"  Winner: {prediction['predicted_winner']}\n"
    
    if 'confidence' in prediction:
        formatted += f"  Confidence: {prediction['confidence']:.1%}\n"
    
    if 'home_win_probability' in prediction:
        formatted += f"  {home_team}: {prediction['home_win_probability']:.1%}\n"
        formatted += f"  {away_team}: {prediction['away_win_probability']:.1%}\n"
    
    return formatted


def analyze_prediction_confidence(predictions_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Analyze the confidence distribution of predictions.
    
    Args:
        predictions_df: DataFrame with predictions including confidence scores
        
    Returns:
        Dictionary with confidence analysis
    """
    if 'confidence' not in predictions_df.columns:
        return {"error": "No confidence scores found in predictions"}
    
    confidence_scores = predictions_df['confidence']
    
    analysis = {
        'total_games': len(predictions_df),
        'avg_confidence': confidence_scores.mean(),
        'min_confidence': confidence_scores.min(),
        'max_confidence': confidence_scores.max(),
        'std_confidence': confidence_scores.std(),
        'high_confidence_games': (confidence_scores > 0.7).sum(),
        'medium_confidence_games': ((confidence_scores > 0.6) & (confidence_scores <= 0.7)).sum(),
        'low_confidence_games': (confidence_scores <= 0.6).sum(),
        'confidence_distribution': {
            '90%+': (confidence_scores > 0.9).sum(),
            '80-90%': ((confidence_scores > 0.8) & (confidence_scores <= 0.9)).sum(),
            '70-80%': ((confidence_scores > 0.7) & (confidence_scores <= 0.8)).sum(),
            '60-70%': ((confidence_scores > 0.6) & (confidence_scores <= 0.7)).sum(),
            '50-60%': ((confidence_scores > 0.5) & (confidence_scores <= 0.6)).sum(),
        }
    }
    
    return analysis