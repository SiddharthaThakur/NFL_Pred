"""
Complete Data Pipeline for NFL Game Prediction

This module combines data collection and feature engineering to create
a complete dataset ready for model training.
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional, List
from datetime import datetime
import logging
import os

from data_collector import NFLDataCollector
from features import FeatureEngineer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class NFLDataPipeline:
    """End-to-end data pipeline for NFL game prediction."""
    
    def __init__(self, data_dir: str = "data"):
        """
        Initialize the data pipeline.
        
        Args:
            data_dir: Base directory for data storage
        """
        self.data_dir = data_dir
        self.collector = NFLDataCollector(cache_dir=f"{data_dir}/raw")
        self.engineer = FeatureEngineer()
        self.current_year = datetime.now().year
        
    def process_year(self, year: int, save_processed: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
        """
        Process all data for a given year.
        
        Args:
            year: Year to process
            save_processed: Whether to save processed data to disk
            
        Returns:
            Tuple of (features_df, matchup_df, validation_results)
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"PROCESSING NFL DATA FOR YEAR {year}")
        logger.info(f"{'='*60}\n")
        
        # Check if year is current/incomplete
        is_current = (year == self.current_year)
        if is_current:
            logger.warning(f"⚠️  Year {year} is the current season - data will be incomplete")
        
        # Step 1: Collect raw data
        logger.info("📊 STEP 1: Collecting raw data...")
        raw_data = self.collector.collect_yearly_data(year)
        
        # Validate collected data
        validation = self.collector.validate_data_completeness(raw_data, year)
        
        # Save raw data
        if save_processed:
            self.collector.save_raw_data(raw_data, year)
        
        # Check minimum requirements
        if raw_data['schedule'].empty or raw_data['play_by_play'].empty:
            logger.error("❌ Insufficient data to create features. Schedule or play-by-play data missing.")
            return pd.DataFrame(), pd.DataFrame(), validation
        
        # Step 2: Create features
        logger.info("\n🔧 STEP 2: Engineering features...")
        
        features_df = self.engineer.create_game_features(
            schedule_df=raw_data['schedule'],
            pbp_df=raw_data['play_by_play'],
            weekly_df=raw_data['weekly'],
            year=year
        )
        
        if features_df.empty:
            logger.error("❌ No features could be created")
            return pd.DataFrame(), pd.DataFrame(), validation
        
        # Step 3: Create matchup features
        logger.info("\n🆚 STEP 3: Creating matchup features...")
        matchup_df = self.engineer.create_matchup_features(features_df)
        
        # Step 4: Save processed data
        if save_processed:
            self._save_processed_data(features_df, matchup_df, year)
        
        # Report results
        self._report_processing_results(features_df, matchup_df, validation, year)
        
        return features_df, matchup_df, validation
    
    def process_multiple_years(self, years: List[int]) -> pd.DataFrame:
        """
        Process multiple years and combine into single dataset.
        
        Args:
            years: List of years to process
            
        Returns:
            Combined DataFrame with all years
        """
        all_features = []
        all_matchups = []
        
        for year in years:
            features_df, matchup_df, _ = self.process_year(year)
            
            if not features_df.empty:
                features_df['season'] = year
                all_features.append(features_df)
            
            if not matchup_df.empty:
                matchup_df['season'] = year
                all_matchups.append(matchup_df)
        
        if all_features:
            combined_features = pd.concat(all_features, ignore_index=True)
            combined_matchups = pd.concat(all_matchups, ignore_index=True)
            
            logger.info(f"\n📈 Combined dataset statistics:")
            logger.info(f"   Total games: {len(combined_matchups)}")
            logger.info(f"   Total team-games: {len(combined_features)}")
            logger.info(f"   Years covered: {years}")
            
            return combined_features, combined_matchups
        else:
            logger.error("No data could be processed for any year")
            return pd.DataFrame(), pd.DataFrame()
    
    def create_training_data(self, 
                           years: List[int],
                           test_year: Optional[int] = None) -> Dict:
        """
        Create train/test split for model training.
        
        Args:
            years: Years to include in dataset
            test_year: Year to use as test set (if None, uses last year)
            
        Returns:
            Dictionary with train/test data
        """
        logger.info("\n🎯 Creating training dataset...")
        
        features_df, matchup_df = self.process_multiple_years(years)
        
        if matchup_df.empty:
            logger.error("No data available for training")
            return {}
        
        # Create full dataset
        X, y = self.engineer.create_training_dataset(features_df, matchup_df)
        
        # Add season for splitting
        X['season'] = matchup_df['season']
        
        # Time-based split
        if test_year is None:
            test_year = max(years)
        
        train_mask = X['season'] < test_year
        test_mask = X['season'] == test_year
        
        # Remove season from features
        X = X.drop('season', axis=1)
        
        data = {
            'X_train': X[train_mask],
            'y_train': y[train_mask],
            'X_test': X[test_mask],
            'y_test': y[test_mask],
            'feature_names': list(X.columns),
            'train_years': [yr for yr in years if yr < test_year],
            'test_year': test_year
        }
        
        logger.info(f"   Training set: {len(data['X_train'])} games from {data['train_years']}")
        logger.info(f"   Test set: {len(data['X_test'])} games from {test_year}")
        logger.info(f"   Features: {len(data['feature_names'])}")
        
        return data
    
    def _save_processed_data(self, features_df: pd.DataFrame, matchup_df: pd.DataFrame, year: int):
        """Save processed data to CSV files."""
        processed_dir = f"{self.data_dir}/processed/{year}"
        os.makedirs(processed_dir, exist_ok=True)
        
        features_df.to_csv(f"{processed_dir}/team_features.csv", index=False)
        matchup_df.to_csv(f"{processed_dir}/matchup_features.csv", index=False)
        
        logger.info(f"💾 Saved processed data to {processed_dir}")
    
    def _report_processing_results(self, 
                                  features_df: pd.DataFrame,
                                  matchup_df: pd.DataFrame,
                                  validation: Dict,
                                  year: int):
        """Report detailed processing results."""
        logger.info(f"\n{'='*60}")
        logger.info(f"PROCESSING RESULTS FOR {year}")
        logger.info(f"{'='*60}")
        
        # Data statistics
        logger.info("\n📊 Data Statistics:")
        logger.info(f"   Team-game records: {len(features_df)}")
        logger.info(f"   Unique games: {len(matchup_df)}")
        
        if not features_df.empty:
            logger.info(f"   Date range: {features_df['game_date'].min()} to {features_df['game_date'].max()}")
            logger.info(f"   Teams: {features_df['team'].nunique()}")
        
        # Feature availability
        logger.info("\n✅ Feature Availability:")
        for feature, status in validation.items():
            symbol = "✓" if "Available" in status else "✗"
            logger.info(f"   {symbol} {feature}: {status}")
        
        # Missing features that need external sources
        logger.info("\n⚠️  Features Requiring External Sources:")
        external_needed = [
            "Weather data (temperature, wind speed)",
            "Injury reports (Wednesday/Friday designations)",
            "Starting QB changes",
            "Travel distance",
            "Betting lines/market consensus",
            "Stadium type (dome/outdoor)"
        ]
        for feature in external_needed:
            logger.info(f"   - {feature}")
        
        # Basic statistics
        if not matchup_df.empty and 'home_win' in matchup_df.columns:
            home_win_pct = matchup_df['home_win'].mean()
            logger.info(f"\n📈 Basic Statistics:")
            logger.info(f"   Home team win rate: {home_win_pct:.2%}")
            logger.info(f"   Away team win rate: {1-home_win_pct:.2%}")


def demonstrate_pipeline():
    """Demonstrate the complete data pipeline."""
    pipeline = NFLDataPipeline()
    
    # Process a single year
    year = 2023
    features_df, matchup_df, validation = pipeline.process_year(year)
    
    if not features_df.empty:
        logger.info("\n📋 Sample Features (first 5 rows):")
        logger.info(f"\n{features_df.head()}")
        
        logger.info("\n🎲 Sample Matchup Features (first 5 rows):")
        logger.info(f"\n{matchup_df.head()}")
    
    # Create training data for multiple years
    # Note: This will take time to download all data
    # training_data = pipeline.create_training_data(years=[2021, 2022, 2023])
    
    return features_df, matchup_df, validation


if __name__ == "__main__":
    features, matchups, validation = demonstrate_pipeline()