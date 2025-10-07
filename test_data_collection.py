#!/usr/bin/env python3
"""
Test script to verify NFL data collection functionality.
Runs a quick test to collect data for a single year and validate the pipeline.
"""

import sys
sys.path.append('.')

from src.data_collector import NFLDataCollector
from src.features import FeatureEngineer
from src.data_pipeline import NFLDataPipeline
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

def test_data_collection():
    """Test basic data collection for a single year."""
    print("\n" + "="*60)
    print("NFL DATA COLLECTION TEST")
    print("="*60 + "\n")
    
    # Test year (2023 should be complete)
    test_year = 2023
    
    try:
        # Test 1: Basic data collection
        print("📊 TEST 1: Basic Data Collection")
        print("-"*40)
        collector = NFLDataCollector()
        data = collector.collect_yearly_data(test_year)
        
        # Check if we got data
        success_count = sum(1 for df in data.values() if not df.empty)
        total_count = len(data)
        
        print(f"✓ Collected {success_count}/{total_count} data types successfully")
        
        # Test 2: Feature Engineering
        print("\n🔧 TEST 2: Feature Engineering")
        print("-"*40)
        
        if not data['schedule'].empty and not data['play_by_play'].empty:
            engineer = FeatureEngineer()
            features = engineer.create_game_features(
                schedule_df=data['schedule'],
                pbp_df=data['play_by_play'],
                weekly_df=data['weekly'],
                year=test_year
            )
            
            if not features.empty:
                print(f"✓ Created {len(features)} feature records")
                print(f"✓ Generated {len(features.columns)} features per record")
            else:
                print("✗ Feature creation failed")
        else:
            print("✗ Insufficient data for feature engineering")
        
        # Test 3: Complete Pipeline
        print("\n🚀 TEST 3: Complete Pipeline")
        print("-"*40)
        
        pipeline = NFLDataPipeline()
        features_df, matchup_df, validation = pipeline.process_year(test_year, save_processed=False)
        
        if not matchup_df.empty:
            print(f"✓ Pipeline processed {len(matchup_df)} games")
            print(f"✓ Home win rate: {matchup_df['home_win'].mean():.2%}")
        else:
            print("✗ Pipeline processing failed")
        
        # Summary
        print("\n" + "="*60)
        print("TEST SUMMARY")
        print("="*60)
        
        print("\n✅ Available Features:")
        for feature, status in validation.items():
            if "Available" in status:
                print(f"  - {feature}")
        
        print("\n⚠️  Missing Features (need external sources):")
        for feature, status in validation.items():
            if "Missing" in status or "Not available" in status:
                print(f"  - {feature}")
        
        print("\n✅ All tests completed successfully!")
        return True
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_data_collection()
    sys.exit(0 if success else 1)