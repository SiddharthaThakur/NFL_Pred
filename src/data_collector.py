"""
NFL Data Collection Module

This module handles the collection of NFL data from various sources including
nfl-data-py package for play-by-play, weekly, and seasonal data.
"""

import nfl_data_py as nfl
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import logging
import warnings

warnings.filterwarnings('ignore')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class NFLDataCollector:
    """Collects and processes NFL data for a given year or range of years."""
    
    def __init__(self, cache_dir: str = "data/raw"):
        """
        Initialize the data collector.
        
        Args:
            cache_dir: Directory to cache raw data files
        """
        self.cache_dir = cache_dir
        self.current_year = datetime.now().year
        self.current_week = self._get_current_week()
        
    def _get_current_week(self) -> int:
        """Get the current NFL week based on the date."""
        current_date = datetime.now()
        # NFL season typically starts in early September
        if current_date.month < 9:
            return 0  # Off-season
        elif current_date.month == 9:
            return max(1, (current_date.day - 7) // 7 + 1)
        elif current_date.month in [10, 11]:
            return 5 + ((current_date - datetime(current_date.year, 9, 30)).days // 7)
        elif current_date.month == 12:
            return 13 + ((current_date.day - 1) // 7)
        else:  # January
            return 17 + ((current_date.day - 1) // 7)
    
    def collect_yearly_data(self, year: int) -> Dict[str, pd.DataFrame]:
        """
        Collect all available NFL data for a specific year.
        
        Args:
            year: The year to collect data for
            
        Returns:
            Dictionary containing different data types as DataFrames
        """
        logger.info(f"Starting data collection for year {year}")
        
        data = {}
        
        # Check if this is the current incomplete season
        is_current_season = (year == self.current_year)
        if is_current_season:
            logger.warning(f"Year {year} is the current season - data may be incomplete")
            logger.info(f"Current week estimated to be: {self.current_week}")
        
        # 1. Collect play-by-play data
        logger.info(f"Collecting play-by-play data for {year}...")
        try:
            pbp_data = nfl.import_pbp_data([year])
            data['play_by_play'] = pbp_data
            logger.info(f"  ✓ Collected {len(pbp_data)} play-by-play records")
        except Exception as e:
            logger.error(f"  ✗ Failed to collect play-by-play data: {e}")
            data['play_by_play'] = pd.DataFrame()
        
        # 2. Collect seasonal data (aggregated team stats)
        logger.info(f"Collecting seasonal data for {year}...")
        try:
            seasonal_data = nfl.import_seasonal_data([year])
            data['seasonal'] = seasonal_data
            logger.info(f"  ✓ Collected seasonal data for {len(seasonal_data)} records")
        except Exception as e:
            logger.error(f"  ✗ Failed to collect seasonal data: {e}")
            data['seasonal'] = pd.DataFrame()
        
        # 3. Collect weekly data (player stats by week)
        logger.info(f"Collecting weekly data for {year}...")
        try:
            weekly_data = nfl.import_weekly_data([year])
            data['weekly'] = weekly_data
            logger.info(f"  ✓ Collected {len(weekly_data)} weekly player records")
        except Exception as e:
            logger.error(f"  ✗ Failed to collect weekly data: {e}")
            data['weekly'] = pd.DataFrame()
        
        # 4. Collect schedule data
        logger.info(f"Collecting schedule data for {year}...")
        try:
            schedule_data = nfl.import_schedules([year])
            data['schedule'] = schedule_data
            logger.info(f"  ✓ Collected schedule for {len(schedule_data)} games")
            
            if is_current_season:
                completed_games = schedule_data[schedule_data['game_type'] == 'REG']
                completed_games = completed_games.dropna(subset=['home_score', 'away_score'])
                logger.info(f"  → {len(completed_games)} regular season games completed so far")
        except Exception as e:
            logger.error(f"  ✗ Failed to collect schedule data: {e}")
            data['schedule'] = pd.DataFrame()
        
        # 5. Collect team descriptions (team info, divisions, etc.)
        logger.info(f"Collecting team descriptions...")
        try:
            team_desc = nfl.import_team_desc()
            data['teams'] = team_desc
            logger.info(f"  ✓ Collected data for {len(team_desc)} teams")
        except Exception as e:
            logger.error(f"  ✗ Failed to collect team descriptions: {e}")
            data['teams'] = pd.DataFrame()
        
        # 6. Collect roster data
        logger.info(f"Collecting roster data for {year}...")
        try:
            # Note: import_rosters might not be available in all versions
            if hasattr(nfl, 'import_rosters'):
                rosters = nfl.import_rosters([year])
                data['rosters'] = rosters
                logger.info(f"  ✓ Collected {len(rosters)} player roster records")
            else:
                logger.info("  → Roster import not available in this nfl-data-py version")
                data['rosters'] = pd.DataFrame()
        except Exception as e:
            logger.error(f"  ✗ Failed to collect roster data: {e}")
            data['rosters'] = pd.DataFrame()
        
        # 7. Collect combine data (for rookie analysis)
        logger.info(f"Collecting combine data for {year}...")
        try:
            combine = nfl.import_combine_data([year])
            data['combine'] = combine
            logger.info(f"  ✓ Collected combine data for {len(combine)} players")
        except Exception as e:
            logger.error(f"  ✗ Failed to collect combine data: {e}")
            data['combine'] = pd.DataFrame()
        
        # 8. Collect snap counts (important for player usage)
        logger.info(f"Collecting snap count data for {year}...")
        try:
            snaps = nfl.import_snap_counts([year])
            data['snap_counts'] = snaps
            logger.info(f"  ✓ Collected snap counts for {len(snaps)} player-game records")
        except Exception as e:
            logger.error(f"  ✗ Failed to collect snap count data: {e}")
            data['snap_counts'] = pd.DataFrame()
            
        # 9. Collect win totals (for season expectations)
        logger.info(f"Collecting win total projections...")
        try:
            win_totals = nfl.import_win_totals([year])
            data['win_totals'] = win_totals
            logger.info(f"  ✓ Collected win total projections")
        except Exception as e:
            logger.error(f"  ✗ Failed to collect win totals: {e}")
            data['win_totals'] = pd.DataFrame()
        
        # 10. Collect QB ranking/stats
        logger.info(f"Collecting QB stats for {year}...")
        try:
            qbr = nfl.import_qbr([year])
            data['qbr'] = qbr
            logger.info(f"  ✓ Collected QBR data for quarterbacks")
        except Exception as e:
            logger.error(f"  ✗ Failed to collect QBR data: {e}")
            logger.warning("  → QBR data may not be available through nfl-data-py")
            data['qbr'] = pd.DataFrame()
        
        # Data validation and summary
        logger.info("\n" + "="*50)
        logger.info("Data Collection Summary:")
        logger.info("="*50)
        for key, df in data.items():
            if not df.empty:
                logger.info(f"{key:20} - Shape: {df.shape}")
            else:
                logger.warning(f"{key:20} - No data collected")
        
        return data
    
    def validate_data_completeness(self, data: Dict[str, pd.DataFrame], year: int) -> Dict[str, str]:
        """
        Validate the completeness of collected data and identify missing features.
        
        Args:
            data: Dictionary of collected DataFrames
            year: Year of data collection
            
        Returns:
            Dictionary with validation results
        """
        validation_results = {}
        
        # Check play-by-play data
        if not data['play_by_play'].empty:
            pbp = data['play_by_play']
            
            # Check for EPA (Expected Points Added)
            if 'epa' in pbp.columns:
                validation_results['epa'] = "Available"
            else:
                validation_results['epa'] = "Missing - Critical for advanced metrics"
            
            # Check for pressure data
            if 'qb_hit' in pbp.columns or 'pressure' in pbp.columns:
                validation_results['pressure_data'] = "Available"
            else:
                validation_results['pressure_data'] = "Partial - QB hits available, pressure rates may need calculation"
            
            # Check for success rate capability
            if 'success' in pbp.columns:
                validation_results['success_rate'] = "Available"
            elif 'epa' in pbp.columns:
                validation_results['success_rate'] = "Can be calculated from EPA"
            else:
                validation_results['success_rate'] = "Cannot be calculated - EPA missing"
        
        # Check schedule data
        if not data['schedule'].empty:
            schedule = data['schedule']
            
            # Check for weather data
            if 'temp' in schedule.columns and 'wind' in schedule.columns:
                validation_results['weather'] = "Available"
            else:
                validation_results['weather'] = "Missing - Will need external source for weather impact"
            
            # Check for stadium/location data
            if 'stadium' in schedule.columns or 'location' in schedule.columns:
                validation_results['location'] = "Available"
            else:
                validation_results['location'] = "Missing - Cannot calculate travel distance"
        
        # Check for injury data
        validation_results['injury_reports'] = "Not available in nfl-data-py - Need external source"
        
        # Check for betting lines
        validation_results['betting_lines'] = "Not available in nfl-data-py - Would need external API"
        
        return validation_results
    
    def save_raw_data(self, data: Dict[str, pd.DataFrame], year: int):
        """
        Save collected raw data to CSV files.
        
        Args:
            data: Dictionary of DataFrames to save
            year: Year of the data
        """
        import os
        
        save_dir = f"{self.cache_dir}/{year}"
        os.makedirs(save_dir, exist_ok=True)
        
        for name, df in data.items():
            if not df.empty:
                file_path = f"{save_dir}/{name}.csv"
                df.to_csv(file_path, index=False)
                logger.info(f"Saved {name} to {file_path}")


def main():
    """Example usage of the data collector."""
    collector = NFLDataCollector()
    
    # Collect data for a specific year
    year = 2023
    logger.info(f"\nCollecting NFL data for year {year}\n")
    
    data = collector.collect_yearly_data(year)
    
    # Validate data completeness
    validation = collector.validate_data_completeness(data, year)
    
    logger.info("\n" + "="*50)
    logger.info("Data Validation Results:")
    logger.info("="*50)
    for feature, status in validation.items():
        logger.info(f"{feature:20} - {status}")
    
    # Save the raw data
    collector.save_raw_data(data, year)
    
    return data, validation


if __name__ == "__main__":
    data, validation = main()