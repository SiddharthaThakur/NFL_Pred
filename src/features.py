"""
Feature Engineering Module for NFL Game Prediction

This module contains functions to engineer features from raw NFL data
including rolling averages, situational variables, and advanced metrics.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Engineers features for NFL game prediction."""
    
    def __init__(self):
        """Initialize the feature engineer."""
        self.feature_names = []
        
    def create_game_features(self, 
                            schedule_df: pd.DataFrame,
                            pbp_df: pd.DataFrame,
                            weekly_df: pd.DataFrame,
                            year: int) -> pd.DataFrame:
        """
        Create comprehensive features for each game in the schedule.
        
        Args:
            schedule_df: Schedule data with game information
            pbp_df: Play-by-play data
            weekly_df: Weekly player statistics
            year: Year of the data
            
        Returns:
            DataFrame with engineered features for each game
        """
        logger.info(f"Creating game features for {year}")
        
        # Filter to regular season and completed games
        all_games = schedule_df[schedule_df['game_type'] == 'REG'].copy()
        all_games = all_games.dropna(subset=['home_score', 'away_score'])
        
        # Convert gameday to datetime for all_games
        all_games['gameday'] = pd.to_datetime(all_games['gameday'])
        
        # Convert game_date in play-by-play data to datetime
        if not pbp_df.empty and 'game_date' in pbp_df.columns:
            pbp_df = pbp_df.copy()
            # Check if already datetime, if not convert it
            if pbp_df['game_date'].dtype == 'object' or pbp_df['game_date'].dtype == 'O':
                pbp_df['game_date'] = pd.to_datetime(pbp_df['game_date'])
        
        # Only create features for Week 2+ games (Week 1 serves as historical data)
        games = all_games[all_games['week'] > 1].copy()
        
        if games.empty:
            logger.warning("No completed games found")
            return pd.DataFrame()
        
        # Sort by date to ensure chronological order
        games = games.sort_values('gameday')
        
        # Initialize feature DataFrames
        home_features = []
        away_features = []
        
        for idx, game in games.iterrows():
            game_date = game['gameday']
            home_team = game['home_team']
            away_team = game['away_team']
            week = game['week']
            
            # Get historical data up to this game (no future data leakage)
            # Use all_games (including Week 1) for historical context
            historical_pbp = pbp_df[pbp_df['game_date'] < game_date] if not pbp_df.empty else pbp_df
            historical_games = all_games[all_games['gameday'] < game_date]
            
            # Calculate features for home team
            home_feat = self._calculate_team_features(
                home_team, game_date, week, historical_games, 
                historical_pbp, weekly_df, is_home=True
            )
            home_feat['game_id'] = game['game_id']
            home_feat['opponent'] = away_team
            home_feat['result'] = 1 if game['home_score'] > game['away_score'] else 0
            home_feat['points_scored'] = game['home_score']
            home_feat['points_allowed'] = game['away_score']
            home_features.append(home_feat)
            
            # Calculate features for away team
            away_feat = self._calculate_team_features(
                away_team, game_date, week, historical_games,
                historical_pbp, weekly_df, is_home=False
            )
            away_feat['game_id'] = game['game_id']
            away_feat['opponent'] = home_team
            away_feat['result'] = 1 if game['away_score'] > game['home_score'] else 0
            away_feat['points_scored'] = game['away_score']
            away_feat['points_allowed'] = game['home_score']
            away_features.append(away_feat)
        
        # Combine home and away features
        all_features = home_features + away_features
        features_df = pd.DataFrame(all_features)
        
        logger.info(f"Created features for {len(features_df)} team-games")
        return features_df
    
    def _calculate_team_features(self,
                                team: str,
                                game_date: pd.Timestamp,
                                week: int,
                                historical_games: pd.DataFrame,
                                historical_pbp: pd.DataFrame,
                                weekly_df: pd.DataFrame,
                                is_home: bool,
                                window: int = 5) -> Dict:
        """
        Calculate features for a specific team going into a game.
        
        Args:
            team: Team abbreviation
            game_date: Date of the game
            week: Week number
            historical_games: Games before this date
            historical_pbp: Play-by-play data before this date
            weekly_df: Weekly player statistics
            is_home: Whether team is playing at home
            window: Number of recent games to consider
            
        Returns:
            Dictionary of features
        """
        features = {
            'team': team,
            'week': week,
            'game_date': game_date,
            'is_home': int(is_home)
        }
        
        # Get team's recent games
        team_games = historical_games[
            (historical_games['home_team'] == team) | 
            (historical_games['away_team'] == team)
        ].copy()
        
        if len(team_games) > 0:
            # Sort by date and get most recent games
            team_games = team_games.sort_values('gameday', ascending=False).head(window)
            
            # Calculate rolling performance metrics
            rolling_features = self._calculate_rolling_features(team, team_games, window)
            features.update(rolling_features)
            
            # Calculate situational features
            situational_features = self._calculate_situational_features(
                team, game_date, week, team_games, is_home
            )
            features.update(situational_features)
            
            # Calculate advanced metrics from play-by-play
            if not historical_pbp.empty:
                advanced_features = self._calculate_advanced_metrics(
                    team, historical_pbp, team_games
                )
                features.update(advanced_features)
            else:
                # No play-by-play data available, use defaults for advanced metrics
                features.update(self._get_default_advanced_features())
        else:
            # Week 2 with no historical games - this shouldn't happen since Week 1 should provide history
            logger.warning(f"No historical games found for {team} in week {week} - unexpected for Week 2+")
            features.update(self._get_empty_rolling_features())
            features.update(self._get_default_advanced_features())
        
        return features
    
    def _calculate_rolling_features(self, 
                                   team: str, 
                                   recent_games: pd.DataFrame,
                                   window: int) -> Dict:
        """
        Calculate weighted rolling average features from recent games.
        Uses 5-game window with heavier weight on most recent 3 games.
        
        Args:
            team: Team abbreviation
            recent_games: Recent games for the team (already sorted by date, most recent first)
            window: Number of games to consider (default 5)
            
        Returns:
            Dictionary of rolling features
        """
        features = {}
        
        # Initialize lists to store game stats
        points_scored = []
        points_allowed = []
        
        for _, game in recent_games.iterrows():
            if game['home_team'] == team:
                points_scored.append(game['home_score'])
                points_allowed.append(game['away_score'])
            else:
                points_scored.append(game['away_score'])
                points_allowed.append(game['home_score'])
        
        if not points_scored:
            return self._get_empty_rolling_features()
        
        # Define weights: [most recent, 2nd, 3rd, 4th, 5th]
        # More weight on latest 3 games: [1.0, 1.0, 1.0, 0.6, 0.3]
        base_weights = [1.0, 1.0, 1.0, 0.6, 0.3]
        weights = base_weights[:len(points_scored)]  # Use only available games
        
        # Calculate weighted averages
        total_weight = sum(weights)
        
        features['pts_scored_avg_l5'] = sum(ps * w for ps, w in zip(points_scored, weights)) / total_weight
        features['pts_allowed_avg_l5'] = sum(pa * w for pa, w in zip(points_allowed, weights)) / total_weight
        features['point_diff_avg_l5'] = features['pts_scored_avg_l5'] - features['pts_allowed_avg_l5']
        
        # Win percentage (weighted)
        wins = [(1 if ps > pa else 0) for ps, pa in zip(points_scored, points_allowed)]
        features['win_pct_l5'] = sum(w * win for w, win in zip(weights, wins)) / total_weight
        
        # Standard metrics (unweighted for consistency measures)
        features['pts_scored_std_l5'] = np.std(points_scored) if len(points_scored) > 1 else 0
        features['pts_allowed_std_l5'] = np.std(points_allowed) if len(points_allowed) > 1 else 0
        
        # Recent form indicators (most recent 3 games only)
        recent_3_scored = points_scored[:3]
        recent_3_allowed = points_allowed[:3]
        
        if len(recent_3_scored) >= 2:
            features['pts_scored_avg_l3'] = np.mean(recent_3_scored)
            features['pts_allowed_avg_l3'] = np.mean(recent_3_allowed)
            features['point_diff_avg_l3'] = features['pts_scored_avg_l3'] - features['pts_allowed_avg_l3']
            features['win_pct_l3'] = sum(1 for ps, pa in zip(recent_3_scored, recent_3_allowed) if ps > pa) / len(recent_3_scored)
        else:
            # For teams with only 1 game of history
            features['pts_scored_avg_l3'] = features['pts_scored_avg_l5']
            features['pts_allowed_avg_l3'] = features['pts_allowed_avg_l5']
            features['point_diff_avg_l3'] = features['point_diff_avg_l5']
            features['win_pct_l3'] = features['win_pct_l5']
        
        # Trend indicators (comparing recent 2 vs previous 3 games)
        if len(points_scored) >= 4:
            recent_2_avg = np.mean(points_scored[:2])
            previous_3_avg = np.mean(points_scored[2:5])
            features['scoring_trend'] = recent_2_avg - previous_3_avg
            
            recent_2_allowed = np.mean(points_allowed[:2])
            previous_3_allowed = np.mean(points_allowed[2:5])
            features['defense_trend'] = previous_3_allowed - recent_2_allowed  # Positive = defense improving
        else:
            features['scoring_trend'] = 0
            features['defense_trend'] = 0
        
        return features
    
    def _get_empty_rolling_features(self) -> Dict:
        """Return empty/default rolling features when no games available."""
        return {
            'pts_scored_avg_l5': 0,
            'pts_allowed_avg_l5': 0,
            'point_diff_avg_l5': 0,
            'win_pct_l5': 0,
            'pts_scored_std_l5': 0,
            'pts_allowed_std_l5': 0,
            'pts_scored_avg_l3': 0,
            'pts_allowed_avg_l3': 0,
            'point_diff_avg_l3': 0,
            'win_pct_l3': 0,
            'scoring_trend': 0,
            'defense_trend': 0
        }
    
    def _calculate_situational_features(self,
                                       team: str,
                                       game_date: pd.Timestamp,
                                       week: int,
                                       recent_games: pd.DataFrame,
                                       is_home: bool) -> Dict:
        """
        Calculate situational features for the upcoming game.
        
        Args:
            team: Team abbreviation
            game_date: Date of the game
            week: Week number
            recent_games: Recent games for the team
            is_home: Whether team is playing at home
            
        Returns:
            Dictionary of situational features
        """
        features = {}
        
        # Rest days calculation
        if len(recent_games) > 0:
            last_game_date = pd.to_datetime(recent_games.iloc[0]['gameday'])
            rest_days = (game_date - last_game_date).days
        else:
            rest_days = 10  # Assume well-rested for first game
        
        features['rest_days'] = rest_days
        features['is_short_week'] = int(rest_days < 7)
        features['is_after_bye'] = int(rest_days > 10)
        features['is_long_rest'] = int(rest_days >= 10)
        
        # Early/late season indicators
        features['is_early_season'] = int(week <= 4)
        features['is_mid_season'] = int(5 <= week <= 13)
        features['is_late_season'] = int(week >= 14)
        
        # Home field advantage
        features['is_home'] = int(is_home)
        
        # Streak calculation
        if len(recent_games) >= 2:
            recent_wins = []
            for _, game in recent_games.head(3).iterrows():
                if game['home_team'] == team:
                    recent_wins.append(1 if game['home_score'] > game['away_score'] else 0)
                else:
                    recent_wins.append(1 if game['away_score'] > game['home_score'] else 0)
            
            # Current streak
            current_streak = 0
            for win in recent_wins:
                if win == recent_wins[0]:
                    current_streak += 1
                else:
                    break
            
            features['win_streak'] = current_streak if recent_wins[0] == 1 else 0
            features['loss_streak'] = current_streak if recent_wins[0] == 0 else 0
        else:
            features['win_streak'] = 0
            features['loss_streak'] = 0
        
        return features
    
    def _calculate_advanced_metrics(self,
                                   team: str,
                                   pbp_df: pd.DataFrame,
                                   recent_games: pd.DataFrame) -> Dict:
        """
        Calculate weighted advanced metrics from play-by-play data.
        Uses same 5-game weighting as basic metrics: [1.0, 1.0, 1.0, 0.6, 0.3]
        
        Args:
            team: Team abbreviation
            pbp_df: Play-by-play data
            recent_games: Recent games for the team (ordered most recent first)
            
        Returns:
            Dictionary of weighted advanced metrics
        """
        features = {}
        
        # Get game IDs for recent games (already ordered most recent first)
        game_ids = recent_games['game_id'].tolist()
        
        if not game_ids:
            return self._get_default_advanced_features()
        
        # Filter play-by-play to recent games
        recent_pbp = pbp_df[pbp_df['game_id'].isin(game_ids)]
        
        if recent_pbp.empty:
            return self._get_default_advanced_features()
        
        # Define same weights as rolling features: [1.0, 1.0, 1.0, 0.6, 0.3]
        base_weights = [1.0, 1.0, 1.0, 0.6, 0.3]
        weights = base_weights[:len(game_ids)]  # Use only available games
        total_weight = sum(weights)
        
        # Calculate per-game advanced metrics, then apply weights
        game_metrics = []
        
        for i, game_id in enumerate(game_ids):
            game_pbp = recent_pbp[recent_pbp['game_id'] == game_id]
            weight = weights[i]
            
            # Initialize game metrics
            game_metric = {'weight': weight}
            
            # Offensive metrics for this game
            offense_plays = game_pbp[game_pbp['posteam'] == team]
            if not offense_plays.empty and 'epa' in offense_plays.columns:
                game_metric['epa_per_play_offense'] = offense_plays['epa'].mean()
                game_metric['success_rate_offense'] = (offense_plays['epa'] > 0).mean()
                
                # Pass/run breakdown
                pass_plays = offense_plays[offense_plays['play_type'] == 'pass']
                run_plays = offense_plays[offense_plays['play_type'] == 'run']
                total_plays = len(pass_plays) + len(run_plays)
                
                game_metric['pass_rate'] = len(pass_plays) / total_plays if total_plays > 0 else 0.5
                game_metric['epa_per_pass'] = pass_plays['epa'].mean() if not pass_plays.empty else 0
                game_metric['epa_per_run'] = run_plays['epa'].mean() if not run_plays.empty else 0
                
                # Explosive plays
                if 'yards_gained' in offense_plays.columns:
                    game_metric['explosive_play_rate'] = (offense_plays['yards_gained'] > 20).mean()
                else:
                    game_metric['explosive_play_rate'] = 0
                
                # Turnovers
                if 'interception' in offense_plays.columns:
                    turnovers = offense_plays['interception'].sum()
                    if 'fumble_lost' in offense_plays.columns:
                        turnovers += offense_plays['fumble_lost'].sum()
                    game_metric['turnover_rate'] = turnovers / len(offense_plays) if len(offense_plays) > 0 else 0
                else:
                    game_metric['turnover_rate'] = 0
            else:
                # No EPA data for this game
                game_metric.update({
                    'epa_per_play_offense': 0,
                    'success_rate_offense': 0.45,
                    'pass_rate': 0.58,
                    'epa_per_pass': 0,
                    'epa_per_run': 0,
                    'explosive_play_rate': 0.1,
                    'turnover_rate': 0.02
                })
            
            # Defensive metrics for this game
            defense_plays = game_pbp[game_pbp['defteam'] == team]
            if not defense_plays.empty and 'epa' in defense_plays.columns:
                game_metric['epa_per_play_defense'] = defense_plays['epa'].mean()
                game_metric['success_rate_allowed'] = (defense_plays['epa'] > 0).mean()
                
                # Explosive plays allowed
                if 'yards_gained' in defense_plays.columns:
                    game_metric['explosive_plays_allowed'] = (defense_plays['yards_gained'] > 20).mean()
                else:
                    game_metric['explosive_plays_allowed'] = 0.1
                
                # Pressure rate (sacks, hits, pressures per pass attempt faced)
                pass_attempts_faced = defense_plays[defense_plays['play_type'] == 'pass']
                if not pass_attempts_faced.empty:
                    pressures = 0
                    # Count sacks
                    if 'sack' in defense_plays.columns:
                        pressures += defense_plays['sack'].sum()
                    # Count QB hits
                    if 'qb_hit' in defense_plays.columns:
                        pressures += defense_plays['qb_hit'].sum()
                    # Count pressures (if available)
                    if 'was_pressure' in defense_plays.columns:
                        pressures += defense_plays['was_pressure'].sum()
                    
                    game_metric['pressure_rate'] = pressures / len(pass_attempts_faced) if len(pass_attempts_faced) > 0 else 0
                else:
                    game_metric['pressure_rate'] = 0
                
                # Third down stop rate
                third_down_plays = defense_plays[defense_plays['down'] == 3]
                if not third_down_plays.empty and 'first_down' in defense_plays.columns:
                    third_down_conversions = third_down_plays['first_down'].sum()
                    game_metric['third_down_stop_rate'] = 1 - (third_down_conversions / len(third_down_plays))
                else:
                    game_metric['third_down_stop_rate'] = 0.65  # NFL average ~35% conversion rate
                
                # Defensive turnover rate (interceptions + fumbles recovered)
                total_defensive_plays = len(defense_plays)
                if total_defensive_plays > 0:
                    turnovers_forced = 0
                    # Count interceptions
                    if 'interception' in defense_plays.columns:
                        turnovers_forced += defense_plays['interception'].sum()
                    # Count fumbles recovered by defense
                    if 'fumble_lost' in defense_plays.columns:
                        # fumble_lost from offense perspective = fumble_recovered from defense perspective
                        turnovers_forced += defense_plays['fumble_lost'].sum()
                    elif 'fumble_recovery_1_team' in defense_plays.columns:
                        # Alternative fumble recovery column
                        fumble_recoveries = defense_plays[defense_plays['fumble_recovery_1_team'] == team]
                        turnovers_forced += len(fumble_recoveries)
                    
                    game_metric['defensive_turnover_rate'] = turnovers_forced / total_defensive_plays
                else:
                    game_metric['defensive_turnover_rate'] = 0.025  # NFL average ~2.5%
                    
            else:
                game_metric.update({
                    'epa_per_play_defense': 0,
                    'success_rate_allowed': 0.45,
                    'explosive_plays_allowed': 0.1,
                    'pressure_rate': 0.25,  # NFL average pressure rate
                    'third_down_stop_rate': 0.65,  # NFL average stop rate
                    'defensive_turnover_rate': 0.025  # NFL average ~2.5%
                })
            
            game_metrics.append(game_metric)
        
        # Calculate weighted averages across all games
        if game_metrics:
            metric_names = [
                'epa_per_play_offense', 'success_rate_offense', 'pass_rate',
                'epa_per_pass', 'epa_per_run', 'explosive_play_rate', 'turnover_rate',
                'epa_per_play_defense', 'success_rate_allowed', 'explosive_plays_allowed',
                'pressure_rate', 'third_down_stop_rate', 'defensive_turnover_rate'
            ]
            
            for metric in metric_names:
                weighted_sum = sum(game[metric] * game['weight'] for game in game_metrics)
                features[metric] = weighted_sum / total_weight
        else:
            features.update(self._get_default_advanced_features())
        
        return features
    
    
    def _get_default_advanced_features(self) -> Dict:
        """Get default advanced feature values."""
        return {
            'epa_per_play_offense': 0.0,
            'epa_per_play_defense': 0.0,
            'success_rate_offense': 0.45,
            'success_rate_allowed': 0.45,
            'pass_rate': 0.58,  # NFL average
            'epa_per_pass': 0.0,
            'epa_per_run': 0.0,
            'explosive_play_rate': 0.1,
            'explosive_plays_allowed': 0.1,
            'turnover_rate': 0.02,
            'pressure_rate': 0.25,  # NFL average pressure rate
            'third_down_stop_rate': 0.65,  # NFL average stop rate (65% stops, 35% conversions)
            'defensive_turnover_rate': 0.025  # NFL average ~2.5% (1 turnover per 40 plays)
        }
    
    def create_matchup_features(self, features_df: pd.DataFrame, random_seed: int = 42) -> pd.DataFrame:
        """
        Create head-to-head matchup features using Team A vs Team B structure.
        
        Uses random assignment to determine Team A/Team B, allowing the model
        to learn home field advantage as a parameter rather than always assuming
        home team perspective.
        
        Args:
            features_df: DataFrame with team features
            random_seed: Random seed for reproducible Team A/B assignment
            
        Returns:
            DataFrame with matchup features where all differentials are TeamA - TeamB
        """
        logger.info("Creating matchup features with Team A vs Team B structure")
        
        # Set random seed for reproducibility
        np.random.seed(random_seed)
        
        # Group by game_id to get both teams
        games = features_df.groupby('game_id')
        
        matchup_features = []
        
        for game_id, teams in games:
            if len(teams) != 2:
                continue
                
            home_team = teams[teams['is_home'] == 1].iloc[0]
            away_team = teams[teams['is_home'] == 0].iloc[0]
            
            # Randomly assign Team A and Team B (50/50 chance)
            if np.random.random() > 0.5:
                team_a = home_team
                team_b = away_team
                is_team_a_home = 1
            else:
                team_a = away_team
                team_b = home_team
                is_team_a_home = 0
            
            # Calculate all differentials as Team A - Team B
            matchup = {
                'game_id': game_id,
                'team_a': team_a['team'],
                'team_b': team_b['team'],
                'team_a_win': team_a['result'],
                'is_team_a_home': is_team_a_home,  # This is the learnable home advantage!
                
                # Point differentials (Team A - Team B)
                'pts_diff_matchup': team_a['pts_scored_avg_l3'] - team_b['pts_scored_avg_l3'],
                'pts_allowed_diff': team_a['pts_allowed_avg_l3'] - team_b['pts_allowed_avg_l3'],
                
                # Performance differentials (Team A - Team B)
                'win_pct_diff': team_a['win_pct_l3'] - team_b['win_pct_l3'],
                'rest_advantage': team_a['rest_days'] - team_b['rest_days'],
                
                # Advanced metric differentials (Team A - Team B)
                'epa_offense_diff': team_a.get('epa_per_play_offense', 0) - team_b.get('epa_per_play_offense', 0),
                'epa_defense_diff': team_a.get('epa_per_play_defense', 0) - team_b.get('epa_per_play_defense', 0),
                'success_rate_diff': team_a.get('success_rate_offense', 0.45) - team_b.get('success_rate_offense', 0.45),
                'success_rate_defense_diff': team_a.get('success_rate_allowed', 0.45) - team_b.get('success_rate_allowed', 0.45),
                'pressure_rate_diff': team_a.get('pressure_rate', 0.25) - team_b.get('pressure_rate', 0.25),
                'third_down_stop_diff': team_a.get('third_down_stop_rate', 0.65) - team_b.get('third_down_stop_rate', 0.65),
                'explosive_defense_diff': team_a.get('explosive_plays_allowed', 0.1) - team_b.get('explosive_plays_allowed', 0.1),
                'defensive_turnover_diff': team_a.get('defensive_turnover_rate', 0.025) - team_b.get('defensive_turnover_rate', 0.025),
                
                # Situational features
                'both_on_short_week': team_a['is_short_week'] * team_b['is_short_week'],
                'is_early_season': team_a['is_early_season'],  # Same for both teams
                
                # Momentum (Team A - Team B)
                'streak_diff': (team_a['win_streak'] - team_a['loss_streak']) - 
                              (team_b['win_streak'] - team_b['loss_streak']),
                
                # For backward compatibility - store actual home/away teams
                'home_team': home_team['team'],
                'away_team': away_team['team'],
                'home_win': home_team['result']  # Keep for validation
            }
            
            matchup_features.append(matchup)
        
        matchup_df = pd.DataFrame(matchup_features)
        
        # Log statistics about the random assignment
        home_percentage = matchup_df['is_team_a_home'].mean()
        logger.info(f"Created {len(matchup_df)} matchup features")
        logger.info(f"Team A is home in {home_percentage:.1%} of games (should be ~50%)")
        
        return matchup_df
    
    def create_training_dataset(self, 
                               features_df: pd.DataFrame,
                               matchup_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Create final training dataset with all features.
        
        Args:
            features_df: Team features
            matchup_df: Matchup features
            
        Returns:
            Tuple of (X features, y target)
        """
        logger.info("Creating training dataset")
        
        # Use matchup features as base
        X = matchup_df.drop(['game_id', 'home_team', 'away_team', 'home_win'], axis=1)
        y = matchup_df['home_win']
        
        # Add any additional engineered features here
        X['home_field_squared'] = X['home_field_advantage'] ** 2
        X['rest_advantage_squared'] = X['rest_advantage'] ** 2
        X['pts_diff_rest_interaction'] = X['pts_diff_matchup'] * X['rest_advantage']
        
        logger.info(f"Final dataset shape: X={X.shape}, y={y.shape}")
        logger.info(f"Features: {list(X.columns)}")
        
        return X, y