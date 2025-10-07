"""
NFL Ensemble Model Trainer - Regression Version

This module provides the NFLEnsembleTrainerRegression class for training ensemble models
to predict point spreads (home team score - away team score) in NFL games.

Similar to classification version but uses regression algorithms and metrics.
"""

import pandas as pd
import numpy as np
import joblib
import logging
from typing import Dict, List, Any, Union
from datetime import datetime

# Import regression models
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

# Import boosting regressors
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

# Try to import CatBoost
try:
    from catboost import CatBoostRegressor
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False
    print("CatBoost not available - will use 4 models instead of 5")

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class NFLEnsembleTrainerRegression:
    """
    NFL Ensemble Model Trainer for spread prediction using regression algorithms.
    
    Combines multiple regression models with weighted voting based on cross-validation performance.
    Uses the same weighting scheme as classification: Best=42%, XGBoost=40%, Others=18%.
    """
    
    def __init__(self, random_state: int = 42):
        """
        Initialize the ensemble trainer.
        
        Args:
            random_state: Random state for reproducibility
        """
        self.random_state = random_state
        self.models = {}
        self.ensemble = None
        self.scaler = StandardScaler()
        self.feature_names = None
        self.validation_scores = {}
        self.is_fitted = False
        
        # Weighted ensemble attributes
        self.ensemble_weights = {}
        self.best_model_name = None
        self.cv_scores = {}
    
    def _get_base_models(self) -> Dict[str, Any]:
        """
        Get base regression models with default parameters.
        
        Returns:
            Dictionary of model name to model instance
        """
        models = {
            'xgboost': XGBRegressor(
                random_state=self.random_state,
                verbosity=0
            ),
            'lightgbm': LGBMRegressor(
                random_state=self.random_state,
                verbosity=-1
            ),
            'random_forest': RandomForestRegressor(
                random_state=self.random_state,
                n_jobs=-1
            ),
            'ridge': Ridge(
                random_state=self.random_state
            ),
            'elastic_net': ElasticNet(
                random_state=self.random_state,
                max_iter=2000
            )
        }
        
        if CATBOOST_AVAILABLE:
            models['catboost'] = CatBoostRegressor(
                random_state=self.random_state,
                verbose=False
            )
        
        return models
    
    def _get_hyperparameter_grids(self) -> Dict[str, Dict[str, List]]:
        """
        Get hyperparameter search grids for each model.
        
        Returns:
            Dictionary of model name to hyperparameter grid
        """
        grids = {
            'xgboost': {
                'n_estimators': [200, 300, 500, 1000],
                'max_depth': [3, 4, 5, 6, -1],
                'learning_rate': [0.01, 0.05, 0.1, 0.2],
                'subsample': [0.8, 0.9, 1.0],
                'colsample_bytree': [0.8, 0.9, 1.0],
                'reg_alpha': [0, 0.1, 0.5],
                'reg_lambda': [0.5, 1, 1.5, 2]
            },
            'lightgbm': {
                'n_estimators': [100, 200, 300, 500],
                'max_depth': [3, 4, 5, 6, -1],
                'learning_rate': [0.01, 0.05, 0.1, 0.2],
                'subsample': [0.8, 0.9, 1.0],
                'colsample_bytree': [0.8, 0.9, 1.0],
                'reg_alpha': [0, 0.1, 0.5],
                'reg_lambda': [0, 0.1, 0.5],
                'num_leaves': [15, 31, 63, 127]
            },
            'random_forest': {
                'n_estimators': [100, 200, 300, 500],
                'max_depth': [3, 5, 7, 10, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4],
                'max_features': ['sqrt', 'log2', 0.5, 0.8]
            },
            'ridge': {
                'alpha': [0.1, 1.0, 10.0, 100.0, 1000.0],
                'solver': ['auto', 'svd', 'cholesky', 'lsqr', 'saga']
            },
            'elastic_net': {
                'alpha': [0.1, 1.0, 10.0, 100.0],
                'l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9],
                'max_iter': [1000, 2000, 5000]
            }
        }
        
        if CATBOOST_AVAILABLE:
            grids['catboost'] = {
                'iterations': [100, 200, 500],
                'depth': [3, 4, 5, 6],
                'learning_rate': [0.01, 0.05, 0.1, 0.2],
                'l2_leaf_reg': [1, 3, 5, 7, 9],
                'border_count': [32, 64, 128],
                'subsample': [0.8, 0.9, 1.0]
            }
        
        return grids
    
    def optimize_hyperparameters(self, X: pd.DataFrame, y: pd.Series, 
                                cv_folds: int = 5, n_iter: int = 100) -> Dict[str, Any]:
        """
        Optimize hyperparameters for each model using time-series cross-validation.
        
        Args:
            X: Feature matrix
            y: Target vector (point spreads)
            cv_folds: Number of cross-validation folds
            n_iter: Number of random search iterations per model
            
        Returns:
            Dictionary of optimized hyperparameters for each model
        """
        logger.info("Starting hyperparameter optimization...")
        
        # Scale features
        X_scaled = pd.DataFrame(
            self.scaler.fit_transform(X),
            columns=X.columns,
            index=X.index
        )
        
        # Time series cross-validation
        tscv = TimeSeriesSplit(n_splits=cv_folds)
        
        # Get base models and search grids
        base_models = self._get_base_models()
        search_grids = self._get_hyperparameter_grids()
        
        best_params = {}
        
        for model_name, model in base_models.items():
            if model_name not in search_grids:
                logger.warning(f"No search grid for {model_name}, skipping optimization")
                best_params[model_name] = {}
                continue
            
            logger.info(f"Optimizing {model_name}...")
            
            # Use a subset of data for faster optimization if dataset is large
            if len(X_scaled) > 1000:
                search_X = X_scaled.iloc[-1000:]  # Use most recent 1000 samples
                search_y = y.iloc[-1000:]
            else:
                search_X = X_scaled
                search_y = y
            
            random_search = RandomizedSearchCV(
                estimator=model,
                param_distributions=search_grids[model_name],
                n_iter=n_iter,
                cv=tscv,
                scoring='neg_mean_absolute_error',  # MAE for regression
                random_state=self.random_state,
                verbose=0,
                n_jobs=-1
            )
            
            try:
                random_search.fit(search_X, search_y)
                best_params[model_name] = random_search.best_params_
                
                logger.info(f"{model_name} best MAE: {-random_search.best_score_:.4f}")
                logger.info(f"{model_name} best params: {random_search.best_params_}")
                
            except Exception as e:
                logger.error(f"Error optimizing {model_name}: {e}")
                best_params[model_name] = {}
        
        return best_params
    
    def train_ensemble(self, X: pd.DataFrame, y: pd.Series, 
                      optimized_params: Dict[str, Any] = None,
                      cv_folds: int = 5) -> Dict[str, float]:
        """
        Train the ensemble model with optimized hyperparameters using weighted voting.
        
        Args:
            X: Feature matrix
            y: Target vector (point spreads)
            optimized_params: Pre-optimized hyperparameters (optional)
            cv_folds: Number of cross-validation folds for validation
            
        Returns:
            Dictionary of validation scores
        """
        logger.info("Training ensemble model with weighted voting...")
        
        self.feature_names = X.columns.tolist()
        
        # Scale features
        X_scaled = pd.DataFrame(
            self.scaler.fit_transform(X),
            columns=X.columns,
            index=X.index
        )
        
        # Get base models
        base_models = self._get_base_models()
        
        # Apply optimized parameters if provided
        if optimized_params:
            for model_name, params in optimized_params.items():
                if model_name in base_models and params:
                    base_models[model_name].set_params(**params)
        
        # Cross-validation to determine best model and calculate weights
        tscv = TimeSeriesSplit(n_splits=cv_folds)
        cv_scores = {}
        
        for model_name, model in base_models.items():
            logger.info(f"Training {model_name}...")
            mae_scores = []
            
            for train_idx, val_idx in tscv.split(X_scaled):
                X_train_cv, X_val_cv = X_scaled.iloc[train_idx], X_scaled.iloc[val_idx]
                y_train_cv, y_val_cv = y.iloc[train_idx], y.iloc[val_idx]
                
                model.fit(X_train_cv, y_train_cv)
                y_pred_cv = model.predict(X_val_cv)
                mae = mean_absolute_error(y_val_cv, y_pred_cv)
                mae_scores.append(mae)
            
            avg_mae = np.mean(mae_scores)
            cv_scores[model_name] = avg_mae
            logger.info(f"{model_name} CV MAE: {avg_mae:.4f}")
        
        # Find best model (lowest MAE)
        best_model_name = min(cv_scores.keys(), key=lambda k: cv_scores[k])
        logger.info(f"Best model: {best_model_name} (MAE: {cv_scores[best_model_name]:.4f})")
        
        # Calculate ensemble weights
        self.best_model_name = best_model_name
        self.cv_scores = cv_scores
        self.ensemble_weights = self._calculate_ensemble_weights(
            best_model_name, list(base_models.keys())
        )
        
        logger.info(f"Ensemble weights: {self.ensemble_weights}")
        
        # Create weighted ensemble
        weighted_estimators = [
            (name, model) for name, model in base_models.items()
        ]
        
        # Create weights list in same order as estimators
        weights = [self.ensemble_weights[name] for name, _ in weighted_estimators]
        
        self.ensemble = VotingRegressor(
            estimators=weighted_estimators,
            weights=weights
        )
        
        # Store individual models
        self.models = base_models
        
        # Fit the ensemble
        self.ensemble.fit(X_scaled, y)
        
        # Validate ensemble performance
        validation_scores = self._validate_ensemble(X_scaled, y, cv_folds)
        self.validation_scores = validation_scores
        self.is_fitted = True
        
        logger.info("Weighted ensemble training completed!")
        return validation_scores
    
    def _calculate_ensemble_weights(self, best_model_name: str, all_model_names: List[str]) -> Dict[str, float]:
        """
        Calculate ensemble weights based on best performing model.
        
        Same weighting scheme as classification:
        - Best model: 0.42 (42%)
        - XGBoost: 0.40 (40%) if not the best model
        - Others: Split remaining 0.18 (18%)
        
        Args:
            best_model_name: Name of the best performing model
            all_model_names: List of all model names
            
        Returns:
            Dictionary mapping model names to weights
        """
        weights = {}
        
        if best_model_name == 'xgboost':
            # XGBoost is best, gets 0.42, others split remaining 0.58
            other_models = [m for m in all_model_names if m != 'xgboost']
            other_weight = 0.58 / len(other_models) if other_models else 0
            
            for model_name in all_model_names:
                if model_name == 'xgboost':
                    weights[model_name] = 0.42
                else:
                    weights[model_name] = other_weight
        else:
            # Best model gets 0.42, XGBoost gets 0.40, others split 0.18
            other_models = [m for m in all_model_names if m not in [best_model_name, 'xgboost']]
            other_weight = 0.18 / len(other_models) if other_models else 0
            
            for model_name in all_model_names:
                if model_name == best_model_name:
                    weights[model_name] = 0.42
                elif model_name == 'xgboost':
                    weights[model_name] = 0.40
                else:
                    weights[model_name] = other_weight
        
        return weights
    
    def _validate_ensemble(self, X: pd.DataFrame, y: pd.Series, 
                          cv_folds: int) -> Dict[str, float]:
        """
        Validate ensemble performance using time-series cross-validation.
        
        Args:
            X: Scaled feature matrix
            y: Target vector
            cv_folds: Number of cross-validation folds
            
        Returns:
            Dictionary of validation metrics
        """
        logger.info("Validating ensemble performance...")
        
        tscv = TimeSeriesSplit(n_splits=cv_folds)
        scores = {
            'mae': [],
            'mse': [],
            'rmse': [],
            'r2': []
        }
        
        for train_idx, val_idx in tscv.split(X):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            
            # Create temporary ensemble for this fold
            temp_models = self._get_base_models()
            temp_estimators = [(name, model) for name, model in temp_models.items()]
            temp_weights = [self.ensemble_weights[name] for name, _ in temp_estimators]
            
            temp_ensemble = VotingRegressor(
                estimators=temp_estimators,
                weights=temp_weights
            )
            
            # Fit and predict
            temp_ensemble.fit(X_train, y_train)
            y_pred = temp_ensemble.predict(X_val)
            
            # Calculate scores
            scores['mae'].append(mean_absolute_error(y_val, y_pred))
            scores['mse'].append(mean_squared_error(y_val, y_pred))
            scores['rmse'].append(np.sqrt(mean_squared_error(y_val, y_pred)))
            scores['r2'].append(r2_score(y_val, y_pred))
        
        # Calculate mean and std for each metric
        validation_results = {}
        for metric, fold_scores in scores.items():
            validation_results[f'{metric}_mean'] = np.mean(fold_scores)
            validation_results[f'{metric}_std'] = np.std(fold_scores)
        
        return validation_results
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions using the trained ensemble.
        
        Args:
            X: Feature matrix
            
        Returns:
            Predicted spreads (home team score - away team score)
        """
        if not self.is_fitted:
            raise ValueError("Model must be trained before making predictions")
        
        # Scale features
        X_scaled = pd.DataFrame(
            self.scaler.transform(X),
            columns=X.columns,
            index=X.index
        )
        
        return self.ensemble.predict(X_scaled)
    
    def get_feature_importance(self) -> pd.DataFrame:
        """
        Get feature importance from tree-based models in the ensemble.
        
        Returns:
            DataFrame with feature importance scores
        """
        if not self.is_fitted:
            raise ValueError("Model must be trained before getting feature importance")
        
        importance_data = []
        
        for model_name, model in self.models.items():
            if hasattr(model, 'feature_importances_'):
                importance = model.feature_importances_
                for i, feature in enumerate(self.feature_names):
                    importance_data.append({
                        'model': model_name,
                        'feature': feature,
                        'importance': importance[i]
                    })
        
        if importance_data:
            importance_df = pd.DataFrame(importance_data)
            # Average importance across models
            avg_importance = importance_df.groupby('feature')['importance'].mean().reset_index()
            avg_importance = avg_importance.sort_values('importance', ascending=False)
            return avg_importance
        else:
            logger.warning("No tree-based models found for feature importance")
            return pd.DataFrame()
    
    def save_model(self, filepath: str):
        """
        Save the trained ensemble model.
        
        Args:
            filepath: Path to save the model
        """
        if not self.is_fitted:
            raise ValueError("Model must be trained before saving")
        
        model_data = {
            'ensemble': self.ensemble,
            'models': self.models,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'validation_scores': self.validation_scores,
            'random_state': self.random_state,
            'ensemble_weights': getattr(self, 'ensemble_weights', {}),
            'best_model_name': getattr(self, 'best_model_name', 'unknown'),
            'cv_scores': getattr(self, 'cv_scores', {}),
            'model_type': 'regression'
        }
        
        joblib.dump(model_data, filepath)
        logger.info(f"Model saved to {filepath}")
        logger.info(f"Weights: {model_data['ensemble_weights']}")
        logger.info(f"Best model: {model_data['best_model_name']}")
    
    def load_model(self, filepath: str):
        """
        Load a trained ensemble model.
        
        Args:
            filepath: Path to the saved model
        """
        model_data = joblib.load(filepath)
        
        self.ensemble = model_data['ensemble']
        self.models = model_data['models']
        self.scaler = model_data['scaler']
        self.feature_names = model_data['feature_names']
        self.validation_scores = model_data['validation_scores']
        self.random_state = model_data['random_state']
        
        # Load weighted ensemble attributes (for backwards compatibility)
        self.ensemble_weights = model_data.get('ensemble_weights', {})
        self.best_model_name = model_data.get('best_model_name', 'unknown')
        self.cv_scores = model_data.get('cv_scores', {})
        
        self.is_fitted = True
        
        logger.info(f"Model loaded from {filepath}")
        if self.ensemble_weights:
            logger.info(f"Loaded weights: {self.ensemble_weights}")
            logger.info(f"Best model: {self.best_model_name}")


def evaluate_nfl_regression_model(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Evaluate NFL spread prediction model with football-specific metrics.
    
    Args:
        y_true: True spreads (home team score - away team score)
        y_pred: Predicted spreads
        
    Returns:
        Dictionary of evaluation metrics
    """
    metrics = {
        'mae': mean_absolute_error(y_true, y_pred),
        'mse': mean_squared_error(y_true, y_pred),
        'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
        'r2': r2_score(y_true, y_pred)
    }
    
    # NFL-specific metrics
    # Accuracy within common betting margins
    within_3_points = np.abs(y_true - y_pred) <= 3
    within_7_points = np.abs(y_true - y_pred) <= 7
    within_14_points = np.abs(y_true - y_pred) <= 14
    
    metrics['accuracy_within_3'] = np.mean(within_3_points)
    metrics['accuracy_within_7'] = np.mean(within_7_points)
    metrics['accuracy_within_14'] = np.mean(within_14_points)
    
    # Sign accuracy (correctly predicting winner)
    sign_accuracy = np.sign(y_true) == np.sign(y_pred)
    metrics['sign_accuracy'] = np.mean(sign_accuracy)
    
    # Push accuracy (correctly predicting non-ties)
    non_tie_mask = y_true != 0
    if np.sum(non_tie_mask) > 0:
        push_accuracy = np.sign(y_true[non_tie_mask]) == np.sign(y_pred[non_tie_mask])
        metrics['push_accuracy'] = np.mean(push_accuracy)
    else:
        metrics['push_accuracy'] = 0.0
    
    return metrics