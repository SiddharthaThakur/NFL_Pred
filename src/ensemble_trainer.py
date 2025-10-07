"""
NFL Game Prediction Ensemble Model Trainer

This module implements an ensemble of machine learning models optimized for NFL game prediction.
The ensemble combines multiple algorithms to leverage their different strengths for better predictions.

Model Selection Rationale:
1. XGBoost: Excellent at handling non-linear relationships and feature interactions
2. LightGBM: Fast training, good performance on tabular data, handles missing values well
3. Random Forest: Provides good baseline, different learning approach (bagging vs boosting)
4. Logistic Regression: Linear baseline, interpretable, good calibration
5. CatBoost: Robust to overfitting, handles categorical features natively
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV, cross_val_score
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, roc_auc_score, precision_score, 
                           recall_score, f1_score, brier_score_loss, log_loss)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb
try:
    import catboost as cb
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False
    print("CatBoost not available - will use 4 models instead of 5")

import joblib
import logging
from typing import Dict, List, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class NFLEnsembleTrainer:
    """
    NFL Game Prediction Ensemble Trainer
    
    Combines multiple machine learning models in an ensemble approach optimized
    for NFL game prediction with time-series aware validation.
    """
    
    def __init__(self, random_state: int = 42, use_calibration: bool = False, calibration_method: str = 'sigmoid'):
        """
        Initialize the ensemble trainer.
        
        Args:
            random_state: Random seed for reproducibility
            use_calibration: Whether to use probability calibration
            calibration_method: 'sigmoid' or 'isotonic' (only used if use_calibration=True)
        """
        self.random_state = random_state
        self.use_calibration = use_calibration
        self.calibration_method = calibration_method
        self.models = {}
        self.ensemble = None
        self.scaler = StandardScaler()
        self.is_fitted = False
        self.feature_names = None
        self.validation_scores = {}
        
    def _get_base_models(self) -> Dict[str, Any]:
        """
        Get base models with default hyperparameters.
        
        Returns:
            Dictionary of model name to model instance
        """
        models = {
            'xgboost': xgb.XGBClassifier(
                random_state=self.random_state,
                eval_metric='logloss',
                verbosity=0
            ),
            'random_forest': RandomForestClassifier(
                random_state=self.random_state,
                n_jobs=-1
            ),
            'logistic_regression': LogisticRegression(
                random_state=self.random_state,
                max_iter=1000
            )
        }
        
        return models
    
    def _get_hyperparameter_grids(self) -> Dict[str, Dict]:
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
            'random_forest': {
                'n_estimators': [100, 200, 300, 500],
                'max_depth': [3, 5, 7, 10, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4],
                'max_features': ['sqrt', 'log2', 0.5, 0.8]
            },
            'logistic_regression': {
                'C': [0.01, 0.1, 1, 10, 100],
                'penalty': ['l1', 'l2', 'elasticnet'],
                'solver': ['liblinear', 'saga'],
                'l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9]  # Only used with elasticnet
            }
        }
        
        return grids
    
    def optimize_hyperparameters(self, X: pd.DataFrame, y: pd.Series, 
                                cv_folds: int = 5, n_iter: int = 100) -> Dict[str, Any]:
        """
        Optimize hyperparameters for each model using time-series cross-validation.
        
        Args:
            X: Feature matrix
            y: Target vector
            cv_folds: Number of cross-validation folds
            n_iter: Number of random search iterations per model
            
        Returns:
            Dictionary of model name to best parameters
        """
        logger.info("Starting hyperparameter optimization...")
        
        # Use TimeSeriesSplit for proper temporal validation
        tscv = TimeSeriesSplit(n_splits=cv_folds)
        
        base_models = self._get_base_models()
        param_grids = self._get_hyperparameter_grids()
        
        best_params = {}
        
        for model_name, model in base_models.items():
            logger.info(f"Optimizing {model_name}...")
            
            # Handle logistic regression scaling
            if model_name == 'logistic_regression':
                X_scaled = self.scaler.fit_transform(X)
                search_X = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
            else:
                search_X = X
            
            # Randomized search with time series CV
            random_search = RandomizedSearchCV(
                estimator=model,
                param_distributions=param_grids[model_name],
                n_iter=n_iter,
                cv=tscv,
                scoring='roc_auc',
                n_jobs=-1,
                random_state=self.random_state,
                verbose=0
            )
            
            try:
                random_search.fit(search_X, y)
                best_params[model_name] = random_search.best_params_
                
                logger.info(f"{model_name} best AUC: {random_search.best_score_:.4f}")
                logger.info(f"{model_name} best params: {random_search.best_params_}")
                
            except Exception as e:
                logger.error(f"Error optimizing {model_name}: {e}")
                best_params[model_name] = {}
        
        return best_params
    
    def train_ensemble(self, X: pd.DataFrame, y: pd.Series, 
                      optimized_params: Dict[str, Any] = None,
                      cv_folds: int = 5) -> Dict[str, float]:
        """
        Train the ensemble model with optimized hyperparameters.
        
        Uses XGBoost-dominated weighted voting scheme:
        - XGBoost: 99% (almost all weight)
        - Others: Split remaining 1%
        
        Args:
            X: Feature matrix
            y: Target vector
            optimized_params: Pre-optimized hyperparameters (optional)
            cv_folds: Number of cross-validation folds for validation
            
        Returns:
            Dictionary of validation scores
        """
        logger.info("Training ensemble model with weighted voting...")
        
        self.feature_names = X.columns.tolist()
        
        # Get base models
        base_models = self._get_base_models()
        
        # Apply optimized parameters if provided
        if optimized_params:
            for model_name, params in optimized_params.items():
                if model_name in base_models and params:
                    base_models[model_name].set_params(**params)
        
        # Prepare data for each model
        X_scaled = self.scaler.fit_transform(X)
        X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
        
        # Train individual models with calibration and track CV scores
        calibrated_models = []
        cv_scores = {}
        tscv = TimeSeriesSplit(n_splits=cv_folds)
        
        for model_name, model in base_models.items():
            logger.info(f"Training {model_name}...")
            
            # Use scaled data for logistic regression, original for others
            model_X = X_scaled_df if model_name == 'logistic_regression' else X
            
            # Get CV score for this model to determine best performer
            try:
                scores = cross_val_score(model, model_X, y, cv=tscv, scoring='roc_auc', n_jobs=-1)
                cv_scores[model_name] = scores.mean()
                logger.info(f"{model_name} CV AUC: {scores.mean():.4f}")
            except Exception as e:
                logger.warning(f"Could not get CV score for {model_name}: {e}")
                cv_scores[model_name] = 0.5  # Default neutral score
            
            # Apply calibration if enabled
            if self.use_calibration:
                calibrated_model = CalibratedClassifierCV(
                    model, 
                    method=self.calibration_method,
                    cv=tscv
                )
                calibrated_model.fit(model_X, y)
                final_model = calibrated_model
                logger.info(f"  Applied {self.calibration_method} calibration to {model_name}")
            else:
                # Use raw model without calibration
                model.fit(model_X, y)
                final_model = model
                logger.info(f"  Using raw {model_name} (no calibration)")
            
            calibrated_models.append((model_name, final_model))
            self.models[model_name] = final_model
        
        # Determine best model and calculate weights
        best_model_name = max(cv_scores, key=cv_scores.get)
        weights = self._calculate_ensemble_weights(best_model_name, list(base_models.keys()))
        
        logger.info(f"Best model: {best_model_name} (AUC: {cv_scores[best_model_name]:.4f})")
        logger.info(f"Ensemble weights: {weights}")
        
        # Create weighted voting ensemble
        self.ensemble = VotingClassifier(
            estimators=calibrated_models,
            voting='soft',  # Use predicted probabilities
            weights=list(weights.values())
        )
        
        # Store weights for reference
        self.ensemble_weights = weights
        self.best_model_name = best_model_name
        self.cv_scores = cv_scores
        
        # Fit the ensemble
        self.ensemble.fit(X, y)
        
        # Validate ensemble performance
        validation_scores = self._validate_ensemble(X, y, cv_folds)
        self.validation_scores = validation_scores
        self.is_fitted = True
        
        logger.info("Weighted ensemble training completed!")
        return validation_scores
    
    def _calculate_ensemble_weights(self, best_model_name: str, all_model_names: List[str]) -> Dict[str, float]:
        """
        Calculate ensemble weights with heavy XGBoost preference.
        
        New weighting scheme:
        - XGBoost: 0.99 (99%) - Almost all weight to XGBoost
        - Others: Split remaining 0.01 (1%)
        
        This essentially makes it a single XGBoost model while maintaining ensemble structure.
        
        Args:
            best_model_name: Name of the best performing model
            all_model_names: List of all model names
            
        Returns:
            Dictionary mapping model names to weights
        """
        weights = {}
        
        # XGBoost gets 99%, others split the remaining 1%
        other_models = [m for m in all_model_names if m != 'xgboost']
        other_weight = 0.01 / len(other_models) if other_models else 0
        
        for model_name in all_model_names:
            if model_name == 'xgboost':
                weights[model_name] = 0.99
            else:
                weights[model_name] = other_weight
        
        return weights
    
    def _validate_ensemble(self, X: pd.DataFrame, y: pd.Series, 
                          cv_folds: int) -> Dict[str, float]:
        """
        Validate ensemble performance using time-series cross-validation.
        
        Args:
            X: Feature matrix
            y: Target vector
            cv_folds: Number of cross-validation folds
            
        Returns:
            Dictionary of validation scores
        """
        logger.info("Validating ensemble performance...")
        
        tscv = TimeSeriesSplit(n_splits=cv_folds)
        
        scores = {
            'accuracy': [],
            'roc_auc': [],
            'precision': [],
            'recall': [],
            'f1': [],
            'brier_score': [],
            'log_loss': []
        }
        
        for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            
            # Create temporary ensemble for this fold
            temp_models = self._get_base_models()
            temp_ensemble = VotingClassifier(
                estimators=[(name, model) for name, model in temp_models.items()],
                voting='soft'
            )
            
            # Fit and predict
            temp_ensemble.fit(X_train, y_train)
            y_pred = temp_ensemble.predict(X_val)
            y_pred_proba = temp_ensemble.predict_proba(X_val)[:, 1]
            
            # Calculate scores
            scores['accuracy'].append(accuracy_score(y_val, y_pred))
            scores['roc_auc'].append(roc_auc_score(y_val, y_pred_proba))
            scores['precision'].append(precision_score(y_val, y_pred))
            scores['recall'].append(recall_score(y_val, y_pred))
            scores['f1'].append(f1_score(y_val, y_pred))
            scores['brier_score'].append(brier_score_loss(y_val, y_pred_proba))
            scores['log_loss'].append(log_loss(y_val, y_pred_proba))
        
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
            Predicted class labels
        """
        if not self.is_fitted:
            raise ValueError("Model must be trained before making predictions")
        
        return self.ensemble.predict(X)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict class probabilities using the trained ensemble.
        
        Args:
            X: Feature matrix
            
        Returns:
            Predicted probabilities for each class
        """
        if not self.is_fitted:
            raise ValueError("Model must be trained before making predictions")
        
        return self.ensemble.predict_proba(X)
    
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
            if hasattr(model.calibrated_classifiers_[0], 'feature_importances_'):
                importance = model.calibrated_classifiers_[0].feature_importances_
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
            'cv_scores': getattr(self, 'cv_scores', {})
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


def evaluate_nfl_model(y_true: np.ndarray, y_pred: np.ndarray, 
                      y_pred_proba: np.ndarray) -> Dict[str, float]:
    """
    Comprehensive evaluation of NFL prediction model.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_pred_proba: Predicted probabilities
        
    Returns:
        Dictionary of evaluation metrics
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'roc_auc': roc_auc_score(y_true, y_pred_proba),
        'precision': precision_score(y_true, y_pred),
        'recall': recall_score(y_true, y_pred),
        'f1_score': f1_score(y_true, y_pred),
        'brier_score': brier_score_loss(y_true, y_pred_proba),
        'log_loss': log_loss(y_true, y_pred_proba)
    }
    
    # NFL-specific metrics
    # Home team baseline (assuming home team wins ~57% of time)
    home_baseline = 0.57
    metrics['vs_home_baseline'] = metrics['accuracy'] - home_baseline
    
    # Calibration assessment (closer to 0 is better)
    metrics['calibration_error'] = np.abs(y_pred_proba.mean() - y_true.mean())
    
    return metrics