"""
NFL Game Prediction XGBoost Model Trainer

This module implements a pure XGBoost model optimized for NFL game prediction.
Simplified version without ensemble complexity.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV, cross_val_score
from sklearn.metrics import (accuracy_score, roc_auc_score, precision_score, 
                           recall_score, f1_score, brier_score_loss, log_loss)
import xgboost as xgb
import joblib
import logging
from typing import Dict, Any, Optional
import warnings
warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class NFLXGBoostTrainer:
    """
    NFL Game Prediction XGBoost Trainer
    
    Pure XGBoost implementation optimized for NFL game prediction
    with time-series aware validation.
    """
    
    def __init__(self, random_state: int = 42):
        """
        Initialize the XGBoost trainer.
        
        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        self.model = None
        self.is_fitted = False
        self.feature_names = None
        self.validation_scores = {}
        self.best_params = {}
        
    def get_default_params(self) -> Dict[str, Any]:
        """
        Get default XGBoost parameters optimized for NFL prediction.
        
        Returns:
            Dictionary of default parameters
        """
        return {
            'n_estimators': 500,
            'max_depth': 5,
            'learning_rate': 0.01,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'reg_alpha': 0.1,
            'reg_lambda': 1.0,
            'random_state': self.random_state,
            'eval_metric': 'logloss',
            'verbosity': 0,
            'n_jobs': -1
        }
    
    def get_hyperparameter_grid(self) -> Dict[str, list]:
        """
        Get hyperparameter search grid for XGBoost.
        
        Returns:
            Dictionary of hyperparameter ranges
        """
        return {
            'n_estimators': [200, 300, 500, 700, 1000],
            'max_depth': [3, 4, 5, 6, 7],
            'learning_rate': [0.005, 0.01, 0.02, 0.05, 0.1],
            'subsample': [0.7, 0.8, 0.9, 1.0],
            'colsample_bytree': [0.7, 0.8, 0.9, 1.0],
            'reg_alpha': [0, 0.1, 0.5, 1.0],
            'reg_lambda': [0.5, 1.0, 1.5, 2.0],
            'min_child_weight': [1, 3, 5],
            'gamma': [0, 0.1, 0.2]
        }
    
    def optimize_hyperparameters(self, X: pd.DataFrame, y: pd.Series, 
                                cv_folds: int = 5, n_iter: int = 100) -> Dict[str, Any]:
        """
        Optimize hyperparameters using time-series cross-validation.
        
        Args:
            X: Feature matrix
            y: Target vector
            cv_folds: Number of cross-validation folds
            n_iter: Number of random search iterations
            
        Returns:
            Dictionary of best parameters
        """
        logger.info("Starting XGBoost hyperparameter optimization...")
        
        # Use TimeSeriesSplit for proper temporal validation
        tscv = TimeSeriesSplit(n_splits=cv_folds)
        
        # Create base model with default params
        base_model = xgb.XGBClassifier(**self.get_default_params())
        
        # Get parameter grid
        param_grid = self.get_hyperparameter_grid()
        
        # Randomized search
        random_search = RandomizedSearchCV(
            estimator=base_model,
            param_distributions=param_grid,
            n_iter=n_iter,
            cv=tscv,
            scoring='roc_auc',
            n_jobs=-1,
            random_state=self.random_state,
            verbose=1
        )
        
        # Fit the search
        random_search.fit(X, y)
        
        # Store best parameters
        self.best_params = random_search.best_params_
        
        logger.info(f"Best AUC: {random_search.best_score_:.4f}")
        logger.info(f"Best params: {random_search.best_params_}")
        
        return self.best_params
    
    def train(self, X: pd.DataFrame, y: pd.Series, 
             params: Optional[Dict[str, Any]] = None,
             cv_folds: int = 5) -> Dict[str, float]:
        """
        Train the XGBoost model.
        
        Args:
            X: Feature matrix
            y: Target vector
            params: Model parameters (if None, uses defaults)
            cv_folds: Number of cross-validation folds for validation
            
        Returns:
            Dictionary of validation scores
        """
        logger.info("Training XGBoost model...")
        
        self.feature_names = X.columns.tolist()
        
        # Use provided params or defaults
        if params is None:
            params = self.get_default_params()
        
        # Create and train model
        self.model = xgb.XGBClassifier(**params)
        
        # Cross-validation for performance metrics
        tscv = TimeSeriesSplit(n_splits=cv_folds)
        
        # Get CV scores
        cv_scores = cross_val_score(
            self.model, X, y, 
            cv=tscv, 
            scoring='roc_auc', 
            n_jobs=-1
        )
        
        logger.info(f"CV AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
        # Fit final model on all data
        self.model.fit(X, y)
        
        # Validate model performance
        validation_scores = self._validate_model(X, y, cv_folds)
        self.validation_scores = validation_scores
        self.is_fitted = True
        
        logger.info("XGBoost training completed!")
        return validation_scores
    
    def _validate_model(self, X: pd.DataFrame, y: pd.Series, 
                       cv_folds: int) -> Dict[str, float]:
        """
        Validate model performance using time-series cross-validation.
        
        Args:
            X: Feature matrix
            y: Target vector
            cv_folds: Number of cross-validation folds
            
        Returns:
            Dictionary of validation scores
        """
        logger.info("Validating model performance...")
        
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
            
            # Create temporary model for this fold
            temp_model = xgb.XGBClassifier(**self.model.get_params())
            temp_model.fit(X_train, y_train)
            
            # Predictions
            y_pred = temp_model.predict(X_val)
            y_pred_proba = temp_model.predict_proba(X_val)[:, 1]
            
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
            
        # Log key metrics
        logger.info(f"Validation Results:")
        logger.info(f"  Accuracy: {validation_results['accuracy_mean']:.3f} ± {validation_results['accuracy_std']:.3f}")
        logger.info(f"  ROC AUC: {validation_results['roc_auc_mean']:.3f} ± {validation_results['roc_auc_std']:.3f}")
        logger.info(f"  Brier Score: {validation_results['brier_score_mean']:.3f} ± {validation_results['brier_score_std']:.3f}")
        
        return validation_results
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions using the trained model.
        
        Args:
            X: Feature matrix
            
        Returns:
            Predicted class labels
        """
        if not self.is_fitted:
            raise ValueError("Model must be trained before making predictions")
        
        return self.model.predict(X)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict class probabilities using the trained model.
        
        Args:
            X: Feature matrix
            
        Returns:
            Predicted probabilities for each class
        """
        if not self.is_fitted:
            raise ValueError("Model must be trained before making predictions")
        
        return self.model.predict_proba(X)
    
    def get_feature_importance(self, importance_type: str = 'gain') -> pd.DataFrame:
        """
        Get feature importance from the trained model.
        
        Args:
            importance_type: Type of importance ('gain', 'weight', 'cover')
        
        Returns:
            DataFrame with feature importance scores
        """
        if not self.is_fitted:
            raise ValueError("Model must be trained before getting feature importance")
        
        # Get importance scores
        importance_dict = self.model.get_booster().get_score(importance_type=importance_type)
        
        # Create DataFrame
        importance_df = pd.DataFrame([
            {'feature': self.feature_names[int(k.replace('f', ''))], 'importance': v}
            for k, v in importance_dict.items()
        ])
        
        # Sort by importance
        importance_df = importance_df.sort_values('importance', ascending=False)
        
        return importance_df
    
    def save_model(self, filepath: str):
        """
        Save the trained model.
        
        Args:
            filepath: Path to save the model
        """
        if not self.is_fitted:
            raise ValueError("Model must be trained before saving")
        
        model_data = {
            'model': self.model,
            'feature_names': self.feature_names,
            'validation_scores': self.validation_scores,
            'best_params': self.best_params,
            'random_state': self.random_state
        }
        
        joblib.dump(model_data, filepath)
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """
        Load a trained model.
        
        Args:
            filepath: Path to the saved model
        """
        model_data = joblib.load(filepath)
        
        self.model = model_data['model']
        self.feature_names = model_data['feature_names']
        self.validation_scores = model_data['validation_scores']
        self.best_params = model_data.get('best_params', {})
        self.random_state = model_data['random_state']
        self.is_fitted = True
        
        logger.info(f"Model loaded from {filepath}")
    
    def explain_prediction(self, X: pd.DataFrame, sample_idx: int = 0) -> Dict[str, Any]:
        """
        Explain a single prediction using feature contributions.
        
        Args:
            X: Feature matrix
            sample_idx: Index of sample to explain
            
        Returns:
            Dictionary with prediction explanation
        """
        if not self.is_fitted:
            raise ValueError("Model must be trained before explaining predictions")
        
        # Get prediction
        prob = self.model.predict_proba(X.iloc[[sample_idx]])[:, 1][0]
        pred_class = 1 if prob > 0.5 else 0
        
        # Get feature contributions (SHAP-like)
        booster = self.model.get_booster()
        
        # Convert to DMatrix for XGBoost
        dmatrix = xgb.DMatrix(X.iloc[[sample_idx]])
        
        # Get leaf predictions
        contribs = booster.predict(dmatrix, pred_contribs=True)[0]
        
        # Create explanation
        explanation = {
            'probability': prob,
            'prediction': pred_class,
            'feature_contributions': {}
        }
        
        # Map contributions to feature names
        for i, feature in enumerate(self.feature_names):
            explanation['feature_contributions'][feature] = contribs[i]
        
        # Add bias term
        explanation['bias'] = contribs[-1]
        
        return explanation


def quick_train_xgboost(X_train: pd.DataFrame, y_train: pd.Series, 
                       X_test: pd.DataFrame = None, y_test: pd.Series = None) -> NFLXGBoostTrainer:
    """
    Quick function to train XGBoost model with minimal configuration.
    
    Args:
        X_train: Training features
        y_train: Training target
        X_test: Test features (optional)
        y_test: Test target (optional)
        
    Returns:
        Trained XGBoost model trainer
    """
    trainer = NFLXGBoostTrainer()
    
    # Train with default parameters
    validation_scores = trainer.train(X_train, y_train, cv_folds=3)
    
    # If test data provided, evaluate
    if X_test is not None and y_test is not None:
        y_pred = trainer.predict(X_test)
        y_pred_proba = trainer.predict_proba(X_test)[:, 1]
        
        test_metrics = {
            'test_accuracy': accuracy_score(y_test, y_pred),
            'test_roc_auc': roc_auc_score(y_test, y_pred_proba),
            'test_brier_score': brier_score_loss(y_test, y_pred_proba)
        }
        
        logger.info("Test Set Performance:")
        for metric, value in test_metrics.items():
            logger.info(f"  {metric}: {value:.3f}")
    
    return trainer