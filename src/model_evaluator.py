"""
NFL Model Evaluation and Testing Framework

This module provides comprehensive evaluation tools for NFL game prediction models,
including time-series aware train/test splits, performance metrics, and visualizations.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import (confusion_matrix, classification_report, 
                           roc_curve, auc, precision_recall_curve,
                           brier_score_loss)
from sklearn.calibration import calibration_curve
import logging
from typing import Dict, List, Tuple, Any, Optional
import warnings
warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class NFLModelEvaluator:
    """
    Comprehensive evaluation framework for NFL prediction models.
    
    Provides time-series aware data splitting, performance evaluation,
    and visualization tools specifically designed for NFL game prediction.
    """
    
    def __init__(self, random_state: int = 42):
        """
        Initialize the model evaluator.
        
        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        self.results = {}
        
    def create_time_based_split(self, df: pd.DataFrame, 
                              test_size: float = 0.2,
                              validation_size: float = 0.1) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Create time-based train/validation/test split for NFL data.
        
        Uses the most recent data for testing to simulate real-world prediction scenarios.
        
        Args:
            df: DataFrame with game data (must have 'game_id' column with year info)
            test_size: Fraction of data to use for testing
            validation_size: Fraction of training data to use for validation
            
        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        logger.info("Creating time-based data split...")
        
        # Extract year from game_id (assumes format like '2023_01_KC_BUF')
        df = df.copy()
        df['year'] = df['game_id'].str[:4].astype(int)
        
        # Sort by year and week if available
        if 'week' in df.columns:
            df = df.sort_values(['year', 'week'])
        else:
            df = df.sort_values('year')
        
        # Calculate split points
        total_samples = len(df)
        test_samples = int(total_samples * test_size)
        
        # Test set: most recent data
        test_df = df.iloc[-test_samples:].copy()
        train_val_df = df.iloc[:-test_samples].copy()
        
        # Validation set: most recent from remaining data
        val_samples = int(len(train_val_df) * validation_size)
        if val_samples > 0:
            val_df = train_val_df.iloc[-val_samples:].copy()
            train_df = train_val_df.iloc[:-val_samples].copy()
        else:
            val_df = pd.DataFrame()
            train_df = train_val_df.copy()
        
        logger.info(f"Data split completed:")
        logger.info(f"  Train: {len(train_df)} samples ({train_df['year'].min()}-{train_df['year'].max()})")
        if not val_df.empty:
            logger.info(f"  Validation: {len(val_df)} samples ({val_df['year'].min()}-{val_df['year'].max()})")
        logger.info(f"  Test: {len(test_df)} samples ({test_df['year'].min()}-{test_df['year'].max()})")
        
        return train_df, val_df, test_df
    
    def evaluate_model(self, model: Any, X_test: pd.DataFrame, y_test: pd.Series,
                      model_name: str = "Model") -> Dict[str, Any]:
        """
        Comprehensive model evaluation on test set.
        
        Args:
            model: Trained model with predict and predict_proba methods
            X_test: Test features
            y_test: Test targets
            model_name: Name for the model (for reporting)
            
        Returns:
            Dictionary containing evaluation results
        """
        logger.info(f"Evaluating {model_name}...")
        
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Basic metrics
        from src.ensemble_trainer import evaluate_nfl_model
        metrics = evaluate_nfl_model(y_test, y_pred, y_pred_proba)
        
        # Additional NFL-specific analysis
        nfl_metrics = self._calculate_nfl_metrics(y_test, y_pred, y_pred_proba, X_test)
        metrics.update(nfl_metrics)
        
        # Store results
        self.results[model_name] = {
            'metrics': metrics,
            'predictions': {
                'y_true': y_test,
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba
            },
            'features': X_test
        }
        
        logger.info(f"{model_name} evaluation completed!")
        return metrics
    
    def _calculate_nfl_metrics(self, y_true: pd.Series, y_pred: np.ndarray, 
                             y_pred_proba: np.ndarray, X_test: pd.DataFrame) -> Dict[str, float]:
        """
        Calculate NFL-specific evaluation metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities
            X_test: Test features
            
        Returns:
            Dictionary of NFL-specific metrics
        """
        nfl_metrics = {}
        
        # Home team advantage analysis
        if 'is_team_a_home' in X_test.columns:
            home_mask = X_test['is_team_a_home'] == 1
            away_mask = X_test['is_team_a_home'] == 0
            
            if home_mask.sum() > 0:
                home_accuracy = (y_true[home_mask] == y_pred[home_mask]).mean()
                nfl_metrics['home_accuracy'] = home_accuracy
                
            if away_mask.sum() > 0:
                away_accuracy = (y_true[away_mask] == y_pred[away_mask]).mean()
                nfl_metrics['away_accuracy'] = away_accuracy
                
            if home_mask.sum() > 0 and away_mask.sum() > 0:
                nfl_metrics['home_away_diff'] = home_accuracy - away_accuracy
        
        # Early vs Late season performance
        if 'is_early_season' in X_test.columns:
            early_mask = X_test['is_early_season'] == 1
            late_mask = X_test['is_early_season'] == 0
            
            if early_mask.sum() > 0:
                early_accuracy = (y_true[early_mask] == y_pred[early_mask]).mean()
                nfl_metrics['early_season_accuracy'] = early_accuracy
                
            if late_mask.sum() > 0:
                late_accuracy = (y_true[late_mask] == y_pred[late_mask]).mean()
                nfl_metrics['late_season_accuracy'] = late_accuracy
        
        # Confidence analysis
        high_conf_mask = (y_pred_proba > 0.7) | (y_pred_proba < 0.3)
        if high_conf_mask.sum() > 0:
            high_conf_accuracy = (y_true[high_conf_mask] == y_pred[high_conf_mask]).mean()
            nfl_metrics['high_confidence_accuracy'] = high_conf_accuracy
            nfl_metrics['high_confidence_games'] = high_conf_mask.sum() / len(y_true)
        
        return nfl_metrics
    
    def plot_evaluation_results(self, model_name: str = None, save_path: str = None):
        """
        Create comprehensive evaluation plots.
        
        Args:
            model_name: Name of model to plot (if None, plots all models)
            save_path: Path to save plots (if None, displays plots)
        """
        if not self.results:
            logger.warning("No evaluation results found. Run evaluate_model first.")
            return
        
        models_to_plot = [model_name] if model_name else list(self.results.keys())
        
        for model in models_to_plot:
            if model not in self.results:
                logger.warning(f"No results found for {model}")
                continue
                
            self._plot_single_model(model, save_path)
    
    def _plot_single_model(self, model_name: str, save_path: str = None):
        """
        Create evaluation plots for a single model.
        
        Args:
            model_name: Name of the model
            save_path: Base path to save plots
        """
        results = self.results[model_name]
        y_true = results['predictions']['y_true']
        y_pred = results['predictions']['y_pred']
        y_pred_proba = results['predictions']['y_pred_proba']
        
        # Create subplots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle(f'{model_name} - Evaluation Results', fontsize=16, fontweight='bold')
        
        # 1. Confusion Matrix
        cm = confusion_matrix(y_true, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0])
        axes[0, 0].set_title('Confusion Matrix')
        axes[0, 0].set_xlabel('Predicted')
        axes[0, 0].set_ylabel('Actual')
        
        # 2. ROC Curve
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        axes[0, 1].plot(fpr, tpr, color='darkorange', lw=2, 
                       label=f'ROC curve (AUC = {roc_auc:.3f})')
        axes[0, 1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        axes[0, 1].set_xlim([0.0, 1.0])
        axes[0, 1].set_ylim([0.0, 1.05])
        axes[0, 1].set_xlabel('False Positive Rate')
        axes[0, 1].set_ylabel('True Positive Rate')
        axes[0, 1].set_title('ROC Curve')
        axes[0, 1].legend(loc="lower right")
        
        # 3. Precision-Recall Curve
        precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
        avg_precision = auc(recall, precision)
        axes[0, 2].plot(recall, precision, color='blue', lw=2,
                       label=f'PR curve (AP = {avg_precision:.3f})')
        axes[0, 2].set_xlabel('Recall')
        axes[0, 2].set_ylabel('Precision')
        axes[0, 2].set_title('Precision-Recall Curve')
        axes[0, 2].legend()
        
        # 4. Calibration Plot
        fraction_of_positives, mean_predicted_value = calibration_curve(
            y_true, y_pred_proba, n_bins=10)
        axes[1, 0].plot(mean_predicted_value, fraction_of_positives, "s-",
                       label=f'{model_name}')
        axes[1, 0].plot([0, 1], [0, 1], "k:", label="Perfectly calibrated")
        axes[1, 0].set_xlabel('Mean Predicted Probability')
        axes[1, 0].set_ylabel('Fraction of Positives')
        axes[1, 0].set_title('Calibration Plot')
        axes[1, 0].legend()
        
        # 5. Prediction Distribution
        axes[1, 1].hist(y_pred_proba[y_true == 0], bins=20, alpha=0.7, 
                       label='Team A Loss', color='red')
        axes[1, 1].hist(y_pred_proba[y_true == 1], bins=20, alpha=0.7, 
                       label='Team A Win', color='blue')
        axes[1, 1].set_xlabel('Predicted Probability')
        axes[1, 1].set_ylabel('Count')
        axes[1, 1].set_title('Prediction Distribution')
        axes[1, 1].legend()
        
        # 6. Feature Importance (if available)
        if hasattr(self.results[model_name], 'feature_importance'):
            importance = self.results[model_name]['feature_importance']
            top_features = importance.head(10)
            axes[1, 2].barh(range(len(top_features)), top_features['importance'])
            axes[1, 2].set_yticks(range(len(top_features)))
            axes[1, 2].set_yticklabels(top_features['feature'])
            axes[1, 2].set_xlabel('Importance')
            axes[1, 2].set_title('Top 10 Feature Importance')
        else:
            # Performance by confidence level
            confidence_bins = np.arange(0, 1.1, 0.1)
            accuracies = []
            counts = []
            
            for i in range(len(confidence_bins) - 1):
                lower, upper = confidence_bins[i], confidence_bins[i + 1]
                mask = (y_pred_proba >= lower) & (y_pred_proba < upper)
                if mask.sum() > 0:
                    acc = (y_true[mask] == y_pred[mask]).mean()
                    accuracies.append(acc)
                    counts.append(mask.sum())
                else:
                    accuracies.append(0)
                    counts.append(0)
            
            x_pos = np.arange(len(confidence_bins) - 1)
            bars = axes[1, 2].bar(x_pos, accuracies, alpha=0.7)
            axes[1, 2].set_xlabel('Prediction Confidence Bin')
            axes[1, 2].set_ylabel('Accuracy')
            axes[1, 2].set_title('Accuracy by Confidence Level')
            axes[1, 2].set_xticks(x_pos)
            axes[1, 2].set_xticklabels([f'{confidence_bins[i]:.1f}-{confidence_bins[i+1]:.1f}' 
                                      for i in range(len(confidence_bins) - 1)], rotation=45)
            
            # Add count labels on bars
            for bar, count in zip(bars, counts):
                height = bar.get_height()
                axes[1, 2].text(bar.get_x() + bar.get_width()/2., height,
                               f'n={count}', ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(f"{save_path}/{model_name}_evaluation.png", dpi=300, bbox_inches='tight')
            logger.info(f"Evaluation plot saved to {save_path}/{model_name}_evaluation.png")
        else:
            plt.show()
    
    def compare_models(self, metrics_to_compare: List[str] = None) -> pd.DataFrame:
        """
        Compare multiple models across different metrics.
        
        Args:
            metrics_to_compare: List of metrics to include in comparison
            
        Returns:
            DataFrame with model comparison results
        """
        if not self.results:
            logger.warning("No evaluation results found.")
            return pd.DataFrame()
        
        if metrics_to_compare is None:
            metrics_to_compare = ['accuracy', 'roc_auc', 'precision', 'recall', 
                                'f1_score', 'brier_score', 'vs_home_baseline']
        
        comparison_data = []
        for model_name, results in self.results.items():
            model_metrics = {'model': model_name}
            for metric in metrics_to_compare:
                if metric in results['metrics']:
                    model_metrics[metric] = results['metrics'][metric]
                else:
                    model_metrics[metric] = np.nan
            comparison_data.append(model_metrics)
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.round(4)
        
        logger.info("Model comparison completed!")
        return comparison_df
    
    def generate_report(self, model_name: str = None) -> str:
        """
        Generate a comprehensive evaluation report.
        
        Args:
            model_name: Name of model to report on (if None, reports on all models)
            
        Returns:
            String containing the evaluation report
        """
        if not self.results:
            return "No evaluation results found. Run evaluate_model first."
        
        models_to_report = [model_name] if model_name else list(self.results.keys())
        
        report = "NFL GAME PREDICTION MODEL EVALUATION REPORT\n"
        report += "=" * 60 + "\n\n"
        
        for model in models_to_report:
            if model not in self.results:
                continue
                
            metrics = self.results[model]['metrics']
            
            report += f"MODEL: {model}\n"
            report += "-" * 30 + "\n"
            
            # Core metrics
            report += f"Accuracy: {metrics.get('accuracy', 0):.4f}\n"
            report += f"ROC AUC: {metrics.get('roc_auc', 0):.4f}\n"
            report += f"Precision: {metrics.get('precision', 0):.4f}\n"
            report += f"Recall: {metrics.get('recall', 0):.4f}\n"
            report += f"F1 Score: {metrics.get('f1_score', 0):.4f}\n"
            report += f"Brier Score: {metrics.get('brier_score', 0):.4f}\n"
            
            # NFL-specific metrics
            report += "\nNFL-Specific Metrics:\n"
            report += f"vs Home Baseline: {metrics.get('vs_home_baseline', 0):+.4f}\n"
            
            if 'home_accuracy' in metrics and 'away_accuracy' in metrics:
                report += f"Home Games Accuracy: {metrics['home_accuracy']:.4f}\n"
                report += f"Away Games Accuracy: {metrics['away_accuracy']:.4f}\n"
                report += f"Home Advantage: {metrics.get('home_away_diff', 0):+.4f}\n"
            
            if 'high_confidence_accuracy' in metrics:
                report += f"High Confidence Accuracy: {metrics['high_confidence_accuracy']:.4f}\n"
                report += f"High Confidence Games: {metrics['high_confidence_games']:.1%}\n"
            
            report += "\n" + "=" * 60 + "\n\n"
        
        return report