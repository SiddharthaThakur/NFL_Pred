"""
PyTorch Neural Network for NFL Prediction - Comparison Only

This is provided for comparison purposes. With only 1,742 samples,
XGBoost will likely outperform this neural network.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
import warnings
warnings.filterwarnings('ignore')


class NFLNet(nn.Module):
    """
    Simple neural network for NFL game prediction.
    
    Architecture designed for small dataset:
    - Small hidden layers to prevent overfitting
    - Heavy dropout for regularization
    - Batch normalization for stability
    """
    
    def __init__(self, input_size=7, hidden_sizes=[32, 16], dropout_rate=0.5):
        super(NFLNet, self).__init__()
        
        layers = []
        prev_size = input_size
        
        # Build hidden layers
        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.BatchNorm1d(hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            ])
            prev_size = hidden_size
        
        # Output layer
        layers.append(nn.Linear(prev_size, 1))
        layers.append(nn.Sigmoid())
        
        self.model = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.model(x)


def train_pytorch_model(X_train, y_train, X_val, y_val, epochs=100, batch_size=32):
    """
    Train a PyTorch model on NFL data.
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_val: Validation features
        y_val: Validation labels
        epochs: Number of training epochs
        batch_size: Batch size
        
    Returns:
        Trained model, training history
    """
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    # Convert to tensors
    X_train_tensor = torch.FloatTensor(X_train_scaled)
    y_train_tensor = torch.FloatTensor(y_train.values.reshape(-1, 1))
    X_val_tensor = torch.FloatTensor(X_val_scaled)
    y_val_tensor = torch.FloatTensor(y_val.values.reshape(-1, 1))
    
    # Create data loaders
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    # Initialize model
    model = NFLNet(input_size=X_train.shape[1])
    
    # Loss and optimizer
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=0.01)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10)
    
    # Training history
    history = {'train_loss': [], 'val_loss': [], 'val_auc': []}
    
    # Training loop
    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        # Validation phase
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_tensor)
            val_loss = criterion(val_outputs, y_val_tensor)
            val_probs = val_outputs.numpy()
            val_auc = roc_auc_score(y_val, val_probs)
        
        # Update scheduler
        scheduler.step(val_loss)
        
        # Record history
        history['train_loss'].append(train_loss / len(train_loader))
        history['val_loss'].append(val_loss.item())
        history['val_auc'].append(val_auc)
        
        # Print progress
        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch+1}/{epochs} - "
                  f"Train Loss: {history['train_loss'][-1]:.4f}, "
                  f"Val Loss: {val_loss:.4f}, "
                  f"Val AUC: {val_auc:.4f}")
    
    return model, scaler, history


def compare_models():
    """
    Compare XGBoost vs PyTorch on NFL data.
    """
    print("=" * 60)
    print("XGBOOST vs PYTORCH COMPARISON")
    print("=" * 60)
    
    # Load data
    df = pd.read_csv("data/processed/final_data_toTrain.csv")
    
    feature_cols = [
        'epa_offense_diff', 'epa_defense_diff', 'defensive_turnover_diff',
        'pressure_rate_diff', 'rest_advantage', 'is_early_season', 'is_team_a_home'
    ]
    
    X = df[feature_cols]
    y = df['team_a_win']
    
    print(f"\nDataset size: {len(X)} samples, {len(feature_cols)} features")
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Further split train into train/val for PyTorch
    X_train_nn, X_val_nn, y_train_nn, y_val_nn = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )
    
    print(f"Train: {len(X_train)}, Test: {len(X_test)}")
    
    # 1. Train XGBoost
    print("\n" + "=" * 40)
    print("TRAINING XGBOOST")
    print("=" * 40)
    
    import xgboost as xgb
    
    xgb_model = xgb.XGBClassifier(
        n_estimators=500,
        max_depth=5,
        learning_rate=0.01,
        random_state=42,
        eval_metric='logloss',
        verbosity=0
    )
    
    xgb_model.fit(X_train, y_train)
    
    xgb_pred = xgb_model.predict(X_test)
    xgb_proba = xgb_model.predict_proba(X_test)[:, 1]
    
    xgb_accuracy = accuracy_score(y_test, xgb_pred)
    xgb_auc = roc_auc_score(y_test, xgb_proba)
    
    print(f"XGBoost Test Accuracy: {xgb_accuracy:.4f}")
    print(f"XGBoost Test AUC: {xgb_auc:.4f}")
    
    # 2. Train PyTorch
    print("\n" + "=" * 40)
    print("TRAINING PYTORCH NEURAL NETWORK")
    print("=" * 40)
    
    model, scaler, history = train_pytorch_model(
        X_train_nn, y_train_nn, X_val_nn, y_val_nn,
        epochs=100, batch_size=32
    )
    
    # Test PyTorch model
    model.eval()
    X_test_scaled = scaler.transform(X_test)
    X_test_tensor = torch.FloatTensor(X_test_scaled)
    
    with torch.no_grad():
        nn_proba = model(X_test_tensor).numpy().flatten()
    
    nn_pred = (nn_proba > 0.5).astype(int)
    nn_accuracy = accuracy_score(y_test, nn_pred)
    nn_auc = roc_auc_score(y_test, nn_proba)
    
    print(f"\nPyTorch Test Accuracy: {nn_accuracy:.4f}")
    print(f"PyTorch Test AUC: {nn_auc:.4f}")
    
    # 3. Comparison
    print("\n" + "=" * 40)
    print("FINAL COMPARISON")
    print("=" * 40)
    
    print(f"\n{'Model':<20} {'Accuracy':<10} {'AUC':<10}")
    print("-" * 40)
    print(f"{'XGBoost':<20} {xgb_accuracy:<10.4f} {xgb_auc:<10.4f}")
    print(f"{'PyTorch NN':<20} {nn_accuracy:<10.4f} {nn_auc:<10.4f}")
    
    # Winner
    print("\n🏆 WINNER: ", end="")
    if xgb_auc > nn_auc:
        print(f"XGBoost (by {(xgb_auc - nn_auc)*100:.1f}% AUC)")
    else:
        print(f"PyTorch (by {(nn_auc - xgb_auc)*100:.1f}% AUC)")
    
    print("\n💡 ANALYSIS:")
    print("With only 1,742 samples, XGBoost typically performs better because:")
    print("  • Better suited for small tabular datasets")
    print("  • Less prone to overfitting")
    print("  • Requires less hyperparameter tuning")
    print("  • Faster training and inference")
    
    return xgb_model, model


if __name__ == "__main__":
    # Run comparison
    xgb_model, nn_model = compare_models()