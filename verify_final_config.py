#!/usr/bin/env python3
"""
Verify final ensemble configuration:
1. No calibration is being used
2. XGBoost has 99% weight
3. Other models have minimal weight
"""

import sys
sys.path.insert(0, 'src')

from ensemble_trainer import NFLEnsembleTrainer
import pandas as pd
import numpy as np

def verify_configuration():
    """Verify the final ensemble configuration."""
    
    print("🔍 VERIFYING FINAL ENSEMBLE CONFIGURATION")
    print("=" * 60)
    
    # 1. Check default initialization
    print("\n1️⃣ CHECKING DEFAULT SETTINGS:")
    trainer = NFLEnsembleTrainer()
    
    print(f"  • use_calibration: {trainer.use_calibration}")
    print(f"  • calibration_method: {trainer.calibration_method}")
    
    if trainer.use_calibration == False:
        print("  ✅ Calibration is OFF by default")
    else:
        print("  ❌ WARNING: Calibration is still ON!")
    
    # 2. Test weight calculation
    print("\n2️⃣ CHECKING WEIGHT CALCULATION:")
    
    # Simulate weight calculation
    all_models = ['xgboost', 'random_forest', 'logistic_regression']
    weights = trainer._calculate_ensemble_weights('random_forest', all_models)
    
    print(f"  Weight distribution:")
    for model, weight in weights.items():
        if model == 'xgboost':
            print(f"  • {model}: {weight:.1%} {'✅' if weight == 0.99 else '❌'}")
        else:
            print(f"  • {model}: {weight:.1%}")
    
    xgb_weight = weights.get('xgboost', 0)
    if xgb_weight == 0.99:
        print("  ✅ XGBoost has 99% weight")
    else:
        print(f"  ❌ XGBoost weight is {xgb_weight:.1%}, not 99%!")
    
    # 3. Quick training test
    print("\n3️⃣ TESTING WITH ACTUAL TRAINING:")
    
    # Create small test dataset
    np.random.seed(42)
    n_samples = 100
    X = pd.DataFrame(np.random.randn(n_samples, 7), 
                     columns=['epa_offense_diff', 'epa_defense_diff', 
                             'defensive_turnover_diff', 'pressure_rate_diff',
                             'rest_advantage', 'is_early_season', 'is_team_a_home'])
    y = pd.Series(np.random.randint(0, 2, n_samples))
    
    # Train quickly
    trainer.train_ensemble(X, y, cv_folds=2)
    
    # Check actual weights used
    print(f"\n  Actual weights after training:")
    for model, weight in trainer.ensemble_weights.items():
        if model == 'xgboost':
            print(f"  • {model}: {weight:.1%} {'✅' if weight == 0.99 else '❌'}")
        else:
            print(f"  • {model}: {weight:.1%}")
    
    # 4. Check calibration in training
    print("\n4️⃣ CHECKING CALIBRATION DURING TRAINING:")
    
    # Check if models are wrapped in CalibratedClassifierCV
    for model_name, model in trainer.models.items():
        model_type = type(model).__name__
        if 'CalibratedClassifierCV' in model_type:
            print(f"  ❌ {model_name} is calibrated: {model_type}")
        else:
            print(f"  ✅ {model_name} is raw: {model_type}")
    
    # 5. Test predictions
    print("\n5️⃣ TESTING PREDICTION SPREADS:")
    
    # Make predictions
    probs = trainer.predict_proba(X[:20])[:, 1]
    
    print(f"  Probability statistics:")
    print(f"  • Range: {probs.min():.3f} - {probs.max():.3f}")
    print(f"  • Mean: {probs.mean():.3f}")
    print(f"  • Std: {probs.std():.3f}")
    
    if probs.max() - probs.min() > 0.5:
        print(f"  ✅ Good probability spread ({probs.max() - probs.min():.1f})")
    else:
        print(f"  ⚠️ Limited spread ({probs.max() - probs.min():.1f})")
    
    # Final summary
    print("\n" + "=" * 60)
    print("📊 FINAL CONFIGURATION SUMMARY:")
    
    all_good = True
    
    if trainer.use_calibration == False:
        print("✅ Calibration: DISABLED")
    else:
        print("❌ Calibration: STILL ENABLED")
        all_good = False
    
    if xgb_weight == 0.99:
        print("✅ XGBoost weight: 99%")
    else:
        print(f"❌ XGBoost weight: {xgb_weight:.1%}")
        all_good = False
    
    other_weights = [w for m, w in weights.items() if m != 'xgboost']
    if all(w <= 0.01 for w in other_weights):
        print(f"✅ Other models: {sum(other_weights):.1%} total")
    else:
        print(f"❌ Other models: {sum(other_weights):.1%} total")
        all_good = False
    
    if all_good:
        print("\n🎉 CONFIGURATION VERIFIED SUCCESSFULLY!")
        print("The ensemble is configured as requested:")
        print("  • NO calibration")
        print("  • XGBoost dominates with 99% weight")
        print("  • Other models have minimal influence")
    else:
        print("\n⚠️ CONFIGURATION ISSUES DETECTED")
        print("Please review the settings above")

if __name__ == "__main__":
    verify_configuration()