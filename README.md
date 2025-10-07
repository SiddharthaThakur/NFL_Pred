# NFL Game Prediction Data Pipeline

A comprehensive data collection and feature engineering pipeline for NFL game prediction using machine learning.

## Features

- **Real Data Collection**: Fetches actual NFL statistics from `nfl-data-py` package
- **Comprehensive Feature Engineering**: Creates 30+ features including:
  - **5-Game Weighted Rolling Metrics**: Recent performance with emphasis on latest 3 games
  - Situational variables (rest days, home/away, streaks, early season flags)
  - Advanced metrics (EPA, success rates, explosive plays) when available
  - Head-to-head matchup differentials and trend indicators
- **Week 1 Exclusion**: Only predicts Week 2+ games (Week 1 serves as historical data)
- **Time-Series Safe**: Ensures no future data leakage in features
- **Current Season Support**: Handles incomplete seasons gracefully

## Installation

```bash
# Install Poetry (if not already installed)
curl -sSL https://install.python-poetry.org | python3 -

# Install dependencies
poetry install
```

## Quick Start

### 1. Collect Data for a Single Year

```python
from src.data_collector import NFLDataCollector

collector = NFLDataCollector()
data = collector.collect_yearly_data(2023)
```

### 2. Process Complete Pipeline

```python
from src.data_pipeline import NFLDataPipeline

pipeline = NFLDataPipeline()
features_df, matchup_df, validation = pipeline.process_year(2023)
```

### 3. Create Multi-Year Training Dataset

```python
training_data = pipeline.create_training_data(years=[2021, 2022, 2023])
X_train = training_data['X_train']
y_train = training_data['y_train']
```

## Project Structure

```
nfl-game-predictor/
├── data/
│   ├── raw/           # Raw data from APIs
│   └── processed/     # Engineered features
├── src/
│   ├── data_collector.py    # NFL data collection
│   ├── features.py          # Feature engineering
│   └── data_pipeline.py     # Complete pipeline
├── notebooks/
│   └── data_collection_demo.ipynb  # Interactive demo
└── test_data_collection.py  # Test script
```

## Available Features

### Currently Implemented
- **Performance Metrics**: 
  - 5-game weighted averages (emphasis on latest 3 games)
  - 3-game recent form indicators
  - Scoring/defensive trends
- **Situational**: Rest days, home/away, division games, win/loss streaks, early season flags
- **Advanced** (when available): EPA per play, success rates, explosive play rates
- **Matchup**: Head-to-head differentials for all metrics

### Requires External Sources
- Weather data (temperature, wind speed)
- Injury reports (player status)
- Starting QB changes
- Travel distances
- Betting lines/spreads
- Stadium types (dome/outdoor)

## Data Sources

Primary data source is `nfl-data-py` which provides:
- Play-by-play data with EPA calculations
- Weekly player statistics
- Season schedules and results
- Team rosters and descriptions

## Testing

Run the test script to verify installation:

```bash
poetry run python test_data_collection.py
```

## Jupyter Notebook Demo

Launch the interactive notebook:

```bash
poetry run jupyter notebook notebooks/data_collection_demo.ipynb
```

## Known Limitations

1. **Week 1 Games**: No predictions made (insufficient historical data)
2. **EPA Data**: Not available for all games/seasons  
3. **Weather Data**: Requires external API integration
4. **Injury Data**: Not included in nfl-data-py
5. **Current Season**: Only includes completed games
6. **Historical Data**: Best results with 2018+ seasons

## Performance Expectations

When trained properly, the model should achieve:
- Accuracy > 57% (better than always picking home team)
- AUC-ROC > 0.60 (meaningful discrimination)

## Next Steps

1. Add weather data integration
2. Implement injury report scraping
3. Add starting QB tracking
4. Integrate betting market data
5. Train and evaluate models (XGBoost/LightGBM)

## Dependencies

- Python 3.11+
- pandas < 2.0 (for nfl-data-py compatibility)
- numpy < 2.0 (for nfl-data-py compatibility)
- nfl-data-py
- scikit-learn
- xgboost
- lightgbm

## License

This project is for educational purposes only. Do not use for actual betting.