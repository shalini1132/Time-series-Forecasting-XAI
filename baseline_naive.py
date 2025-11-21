import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

def naive_forecast(series):
    """Simple naive forecast: predict previous value"""
    return series.shift(1)

def seasonal_naive_forecast(series, season_length=7):
    """Seasonal naive: predict value from same day last week"""
    return series.shift(season_length)

def evaluate_baseline(df, target_col='energy_consumption'):
    """
    Evaluate baseline models
    """
    # Split train/test
    train_size = int(len(df) * 0.8)
    train = df[:train_size][target_col]
    test = df[train_size:][target_col]

    # Naive forecast
    naive_pred = naive_forecast(test)
    naive_mae = mean_absolute_error(test[1:], naive_pred[1:])
    naive_rmse = np.sqrt(mean_squared_error(test[1:], naive_pred[1:]))

    # Seasonal naive (7-day)
    seasonal_pred = seasonal_naive_forecast(test)
    seasonal_mae = mean_absolute_error(test[7:], seasonal_pred[7:])
    seasonal_rmse = np.sqrt(mean_squared_error(test[7:], seasonal_pred[7:]))

    results = {
        'Naive': {'MAE': round(naive_mae, 4), 'RMSE': round(naive_rmse, 4)},
        'Seasonal_Naive_7d': {'MAE': round(seasonal_mae, 4), 'RMSE': round(seasonal_rmse, 4)}
    }

    return results, naive_mae, naive_rmse

if __name__ == "__main__":
    df = pd.read_csv('../data/processed_data.csv')
    results, mae, rmse = evaluate_baseline(df)

    print("\n" + "="*50)
    print("BASELINE MODEL RESULTS")
    print("="*50)
    for model, metrics in results.items():
        print(f"{model}: MAE={metrics['MAE']}, RMSE={metrics['RMSE']}")
    print("="*50)
