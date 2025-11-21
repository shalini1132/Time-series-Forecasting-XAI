import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
import json

def evaluate_model(y_true, y_pred, model_name):
    """Calculate comprehensive metrics"""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = mean_absolute_percentage_error(y_true, y_pred)

    metrics = {
        'model': model_name,
        'MAE': round(mae, 4),
        'RMSE': round(rmse, 4),
        'MAPE': round(mape, 4)
    }
    return metrics

def compare_all_models(baseline_mae, baseline_rmse, lstm_mae, lstm_rmse, prophet_mae, prophet_rmse):
    """Generate comprehensive comparison table"""
    comparison = {
        'Baseline': {'MAE': baseline_mae, 'RMSE': baseline_rmse},
        'LSTM': {'MAE': lstm_mae, 'RMSE': lstm_rmse},
        'Prophet': {'MAE': prophet_mae, 'RMSE': prophet_rmse}
    }

    # Calculate improvements
    lstm_improve_mae = ((baseline_mae - lstm_mae) / baseline_mae) * 100
    lstm_improve_rmse = ((baseline_rmse - lstm_rmse) / baseline_rmse) * 100

    return comparison, lstm_improve_mae, lstm_improve_rmse

if __name__ == "__main__":
    print("Evaluation utilities ready - import and use in main scripts")
