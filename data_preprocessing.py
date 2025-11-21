import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import os

def load_data(filepath):
    """Load raw CSV data"""
    df = pd.read_csv(filepath)
    return df

def clean_and_preprocess(df):
    """
    Clean data:
    - Handle missing values
    - Remove outliers
    - Feature engineering for time series
    """
    # Check for missing values
    if df.isnull().any().any():
        print("Missing values found, filling forward...")
        df = df.fillna(method='ffill').fillna(method='bfill')

    # Basic outlier detection (IQR method)
    for col in df.select_dtypes(include=[np.number]).columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        outliers = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
        if outliers > 0:
            print(f"Found {outliers} outliers in {col}")

    # Add lag features (for time series)
    df['energy_lag1'] = df['energy_consumption'].shift(1)
    df['energy_lag2'] = df['energy_consumption'].shift(2)
    df['energy_lag3'] = df['energy_consumption'].shift(3)

    # Rolling statistics
    df['energy_rolling_mean_7'] = df['energy_consumption'].rolling(window=7).mean()

    return df.dropna()

def save_processed_data(df, output_path):
    """Save cleaned data"""
    df.to_csv(output_path, index=False)
    print(f"✓ Processed data saved to {output_path}")
    print(f"  Shape: {df.shape}")
    print(f"  Columns: {list(df.columns)}")

if __name__ == "__main__":
    # Load and process
    raw_data = load_data('../data/raw_data.csv')
    print(f"Raw data shape: {raw_data.shape}")
    print(f"Columns: {list(raw_data.columns)}")

    processed_data = clean_and_preprocess(raw_data)
    save_processed_data(processed_data, '../data/processed_data_full.csv')
