import pandas as pd
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Load processed data
df = pd.read_csv('../data/processed_data.csv')

# Prepare data for Prophet (Prophet expects columns: 'ds' and 'y')
df_prophet = df[['date', 'energy_consumption']].copy()
df_prophet.columns = ['ds', 'y']
df_prophet['ds'] = pd.to_datetime(df_prophet['ds'])

# Initialize Prophet model
model = Prophet(yearly_seasonality=True, daily_seasonality=False, weekly_seasonality=True)

# Fit model
model.fit(df_prophet)

# Make forecast (forecast for 30 days ahead)
future = model.make_future_dataframe(periods=30)
forecast = model.predict(future)

# Evaluate on historical data
forecast_eval = forecast[['ds', 'yhat']].rename(columns={'yhat': 'pred'})
df_eval = df_prophet.merge(forecast_eval, on='ds', how='left')

# Calculate metrics
mae = mean_absolute_error(df_eval['y'].dropna(), df_eval['pred'].dropna())
rmse = np.sqrt(mean_squared_error(df_eval['y'].dropna(), df_eval['pred'].dropna()))

print(f"Prophet MAE: {mae:.2f}, RMSE: {rmse:.2f}")

# Save model
with open('../models/prophet_model.pkl', 'wb') as f:
    import pickle
    pickle.dump(model, f)

print("Prophet model saved!")

# Save forecast plot
model.plot(forecast)
import matplotlib.pyplot as plt
plt.savefig('../reports/prophet_forecast_plot.png')
print("Prophet forecast plot saved!")
