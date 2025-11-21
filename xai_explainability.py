import numpy as np
import pandas as pd
import shap
from tensorflow.keras.models import load_model
import pickle
import warnings
warnings.filterwarnings('ignore')

# Load trained LSTM model and scaler
model = load_model('../models/lstm_model.h5')
with open('../models/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Load processed data
df = pd.read_csv('../data/processed_data.csv')
data = df['energy_consumption'].values.reshape(-1, 1)
scaled_data = scaler.transform(data)

# Create sequences for LSTM
def create_sequences(data, lookback=10):
    X, y = [], []
    for i in range(len(data) - lookback):
        X.append(data[i:i+lookback])
        y.append(data[i+lookback])
    return np.array(X), np.array(y)

lookback = 10
X, y = create_sequences(scaled_data, lookback)

# Use background data (first 100 samples) for SHAP explainer
background = X[:100]
test_samples = X[100:150]

# Create SHAP explainer for LSTM
# For deep learning, use DeepExplainer
explainer = shap.DeepExplainer(model, background)
shap_values = explainer.shap_values(test_samples)

# Generate SHAP summary plot (global importance)
import matplotlib.pyplot as plt
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values[0], test_samples.reshape(test_samples.shape[0], -1), plot_type="bar")
plt.title("SHAP Global Importance - LSTM Model")
plt.tight_layout()
plt.savefig('../reports/shap_summary_plot.png', dpi=300, bbox_inches='tight')
print("SHAP summary plot saved!")

# Force plot for individual sample (local explanation)
plt.figure(figsize=(14, 4))
shap.force_plot(explainer.expected_value[0], shap_values[0][0], test_samples[0].reshape(-1), 
                matplotlib=True, show=False)
plt.tight_layout()
plt.savefig('../reports/shap_force_plot_sample.png', dpi=300, bbox_inches='tight')
print("SHAP force plot (local) saved!")

# Save interpretation summary
with open('../reports/interpretation_summary.md', 'w') as f:
    f.write("""## XAI Interpretation Insights (SHAP Analysis)

### Global Importance (All Predictions)
- Top drivers of energy consumption identified via SHAP feature importance
- Temporal patterns: Past energy consumption values have highest influence
- Features ranked by average absolute SHAP values

### Local Interpretation (Sample-level)
- Example sample: Shows which time steps contributed most to specific prediction
- Positive/negative SHAP values indicate increase/decrease in predicted value

### Actionable Insights
1. Focus on recent historical values for prediction
2. Consider temporal patterns in forecasting strategy
3. Cross-validate with domain expertise

### Files Generated
- `shap_summary_plot.png`: Global feature importance
- `shap_force_plot_sample.png`: Local explanation for one sample
""")

print("XAI interpretation summary saved!")
print("\nAll SHAP analysis complete!")
