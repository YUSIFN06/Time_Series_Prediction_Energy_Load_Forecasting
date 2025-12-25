# Energy Load Forecasting with LSTM (Time Series)

This project builds a deep learning pipeline (LSTM) to forecast **national energy demand** from historical load, weather signals, and calendar features.  
It includes correct time-series practices: **no shuffling**, **no data leakage**, and proper scaling fit only on the training split.

## Project Overview
- **Task**: Regression / time-series forecasting (energy load)
- **Target**: `nat_demand`
- **Model**: LSTM (Keras / TensorFlow)
- **Features**: weather variables + calendar flags (holiday/school) + historical demand
- **Sequence method**: sliding window (e.g., 24-hour lookback)

## Dataset
The dataset contains hourly records with:
- `datetime` timestamp
- `nat_demand` (target)
- Weather signals (T2M/QV2M/TQL/W2M for multiple locations)
- Calendar variables: `Holiday_ID`, `holiday`, `school`

The dataset is not included in this repository.

After downloading the dataset, place it here:
data/continuous dataset.csv

## Methodology
### 1) Preprocessing
- Parse `datetime` and set as index
- Sort by time
- Split into Train / Validation / Test chronologically
- Scale using `MinMaxScaler` (fit on train only)

### 2) Sliding Window (Sequences)
For LSTM input:
- `X`: `(samples, timesteps, features)`
- `y`: `(samples, 1)`

Example configuration:
- `window_size = 24` (last 24 hours)
- `step = 1` (create a sample every hour)  
  *(step=24 creates one sample per day and reduces training samples)*

### 3) Model
A standard stacked LSTM:
- LSTM → Dropout → LSTM → Dense(1)

Loss functions tested:
- MSE (smooth predictions)
- MAE (better peak tracking)
- Huber (balance between MSE and MAE)

### 4) Evaluation
Because this is forecasting (regression), we do **not** use classification accuracy.
Recommended metrics:
- MAE
- RMSE
- (optional) MAPE

Baseline:
- Persistence / naive forecast (use last value in the window)

## Results
Example (replace with your final numbers):
- **Model MAE**: ~99
- **Baseline MAE**: ~336
- Model tracks daily patterns and peaks significantly better than baseline.

Add plots:
- True vs Predicted demand (test subset)
- Loss curves (train vs val)