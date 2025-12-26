# SLA-Forecast

A simple ConvLSTM model for Sea Level Anomaly (SLA) prediction.

## What It Does

```
Input: 7 days of SLA data  -->  [ConvLSTM]  -->  Output: Next 7 days prediction
```

Given 7 days of historical sea level anomaly data, the model predicts SLA for the next 7 days.

## Example Output

![Example Output](docs/example_output.png)

## Project Structure

```
SLA-Forecast/
├── model.py        # ConvLSTM neural network
├── train.py        # Train the model
├── predict.py      # Make predictions
├── evaluate.py     # Compare predictions with ground truth
├── utils.py        # Shared utilities
└── requirements.txt
```

## Quick Start

### 1. Install

```bash
pip install -r requirements.txt
```

### 2. Get Data

Download SLA data from [Copernicus Marine Service](https://data.marine.copernicus.eu/):

1. Register for a free account
2. Search for product: `SEALEVEL_GLO_PHY_L4_NRT_008_046`
3. Download data for your region of interest

The data should be NetCDF format with variables:
- `sla`: Sea Level Anomaly (time, latitude, longitude)
- `latitude`, `longitude`: Coordinates

### 3. Train

```bash
python train.py
```

**Input:** `sla_2001_2024.nc` (historical data)
**Output:** `best_model.pth` (trained model)

### 4. Predict

```bash
python predict.py --input sla_1112_1118.nc --start-date 2024-11-19
```

**Input:** 7 days of SLA data
**Output:** `SLA_20241119_20241125.png` and `.nc`

### 5. Evaluate

```bash
python evaluate.py \
    --input sla_1112_1118.nc \
    --target sla_1119_1125.nc \
    --start-date 2024-11-19
```

**Output:** RMSE metrics + comparison plots in `evaluation/`

## Command Reference

### train.py

No arguments needed. Edit configuration at top of file:

```python
SEQUENCE_LENGTH = 7      # Input days
TRAIN_RATIO = 0.8        # Train/val split
BATCH_SIZE = 16
NUM_EPOCHS = 10
LEARNING_RATE = 0.01
DATA_FILE = 'sla_2001_2024.nc'
```

### predict.py

```
python predict.py --input FILE --start-date DATE [--days N] [--model FILE]

Arguments:
  --input       Input NetCDF file (7+ days of SLA)
  --start-date  First prediction date (YYYY-MM-DD)
  --days        Days to predict (default: 7)
  --model       Model file (default: best_model.pth)
```

### evaluate.py

```
python evaluate.py --input FILE --target FILE --start-date DATE

Arguments:
  --input       Input NetCDF file (7 days)
  --target      Ground truth NetCDF file
  --start-date  Start date (YYYY-MM-DD)
  --output-dir  Output folder (default: evaluation)
```

## How It Works

```
┌─────────────────────────────────────────────────────────┐
│ Training                                                │
│                                                         │
│   Historical data (years of SLA)                        │
│         ↓                                               │
│   Create samples: [day 0-6] → predict [day 7]          │
│         ↓                                               │
│   Train ConvLSTM model                                  │
│         ↓                                               │
│   Save best_model.pth                                   │
└─────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────┐
│ Prediction (autoregressive)                             │
│                                                         │
│   [day 1-7] → model → [day 8]                          │
│   [day 2-8] → model → [day 9]                          │
│   [day 3-9] → model → [day 10]                         │
│   ...                                                   │
└─────────────────────────────────────────────────────────┘
```

## Model Architecture

3-layer ConvLSTM with 64 hidden channels:

```
Input (batch, 7, 1, H, W)
    ↓
ConvLSTMCell (1 → 64)
    ↓
ConvLSTMCell (64 → 64)
    ↓
ConvLSTMCell (64 → 64)
    ↓
Conv2d (64 → 1)
    ↓
Output (batch, 1, 1, H, W)
```
