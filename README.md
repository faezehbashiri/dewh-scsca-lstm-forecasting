# SCSCA-LSTM for Day-Ahead DEWH Power Demand Forecasting

This repository contains the SCSCA-LSTM implementation and associated forecasting and evaluation code for the manuscript:

**Context-Aware Day-Ahead Forecasting of Aggregated Electric Water Heater Power Demand**

Faezeh Bashiri, Julian L. Cardenas-Barrera, and E. Castillo-Guerra  
Department of Electrical and Computer Engineering, University of New Brunswick, Canada

## Files

- `config.py` — configuration
- `data_prep.py` — data preparation and time-series splits
- `models.py` — SCSCA-LSTM model
- `experiment.py` — model training and forecasting
- `evaluate.py` — forecast evaluation

## Data

The PowerShift Atlantic dataset is not included because access is subject to non-disclosure restrictions.

Authorized users should place the prepared hourly input file as `data_hourly.xlsx` in the repository root.

## Installation

```bash
python -m pip install -r requirements.txt
```

A Python environment compatible with TensorFlow is required.

## Run

```bash
python experiment.py
python evaluate.py
```
