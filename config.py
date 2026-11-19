# ===================== config.py =====================

# ---- Repro & top split ----
SEED = 42
TRAIN_VAL_FRAC = 0.80
ROUND_TEST_TO_DAYS = True   # round test to whole days

# ---- Forecasting geometry ----
HORIZON_H = 24              # one-day-ahead forecast (24 hours)
L_IN      = 7 * 24          # 7-day lookback (in hours)
STRIDE_H  = 24              # build one supervised sample per day

# ---- Rolling-origin CV window (calendar-day concept) ----
TRAIN_DAYS = 31             # fixed train window = 31 days
VAL_DAYS   = 1              # fixed outer validation = 1 day

# ---- Feature engineering ----
ADD_CALENDAR_FEATURES = True
FOURIER_TOD_K = 2   # hour-of-day basis (sin/cos for k=1..K)
FOURIER_DOW_K = 1   # day-of-week basis (k=1)

# ---- Regularization (model) ----
# (No fixed l2; tuned via HPO spaces below.)

# ---- EarlyStopping (inner, per fold) ----
ES_PATIENCE     = 5
ES_VAL_FRAC     = 1.0 / (TRAIN_DAYS - (L_IN // 24))  # ≈ one label-day from the TRAIN fold
ES_MIN_DELTA    = 1e-3
ES_MAVG_WINDOW  = 3

# ---- HPO budget ----
EPOCHS   = 150
N_TRIALS = 100


# ---- HPO search space for SCSCA_LSTM (used by experiment.py) ----
HPO_SPACE_SCSCA_LSTM = {
    "model__units":             {"type": "categorical", "choices": [16, 32, 64]},
    "model__layers":            {"type": "categorical", "choices": [1, 2]},
    "model__dropout":           {"type": "float",       "low": 0.05, "high": 0.20, "log": False},
    "model__gamma":             {"type": "int",         "low": 5,     "high": 15},
    # L2 regularization RANGE for SCSCA-LSTM (log-uniform)
    "model__l2":                {"type": "float",       "low": 1e-8,  "high": 1e-1, "log": True},
    "optimizer__learning_rate": {"type": "float",       "low": 1e-4,  "high": 5e-3, "log": True},
    "batch_size":               {"type": "categorical", "choices": [2, 4]},
}

# ---- BayesSearchCV plateau early-stop (callback across trials) ----
HPO_PLATEAU_MIN_DELTA = 1e-3
HPO_PLATEAU_PATIENCE  = 5
HPO_PLATEAU_WARMUP    = 5

# ---- Output file paths ----
WINDOWS_XLSX     = "data_windows.xlsx"
FORECAST_XLSX    = "final_forecast_vs_actual.xlsx"
BEST_PARAMS_JSON = "best_SCSCA-LSTM_params.json"
HPO_TRIALS_CSV   = "hpo_trials_log.csv"
EARLYSTOP_CSV    = "early_stopping_log.csv"

# ---- Attention export paths (needed by experiment.py) ----
ATTN_DIR    = "attention_outputs"
ATTN_XLSX   = "attention_weights.xlsx"
ATTN_NPZ    = "attention_weights.npz"
BEST_MODEL_H5 = "best_SCSCA-LSTM.h5"

# =================== end config.py ===================
