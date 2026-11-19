# ===================== experiment.py — SCSCA_LSTM =====================
import os, json, warnings
import numpy as np

if not hasattr(np, "int"):
    np.int = int

import pandas as pd
import tensorflow as tf

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import make_scorer, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
from skopt import BayesSearchCV
from skopt.space import Real, Integer, Categorical
from scikeras.wrappers import KerasRegressor
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras import backend as K

from config import (
    SEED,
    TRAIN_VAL_FRAC, ROUND_TEST_TO_DAYS,
    HORIZON_H, L_IN, STRIDE_H,
    TRAIN_DAYS, VAL_DAYS,
    ADD_CALENDAR_FEATURES, FOURIER_TOD_K, FOURIER_DOW_K,
    ES_PATIENCE, ES_VAL_FRAC, ES_MIN_DELTA,
    EPOCHS, N_TRIALS,
    HPO_SPACE_SCSCA_LSTM,                      
    HPO_PLATEAU_MIN_DELTA, HPO_PLATEAU_PATIENCE, HPO_PLATEAU_WARMUP,
    WINDOWS_XLSX, FORECAST_XLSX, BEST_PARAMS_JSON, HPO_TRIALS_CSV,
    ATTN_DIR, ATTN_XLSX, ATTN_NPZ, BEST_MODEL_H5  
)
from data_prep import prepare_all_splits_and_exports, assert_no_leakage
from models import build_SCSCA_LSTM_one_shot

# ---------------------------- reproducibility ----------------------------
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["TF_DETERMINISTIC_OPS"] = "1"
np.random.seed(SEED); tf.random.set_seed(SEED)
warnings.filterwarnings("ignore")

# ---------------------------- data loader ----------------------------
def load_series_from_excel(path: str = "data_hourly.xlsx") -> pd.Series:
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found")
    df = pd.read_excel(path)
    if "Demand" not in df.columns:
        df = df.rename(columns={df.columns[0]: "Demand"})
    s = df["Demand"].astype(np.float32)

    ts_col = None
    for c in df.columns:
        n = str(c).lower()
        if any(k in n for k in ["time", "date", "stamp", "datetime"]):
            ts_col = c; break
    if ts_col is not None:
        df[ts_col] = pd.to_datetime(df[ts_col], errors="coerce")
        df = df.dropna(subset=[ts_col]).sort_values(ts_col).set_index(ts_col)
        s = df["Demand"].astype(np.float32)
    else:
        s.index = pd.date_range("2014-07-07", periods=len(s), freq="h")

    s = s[~s.index.duplicated()].asfreq("h")
    s.name = "Demand"
    return s

# ---------------------------- scalers  ----------------------------
class SeqMinMaxScaler(BaseEstimator, TransformerMixin):
    def __init__(self, feature_range=(0.0, 1.0)): self.feature_range = feature_range
    def fit(self, X, y=None):
        X_ = X.reshape(-1, X.shape[-1])
        self.min_ = X_.min(axis=0); self.max_ = X_.max(axis=0)
        denom = self.max_ - self.min_
        if np.any(denom == 0.0):
            raise ValueError("SeqMinMaxScaler: zero range found in TRAIN fold.")
        self.scale_ = (self.feature_range[1] - self.feature_range[0]) / denom
        self.min_range_ = self.feature_range[0]
        return self
    def transform(self, X):
        X_ = X.reshape(-1, X.shape[-1])
        Xs = (X_ - self.min_) * self.scale_ + self.min_range_
        return Xs.reshape(X.shape)
    def inverse_transform(self, X):
        X_ = X.reshape(-1, X.shape[-1])
        Xo = (X_ - self.min_range_) / self.scale_ + self.min_
        return Xo.reshape(X.shape)

class HorizonMinMaxScaler(BaseEstimator, TransformerMixin):
    def __init__(self, feature_range=(0.0, 1.0)): self.feature_range = feature_range
    def fit(self, y, X=None):
        y_ = np.asarray(y); self.y_min_ = y_.min(axis=0); self.y_max_ = y_.max(axis=0)
        denom = self.y_max_ - self.y_min_
        if np.any(denom == 0.0):
            raise ValueError("HorizonMinMaxScaler: zero range in TRAIN targets.")
        self.scale_ = (self.feature_range[1] - self.feature_range[0]) / denom
        self.min_range_ = self.feature_range[0]
        return self
    def transform(self, y):
        y_ = np.asarray(y); return (y_ - self.y_min_) * self.scale_ + self.min_range_
    def inverse_transform(self, y):
        y_ = np.asarray(y); return (y_ - self.min_range_) / self.scale_ + self.y_min_

# ---------------------------- SciKeras builder  ----------------------------
def make_sklearn_SCSCA_LSTM():
    def _builder(units, layers, dropout, gamma, l2, meta):
        K.clear_session()
        xshape = meta.get("X_shape_", None)
        n_features = int(xshape[2]) if (xshape is not None and len(xshape) >= 3) else 1
        return build_SCSCA_LSTM_one_shot(
            lookback_h=int(L_IN),
            n_features=n_features,
            horizon_h=int(HORIZON_H),
            units=int(units),
            layers=int(layers),
            dropout=float(dropout),
            gamma=float(gamma),
            lr=None,
            l2=float(l2),                   
            return_attention=False,
        )

    es = EarlyStopping(
        monitor="val_loss",
        patience=int(ES_PATIENCE),
        min_delta=float(ES_MIN_DELTA),
        restore_best_weights=True
    )

    est = KerasRegressor(
        model=_builder,
        optimizer="adam",
        loss="mse",
        epochs=int(EPOCHS),
        verbose=0,
        random_state=SEED,
        shuffle=False,
        validation_split=float(ES_VAL_FRAC),
        callbacks=[es]
    )
    return est

# ---------------------------- HPO helpers  ----------------------------
def to_skopt_space(spec: dict):
    space = {}
    for k, v in spec.items():
        t = v["type"]
        if t == "categorical":
            space[k] = Categorical(v["choices"])
        elif t == "float":
            space[k] = Real(v["low"], v["high"], prior="log-uniform" if v.get("log") else "uniform")
        elif t == "int":
            space[k] = Integer(v["low"], v["high"])
        else:
            raise ValueError(f"Unknown HPO spec type for key {k}: {t}")
    return space

def prefix_hpo_keys_for_nested_estimator(spec: dict, prefix: str = "regressor__reg__") -> dict:
    mapped = {}
    for k, v in spec.items():
        if k.startswith("regressor__") or k.startswith("transformer__"):
            mapped[k] = v
        else:
            mapped[f"{prefix}{k}"] = v
    return mapped

def rmse_scorer(y_true, y_pred):
    return -float(np.sqrt(mean_squared_error(y_true, y_pred)))

# ---------------------------- Fourier features ----------------------------
def _fourier_columns_from_index(idx: pd.DatetimeIndex) -> np.ndarray:
    cols = []
    if int(FOURIER_TOD_K) > 0:
        hfrac = (idx.hour.values + idx.minute.values/60.0) / 24.0
        for k in range(1, int(FOURIER_TOD_K) + 1):
            cols.append(np.sin(2.0 * np.pi * k * hfrac))
            cols.append(np.cos(2.0 * np.pi * k * hfrac))
    if int(FOURIER_DOW_K) > 0:
        dow = idx.dayofweek.values / 7.0
        for k in range(1, int(FOURIER_DOW_K) + 1):
            cols.append(np.sin(2.0 * np.pi * k * dow))
            cols.append(np.cos(2.0 * np.pi * k * dow))
    if len(cols) == 0:
        return np.zeros((len(idx), 0), dtype=np.float32)
    return np.stack(cols, axis=1).astype(np.float32)

def _make_context_from_history(history: pd.Series, L: int) -> (np.ndarray, pd.DatetimeIndex):
    tail = history.iloc[-L:]
    idx = tail.index
    demand = tail.to_numpy(dtype=np.float32).reshape(L, 1)
    fourier = _fourier_columns_from_index(idx)
    X = np.concatenate([demand, fourier], axis=1) if fourier.shape[1] > 0 else demand
    return X.reshape(1, L, X.shape[1]), idx

# ---------------------------- main ----------------------------
def main():
    # 1) Load & split
    y_full = load_series_from_excel("data_hourly.xlsx")
    X_tv, y_tv, lab_idx, folds, series_trainval, series_test = prepare_all_splits_and_exports(
        y_full, windows_xlsx=WINDOWS_XLSX, cv_windows_xlsx="cv_windows.xlsx"
    )
    assert_no_leakage(series_trainval, series_test, folds, lab_idx)

    # 2) Estimator: (X scaler) -> Keras (SCSCA_LSTM) -> (y scaler)
    scsca = make_sklearn_SCSCA_LSTM()
    pipe = Pipeline(steps=[("xscale", SeqMinMaxScaler()), ("reg", scsca)])
    estimator = TransformedTargetRegressor(regressor=pipe, transformer=HorizonMinMaxScaler())

    # 3) HPO
    nested = prefix_hpo_keys_for_nested_estimator(HPO_SPACE_SCSCA_LSTM, prefix="regressor__reg__")
    search_space = to_skopt_space(nested)
    scoring = make_scorer(rmse_scorer, greater_is_better=True)

    opt = BayesSearchCV(
        estimator=estimator,
        search_spaces=search_space,
        n_iter=int(N_TRIALS),
        cv=folds,
        scoring=scoring,
        refit=True,
        n_jobs=1,
        random_state=SEED,
        return_train_score=True,
        error_score="raise",
        verbose=0
    )

    # Plateau across trials
    best_so_far = -np.inf; stale = 0
    def on_step(_res):
        nonlocal best_so_far, stale
        if not hasattr(opt, "cv_results_") or "mean_test_score" not in opt.cv_results_:
            return False
        current_best = float(np.max(opt.cv_results_["mean_test_score"]))
        n_done = len(opt.cv_results_["mean_test_score"])
        if n_done < int(HPO_PLATEAU_WARMUP):
            best_so_far = max(best_so_far, current_best); return False
        if current_best > best_so_far + float(HPO_PLATEAU_MIN_DELTA):
            best_so_far = current_best; stale = 0
        else:
            stale += 1
            if stale >= int(HPO_PLATEAU_PATIENCE):
                print(f"[HPO] Early stop on plateau: best={best_so_far:.6f}, trials={n_done}")
                return True
        return False

    # 4) Fit HPO
    opt.fit(X_tv, y_tv, callback=on_step)

    # 5) Save HPO results + best params
    cvres = pd.DataFrame(opt.cv_results_)
    keep = [c for c in cvres.columns if c.startswith("split")] + ["mean_test_score", "std_test_score", "params", "rank_test_score"]
    cvres[keep].to_csv(HPO_TRIALS_CSV, index=False)
    with open(BEST_PARAMS_JSON, "w") as f:
        json.dump(dict(opt.best_params_), f, indent=2)

    # 6) Walk-forward forecast on untouched Test + ATTENTION CAPTURE
    os.makedirs(ATTN_DIR, exist_ok=True)

    best_pipe = opt.best_estimator_.regressor_        # Pipeline(xscale -> reg)
    x_scaler  = best_pipe.named_steps["xscale"]       # fitted SeqMinMaxScaler
    trained   = best_pipe.named_steps["reg"].model_   # trained Keras model (return_attention=False)
    y_scaler  = opt.best_estimator_.transformer_      # fitted HorizonMinMaxScaler
    trained.save(BEST_MODEL_H5)

    # Extract *tuned* hyperparameters for probe 
    bp      = opt.best_params_
    units   = int(bp.get("regressor__reg__model__units",   bp.get("model__units", 32)))
    layers  = int(bp.get("regressor__reg__model__layers",  bp.get("model__layers", 1)))
    dropout = float(bp.get("regressor__reg__model__dropout", bp.get("model__dropout", 0.05)))
    gamma   = float(bp.get("regressor__reg__model__gamma",   bp.get("model__gamma", 11.0)))
    l2_best = float(bp.get("regressor__reg__model__l2",      bp.get("model__l2", 0.0)))  

    n_features = X_tv.shape[-1]
    probe = build_SCSCA_LSTM_one_shot(
        lookback_h=int(L_IN), n_features=int(n_features), horizon_h=int(HORIZON_H),
        units=units, layers=layers, dropout=dropout, gamma=gamma,
        l2=l2_best, return_attention=True
    )
    probe.set_weights(trained.get_weights())

    preds_rows, attn_records, day_heatmaps = [], [], []
    H = int(HORIZON_H); L = int(L_IN)
    history = series_trainval.copy()
    n_days = len(series_test) // H

    for d in range(n_days):
        X_ctx_raw, key_times = _make_context_from_history(history, L)
        X_ctx = x_scaler.transform(X_ctx_raw.reshape(-1, X_ctx_raw.shape[-1])).reshape(X_ctx_raw.shape)

        yhat_scaled, A = probe.predict(X_ctx, verbose=0)  # yhat_scaled: (1,H), A: (1,H,L)
        yhat = y_scaler.inverse_transform(yhat_scaled.reshape(1, -1)).ravel()
        A = A.reshape(H, L)

        day_start = series_test.index[d * H]
        query_times = pd.date_range(day_start, periods=H, freq="h")
        yact = series_test.iloc[d * H:(d + 1) * H].to_numpy()

        for t, a, p in zip(query_times, yact, yhat):
            preds_rows.append({"time": t, "actual": float(a), "pred": float(p)})

        for qi in range(H):
            for kj in range(L):
                attn_records.append({
                    "day": query_times[0].date(),
                    "query_step": int(qi),
                    "key_step": int(kj),
                    "key_lag_from_now": int(L - 1 - kj),
                    "query_time": query_times[qi],
                    "key_time": key_times[kj],
                    "alpha": float(A[qi, kj]),
                })

        history = pd.concat([history, series_test.iloc[d * H:(d + 1) * H]], axis=0)
        day_heatmaps.append(A.copy())

    df_fore = pd.DataFrame(preds_rows).sort_values("time")
    with pd.ExcelWriter(FORECAST_XLSX) as xlw:
        df_fore.to_excel(xlw, sheet_name="forecast", index=False)
        pd.DataFrame([opt.best_params_]).to_excel(xlw, sheet_name="best_params", index=False)

    attn_df = pd.DataFrame(attn_records)
    with pd.ExcelWriter(ATTN_XLSX) as xlw:
        attn_df.to_excel(xlw, sheet_name="attention", index=False)

    if len(day_heatmaps):
        A_stack = np.stack(day_heatmaps, axis=0)
        np.savez(ATTN_NPZ, A=A_stack)

    print(f"[OK] CV folds & splits → {WINDOWS_XLSX}")
    print(f"[OK] HPO trials        → {HPO_TRIALS_CSV}")
    print(f"[OK] Best params       → {BEST_PARAMS_JSON}")
    print(f"[OK] Model saved       → {BEST_MODEL_H5}")
    print(f"[OK] Forecasts         → {FORECAST_XLSX}")
    print(f"[OK] Attention (xlsx)  → {ATTN_XLSX}")
    print(f"[OK] Attention (npz)   → {ATTN_NPZ}")

if __name__ == "__main__":
    main()
# =================== end experiment.py =====================
