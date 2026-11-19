# data_prep.py — 80/20 split + supervised windows + TimeSeriesSplit folds + Excel exports
import os
from typing import Tuple, List
import numpy as np

# ---- NumPy 2.0 compatibility shim ----
if not hasattr(np, "int"):
    np.int = int

import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from config import (
    TRAIN_VAL_FRAC, ROUND_TEST_TO_DAYS,
    HORIZON_H, TRAIN_DAYS, VAL_DAYS,
    L_IN, STRIDE_H,
    WINDOWS_XLSX,
    ADD_CALENDAR_FEATURES, FOURIER_TOD_K, FOURIER_DOW_K
)

def initial_trainval_test_split(y: pd.Series) -> Tuple[pd.Series, pd.Series]:
    T = len(y)
    if not isinstance(y.index, pd.DatetimeIndex):
        y = y.copy()
        y.index = pd.date_range("2014-07-07", periods=T, freq="h")
    split_h = int(round(TRAIN_VAL_FRAC * T))
    if ROUND_TEST_TO_DAYS:
        test_h = T - split_h
        test_days = test_h // 24
        if test_days < 1:
            raise RuntimeError("Test window < 1 day; add data or adjust TRAIN_VAL_FRAC.")
        split_h = T - (test_days * 24)
    y_trainval = y.iloc[:split_h]
    y_test     = y.iloc[split_h:]
    if len(y_test) % 24 != 0:
        cut = len(y_test) % 24
        y_test = y_test.iloc[cut:]
    return y_trainval, y_test

def calendar_features_for_index(index: pd.DatetimeIndex) -> np.ndarray:
    feats = []
    hrs = index.hour.to_numpy()
    dws = index.dayofweek.to_numpy()
    if FOURIER_TOD_K > 0:
        for k in range(1, int(FOURIER_TOD_K) + 1):
            feats.append(np.sin(2 * np.pi * k * hrs / 24.0))
            feats.append(np.cos(2 * np.pi * k * hrs / 24.0))
    if FOURIER_DOW_K > 0:
        for k in range(1, int(FOURIER_DOW_K) + 1):
            feats.append(np.sin(2 * np.pi * k * dws / 7.0))
            feats.append(np.cos(2 * np.pi * k * dws / 7.0))
    if not feats:
        return np.empty((len(index), 0), dtype=np.float32)
    return np.vstack(feats).T.astype(np.float32)

def make_supervised_from_block(y_block: pd.Series):
    demand = y_block.to_numpy(dtype=np.float32).reshape(-1, 1)
    if ADD_CALENDAR_FEATURES:
        cal = calendar_features_for_index(y_block.index)
        arrF = np.hstack([demand, cal])
    else:
        arrF = demand
    T = arrF.shape[0]
    step = int(STRIDE_H)
    look = int(L_IN)
    H = int(HORIZON_H)
    samples, labels, label_times = [], [], []
    for i in range(0, T - look - H + 1, step):
        X_i = arrF[i : i + look, :]
        y_i = demand[i + look : i + look + H, 0]
        samples.append(X_i)
        labels.append(y_i)
        label_times.append(y_block.index[i + look])
    if not samples:
        F = arrF.shape[1]
        return (np.empty((0, look, F), dtype=np.float32),
                np.empty((0, H), dtype=np.float32),
                pd.DatetimeIndex([]))
    X = np.stack(samples).astype(np.float32)
    Y = np.stack(labels).astype(np.float32)
    lab_idx = pd.DatetimeIndex(label_times)
    return X, Y, lab_idx

def build_daily_tscv_folds(n_label_samples: int,
                           train_days: int,
                           val_days: int,
                           lookback_h: int):
    lookback_days = int(lookback_h // 24)
    train_len_samples = int(train_days - lookback_days)
    test_size = int(val_days)
    if train_len_samples <= 0:
        raise ValueError("TRAIN_DAYS must be greater than L_IN/24 (lookback days).")
    n_splits = n_label_samples - train_len_samples - test_size + 1
    if n_splits <= 0:
        raise ValueError(f"Not enough samples for CV: n={n_label_samples}, "
                         f"train_len={train_len_samples}, test_size={test_size}")
    tscv = TimeSeriesSplit(
        n_splits=n_splits,
        test_size=test_size,
        gap=0,
        max_train_size=train_len_samples
    )
    folds = list(tscv.split(np.arange(n_label_samples)))
    return folds

def assert_no_leakage(y_trainval: pd.Series,
                      y_test: pd.Series,
                      folds: List[tuple],
                      lab_idx: pd.DatetimeIndex) -> None:
    assert not y_trainval.index.isin(y_test.index).any(), "Test data leaked into Train+Val"
    for (tr, va) in folds:
        tr_times = lab_idx[tr]
        va_times = lab_idx[va]
        assert tr_times.max() < va_times.min(), "Outer CV Val must occur after Train window"
        assert tr_times.isin(va_times).sum() == 0, "Outer CV Train & Val overlap"

def export_all_windows_excel(y_full, y_trainval, y_test, folds, lab_idx, out_path):
    rows = []
    for i, (tr, va) in enumerate(folds, start=1):
        rows.append({
            "fold": i,
            "train_label_first_day": lab_idx[tr[0]],
            "train_label_last_day":  lab_idx[tr[-1]],
            "n_train_label_days":    len(tr),
            "val_label_day":         lab_idx[va[0]],
            "lookback_days":         int(L_IN // 24),
            "train_raw_first_day":   (lab_idx[tr[0]] - pd.Timedelta(hours=L_IN)),
            "train_raw_last_day":    lab_idx[tr[-1]],
        })
    df = pd.DataFrame(rows)
    with pd.ExcelWriter(out_path) as xlw:
        df.to_excel(xlw, sheet_name="cv_overview", index=False)
        y_full.to_frame("Demand").to_excel(xlw, sheet_name="full_series")

def export_cv_detail_and_values(y_trainval, folds, lab_idx, out_path="cv_windows.xlsx"):
    rows = []
    for i, (tr, va) in enumerate(folds, start=1):
        rows.append({
            "fold": i,
            "train_label_first_day": lab_idx[tr[0]],
            "train_label_last_day":  lab_idx[tr[-1]],
            "val_label_day":         lab_idx[va[0]],
        })
    pd.DataFrame(rows).to_excel(out_path, index=False)

def prepare_all_splits_and_exports(y_full: pd.Series,
                                   windows_xlsx: str = WINDOWS_XLSX,
                                   cv_windows_xlsx: str = "cv_windows.xlsx"):
    y_trainval, y_test = initial_trainval_test_split(y_full)
    X_tv, y_tv, lab_idx = make_supervised_from_block(y_trainval)
    folds = build_daily_tscv_folds(
        n_label_samples=len(y_tv),
        train_days=TRAIN_DAYS,
        val_days=VAL_DAYS,
        lookback_h=L_IN
    )
    export_all_windows_excel(y_full, y_trainval, y_test, folds, lab_idx, out_path=windows_xlsx)
    export_cv_detail_and_values(y_trainval, folds, lab_idx, out_path=cv_windows_xlsx)
    return X_tv, y_tv, lab_idx, folds, y_trainval, y_test
