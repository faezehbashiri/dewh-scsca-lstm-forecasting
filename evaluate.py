# evaluate.py — Simple plot & metrics for final forecast
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from config import FORECAST_XLSX

def mape(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    mask = (np.abs(y_true) > 0)
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0 if np.any(mask) else np.inf

def main():
    df = pd.read_excel(FORECAST_XLSX)
    mse = mean_squared_error(df["actual"], df["pred"])
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(df["actual"], df["pred"])
    r2 = r2_score(df["actual"], df["pred"])
    mp = mape(df["actual"], df["pred"])

    print("\n=== Final Test Metrics ===")
    print(f"MSE  = {mse:.4f}")
    print(f"RMSE = {rmse:.4f}")
    print(f"MAE  = {mae:.4f}")
    print(f"MAPE = {mp:.2f}%")
    print(f"R2   = {r2:.4f}")

    plt.figure(figsize=(12, 5))
    plt.plot(df["time"], df["actual"], label="Actual")
    plt.plot(df["time"], df["pred"], label="Predicted")
    plt.title("Final Test: Actual vs Predicted")
    plt.xlabel("Time")
    plt.ylabel("Demand")
    plt.legend()
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
