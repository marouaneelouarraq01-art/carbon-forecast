"""Predict: same half-hour yesterday. Run: python -m src.baseline"""

import mlflow
import pandas as pd

df = pd.read_csv("data/carbon.csv", parse_dates=["time"], index_col="time")
y = df["actual"].asfreq("30min")  # gaps stay visible
pred = y.shift(48)

test = y.index >= y.index.max() - pd.Timedelta(days=60)
mae = (y[test] - pred[test]).abs().mean()

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("carbon-forecast")
with mlflow.start_run(run_name="baseline"):
    mlflow.log_param("test_days", 60)
    mlflow.log_metric("mae", mae)
print(f"Baseline MAE: {mae:.1f} gCO2/kWh")
pd.DataFrame({"actual": y[test], "baseline": pred[test]}).to_csv("data/predictions.csv")
