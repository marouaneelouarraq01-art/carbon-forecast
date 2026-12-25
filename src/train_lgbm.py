"""24h-ahead LightGBM. Run: python -m src.train_lgbm"""
from pathlib import Path

import lightgbm as lgb
import mlflow
import pandas as pd

df = pd.read_csv("data/carbon.csv", parse_dates=["time"], index_col="time")
y = df["actual"].asfreq("30min")

X = pd.DataFrame(index=y.index)
for lag in (48, 49, 50, 96, 336):  # 336 = one week
    X[f"lag_{lag}"] = y.shift(lag)
past = y.shift(48).rolling(48, min_periods=24)
X["mean_24h"], X["std_24h"] = past.mean(), past.std()
X["half_hour"] = y.index.hour * 2 + y.index.minute // 30
X["weekday"] = y.index.dayofweek
X["month"] = y.index.month

test_start = y.index.max() - pd.Timedelta(days=60)
val_start = test_start - pd.Timedelta(days=30)
known = y.notna()
train = known & (y.index < val_start)
val = known & (y.index >= val_start) & (y.index < test_start)
test = y.index >= test_start

params = dict(objective="mae", n_estimators=2000, learning_rate=0.02,
              num_leaves=31)
model = lgb.LGBMRegressor(**params)
model.fit(X[train], y[train], eval_set=[(X[val], y[val])], eval_metric="mae",
          callbacks=[lgb.early_stopping(100, verbose=False)])

pred = pd.Series(model.predict(X[test]), index=y.index[test])
mae = (y[test] - pred).abs().mean()

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("carbon-forecast")
with mlflow.start_run(run_name="lightgbm"):
    mlflow.log_params({**params, "test_days": 60,
                       "best_iteration": model.best_iteration_})
    mlflow.log_metric("mae", mae)
    Path("models").mkdir(exist_ok=True)
    model.booster_.save_model("models/lgbm.txt")
    mlflow.log_artifact("models/lgbm.txt")

out = pd.read_csv("data/predictions.csv", parse_dates=["time"], index_col="time")
out["lightgbm"] = pred
out.to_csv("data/predictions.csv")
print(f"LightGBM MAE: {mae:.1f} gCO2/kWh")