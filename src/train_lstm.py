"""24h-ahead LSTM. Run: python -m src.train_lstm"""

import mlflow
import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view
from torch import nn

W, H = 96, 48  # history length, forecast horizon

df = pd.read_csv("data/carbon.csv", parse_dates=["time"], index_col="time")
y = df["actual"].asfreq("30min")

test_start = y.index.max() - pd.Timedelta(days=60)
val_start = test_start - pd.Timedelta(days=30)
mean, std = y[y.index < val_start].mean(), y[y.index < val_start].std()

filled = ((y.ffill() - mean) / std).to_numpy(dtype="float32")  # inputs only
offset = W - 1 + H
seq = sliding_window_view(filled, W)[: len(y) - offset]
times = y.index[offset:]
target = ((y.iloc[offset:] - mean) / std).to_numpy(dtype="float32")

angle = 2 * np.pi * (times.hour * 2 + times.minute // 30) / 48
clock = np.column_stack([np.sin(angle), np.cos(angle)]).astype("float32")

ok = ~np.isnan(target) & ~np.isnan(seq).any(axis=1)
train = ok & (times < val_start)
val = ok & (times >= val_start) & (times < test_start)
test = ok & (times >= test_start)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(1, 32, batch_first=True)
        self.head = nn.Linear(34, 1)

    def forward(self, s, c):
        _, (h, _) = self.lstm(s.unsqueeze(-1))
        return self.head(torch.cat([h[-1], c], dim=1)).squeeze(1)


def tensors(mask):
    return [torch.tensor(np.array(a[mask])) for a in (seq, clock, target)]


torch.manual_seed(42)
model, loss_fn = Net(), nn.L1Loss()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
s, c, t = tensors(train)
sv, cv, tv = tensors(val)
best = float("inf")

for epoch in range(20):
    model.train()
    for i in torch.randperm(len(s)).split(128):
        loss = loss_fn(model(s[i], c[i]), t[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        v = loss_fn(model(sv, cv), tv).item() * std
    print(f"epoch {epoch + 1}: validation MAE {v:.1f}")
    if v < best:
        best = v
        torch.save(model.state_dict(), "models/lstm.pt")

model.load_state_dict(torch.load("models/lstm.pt"))
model.eval()
st_, ct, tt = tensors(test)
with torch.no_grad():
    pred = model(st_, ct).numpy() * std + mean
mae = np.abs(tt.numpy() * std + mean - pred).mean()

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("carbon-forecast")
with mlflow.start_run(run_name="lstm"):
    mlflow.log_params({"window": W, "hidden": 32, "epochs": 20, "lr": 1e-3})
    mlflow.log_metric("mae", float(mae))
    mlflow.log_artifact("models/lstm.pt")

out = pd.read_csv("data/predictions.csv", parse_dates=["time"], index_col="time")
out["lstm"] = pd.Series(pred, index=times[test])
out.to_csv("data/predictions.csv")
print(f"LSTM MAE: {mae:.1f} gCO2/kWh")
