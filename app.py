# """Monitoring page. Run: streamlit run app.py"""
# import pandas as pd
# import streamlit as st

# df = pd.read_csv("data/predictions.csv", parse_dates=["time"], index_col="time")
# models = [c for c in df.columns if c != "actual"]
# errors = df[models].sub(df["actual"], axis=0).abs()
# daily = errors.resample("D").mean()

# st.title("Carbon intensity forecast monitoring")
# for col, name in zip(st.columns(len(models)), models):
#     col.metric(f"{name}: MAE, last 7 days", f"{errors[name].tail(336).mean():.1f}")

# st.subheader("Daily error (gCO2/kWh)")
# st.line_chart(daily)

# st.subheader("Predicted vs actual, last 7 days")
# st.line_chart(df.tail(336))
"""Monitoring page. Run: streamlit run app.py"""

import pandas as pd
import streamlit as st

df = pd.read_csv("data/predictions.csv", parse_dates=["time"], index_col="time")
df = df.dropna()  # hide rows with missing values
models = [c for c in df.columns if c != "actual"]

st.title("Carbon intensity forecast monitoring")

first, last = df.index.min().date(), df.index.max().date()
dates = st.date_input(
    "Period",
    (max(first, last - pd.Timedelta(days=3)), last),
    min_value=first,
    max_value=last,
)
if len(dates) != 2:
    st.stop()  # wait until both dates are picked
view = df.loc[str(dates[0]) : str(dates[1])]
if view.empty:
    st.warning("No data in this period.")
    st.stop()

errors = view[models].sub(view["actual"], axis=0).abs()
for col, name in zip(st.columns(len(models)), models):
    col.metric(f"{name}: MAE", f"{errors[name].mean():.1f}")

st.subheader("Daily error (gCO2/kWh)")
st.line_chart(errors.resample("D").mean().dropna())

st.subheader("Predicted vs actual")
st.line_chart(view)
