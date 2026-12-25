"""Download 12 months of carbon intensity. Run: python -m src.download"""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

URL = "https://api.carbonintensity.org.uk/intensity/{}/{}"
FMT = "%Y-%m-%dT%H:%MZ"

end = datetime.now(timezone.utc)
start = end - timedelta(days=365)
rows = []
while start < end:
    stop = min(start + timedelta(days=14), end)
    r = requests.get(URL.format(start.strftime(FMT), stop.strftime(FMT)), timeout=30)
    r.raise_for_status()
    rows += [
        {"time": d["from"], "actual": d["intensity"]["actual"]}
        for d in r.json()["data"]
    ]
    start = stop

df = pd.DataFrame(rows).drop_duplicates("time").sort_values("time")
Path("data").mkdir(exist_ok=True)
df.to_csv("data/carbon.csv", index=False)
print(len(df), "rows,", df.actual.isna().sum(), "missing values")
