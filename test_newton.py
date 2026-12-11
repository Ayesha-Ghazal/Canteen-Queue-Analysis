"""
test_newton.py  -  Newton Forward ko Streamlit ke baghair asli dataset par test karne ke liye.

Chalane ka tareeqa (VS Code terminal mein):
    python test_newton.py apna_dataset.csv
    python test_newton.py apna_dataset.xlsx --interval 5

Agar dataset ke column naam alag hon:
    python test_newton.py data.csv --arrival "Arrival" --start "Start"
"""
import argparse
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from newton_forward import (
    build_queue_length_series,
    newton_forward_interpolate,
    run_newton_forward,
)

p = argparse.ArgumentParser()
p.add_argument("file")
p.add_argument("--interval", type=float, default=5)
p.add_argument("--arrival", default="Arrival_Time")
p.add_argument("--start", default="Service_Start_Time")
a = p.parse_args()

# 1) Dataset load + app.py jaisi cleaning
df = pd.read_csv(a.file) if a.file.endswith(".csv") else pd.read_excel(a.file)
print(f"Loaded {len(df)} rows, columns: {list(df.columns)}")
for c in (a.arrival, a.start):
    if c not in df.columns:
        sys.exit(f"ERROR: column '{c}' dataset mein nahi hai. --arrival / --start use karein.")
    df[c] = pd.to_datetime(df[c], errors="coerce")
df = df.drop_duplicates().dropna(subset=[a.arrival, a.start])
df = df.rename(columns={a.arrival: "Arrival_Time", a.start: "Service_Start_Time"})
print(f"Cleaning ke baad {len(df)} rows\n")

ok = True
def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("PASS  " if cond else "FAIL  ") + name)

# 2) Newton run
out = run_newton_forward(df, interval_minutes=a.interval)
s, r = out["series"], out["results"]
print("\nQueue series (pehli 8):\n", s.head(8).to_string(index=False))
print("\nNewton results (pehli 8):\n", r.head(8).to_string(index=False), "\n")

# 3) Checks
x, y = s["Time_Minutes"].to_numpy(), s["Queue_Length"].to_numpy()

check("Queue length kabhi negative nahi", (y >= 0).all())
check("Time points barabar faasle par hain", np.allclose(np.diff(x), a.interval))
check("Results mein koi NaN nahi", not r["Estimated_Queue_Length"].isna().any())
check("Estimates negative nahi", (r["Estimated_Queue_Length"] >= 0).all())

# recorded point par interpolation wapas wohi value dena chahiye (u = 0)
mid = len(x) // 2
check("Recorded point par interpolation == asli value",
      abs(newton_forward_interpolate(x, y, x[mid])["value"] - y[mid]) < 1e-9)

# hath se (manual) calculation se match
t = x[mid] + a.interval / 2
res = newton_forward_interpolate(x, y, t, window=4)
i = int(np.where(x == res["x0"])[0][0])
y0, y1, y2, y3 = y[i:i + 4]
d1, d2, d3 = y1 - y0, y2 - 2 * y1 + y0, y3 - 3 * y2 + 3 * y1 - y0
u = 0.5
manual = y0 + u * d1 + u * (u - 1) / 2 * d2 + u * (u - 1) * (u - 2) / 6 * d3
check(f"Hath se nikala hua jawab ({manual:.4f}) code ke jawab ({res['value']:.4f}) se match",
      abs(manual - res["value"]) < 1e-9)

# estimate aas-paas ki values se bohat door na ho (sanity)
lo, hi = y.min() - 0.5 * (y.max() - y.min()), y.max() + 0.5 * (y.max() - y.min())
check("Estimates data ki range ke qareeb hain", r["Estimated_Queue_Length"].between(lo, hi).all())

# 4) Graph
plt.figure(figsize=(10, 4))
plt.plot(x, y, "o-", label="Recorded queue length")
plt.plot(r["Time_Minutes"], r["Estimated_Queue_Length"], "x--", color="red", label="Newton estimate")
plt.xlabel("Time (minutes)"); plt.ylabel("Queue length"); plt.legend(); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig("newton_check.png", dpi=120)
print("\nGraph save hua: newton_check.png")
print("\nSAB TESTS PASS" if ok else "\nKUCH TESTS FAIL - upar dekhein")
