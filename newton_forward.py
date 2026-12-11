"""
newton_forward.py
-----------------
Newton Forward Interpolation module for the Canteen Queue Analysis project.

Is file mein 4 cheezein hain:
    1. build_queue_length_series()  -> dataset se queue length ki equally spaced series banata hai
    2. forward_difference_table()   -> forward difference table (delta y, delta^2 y, ...)
    3. newton_forward_interpolate() -> kisi ek point par Newton Forward formula lagata hai
    4. run_newton_forward()         -> upar sab ko jod kar ek hi call mein poora result deta hai
                                       (app.py ko sirf yehi function call karna hai)

Streamlit ya app.py ka koi import is file mein nahi hai, isliye isay alag se test kiya ja sakta hai.
"""

from math import factorial

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------
# Step 1: Queue length series (equally spaced time points)
# ----------------------------------------------------------------------
def build_queue_length_series(
    df,
    interval_minutes=5,
    arrival_col="Arrival_Time",
    start_col="Service_Start_Time",
):
    """
    Har `interval_minutes` baad queue mein kitne customers wait kar rahe hain, wo nikalta hai.

    Queue length at time t = (t tak aaye hue customers) - (t tak service shuru ho chuki)

    Returns a DataFrame with columns:
        Time_Minutes  : first arrival se kitne minute baad (x values, equally spaced)
        Clock_Time    : asli time (datetime)
        Queue_Length  : us waqt queue mein customers (y values)
    """
    if interval_minutes <= 0:
        raise ValueError("interval_minutes must be greater than 0.")

    data = df[[arrival_col, start_col]].dropna()
    if data.empty:
        raise ValueError("No valid arrival / service start times found.")

    arrivals = pd.to_datetime(data[arrival_col])
    starts = pd.to_datetime(data[start_col])

    t0 = arrivals.min()
    t_end = starts.max()
    total_minutes = (t_end - t0).total_seconds() / 60.0

    n_points = int(np.ceil(total_minutes / interval_minutes)) + 1
    n_points = max(n_points, 2)

    x = np.arange(n_points) * float(interval_minutes)
    grid = t0 + pd.to_timedelta(x, unit="min")

    arr_sorted = np.sort(arrivals.values)
    start_sorted = np.sort(starts.values)

    arrived = np.searchsorted(arr_sorted, grid.values, side="right")
    started = np.searchsorted(start_sorted, grid.values, side="right")
    queue_length = np.maximum(arrived - started, 0)

    return pd.DataFrame(
        {
            "Time_Minutes": x,
            "Clock_Time": grid,
            "Queue_Length": queue_length.astype(float),
        }
    )


# ----------------------------------------------------------------------
# Step 2: Forward difference table
# ----------------------------------------------------------------------
def forward_difference_table(y):
    """
    Forward difference table banata hai.

    Column 0 = y, Column 1 = delta y, Column 2 = delta^2 y, ...
    Returns a DataFrame (NaN jahan difference mumkin nahi).
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    table = np.full((n, n), np.nan)
    table[:, 0] = y
    for j in range(1, n):
        table[: n - j, j] = table[1 : n - j + 1, j - 1] - table[: n - j, j - 1]

    columns = ["y"] + [f"Δ{j}y" if j > 1 else "Δy" for j in range(1, n)]
    return pd.DataFrame(table, columns=columns)


# ----------------------------------------------------------------------
# Step 3: Newton Forward formula
#   f(x) = y0 + u*Δy0 + u(u-1)/2! * Δ²y0 + u(u-1)(u-2)/3! * Δ³y0 + ...
#   jahan  u = (x - x0) / h
# ----------------------------------------------------------------------
def newton_forward_interpolate(x, y, x_target, window=4):
    """
    Ek target point par Newton Forward Interpolation.

    Parameters
    ----------
    x, y     : equally spaced data points
    x_target : jahan value chahiye (x ki range ke andar)
    window   : kitne nearby points use karne hain (default 4 -> degree 3).
               Saare points use karne se polynomial oscillate karta hai (Runge
               phenomenon), isliye target ke qareeb ke chhote window ko use karte hain.

    Returns a dict with the value and all the working (steps).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if len(x) != len(y):
        raise ValueError("x and y must have the same length.")
    if len(x) < 2:
        raise ValueError("At least 2 data points are required.")

    h_all = np.diff(x)
    if not np.allclose(h_all, h_all[0]):
        raise ValueError("Newton Forward needs equally spaced x values.")
    h = float(h_all[0])

    if x_target < x[0] - 1e-9 or x_target > x[-1] + 1e-9:
        raise ValueError(
            f"x_target={x_target} is outside the data range [{x[0]}, {x[-1]}]. "
            "Interpolation only works inside the range."
        )

    window = int(max(2, min(window, len(x))))

    # Target ke baad wala pehla window shuru karo (x0 <= x_target)
    i = int(np.floor((x_target - x[0]) / h + 1e-9))
    i = min(max(i, 0), len(x) - window)

    xw = x[i : i + window]
    yw = y[i : i + window]

    diff_table = forward_difference_table(yw)
    x0 = xw[0]
    u = (x_target - x0) / h

    value = yw[0]
    u_term = 1.0
    terms = [{"Term": "y0", "Coefficient": 1.0, "Difference": yw[0], "Contribution": yw[0]}]
    for k in range(1, window):
        u_term *= (u - (k - 1))
        coeff = u_term / factorial(k)
        delta = diff_table.iloc[0, k]
        contribution = coeff * delta
        value += contribution
        terms.append(
            {
                "Term": f"Δ{k}y0",
                "Coefficient": coeff,
                "Difference": delta,
                "Contribution": contribution,
            }
        )

    return {
        "x_target": float(x_target),
        "value": float(value),                  # raw interpolated value
        "queue_estimate": float(max(value, 0)), # queue length negative nahi ho sakti
        "x0": float(x0),
        "h": h,
        "u": float(u),
        "degree": window - 1,
        "window_x": xw,
        "window_y": yw,
        "difference_table": diff_table,
        "terms": pd.DataFrame(terms),
    }


# ----------------------------------------------------------------------
# Step 4: One-call function for app.py
# ----------------------------------------------------------------------
def run_newton_forward(
    df,
    interval_minutes=5,
    target_times=None,
    window=4,
    arrival_col="Arrival_Time",
    start_col="Service_Start_Time",
):
    """
    Poora Newton Forward pipeline ek call mein.

    Parameters
    ----------
    df               : processed_df (Arrival_Time, Service_Start_Time datetime columns ke saath)
    interval_minutes : queue length kitne minute ke gap par record karni hai
    target_times     : minutes (first arrival se) jin par estimate chahiye.
                       None ho to har do recorded points ke beech ka midpoint use hota hai.
    window           : interpolation ke liye nearby points ki tadaad

    Returns dict:
        series        : DataFrame (Time_Minutes, Clock_Time, Queue_Length)  -> graph / trapezoid ke liye
        results       : DataFrame (Time_Minutes, Estimated_Queue_Length, u, Degree)
        diff_table    : poore series ki forward difference table
        details       : har target ka poora working (list of dicts)
        interval      : h
    """
    series = build_queue_length_series(df, interval_minutes, arrival_col, start_col)
    x = series["Time_Minutes"].to_numpy()
    y = series["Queue_Length"].to_numpy()

    if len(x) < 2:
        raise ValueError("Not enough points to interpolate.")

    if target_times is None:
        target_times = x[:-1] + interval_minutes / 2.0

    details, rows = [], []
    for t in target_times:
        res = newton_forward_interpolate(x, y, t, window=window)
        details.append(res)
        rows.append(
            {
                "Time_Minutes": res["x_target"],
                "Estimated_Queue_Length": round(res["queue_estimate"], 3),
                "u": round(res["u"], 4),
                "Degree": res["degree"],
            }
        )

    return {
        "series": series,
        "results": pd.DataFrame(rows),
        "diff_table": forward_difference_table(y),
        "details": details,
        "interval": float(interval_minutes),
    }


# ----------------------------------------------------------------------
# Quick self-test:  python newton_forward.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    # 1) Exactness check: y = x^2 + 1 par degree-3 polynomial exact hona chahiye
    xs = np.arange(0, 50, 5, dtype=float)
    ys = xs ** 2 + 1
    r = newton_forward_interpolate(xs, ys, 17.5, window=4)
    assert abs(r["value"] - (17.5 ** 2 + 1)) < 1e-9, r["value"]
    print("Exactness test passed:", round(r["value"], 4))

    # 2) Synthetic canteen data
    rng = np.random.default_rng(0)
    n = 120
    arrival = pd.Timestamp("2026-12-01 12:00") + pd.to_timedelta(
        np.cumsum(rng.exponential(0.7, n)), unit="min"
    )
    service = rng.exponential(1.0, n)
    start, end, free_at = [], [], arrival[0]
    for a, s in zip(arrival, service):
        st_ = max(a, free_at)
        en_ = st_ + pd.to_timedelta(s, unit="min")
        start.append(st_)
        end.append(en_)
        free_at = en_
    demo = pd.DataFrame(
        {"Arrival_Time": arrival, "Service_Start_Time": start, "Service_End_Time": end}
    )

    out = run_newton_forward(demo, interval_minutes=5)
    print("\nQueue length series (first 8):")
    print(out["series"].head(8).to_string(index=False))
    print("\nNewton Forward results (first 8):")
    print(out["results"].head(8).to_string(index=False))
