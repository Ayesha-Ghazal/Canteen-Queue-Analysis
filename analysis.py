"""
analysis.py
-----------
Helper functions used by app.py for the parts of the project that are
not Newton Forward / Trapezoidal / Simulation themselves:

    1. compute_rates()      -> arrival rate, service rate, utilization
    2. arrivals_per_period()-> number of customers arriving in each time slot
    3. recommend_counters() -> picks the best number of counters
    4. build_report_text()  -> text for the downloadable final report
"""

import pandas as pd


# ----------------------------------------------------------------------
# 1) Rates
# ----------------------------------------------------------------------
def compute_rates(df):
    """
    lambda (arrival rate)  = customers per minute = 1 / mean interarrival time
    mu     (service rate)  = customers per minute one counter can serve
                           = 1 / mean service time
    utilization            = lambda / (c * mu)   (c = number of counters used)
    """
    mean_inter = df["Interarrival_Time"].mean()
    mean_service = df["Service_Time"].mean()

    lam = 1 / mean_inter if mean_inter and mean_inter > 0 else float("nan")
    mu = 1 / mean_service if mean_service and mean_service > 0 else float("nan")

    if "Cashier_ID" in df.columns:
        c = max(int(df["Cashier_ID"].nunique()), 1)
    else:
        c = 1

    return {
        "arrival_rate": lam,
        "service_rate": mu,
        "counters_in_data": c,
        "utilization_pct": 100 * lam / (c * mu) if mu == mu else float("nan"),
    }


# ----------------------------------------------------------------------
# 2) Arrivals per time period (for the arrival-rate chart)
# ----------------------------------------------------------------------
def arrivals_per_period(df, minutes=5):
    t0 = df["Arrival_Time"].min()
    slot = ((df["Arrival_Time"] - t0).dt.total_seconds() // (minutes * 60)).astype(int)
    counts = slot.value_counts().sort_index()
    # include empty slots too
    full = counts.reindex(range(int(slot.max()) + 1), fill_value=0)
    return pd.DataFrame(
        {
            "Time_Slot_Start_Min": [int(i * minutes) for i in full.index],
            "Customers_Arrived": full.values,
        }
    )


# ----------------------------------------------------------------------
# 3) Recommendation
# ----------------------------------------------------------------------
def recommend_counters(results_df, max_wait=2.0, min_util=50.0):
    """
    Rule:
      - keep only scenarios where the average wait is <= max_wait minutes
        AND the counters are busy at least min_util % of the time
      - from those, choose the smallest number of counters (cheapest)
      - if none qualify, relax: smallest counters with wait <= max_wait
      - if still none, choose the scenario with the lowest waiting time
    Returns (counters, explanation_text)
    """
    wait_col = "Avg Waiting Time (min)"
    util_col = "Utilization %"

    good = results_df[
        (results_df[wait_col] <= max_wait) & (results_df[util_col] >= min_util)
    ]
    if len(good):
        best = int(good["Counters"].min())
        why = (
            f"{best} counter(s) is the smallest setup that keeps the average "
            f"wait at or below {max_wait:g} minutes while counters stay at "
            f"least {min_util:g}% busy."
        )
        return best, why

    ok_wait = results_df[results_df[wait_col] <= max_wait]
    if len(ok_wait):
        best = int(ok_wait["Counters"].min())
        why = (
            f"{best} counter(s) keeps the average wait at or below "
            f"{max_wait:g} minutes, but utilization is under {min_util:g}%, "
            f"so some staff capacity is unused."
        )
        return best, why

    best = int(results_df.loc[results_df[wait_col].idxmin(), "Counters"])
    why = (
        f"No scenario reaches an average wait of {max_wait:g} minutes. "
        f"{best} counter(s) gives the lowest waiting time among those tested."
    )
    return best, why


# ----------------------------------------------------------------------
# 4) Report text
# ----------------------------------------------------------------------
def build_report_text(df, rates, newton_out, trap, sim_df, best, why):
    lines = []
    add = lines.append
    add("CAMPUS CANTEEN QUEUE ANALYSIS - FINAL REPORT")
    add("=" * 50)
    add("")
    add("1. DATASET SUMMARY")
    add(f"   Total customers      : {len(df)}")
    add("")
    add("2. QUEUE PERFORMANCE")
    add(f"   Average waiting time : {df['Waiting_Time'].mean():.2f} min")
    add(f"   Average service time : {df['Service_Time'].mean():.2f} min")
    add(f"   Arrival rate         : {rates['arrival_rate']:.3f} customers/min")
    add(f"   Service rate         : {rates['service_rate']:.3f} customers/min/counter")
    add(f"   Utilization (data)   : {rates['utilization_pct']:.1f}% "
        f"({rates['counters_in_data']} counter(s) in data)")
    add("")
    add("3. NUMERICAL ANALYSIS")
    add(f"   Newton Forward: time step h = {newton_out['interval']:g} min, "
        f"{len(newton_out['results'])} intermediate points estimated")
    add(f"   Trapezoidal Rule: area under queue curve = {trap['area']:.2f} customer-minutes")
    add(f"   Average queue length over the period     = {trap['avg_queue']:.2f}")
    add("")
    add("4. SIMULATION (1, 2, 3 counters)")
    add(sim_df.to_string(index=False))
    add("")
    add("5. RECOMMENDATION")
    add(f"   Recommended counters : {best}")
    add(f"   Reason               : {why}")
    return "\n".join(lines)
