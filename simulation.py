import heapq
import pandas as pd

def simulate(df, counters):
    df = df.sort_values("Arrival_Time")
    t0 = df["Arrival_Time"].iloc[0]
    arrivals = ((df["Arrival_Time"] - t0).dt.total_seconds() / 60).tolist()
    services = df["Service_Time"].tolist()

    free_at = [0.0] * counters          # when each counter becomes free
    heapq.heapify(free_at)
    waits, busy, last_end = [], 0.0, 0.0

    for a, s in zip(arrivals, services):
        counter_free = heapq.heappop(free_at)
        start = max(a, counter_free)
        waits.append(start - a)
        end = start + s
        heapq.heappush(free_at, end)
        busy += s
        last_end = max(last_end, end)

    return {
        "Counters": counters,
        "Avg Waiting Time (min)": round(sum(waits) / len(waits), 3),
        "Avg Queue Length": round(sum(waits) / last_end, 3),   # Little's Law
        "Utilization %": round(100 * busy / (counters * last_end), 1),
    }

def compare_scenarios(df):
    return pd.DataFrame([simulate(df, c) for c in (1, 2, 3)])