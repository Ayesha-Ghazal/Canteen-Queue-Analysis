def trapezoidal_rule(x, y):
    n = len(x) - 1
    h = x[1] - x[0]
    area = y[0] + y[n] + 2 * sum(y[1:n])
    area = (h / 2) * area
    return {"area": area, "h": h, "n": n,
            "avg_queue": area / (x[-1] - x[0])}