"""Amer Karim 1D Heat Conduction Solver: explicit finite differences for a rod, fixed end temperatures."""
def simulate(n, length, alpha, t_end, left, right, init=0.0):
    """Return temperatures at n nodes after t_end seconds. Raises ValueError if the explicit scheme is unstable."""
    if n < 3 or length <= 0 or alpha <= 0 or t_end < 0:
        raise ValueError("bad parameters")
    dx = length / (n - 1)
    dt = 0.4 * dx * dx / alpha          # r = 0.4 <= 0.5 keeps the scheme stable
    r = alpha * dt / (dx * dx)
    T = [init] * n; T[0], T[-1] = left, right
    t = 0.0
    while t < t_end:
        step = min(dt, t_end - t); rr = alpha * step / (dx * dx)
        T = [left] + [T[i] + rr * (T[i+1] - 2*T[i] + T[i-1]) for i in range(1, n-1)] + [right]
        t += step
    return T
def steady(n, left, right):
    return [left + (right - left) * i / (n - 1) for i in range(n)]
if __name__ == "__main__":
    print([round(x, 2) for x in simulate(11, 1.0, 1e-4, 2000, 100.0, 0.0)])
