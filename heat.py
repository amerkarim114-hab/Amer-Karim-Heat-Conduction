"""Amer Karim 1D heat conduction solver.

Heat equation on a rod:  dT/dt = alpha * d2T/dx2  on 0 < x < L,
with fixed end temperatures T(0) = left and T(L) = right.

Two schemes:
  "explicit"       - forward Euler in time, second order in space. Cheap, but only
                     stable while r = alpha*dt/dx^2 <= 0.5.
  "crank-nicolson" - second order in time and space, unconditionally stable, solved
                     with the Thomas algorithm for the tridiagonal system.

Pure standard library. No dependencies.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import Callable, Iterable, List, Sequence, Tuple

SCHEMES = ("explicit", "crank-nicolson")


def _check(n: int, length: float, alpha: float, t_end: float) -> None:
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError("n must be an int, got %r" % (n,))
    if n < 3:
        raise ValueError("n must be at least 3 nodes, got %d" % n)
    if not math.isfinite(length) or length <= 0:
        raise ValueError("length must be a positive finite number, got %r" % (length,))
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be a positive finite number, got %r" % (alpha,))
    if not math.isfinite(t_end) or t_end < 0:
        raise ValueError("t_end must be a non-negative finite number, got %r" % (t_end,))


def _initial_profile(n: int, init) -> List[float]:
    if callable(init):
        return [float(init(i / (n - 1))) for i in range(n)]
    return [float(init)] * n


def _thomas(
    a: Sequence[float], b: Sequence[float], c: Sequence[float], d: Sequence[float]
) -> List[float]:
    """Solve a tridiagonal system. a: sub-diagonal, b: diagonal, c: super, d: rhs."""
    m = len(b)
    cp = [0.0] * m
    dp = [0.0] * m
    cp[0] = c[0] / b[0]
    dp[0] = d[0] / b[0]
    for i in range(1, m):
        den = b[i] - a[i] * cp[i - 1]
        if den == 0:
            raise ZeroDivisionError("singular tridiagonal system")
        cp[i] = c[i] / den
        dp[i] = (d[i] - a[i] * dp[i - 1]) / den
    x = [0.0] * m
    x[-1] = dp[-1]
    for i in range(m - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


@dataclass(frozen=True)
class Result:
    """Outcome of a run: node positions, final temperatures, and how it was solved."""

    x: List[float]
    T: List[float]
    scheme: str
    steps: int
    dt: float
    r: float

    def as_rows(self) -> List[Tuple[float, float]]:
        return list(zip(self.x, self.T))


def simulate(
    n: int,
    length: float,
    alpha: float,
    t_end: float,
    left: float,
    right: float,
    init=0.0,
    scheme: str = "explicit",
    dt: float | None = None,
) -> Result:
    """Run the rod to t_end and return a Result.

    `init` is a constant or a function of the normalised position s = x/L.
    `dt` overrides the automatically chosen time step; an explicit run with a step
    that breaks r = alpha*dt/dx^2 <= 0.5 raises ValueError instead of producing noise.
    Raises ValueError for bad parameters.
    """
    _check(n, length, alpha, t_end)
    if scheme not in SCHEMES:
        raise ValueError("scheme must be one of %s, got %r" % (SCHEMES, scheme))
    if not math.isfinite(left) or not math.isfinite(right):
        raise ValueError("boundary temperatures must be finite")

    dx = length / (n - 1)
    T = _initial_profile(n, init)
    T[0], T[-1] = float(left), float(right)

    if dt is not None:
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be a positive finite number, got %r" % (dt,))
    elif scheme == "explicit":
        dt = 0.4 * dx * dx / alpha  # r = 0.4, comfortably inside the limit 0.5
    else:
        dt = max(dx * dx / alpha, t_end / 200.0) if t_end > 0 else dx * dx / alpha

    steps = 0
    t = 0.0
    while t < t_end - 1e-15:
        step = min(dt, t_end - t)
        r = alpha * step / (dx * dx)
        if scheme == "explicit":
            if r > 0.5 + 1e-12:
                raise ValueError(
                    "explicit scheme unstable: r = %.3f > 0.5, use crank-nicolson or more nodes" % r
                )
            T = [float(left)] + [
                T[i] + r * (T[i + 1] - 2.0 * T[i] + T[i - 1]) for i in range(1, n - 1)
            ] + [float(right)]
        else:
            # Crank-Nicolson: (I - r/2 A) T_new = (I + r/2 A) T_old on the interior nodes.
            m = n - 2
            a = [-r / 2.0] * m
            b = [1.0 + r] * m
            c = [-r / 2.0] * m
            d = [0.0] * m
            for k in range(m):
                i = k + 1
                d[k] = (r / 2.0) * T[i - 1] + (1.0 - r) * T[i] + (r / 2.0) * T[i + 1]
            d[0] += (r / 2.0) * left
            d[-1] += (r / 2.0) * right
            T = [float(left)] + _thomas(a, b, c, d) + [float(right)]
        t += step
        steps += 1

    return Result(
        x=[i * dx for i in range(n)],
        T=T,
        scheme=scheme,
        steps=steps,
        dt=dt,
        r=alpha * dt / (dx * dx),
    )


def steady(n: int, left: float, right: float, length: float = 1.0) -> List[float]:
    """Linear steady-state profile between the two fixed end temperatures."""
    _check(n, length, 1.0, 0.0)
    return [left + (right - left) * i / (n - 1) for i in range(n)]


def analytic_sine(
    n: int,
    length: float,
    alpha: float,
    t_end: float,
    amplitude: float = 1.0,
    mode: int = 1,
) -> List[float]:
    """Exact solution for zero ends and a sine initial profile.

    T(x, 0) = amplitude * sin(mode*pi*x/L) with T(0) = T(L) = 0 has the exact solution
    T(x, t) = amplitude * sin(mode*pi*x/L) * exp(-alpha*(mode*pi/L)^2 * t).
    """
    _check(n, length, alpha, t_end)
    if mode < 1:
        raise ValueError("mode must be at least 1, got %d" % mode)
    decay = math.exp(-alpha * (mode * math.pi / length) ** 2 * t_end)
    return [amplitude * math.sin(mode * math.pi * (i / (n - 1))) * decay for i in range(n)]


def max_abs_diff(a: Iterable[float], b: Iterable[float]) -> float:
    """L-infinity distance between two profiles. Raises ValueError on different lengths."""
    a, b = list(a), list(b)
    if len(a) != len(b):
        raise ValueError("profiles differ in length: %d vs %d" % (len(a), len(b)))
    return max((abs(x - y) for x, y in zip(a, b)), default=0.0)


def energy(profile: Iterable[float]) -> float:
    """Sum of squares: a discrete measure of the heat stored above zero."""
    return sum(v * v for v in profile)


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point: solve a rod and print a table of x and T."""
    p = argparse.ArgumentParser(
        prog="heat-rod",
        description="1D heat conduction on a rod with fixed end temperatures.",
    )
    p.add_argument("--n", type=int, default=11, help="number of nodes (default 11)")
    p.add_argument("--length", type=float, default=1.0, help="rod length in m (default 1.0)")
    p.add_argument("--alpha", type=float, default=1e-4, help="thermal diffusivity in m^2/s (default 1e-4)")
    p.add_argument("--t-end", type=float, default=2000.0, help="end time in s (default 2000)")
    p.add_argument("--left", type=float, default=100.0, help="temperature at x=0 (default 100)")
    p.add_argument("--right", type=float, default=0.0, help="temperature at x=L (default 0)")
    p.add_argument("--init", type=float, default=0.0, help="initial temperature (default 0)")
    p.add_argument("--scheme", choices=SCHEMES, default="crank-nicolson", help="time stepping scheme")
    p.add_argument("--dt", type=float, default=None, help="time step in s (default: chosen for stability)")
    args = p.parse_args(argv)

    res = simulate(
        args.n, args.length, args.alpha, args.t_end, args.left, args.right,
        init=args.init, scheme=args.scheme, dt=args.dt,
    )
    print("scheme=%s steps=%d dt=%.6g r=%.3f" % (res.scheme, res.steps, res.dt, res.r))
    print("%10s %12s" % ("x (m)", "T (C)"))
    for x, t in res.as_rows():
        print("%10.4f %12.4f" % (x, t))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
