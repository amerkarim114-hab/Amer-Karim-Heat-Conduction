<!-- ak-author -->
<p align="center">
  <a href="https://eng-amer-karim.vercel.app"><img src="author.png" width="88" height="88" alt="Eng. Amer Karim"></a><br>
  <a href="https://eng-amer-karim.vercel.app"><b>Eng. Amer Karim</b> — Senior 2027 · One Day or Day One</a>
</p>

---

# Amer Karim Heat Conduction

1D heat conduction on a rod, in pure Python with no dependencies: the heat equation `dT/dt = alpha * d2T/dx2` with fixed end temperatures, solved two ways and checked against the exact solution.

[![CI](https://github.com/amerkarim114-hab/Amer-Karim-Heat-Conduction/actions/workflows/ci.yml/badge.svg)](https://github.com/amerkarim114-hab/Amer-Karim-Heat-Conduction/actions/workflows/ci.yml)

**Live demo:** https://amerkarim114-hab.github.io/Amer-Karim-Heat-Conduction/ - the solver's own output plotted against the exact solution, frame by frame.

## What it does

- `simulate(n, length, alpha, t_end, left, right, init, scheme, dt)` runs a rod from an initial temperature to `t_end` and returns a `Result` (node positions, temperatures, the scheme, the number of steps, the step size and the mesh ratio `r`).
- `scheme="explicit"` is forward Euler in time, second order in space. It is only stable while `r = alpha*dt/dx^2 <= 0.5`; the function picks `r = 0.4` automatically, and **refuses** a caller-supplied `dt` that would break the limit instead of returning noise.
- `scheme="crank-nicolson"` is second order in time and space, unconditionally stable, and solves the tridiagonal system with the Thomas algorithm. Use it for long runs.
- `steady(n, left, right)` gives the linear steady-state profile the rod must end at.
- `analytic_sine(n, length, alpha, t_end, amplitude, mode)` gives the exact solution for zero ends and a sine initial profile, which is what the tests compare against.
- `energy(profile)` and `max_abs_diff(a, b)` are small helpers the tests use for the energy-decay and error checks.

## Install

```bash
pip install -e .
# for the test suite
pip install -e ".[dev]"
```

## Command line

```bash
python -m heat --n 11 --alpha 1e-4 --t-end 2000 --left 100 --right 0 --scheme crank-nicolson
```

```
scheme=crank-nicolson steps=5 dt=400 r=1.000
     x (m)        T (C)
    0.0000     100.0000
    0.2000      74.7700
    0.4000      51.5173
    0.6000      31.5484
    0.8000      14.7656
    1.0000       0.0000
```

After `pip install -e .` the same thing is on the path as `heat-rod`.

## Use as a library

```python
import math
import heat

# Zero ends, sine initial profile: the exact answer is sin(pi x) exp(-alpha pi^2 t).
res = heat.simulate(41, 1.0, 0.01, 2.0, 0.0, 0.0,
                    init=lambda s: math.sin(math.pi * s),
                    scheme="crank-nicolson")
exact = heat.analytic_sine(41, 1.0, 0.01, 2.0)
print(heat.max_abs_diff(res.T, exact))   # about 1.4e-4
```

## Tests

```bash
python -m pytest
```

20 tests, all physics checks rather than stored numbers:

- the long run converges to the linear steady-state profile;
- the explicit and Crank-Nicolson runs both match the exact sine solution to 2e-3 at 41 nodes;
- Crank-Nicolson stays finite and inside the initial bounds at `r` far above 0.5, where the explicit scheme would blow up;
- an explicit run with a caller-chosen `dt` that breaks `r <= 0.5` raises instead of integrating;
- the maximum principle holds on 60 random runs (no interior node leaves the range of the two end temperatures);
- the ends are held exactly; energy never grows with zero ends; a symmetric initial pulse stays symmetric;
- higher modes decay faster; bad parameters, bad types, a bad scheme and a bad `dt` all raise with a specific message;
- the CLI prints a table.

## CI

`.github/workflows/ci.yml` runs on every push and pull request: the suite on Python 3.10, 3.11 and 3.12, plus a command-line smoke run and a check that the package installs.

## Licence

MIT. See [LICENSE](LICENSE).
