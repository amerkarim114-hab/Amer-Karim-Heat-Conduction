"""Tests for the Amer Karim 1D heat conduction solver.

Run with:  python -m pytest
The physical checks are compared against the exact solution of the heat equation,
not against stored numbers, so a regression cannot hide behind a golden file.
"""

import math
import random

import pytest

import heat


def test_steady_state_is_linear_and_held():
    prof = heat.steady(11, 100.0, 20.0)
    assert prof[0] == 100.0 and prof[-1] == 20.0
    for i in range(1, 10):
        assert prof[i] == pytest.approx(100.0 - 80.0 * i / 10)


def test_long_run_converges_to_steady_state():
    res = heat.simulate(11, 1.0, 1e-2, 200, 100.0, 20.0)
    assert heat.max_abs_diff(res.T, heat.steady(11, 100.0, 20.0)) < 0.5


def test_explicit_matches_exact_sine_solution():
    # T(x,0) = sin(pi x), zero ends: exact T = sin(pi x) exp(-alpha pi^2 t)
    n, length, alpha, t_end = 41, 1.0, 0.01, 2.0
    init = lambda s: math.sin(math.pi * s)
    res = heat.simulate(n, length, alpha, t_end, 0.0, 0.0, init=init, scheme="explicit")
    exact = heat.analytic_sine(n, length, alpha, t_end)
    assert heat.max_abs_diff(res.T, exact) < 2e-3


def test_crank_nicolson_matches_exact_sine_solution():
    n, length, alpha, t_end = 41, 1.0, 0.01, 2.0
    init = lambda s: math.sin(math.pi * s)
    res = heat.simulate(n, length, alpha, t_end, 0.0, 0.0, init=init, scheme="crank-nicolson")
    exact = heat.analytic_sine(n, length, alpha, t_end)
    assert heat.max_abs_diff(res.T, exact) < 2e-3


def test_crank_nicolson_stays_stable_at_large_step():
    # A big alpha with few nodes makes r large; explicit would blow up, CN must not.
    n, length, alpha, t_end = 7, 1.0, 1.0, 5.0
    init = lambda s: math.sin(math.pi * s)
    res = heat.simulate(n, length, alpha, t_end, 0.0, 0.0, init=init, scheme="crank-nicolson")
    assert all(math.isfinite(v) for v in res.T)
    assert max(res.T) <= 1.0 + 1e-9
    assert min(res.T) >= -1e-9


def test_explicit_refuses_an_unstable_step():
    # A caller-chosen dt that breaks r <= 0.5 must be refused, not silently integrated.
    with pytest.raises(ValueError, match="unstable"):
        heat.simulate(11, 1.0, 1e-2, 1.0, 1.0, 0.0, scheme="explicit", dt=0.6)
    # The same step is fine for crank-nicolson, which is unconditionally stable.
    res = heat.simulate(11, 1.0, 1e-2, 1.0, 1.0, 0.0, scheme="crank-nicolson", dt=0.5)
    assert all(math.isfinite(v) for v in res.T)


def test_bad_dt_raises():
    with pytest.raises(ValueError, match="dt"):
        heat.simulate(11, 1.0, 1e-2, 1.0, 1.0, 0.0, dt=0.0)
    with pytest.raises(ValueError, match="dt"):
        heat.simulate(11, 1.0, 1e-2, 1.0, 1.0, 0.0, dt=float("inf"))


def test_maximum_principle_on_random_runs():
    random.seed(4)
    for _ in range(60):
        n = random.randint(3, 20)
        left = random.uniform(0, 100)
        right = random.uniform(0, 100)
        lo, hi = min(left, right), max(left, right)
        res = heat.simulate(
            n, 1.0, 1e-3, random.uniform(0, 120), left, right,
            init=lo, scheme=random.choice(heat.SCHEMES),
        )
        assert res.T[0] == left and res.T[-1] == right
        assert all(lo - 1e-9 <= v <= hi + 1e-9 for v in res.T), res.T


def test_boundaries_are_exactly_held():
    res = heat.simulate(21, 2.0, 5e-3, 100.0, 250.0, -10.0, scheme="crank-nicolson")
    assert res.T[0] == 250.0
    assert res.T[-1] == -10.0


def test_energy_never_grows_with_zero_boundaries():
    n = 31
    init = lambda s: math.sin(math.pi * s) + 0.5 * math.sin(3 * math.pi * s)
    prev = heat.energy(heat._initial_profile(n, init))
    for t in (0.05, 0.1, 0.25, 0.5, 1.0):
        res = heat.simulate(n, 1.0, 0.05, t, 0.0, 0.0, init=init, scheme="crank-nicolson")
        cur = heat.energy(res.T)
        assert cur <= prev + 1e-12
        prev = cur


def test_symmetry_of_the_profile():
    n = 21
    init = lambda s: 1.0 if 0.4 < s < 0.6 else 0.0
    res = heat.simulate(n, 1.0, 0.01, 0.3, 0.0, 0.0, init=init, scheme="crank-nicolson")
    for i in range(n):
        assert res.T[i] == pytest.approx(res.T[n - 1 - i], abs=1e-12)


def test_higher_mode_decays_faster():
    a1 = heat.analytic_sine(11, 1.0, 0.1, 0.2, mode=1)
    a3 = heat.analytic_sine(11, 1.0, 0.1, 0.2, mode=3)
    assert max(a3) < max(a1)


@pytest.mark.parametrize(
    "args",
    [
        (2, 1.0, 1.0, 1.0),
        (5, -1.0, 1.0, 1.0),
        (5, 1.0, 0.0, 1.0),
        (5, 1.0, 1.0, -1.0),
        (5, float("nan"), 1.0, 1.0),
    ],
)
def test_bad_parameters_raise(args):
    with pytest.raises(ValueError):
        heat.simulate(*args, 0.0, 0.0)


def test_bad_types_and_scheme_raise():
    with pytest.raises(TypeError):
        heat.simulate(5.5, 1.0, 1.0, 1.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="scheme"):
        heat.simulate(5, 1.0, 1.0, 1.0, 0.0, 0.0, scheme="backward-euler")


def test_max_abs_diff_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        heat.max_abs_diff([1, 2, 3], [1, 2])


def test_cli_prints_a_table(capsys):
    assert heat.main(["--n", "5", "--alpha", "1e-2", "--t-end", "10", "--left", "100", "--right", "0"]) == 0
    out = capsys.readouterr().out
    assert "scheme=crank-nicolson" in out
    assert out.count("\n") >= 7  # header + scheme line + 5 nodes
    assert "100.0000" in out
