"""Numbers for stateful-nets session 3 (module m04: LRU and RG-LRU), page stateful-nets-s3.html.

    .venv/Scripts/python.exe -I m04_lru_numbers.py

Every number on the page and in the key is computed and asserted here, and written to m04_lru_verified.json.
Closed forms first (stdlib), then one simulation (numpy + scipy.signal.lfilter, single thread, a few seconds)
that measures the state's scale for three kinds of input. The page's unit:

    h_t = a h_(t-1) + b u_t            (linear, one unit of a diagonal recurrence)
    LRU normalisation  b = gamma(a) := sqrt(1 - a^2)
    RG-LRU             a_t = a^(c r_t), input weight sqrt(1 - a_t^2)
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

HERE = Path(__file__).resolve().parent
OUT = HERE / "m04_lru_verified.json"

A_SHORT, A_LONG, A_VERY = 0.9, 0.99, 0.999
RHO = 0.95          # autocorrelation of the persistent test input
AC = 0.9            # a^c, the keep fraction of the RG-LRU with the gate fully open (r = 1)


def gamma(a: float) -> float:
    """LRU input weight: sqrt(1 - a^2)."""
    return math.sqrt(1.0 - a * a)


def var_white(a: float, b: float) -> float:
    """Stationary variance of h_t = a h + b u for white u with variance 1: b^2 / (1 - a^2)."""
    return b * b / (1.0 - a * a)


def level_const(a: float, b: float, m: float = 1.0) -> float:
    """Fixed point of h = a h + b m."""
    return b * m / (1.0 - a)


def var_ar1(a: float, b: float, rho: float) -> float:
    """Stationary variance for an AR(1) input with unit variance and autocorrelation rho:
    b^2 / (1 - a^2) * (1 + a rho) / (1 - a rho)."""
    return b * b / (1.0 - a * a) * (1.0 + a * rho) / (1.0 - a * rho)


def half_life(a: float) -> float:
    return math.log(0.5) / math.log(a)


def gate_keep(ac: float, r: float) -> float:
    """RG-LRU keep fraction a_t = (a^c)^r for gate value r in [0, 1]."""
    return ac ** r


def norm2_2x2(m: list[list[float]]) -> float:
    """Largest singular value of a real 2x2 matrix."""
    (p, q), (r, s) = m
    t = p * p + q * q + r * r + s * s
    d = p * s - q * r
    return math.sqrt((t + math.sqrt(max(t * t - 4 * d * d, 0.0))) / 2.0)


def matpow(m: list[list[float]], k: int) -> list[list[float]]:
    out = [[1.0, 0.0], [0.0, 1.0]]
    for _ in range(k):
        out = [[sum(out[i][x] * m[x][j] for x in range(2)) for j in range(2)] for i in range(2)]
    return out


def closed_forms() -> dict:
    res: dict = {}

    # Part 1: last session's counterexample against a diagonal matrix with the same eigenvalues
    w = [[0.9, 100.0], [0.0, 0.9]]
    res["norm_W5"] = norm2_2x2(matpow(w, 5))
    res["norm_diag5"] = 0.9 ** 5
    assert round(res["norm_W5"]) == 328
    assert abs(res["norm_diag5"] - 0.59049) < 1e-9

    # weights on an input k steps back
    res["a^40"] = {str(a): a ** 40 for a in (A_SHORT, A_LONG)}
    assert abs(A_SHORT ** 40 - 0.0148) < 5e-5 and abs(A_LONG ** 40 - 0.669) < 5e-4
    res["half_life"] = {str(a): half_life(a) for a in (A_SHORT, A_LONG, A_VERY)}
    assert abs(half_life(A_SHORT) - 6.58) < 0.005 and abs(half_life(A_LONG) - 68.97) < 0.005

    # Part 2: variance without normalisation (b = 1), white input
    res["var_b1"] = {str(a): var_white(a, 1.0) for a in (A_SHORT, A_LONG, A_VERY)}
    res["std_b1"] = {str(a): math.sqrt(var_white(a, 1.0)) for a in (A_SHORT, A_LONG, A_VERY)}
    assert abs(var_white(A_SHORT, 1.0) - 5.263) < 5e-4
    assert abs(var_white(A_LONG, 1.0) - 50.25) < 5e-3
    assert abs(var_white(A_VERY, 1.0) - 500.25) < 5e-3
    assert abs(math.sqrt(var_white(A_SHORT, 1.0)) - 2.294) < 5e-4
    assert abs(math.sqrt(var_white(A_LONG, 1.0)) - 7.089) < 5e-4
    assert abs(math.sqrt(var_white(A_VERY, 1.0)) - 22.366) < 5e-4

    # the LRU input weight and the variance it gives
    res["gamma"] = {str(a): gamma(a) for a in (A_SHORT, A_LONG, A_VERY)}
    assert abs(gamma(A_SHORT) - 0.4359) < 5e-5 and abs(gamma(A_LONG) - 0.1411) < 5e-5 and abs(gamma(A_VERY) - 0.0447) < 5e-5
    for a in (A_SHORT, A_LONG, A_VERY):
        assert abs(var_white(a, gamma(a)) - 1.0) < 1e-12

    # figure 1: weight gamma a^k on the input k steps back; where the two curves cross; values at k = 40
    cross = math.log(gamma(A_LONG) / gamma(A_SHORT)) / math.log(A_SHORT / A_LONG)
    res["weights_cross_k"] = cross
    res["weight_k40"] = {str(a): gamma(a) * a ** 40 for a in (A_SHORT, A_LONG)}
    assert abs(cross - 11.84) < 0.005
    assert abs(gamma(A_SHORT) * A_SHORT ** 40 - 0.0064) < 5e-5
    assert abs(gamma(A_LONG) * A_LONG ** 40 - 0.0944) < 5e-5

    # A3: a 20-day moving average of white returns is correlated in time (lag-1 autocorrelation 19/20)
    res["ma20_lag1_autocorr"] = 19 / 20

    # Part 3: the gate. a_t = (a^c)^r with a^c = 0.9
    res["gate_keep"] = {str(r): gate_keep(AC, r) for r in (0.0, 0.1, 0.5, 1.0)}
    res["gate_intake"] = {str(r): gamma(gate_keep(AC, r)) for r in (0.0, 0.1, 0.5, 1.0)}
    assert gate_keep(AC, 0.0) == 1.0 and gamma(gate_keep(AC, 0.0)) == 0.0
    assert abs(gate_keep(AC, 0.5) - 0.9487) < 5e-5 and abs(gamma(gate_keep(AC, 0.5)) - 0.3162) < 5e-5
    assert abs(gate_keep(AC, 0.1) - 0.9895) < 5e-5 and abs(gamma(gate_keep(AC, 0.1)) - 0.1444) < 5e-5
    assert abs(gamma(AC) - 0.4359) < 5e-5
    # Griffin initialises a^c between 0.9 and 0.999 with c = 8: a itself
    res["a_from_ac"] = {str(x): x ** (1 / 8) for x in (0.9, 0.999)}
    assert abs(0.9 ** (1 / 8) - 0.9869) < 5e-5 and abs(0.999 ** (1 / 8) - 0.99987) < 5e-6

    # A4: 40 steps, keep at least 90% of h_0 with a^c = 0.9: (a^c)^(sum r) >= 0.9  <=>  sum r <= 1
    assert AC ** 1.0 >= 0.9 and AC ** 1.01 < 0.9
    res["A4_all_open"] = AC ** 40                 # gate open on all 40 steps
    res["A4_five_open"] = AC ** 5                 # gate open on 5 steps, closed on 35
    assert abs(AC ** 40 - 0.0148) < 5e-5 and abs(AC ** 5 - 0.590) < 5e-4

    # X1: constant input m, constant gate r: level m sqrt((1 + a_t)/(1 - a_t))
    def gain(a: float) -> float:
        return math.sqrt((1.0 + a) / (1.0 - a))

    for a in (A_SHORT, A_LONG, A_VERY, gate_keep(AC, 0.5), gate_keep(AC, 0.1)):
        assert abs(level_const(a, gamma(a)) - gain(a)) < 1e-9
    res["X1_gain_by_r"] = {str(r): gain(gate_keep(AC, r)) for r in (1.0, 0.5, 0.1, 0.01)}
    assert abs(gain(gate_keep(AC, 1.0)) - 4.36) < 0.005
    assert abs(gain(gate_keep(AC, 0.5)) - 6.16) < 0.005
    assert abs(gain(gate_keep(AC, 0.1)) - 13.78) < 0.005
    assert abs(gain(gate_keep(AC, 0.01)) - 43.57) < 0.005
    # time constant 1 / (1 - a_t) at r = 0.1
    res["X1_time_constant_r0.1"] = 1.0 / (1.0 - gate_keep(AC, 0.1))
    assert abs(res["X1_time_constant_r0.1"] - 95.4) < 0.05
    # forgetting 1 - a_t against intake sqrt(1 - a_t^2) at r = 1 and r = 0.1
    res["X1_forget_intake"] = {str(r): [1 - gate_keep(AC, r), gamma(gate_keep(AC, r))] for r in (1.0, 0.1)}
    assert abs((1 - gate_keep(AC, 0.1)) - 0.0105) < 5e-5

    # closing box: gains by kind of input, closed form
    res["closing_const_gain"] = {str(a): gain(a) for a in (A_SHORT, A_LONG, A_VERY)}
    assert abs(gain(A_SHORT) - 4.36) < 0.005 and abs(gain(A_LONG) - 14.11) < 0.005 and abs(gain(A_VERY) - 44.71) < 0.005
    res["closing_ar1_std"] = {str(a): math.sqrt(var_ar1(a, gamma(a), RHO)) for a in (A_SHORT, A_LONG, A_VERY)}
    assert abs(math.sqrt(var_ar1(A_SHORT, gamma(A_SHORT), RHO)) - 3.58) < 0.005
    assert abs(math.sqrt(var_ar1(A_LONG, gamma(A_LONG), RHO)) - 5.71) < 0.005
    assert abs(math.sqrt(var_ar1(A_VERY, gamma(A_VERY), RHO)) - 6.185) < 0.005
    # the running average with b = 1 - a: level of a constant is m; white-noise variance (1 - a)/(1 + a)
    res["ewma_white_var"] = {str(a): var_white(a, 1 - a) for a in (A_SHORT, A_LONG)}
    for a in (A_SHORT, A_LONG):
        assert abs(level_const(a, 1 - a) - 1.0) < 1e-12
        assert abs(var_white(a, 1 - a) - (1 - a) / (1 + a)) < 1e-12
        # the two normalisations differ by the constant factor sqrt((1 + a)/(1 - a)) on every input
        assert abs(gamma(a) / (1 - a) - gain(a)) < 1e-9
    assert abs(var_white(A_LONG, 1 - A_LONG) - 0.00503) < 5e-6
    # Orvieto et al., Proposition 3.3 covers a constant input for complex keep fractions with uniform phase:
    # the squared gain of a constant, |1/(1 - lam)|^2 with lam = r exp(i theta), averaged over theta, is
    # 1/(1 - r^2), the white-noise value. A real positive keep fraction is theta = 0, the largest value.
    res["const_gain_sq_phase_avg"] = {}
    for a in (A_SHORT, A_LONG):
        n = 200_000
        avg = sum(1.0 / (1 - 2 * a * math.cos(2 * math.pi * (i + 0.5) / n) + a * a) for i in range(n)) / n
        res["const_gain_sq_phase_avg"][str(a)] = avg
        assert abs(avg - 1 / (1 - a * a)) / avg < 1e-6, (a, avg)
        assert abs(1.0 / (1 - a) ** 2 - gain(a) ** 2 / (1 - a * a)) < 1e-6
    return res


def simulate() -> dict:
    """Measured scale of the normalised unit h_t = a h + sqrt(1 - a^2) u_t for three inputs."""
    import numpy as np
    from scipy.signal import lfilter

    rng = np.random.default_rng(20261212)
    n, burn = 4_000_000, 200_000
    e = rng.standard_normal(n)
    white = e
    ar1 = lfilter([math.sqrt(1 - RHO * RHO)], [1.0, -RHO], rng.standard_normal(n))
    const = np.ones(n)
    out: dict = {"n": n, "burn": burn, "rho": RHO, "seed": 20261212}
    for a in (A_SHORT, A_LONG, A_VERY):
        g = gamma(a)
        row = {}
        for name, u in (("white", white), ("ar1", ar1), ("const", const)):
            h = lfilter([g], [1.0, -a], u)[burn:]
            row[name] = float(h[-1]) if name == "const" else float(h.std())
        out[str(a)] = row
        assert abs(row["white"] - 1.0) < 0.03, row
        assert abs(row["ar1"] - math.sqrt(var_ar1(a, g, RHO))) / math.sqrt(var_ar1(a, g, RHO)) < 0.04, row
        assert abs(row["const"] - level_const(a, g)) < 1e-6, row
    out["input_std"] = {"white": float(white.std()), "ar1": float(ar1.std())}
    return out


def main() -> None:
    res = closed_forms()
    res["simulation"] = simulate()
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    for k, v in res.items():
        print(k, "=", v)
    print("all assertions hold; written", OUT)


if __name__ == "__main__":
    main()
