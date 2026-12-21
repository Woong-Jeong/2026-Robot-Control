"""Parametric models with input delay.

Discrete:   ARX  A(q) y = B(q) q^-d u + e      (linear least squares)
            OE   y = B(q)/F(q) q^-d u + e      (prediction error, initialised from ARX)
Continuous: G(s) e^{-s tau} with stable denominator factors, fitted on the time-domain
            simulation error of its ZOH discretisation (tau = d * ts on the sample grid).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import BadCoefficients, cont2discrete, lfilter, ss2tf, tf2ss


def delayed(u, d):
    return np.concatenate([np.zeros(d), u[:-d]]) if d > 0 else u.copy()


def zoh_tf(num, den, ts):
    """ZOH discretisation through a state-space realisation; returns (b, a) in q^-1.

    For a strictly proper G(s) the leading coefficient of b is exactly zero; ss2tf leaves a
    round-off residue there (scipy's BadCoefficients warning), which is removed explicitly.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", BadCoefficients)
        A, B, C, D = tf2ss(num, den)
        Ad, Bd, Cd, Dd, _ = cont2discrete((A, B, C, D), ts, method="zoh")
        b, a = ss2tf(Ad, Bd, Cd, Dd)
    b = np.atleast_1d(np.squeeze(b)).astype(float)
    if len(np.atleast_1d(num)) < len(den) and abs(b[0]) < 1e-9 * np.max(np.abs(b)):
        b[0] = 0.0
    return b, np.asarray(a, float)


# ------------------------------------------------------------------ metrics
def fit_percent(y, yhat):
    return 100.0 * (1.0 - np.linalg.norm(y - yhat) / np.linalg.norm(y - y.mean()))


def vaf(y, yhat):
    return 100.0 * (1.0 - np.var(y - yhat) / np.var(y))


def aic(e, p):
    n = len(e)
    return n * np.log(np.mean(e ** 2)) + 2 * p


def fpe(e, p):
    n = len(e)
    return np.mean(e ** 2) * (1 + p / n) / (1 - p / n)


def xcorr_norm(a, b, max_lag):
    a = a - a.mean()
    b = b - b.mean()
    n = len(a)
    den = np.sqrt(np.sum(a * a) * np.sum(b * b))
    lags = np.arange(-max_lag, max_lag + 1)
    r = np.array([np.sum(a[max(0, -k):n - max(0, k)] * b[max(0, k):n - max(0, -k)]) for k in lags]) / den
    return lags, r


def block_mean(x, block):
    n = len(x) // block * block
    return x[:n].reshape(-1, block).mean(axis=1)


def residual_tests(e, u, max_lag=50, block=1):
    """Whiteness of e and independence from u; 99 % band +-2.58/sqrt(N).

    block > 1 averages u and e over the PRBS clock period first: the held PRBS is then white, so the
    cross-correlation test is not biased by the colour of the input (a plain AR prewhitening filter is
    ill-conditioned here because a held PRBS has spectral nulls at multiples of the clock frequency).
    """
    if block > 1:
        e, u = block_mean(e, block), block_mean(u, block)
    n = len(e)
    band = 2.58 / np.sqrt(n)
    lags, ree = xcorr_norm(e, e, max_lag)
    _, reu = xcorr_norm(u, e, max_lag)
    m = lags != 0
    return dict(band=band, lags=lags, ree=ree, reu=reu,
                ree_out=float(np.mean(np.abs(ree[m]) > band)), reu_out=float(np.mean(np.abs(reu) > band)))


# ------------------------------------------------------------------ discrete ARX / OE
@dataclass
class DiscreteModel:
    kind: str
    b: np.ndarray   # numerator in q^-1 (b0 + b1 q^-1 + ...)
    a: np.ndarray   # denominator in q^-1 (1 + a1 q^-1 + ...)
    d: int
    ts: float

    def simulate(self, u):
        return lfilter(self.b, self.a, delayed(u, self.d))

    @property
    def n_params(self):
        return len(self.b) + len(self.a) - 1


def arx(u, y, na, nb, d, ts) -> DiscreteModel:
    ud = delayed(u, d)
    n0 = max(na, nb)
    rows = []
    for k in range(n0, len(y)):
        rows.append(np.concatenate([-y[k - na:k][::-1], ud[k - nb + 1:k + 1][::-1]]))
    Phi = np.array(rows)
    theta, *_ = np.linalg.lstsq(Phi, y[n0:], rcond=None)
    return DiscreteModel("arx", theta[na:], np.concatenate([[1.0], theta[:na]]), d, ts)


def oe(u, y, nf, nb, d, ts, init: DiscreteModel | None = None) -> DiscreteModel:
    init = init or arx(u, y, nf, nb, d, ts)
    x0 = np.concatenate([init.b[:nb], init.a[1:nf + 1]])
    ud = delayed(u, d)

    def res(th):
        a = np.concatenate([[1.0], th[nb:]])
        if np.any(np.abs(np.roots(a)) >= 0.9999):
            return np.full(len(y), 1e3 * np.std(y))
        return lfilter(th[:nb], a, ud) - y

    sol = least_squares(res, x0, method="lm", max_nfev=4000)
    return DiscreteModel("oe", sol.x[:nb], np.concatenate([[1.0], sol.x[nb:]]), d, ts)


# ------------------------------------------------------------------ continuous-time model with delay
@dataclass
class CtModel:
    """G(s) = K * N(s) / D(s) * exp(-s*tau), N(0) = D(0) = 1 normalised.

    structure: 'p1' (s/p+1), 'p2' (s^2/w^2 + 2 z s/w + 1), 'p2z1' (p2 with zero), 'p3z1',
               'p2z1r' (p2z1 times relaxation lead-lag (s/zr+1)/(s/pr+1)).
    """
    structure: str
    params: dict
    d: int
    ts: float
    extra: dict = field(default_factory=dict)

    @property
    def tau(self):
        return self.d * self.ts

    def tf(self):
        """(num, den) in descending powers of s, without the delay."""
        p = self.params
        num = np.array([1.0])
        den = np.array([1.0])
        if "p" in p:
            den = np.polymul(den, [1.0 / p["p"], 1.0])
        if "w" in p:
            den = np.polymul(den, [1.0 / p["w"] ** 2, 2.0 * p["zeta"] / p["w"], 1.0])
        if "p3" in p:
            den = np.polymul(den, [1.0 / p["p3"], 1.0])
        if "z" in p:
            num = np.polymul(num, [1.0 / p["z"], 1.0])
        if "zr" in p:
            num = np.polymul(num, [1.0 / p["zr"], 1.0])
            den = np.polymul(den, [1.0 / p["pr"], 1.0])
        return p["K"] * num, den

    def discrete(self):
        num, den = self.tf()
        return zoh_tf(num, den, self.ts)

    def simulate(self, u):
        b, a = self.discrete()
        return lfilter(b, a, delayed(u, self.d))

    def freqresp(self, f):
        num, den = self.tf()
        s = 2j * np.pi * np.asarray(f)
        return np.polyval(num, s) / np.polyval(den, s) * np.exp(-s * self.tau)

    @property
    def n_params(self):
        return len(self.params)

    def describe(self):
        p = self.params
        parts = [f"K={p['K']:.6g}"]
        if "w" in p:
            parts.append(f"wn={p['w']:.4g} rad/s ({p['w'] / 2 / np.pi:.3g} Hz), zeta={p['zeta']:.3g}")
        if "p" in p:
            parts.append(f"pole={p['p']:.4g} rad/s")
        if "p3" in p:
            parts.append(f"p3={p['p3']:.4g} rad/s")
        if "z" in p:
            parts.append(f"zero={p['z']:.4g} rad/s")
        if "zr" in p:
            parts.append(f"relax zero/pole={p['zr']:.3g}/{p['pr']:.3g} rad/s")
        parts.append(f"tau={self.tau * 1e3:.1f} ms")
        return f"{self.structure}: " + ", ".join(parts)


_STRUCT = {
    "p1": ["K", "p"],
    "p2": ["K", "w", "zeta"],
    "p2z1": ["K", "w", "zeta", "z"],
    "p3z1": ["K", "w", "zeta", "z", "p3"],
    "p2z1r": ["K", "w", "zeta", "z", "zr", "pr"],
}


def fit_ct(u, y, ts, structure, d, x0: dict | None = None) -> CtModel:
    """u, y: arrays, or lists of arrays (several segments fitted jointly, each simulated from rest)."""
    us = [np.asarray(v, float) for v in (u if isinstance(u, (list, tuple)) else [u])]
    ys = [np.asarray(v, float) for v in (y if isinstance(y, (list, tuple)) else [y])]
    names = _STRUCT[structure]
    K0 = float(sum(np.dot(a, b) for a, b in zip(us, ys)) / sum(np.dot(a, a) for a in us))
    default = {"K": K0, "p": 30.0, "w": 60.0, "zeta": 0.7, "z": 200.0, "p3": 150.0, "zr": 0.5, "pr": 0.7}
    init = {**default, **(x0 or {})}
    # positive parameters are fitted in log space; K keeps its sign
    x = np.array([init["K"] if n == "K" else np.log(init[n]) for n in names])
    uds = [delayed(v, d) for v in us]

    def model(th):
        p = {n: (th[i] if n == "K" else float(np.exp(th[i]))) for i, n in enumerate(names)}
        return CtModel(structure, p, d, ts)

    n_res = sum(len(yy) for yy in ys)
    big = 1e3 * max(1.0, max(float(np.max(np.abs(yy))) for yy in ys))

    def res(th):
        # a trial step of the optimizer can overflow exp() or make the discrete model non-finite / unstable:
        # answer with a large finite residual so that least_squares steps back instead of raising
        try:
            with np.errstate(over="ignore", invalid="ignore"):
                b, a = model(th).discrete()
                r = np.concatenate([lfilter(b, a, ud) - yy for ud, yy in zip(uds, ys)])
        except (np.linalg.LinAlgError, ValueError, FloatingPointError, ZeroDivisionError):
            return np.full(n_res, big)
        return r if np.all(np.isfinite(r)) else np.full(n_res, big)

    sol = least_squares(res, x, method="trf", x_scale="jac", max_nfev=3000)
    m = model(sol.x)
    m.extra["cost"] = float(np.mean(sol.fun ** 2))
    return m


def delay_scan(u, y, ts, d_grid, structure="p2", x0=None):
    """Fit the CT model for every candidate delay; return (best model, table)."""
    table = []
    best = None
    for d in d_grid:
        m = fit_ct(u, y, ts, structure, int(d), x0)
        table.append((int(d), m.extra["cost"]))
        if best is None or m.extra["cost"] < best.extra["cost"]:
            best = m
    return best, np.array(table)
