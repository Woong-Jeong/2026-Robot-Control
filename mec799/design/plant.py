"""Nominal plant: identified G(s) e^{-s tau} -> discrete (ZOH, Ts) physical part + integer input delay d.

    x[k+1] = A x[k] + B u[k-d],   y[k] = C x[k]

Delay-augmented realisation (for analysis, LQR/KF cross-checks and closed-loop checks):
    X = [x; u[k-d]; ...; u[k-1]]   (n + d states), input u[k].
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm, solve_discrete_lyapunov
from scipy.signal import cont2discrete, tf2ss


@dataclass
class NominalPlant:
    num: np.ndarray   # G(s) numerator (descending powers), N/m
    den: np.ndarray
    d: int
    ts: float

    @classmethod
    def from_params(cls, K, wn, zeta, tau, ts=0.002, zero=None):
        num = np.array([K]) if zero is None else K * np.array([1.0 / zero, 1.0])
        den = np.array([1.0 / wn ** 2, 2 * zeta / wn, 1.0])
        return cls(num, den, int(round(tau / ts)), ts)

    @classmethod
    def from_ct_model(cls, m):
        num, den = m.tf()
        return cls(np.asarray(num, float), np.asarray(den, float), m.d, m.ts)

    @property
    def w0(self):
        """Characteristic frequency (geometric mean of the pole magnitudes) used to scale the states."""
        return float(abs(self.den[-1] / self.den[0]) ** (1.0 / self.n))

    def ss_c(self):
        """Continuous realisation in scaled observability coordinates x = [y, y'/w0, y''/w0^2, ...]
        (states in newtons, C = [1, 0, ..]), which keeps observer/Kalman gains and Lyapunov
        matrices well conditioned; obtained from the controllable canonical form by T = S O_c."""
        A, B, C, D = tf2ss(self.num, self.den)
        n = A.shape[0]
        O = np.vstack([C @ np.linalg.matrix_power(A, i) for i in range(n)])
        T = np.diag(self.w0 ** -np.arange(n)) @ O
        Ti = np.linalg.inv(T)
        return T @ A @ Ti, T @ B, C @ Ti, D

    def ss_d(self):
        A, B, C, D = self.ss_c()
        Ad, Bd, Cd, Dd, _ = cont2discrete((A, B, C, D), self.ts, method="zoh")
        if np.max(np.abs(Dd)) > 1e-12:
            raise ValueError("expected a strictly proper plant")
        return Ad, Bd, Cd

    @property
    def n(self):
        return len(self.den) - 1

    @property
    def dc_gain(self):
        return float(self.num[-1] / self.den[-1])

    def augmented(self):
        """Delay-augmented discrete model (Aa, Ba, Ca), state [x; u_{k-d} .. u_{k-1}]."""
        A, B, C = self.ss_d()
        n, d = self.n, self.d
        N = n + d
        Aa = np.zeros((N, N))
        Ba = np.zeros((N, 1))
        Ca = np.zeros((1, N))
        Aa[:n, :n] = A
        Ca[0, :n] = C[0]
        if d == 0:
            Ba[:n] = B
            return Aa, Ba, Ca
        Aa[:n, n] = B[:, 0]               # x+ = A x + B u_{k-d}
        for i in range(d - 1):            # shift register
            Aa[n + i, n + i + 1] = 1.0
        Ba[N - 1, 0] = 1.0                # newest element <- u_k
        return Aa, Ba, Ca

    def freqresp(self, f):
        s = 2j * np.pi * np.asarray(f)
        return np.polyval(self.num, s) / np.polyval(self.den, s) * np.exp(-s * self.d * self.ts)


def ctrb(A, B):
    n = A.shape[0]
    cols = [B]
    for _ in range(n - 1):
        cols.append(A @ cols[-1])
    return np.hstack(cols)


def obsv(A, C):
    return ctrb(A.T, C.T).T


def gramians(A, B, C):
    """Discrete infinite-horizon Gramians (A Schur stable)."""
    Wc = solve_discrete_lyapunov(A, B @ B.T)
    Wo = solve_discrete_lyapunov(A.T, C.T @ C)
    return Wc, Wo


def lyapunov_certificate(A, Q=None):
    """Solve A^T P A - P = -Q; stable iff P > 0."""
    Q = np.eye(A.shape[0]) if Q is None else Q
    P = solve_discrete_lyapunov(A.T, Q)
    eig = np.linalg.eigvalsh(0.5 * (P + P.T))
    return P, eig


def analysis(plant: NominalPlant) -> dict:
    A, B, C = plant.ss_d()
    Aa, Ba, Ca = plant.augmented()
    Ac, Bc, Cc, _ = plant.ss_c()
    out = {}
    out["poles_s"] = np.roots(plant.den)
    out["zeros_s"] = np.roots(plant.num) if len(plant.num) > 1 else np.array([])
    out["poles_z"] = np.linalg.eigvals(A)
    out["poles_aug"] = np.linalg.eigvals(Aa)
    Mc, Mo = ctrb(A, B), obsv(A, C)
    out["rank_ctrb"], out["rank_obsv"] = np.linalg.matrix_rank(Mc), np.linalg.matrix_rank(Mo)
    out["cond_ctrb"], out["cond_obsv"] = np.linalg.cond(Mc), np.linalg.cond(Mo)
    Mca, Moa = ctrb(Aa, Ba), obsv(Aa, Ca)
    out["rank_ctrb_aug"], out["rank_obsv_aug"] = np.linalg.matrix_rank(Mca), np.linalg.matrix_rank(Moa)
    Wc, Wo = gramians(A, B, C)
    out["hsv"] = np.sqrt(np.abs(np.linalg.eigvals(Wc @ Wo)))
    out["gram_ctrb_eig"], out["gram_obsv_eig"] = np.linalg.eigvalsh(Wc), np.linalg.eigvalsh(Wo)
    P, peig = lyapunov_certificate(A)
    out["lyap_P_eig"] = peig
    Pa, paeig = lyapunov_certificate(Aa)
    out["lyap_P_aug_eig_min"] = float(paeig.min())
    # continuous Lyapunov check A^T P + P A = -I
    from scipy.linalg import solve_continuous_lyapunov
    Pc = solve_continuous_lyapunov(Ac.T, -np.eye(Ac.shape[0]))
    out["lyap_Pc_eig"] = np.linalg.eigvalsh(0.5 * (Pc + Pc.T))
    out["zoh_check"] = float(np.max(np.abs(A - expm(Ac * plant.ts))))
    return out
