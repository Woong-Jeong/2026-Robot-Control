"""Closed-loop assembly, stability certificates, margins and robustness sweeps.

Closed loop of a (possibly different) true plant with an exported LTI controller, exactly as the
session wires it:  v = [r, y + n, u_{k-1}, 0],  plant input = u + dist.
State: [X_true (n + d) | xc | u_{k-1}];  inputs [r, dist, n];  outputs [y, u].
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import matrix_balance, solve_discrete_lyapunov

from mec799.design.controllers import FullState, design_model
from mec799.design.plant import NominalPlant


def closed_loop(true: NominalPlant, lti):
    Aa, Ba, Ca = true.augmented()
    N = Aa.shape[0]
    Ac, Bc, Cc, Dc = (np.asarray(m, float) for m in lti)
    nc = Ac.shape[0]
    Cc = Cc.reshape(1, nc)
    Dc = Dc.reshape(1, 4)
    # v = Vx [X; xc; up] + Vw [r, dist, n]
    nt = N + nc + 1
    Vx = np.zeros((4, nt))
    Vx[1, :N] = Ca[0]
    Vx[2, N + nc] = 1.0
    Vw = np.zeros((4, 3))
    Vw[0, 0] = 1.0
    Vw[1, 2] = 1.0
    # u = Cu s + Du w
    Cu = Dc @ Vx
    Cu[0, N:N + nc] += Cc[0]
    Du = Dc @ Vw
    A = np.zeros((nt, nt))
    B = np.zeros((nt, 3))
    A[:N, :N] = Aa
    A[:N] += Ba @ Cu
    B[:N] = Ba @ Du
    B[:N, 1] += Ba[:, 0]
    A[N:N + nc] = Bc @ Vx
    A[N:N + nc, N:N + nc] += Ac
    B[N:N + nc] = Bc @ Vw
    A[N + nc] = Cu[0]
    B[N + nc] = Du[0]
    C = np.zeros((2, nt))
    C[0, :N] = Ca[0]
    C[1] = Cu[0]
    D = np.zeros((2, 3))
    D[1] = Du[0]
    return A, B, C, D


def closed_loop_full_state(plant: NominalPlant, K):
    """C1 benchmark on the nominal plant: Z = [X; q], u = -K Z_true (noise enters only the integrator)."""
    Az, Bz, Er, Cz = design_model(plant)
    K = np.asarray(K).reshape(1, -1)
    A = Az - Bz @ K
    B = np.zeros((Az.shape[0], 3))
    B[:, 0] = Er[:, 0]
    B[:, 1] = Bz[:, 0]
    B[-1, 2] = -plant.ts
    C = np.vstack([Cz, -K])
    D = np.zeros((2, 3))
    return A, B, C, D


def spectral_radius(A):
    return float(np.max(np.abs(np.linalg.eigvals(A))))


def lyapunov_certificate(A):
    """Solve Ab'P Ab - P = -I for the diagonally balanced Ab = T^-1 A T (same eigenvalues, better
    conditioned). Returns (min eig P, max eig P, relative residual); P > 0 certifies Schur stability
    and V(x) = (T^-1 x)' P (T^-1 x) is a Lyapunov function of the original closed loop."""
    if spectral_radius(A) >= 1.0:
        return float("nan"), float("nan"), float("nan")
    Ab, T = matrix_balance(A, permute=False)
    P = solve_discrete_lyapunov(Ab.T, np.eye(A.shape[0]))
    P = 0.5 * (P + P.T)
    res = np.max(np.abs(Ab.T @ P @ Ab - P + np.eye(A.shape[0]))) / np.max(np.abs(P))
    ev = np.linalg.eigvalsh(P)
    return float(ev.min()), float(ev.max()), float(res)


def lyapunov_min_eig(A):
    return lyapunov_certificate(A)[0]


def freq(A, B, C, D, f, ts, i_in, i_out):
    z = np.exp(2j * np.pi * np.asarray(f) * ts)
    n = A.shape[0]
    I = np.eye(n)
    out = np.empty(len(z), complex)
    for k, zk in enumerate(z):
        out[k] = C[i_out] @ np.linalg.solve(zk * I - A, B[:, i_in]) + D[i_out, i_in]
    return out


def lti_freq(lti, f, ts, col):
    Ac, Bc, Cc, Dc = (np.asarray(m, float) for m in lti)
    z = np.exp(2j * np.pi * np.asarray(f) * ts)
    I = np.eye(Ac.shape[0])
    return np.array([Cc @ np.linalg.solve(zk * I - Ac, Bc[:, col]) + Dc[col] for zk in z])


def loop_gain(true: NominalPlant, lti, f):
    """L(e^{jw}) broken at the plant input: u = Ky y + Ka z^-1 u  ->  L = -P Ky / (1 - z^-1 Ka)."""
    z = np.exp(2j * np.pi * np.asarray(f) * true.ts)
    Aa, Ba, Ca = true.augmented()
    I = np.eye(Aa.shape[0])
    Pz = np.array([(Ca @ np.linalg.solve(zk * I - Aa, Ba))[0, 0] for zk in z])
    Ky = lti_freq(lti, f, true.ts, 1)
    Ka = lti_freq(lti, f, true.ts, 2)
    return -Pz * Ky / (1.0 - Ka / z)


def loop_gain_full_state(plant: NominalPlant, K, f):
    Az, Bz, _, _ = design_model(plant)
    z = np.exp(2j * np.pi * np.asarray(f) * plant.ts)
    I = np.eye(Az.shape[0])
    K = np.asarray(K).reshape(1, -1)
    return np.array([(K @ np.linalg.solve(zk * I - Az, Bz))[0, 0] for zk in z])


def margins(L, f):
    """Gain margin [dB], phase margin [deg], delay margin [s], crossover [Hz], vector margin min|1+L|."""
    mag = np.abs(L)
    ph = np.unwrap(np.angle(L))
    out = {"vector_margin": float(np.min(np.abs(1 + L)))}
    ic = np.where((mag[:-1] >= 1) & (mag[1:] < 1))[0]
    if len(ic):
        i = ic[0]
        t = (0 - np.log(mag[i])) / (np.log(mag[i + 1]) - np.log(mag[i]))
        fc = f[i] + t * (f[i + 1] - f[i])
        phc = ph[i] + t * (ph[i + 1] - ph[i])
        pm = np.degrees(np.angle(np.exp(1j * (phc - np.pi))))   # wrapped to (-180, 180]
        out.update(f_c=float(fc), pm_deg=float(pm), delay_margin_s=float(np.radians(pm) / (2 * np.pi * fc)))
    else:
        out.update(f_c=float("nan"), pm_deg=float("nan"), delay_margin_s=float("nan"))
    # phase crossings of -180 (mod 360)
    k = np.floor((ph + np.pi) / (2 * np.pi))
    ix = np.where(np.diff(k) != 0)[0]
    gms = [1.0 / mag[i] for i in ix]
    out["gm_db"] = float(20 * np.log10(min(gms))) if gms else float("inf")
    return out


def sweep_gain_delay(design_plant: NominalPlant, lti, k_scales, d_offsets, true_factory=None):
    """Spectral radius map over plant gain scale x delay offset (true plant = nominal with K, d changed)."""
    rho = np.zeros((len(k_scales), len(d_offsets)))
    for i, ks in enumerate(k_scales):
        for j, dd in enumerate(d_offsets):
            tp = true_factory(ks, dd) if true_factory else NominalPlant(design_plant.num * ks, design_plant.den,
                                                                         max(1, design_plant.d + dd), design_plant.ts)
            rho[i, j] = spectral_radius(closed_loop(tp, lti)[0])
    return rho


def step_response(A, B, C, D, i_in, n_steps, amp=1.0):
    x = np.zeros(A.shape[0])
    ys = np.zeros((n_steps, C.shape[0]))
    for k in range(n_steps):
        ys[k] = C @ x + D[:, i_in] * amp
        x = A @ x + B[:, i_in] * amp
    return ys


def step_metrics(t, y, r_final, y0=0.0, t0=0.0, band=0.05):
    """overshoot [%], rise 10-90 [s], settling to +-band of the step [s] (all relative to the step at t0)."""
    m = t >= t0
    tt, yy = t[m] - t0, y[m]
    span = r_final - y0
    if abs(span) < 1e-12:
        return {}
    yn = (yy - y0) / span
    os_ = max(0.0, float(np.max(yn) - 1.0) * 100)
    try:
        r10 = tt[np.argmax(yn >= 0.1)]
        r90 = tt[np.argmax(yn >= 0.9)]
        rise = float(r90 - r10) if np.any(yn >= 0.9) else float("nan")
    except ValueError:
        rise = float("nan")
    out_band = np.where(np.abs(yn - 1.0) > band)[0]
    ts_ = float(tt[out_band[-1] + 1]) if len(out_band) and out_band[-1] + 1 < len(tt) else (0.0 if not len(out_band)
                                                                                         else float("nan"))
    return {"overshoot_pct": os_, "rise_s": rise, "settling_s": ts_}


def is_full_state(c):
    return isinstance(c, FullState)
