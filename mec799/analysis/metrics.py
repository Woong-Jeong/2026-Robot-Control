"""Control-phase metrics, identical for robot logs (force_lab_node CSV) and simulated runs."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import welch

from mec799 import core

_trapz = getattr(np, "trapezoid", None) or np.trapz  # numpy < 2 in the ROS image


def control_segment(df: pd.DataFrame) -> pd.DataFrame:
    s = df[df["phase"] == core.CONTROL].copy()
    if s.empty:
        raise ValueError("no CONTROL phase")
    s["tc"] = s["t"] - s["t"].iloc[0]
    return s


def _steps(r, min_jump=0.5):
    idx = np.where(np.abs(np.diff(r)) > min_jump)[0] + 1
    return idx


def step_metrics(t, r, f, i0, i1, band=0.05, ss_s=1.0):
    r0, r1 = r[i0 - 1], r[i0]
    span = r1 - r0
    tt, yy = t[i0:i1] - t[i0], f[i0:i1]
    yn = (yy - r0) / span
    out = {"from": float(r0), "to": float(r1), "overshoot_pct": max(0.0, float(np.max(yn) - 1) * 100)}
    hit90 = np.where(yn >= 0.9)[0]
    hit10 = np.where(yn >= 0.1)[0]
    out["rise_s"] = float(tt[hit90[0]] - tt[hit10[0]]) if len(hit90) and len(hit10) else float("nan")
    outside = np.where(np.abs(yn - 1) > band)[0]
    out["settling_s"] = float(tt[outside[-1] + 1]) if len(outside) and outside[-1] + 1 < len(tt) else (
        0.0 if not len(outside) else float("nan"))
    m = tt >= tt[-1] - ss_s
    out["ss_error"] = float(np.mean(r1 - yy[m]))
    return out


def lockin(t, x, f_hz):
    """Amplitude of the f_hz component of x (least squares on sin/cos)."""
    w = 2 * np.pi * f_hz
    Phi = np.column_stack([np.sin(w * t), np.cos(w * t), np.ones_like(t)])
    c, *_ = np.linalg.lstsq(Phi, x, rcond=None)
    return float(np.hypot(c[0], c[1]))


def control_metrics(df: pd.DataFrame, cfg_kv: dict | None = None, settle_skip_s=0.0) -> dict:
    s = control_segment(df)
    ts = float(np.median(np.diff(df["t"])))
    t, r, f, u = s["tc"].to_numpy(), s["r"].to_numpy(), s["f"].to_numpy(), s["u"].to_numpy()
    m = t >= settle_skip_s
    e = r - f
    du = np.diff(u) / ts
    out = {"duration_s": float(t[-1]), "rmse": float(np.sqrt(np.mean(e[m] ** 2))), "iae": float(np.sum(np.abs(e[m])) * ts),
           "max_abs_e": float(np.max(np.abs(e[m]))), "f_max": float(np.max(f)), "f_min": float(np.min(f)),
           "u_range_mm": float((u.max() - u.min()) * 1e3), "rms_du_mm_s": float(np.sqrt(np.mean(du ** 2)) * 1e3),
           "max_du_mm_s": float(np.max(np.abs(du)) * 1e3)}
    if "limiter_sat" in s:
        out["sat_ratio"] = float(s["limiter_sat"].mean())
    fq, pe = welch(e[m] - e[m].mean(), fs=1 / ts, nperseg=min(int(m.sum()), 2048))
    band = (fq >= 3) & (fq <= 6)
    out["e_power_3_6Hz"] = float(_trapz(pe[band], fq[band])) if band.any() else float("nan")
    peak_f = fq[1:][np.argmax(pe[1:])]
    out["e_peak_freq_hz"] = float(peak_f)
    idx = _steps(r)
    bounds = list(idx) + [len(r)]
    out["steps"] = [step_metrics(t, r, f, a, b) for a, b in zip(bounds[:-1], bounds[1:])]
    dist = s["dist"].to_numpy()
    if np.any(np.abs(dist) > 0):
        on = np.where(np.abs(dist) > 0)[0][0]
        jumps = np.where(np.abs(np.diff(dist)) > 1e-5)[0] + 1
        if len(jumps):   # step-type disturbance
            i0 = jumps[0]
            i1 = jumps[1] if len(jumps) > 1 else len(t)
            seg = e[i0:i1]
            out["dist_peak_e"] = float(np.max(np.abs(seg)))
            out["dist_iae"] = float(np.sum(np.abs(seg)) * ts)
            big = np.where(np.abs(seg) > 1.0)[0]
            out["dist_recovery_s"] = float(t[i0 + big[-1]] - t[i0]) if len(big) else 0.0
        if cfg_kv and cfg_kv.get("dist.sine.freq_hz"):
            fd = cfg_kv["dist.sine.freq_hz"][0]
            amp = cfg_kv["dist.sine.amp"][0]
            t_on = cfg_kv.get("dist.sine.t_on", [0.0])[0] + cfg_kv.get("dist.sine.ramp_s", [0.0])[0] + 1.0
            mm = t >= t_on
            out["sine_f_hz"] = fd
            out["sine_e_amp"] = lockin(t[mm], e[mm], fd)
            out["sine_u_amp_mm"] = lockin(t[mm], s["u_ctrl"].to_numpy()[mm], fd) * 1e3
            out["sine_dist_amp_mm"] = amp * 1e3
        out["dist_onset_s"] = float(t[on])
    out.update(peel_metrics(df))
    return out


PEEL_BAND_N = 1.0        # hold band |f - r| <= 1 N
PEEL_LOSS_N = 1.0        # contact loss: f below 1 N
PEEL_OVER_N = 5.0        # over-force: f above r + 5 N


def _entries(mask):
    """Number of runs of True in a boolean array."""
    m = np.asarray(mask, bool)
    return int(np.sum(m[1:] & ~m[:-1]) + (1 if len(m) and m[0] else 0))


def peel_metrics(df: pd.DataFrame) -> dict:
    """Force during the constant-speed part of a stroke (cruise == 1): RMSE, std, +-1 N hold ratio,
    contact loss (f < 1 N: time, count), over-force (f > r + 5 N: count), tangential force, stroke speed."""
    if "cruise" not in df or not (df["cruise"] > 0).any():
        return {}
    c = df[df["cruise"] > 0]
    ts = float(np.median(np.diff(df["t"])))
    f, r = c["f"].to_numpy(), c["r"].to_numpy()
    e = f - r
    loss = f < PEEL_LOSS_N
    over = f > r + PEEL_OVER_N
    out = {"peel_cruise_s": float(len(c) * ts), "peel_f_mean": float(f.mean()), "peel_f_std": float(f.std()),
           "peel_rmse": float(np.sqrt(np.mean(e ** 2))), "peel_hold_ratio": float(np.mean(np.abs(e) <= PEEL_BAND_N)),
           "peel_loss_s": float(loss.sum() * ts), "peel_loss_n": _entries(loss), "peel_over_n": _entries(over),
           "peel_u_range_mm": float((c["u"].max() - c["u"].min()) * 1e3),
           "peel_bias": float(np.mean(r - f))}      # mean force deficit (> 0: below the target)
    if "ft" in c:
        out.update(peel_ft_mean=float(c["ft"].mean()), peel_ft_max=float(c["ft"].max()))
    sm = "s_meas" if "s_meas" in c and np.isfinite(c["s_meas"]).all() else "s"
    if sm in c and len(c) > 10:
        out["peel_speed_mm_s"] = float(np.polyfit(c["t"], c[sm], 1)[0] * 1e3)
        out["peel_length_mm"] = float((c[sm].max() - c[sm].min()) * 1e3)
        if "x_meas" in c and np.ptp(c[sm]) > 1e-3:   # surface slope along the stroke (the normal follows the surface)
            out["peel_slope_deg"] = float(np.degrees(np.arctan(np.polyfit(c[sm], c["x_meas"], 1)[0])))
    return out


def flat(m: dict) -> dict:
    """Flatten step list for tables: step{i}_{key}."""
    o = {k: v for k, v in m.items() if k != "steps"}
    for i, st in enumerate(m.get("steps", [])):
        for k, v in st.items():
            o[f"step{i}_{k}"] = v
    return o
