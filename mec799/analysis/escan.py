"""E-scan: surface profile along the peeling stroke from light-force runs, and its spectrum (DOB f_Q basis).

    python -m mec799.analysis.escan data/runs --model results/sysid/model.json --out results/escan

Per escan run, over the stroke at constant speed (cruise):
    surface depth along n   z(s) = x_n - f / K     (blade position minus the compression of the tissue)
    surface height          h(s) = -(z(s) - z(0))  (toward the tool, as sim surface_s / sites profile_mm)
x_n is the measured normal position x_meas (robot: forward kinematics of the joint encoders; linear
simulation has none: the command u is used), s the measured stroke position s_meas (else the command s).
K is the static gain of the identified G(s) (model.json).

The curvature (parabola fit) is reported as a radius and removed; the residual ("roughness") is resampled on a
0.1 mm grid and its PSD computed over space; time frequency = spatial frequency x stroke speed. f90_hz: the
frequency below which 90 % of the residual power lies (input of design.cli --surface-spectrum).

Outputs in --out: spectrum.json (profile_mm = mean profile with curvature, f_hz / psd, f_peak_hz, f90_hz,
radius_mm, rough_rms_mm, per-run table) and figures/escan_profile, figures/escan_psd.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch

from mec799 import core
from mec799.analysis import plots as P
from mec799.sysid.data import load_run

ROOT = Path(__file__).resolve().parents[2]
PREFIX = "escan"
GRID = 1e-4          # resampling step along s [m]


def static_gain(model_path) -> float:
    m = json.loads(Path(model_path).read_text())
    num, den = m["plant"]["num"], m["plant"]["den"]
    return float(num[-1] / den[-1])


def profile(df: pd.DataFrame, K: float) -> dict | None:
    """Surface profile of one run over the cruise window (None if the run has no cruise samples)."""
    if "cruise" not in df or not (df["cruise"] > 0).any():
        return None
    c = df[(df["cruise"] > 0) & (df["phase"] == core.CONTROL)]
    x = c["x_meas"].to_numpy() if "x_meas" in c and np.isfinite(c["x_meas"]).all() else c["u"].to_numpy()
    s = c["s_meas"].to_numpy() if "s_meas" in c and np.isfinite(c["s_meas"]).all() else c["s"].to_numpy()
    z = x - c["f"].to_numpy() / K
    order = np.argsort(s)
    s, z = s[order], z[order]
    grid = np.arange(s[0], s[-1], GRID)
    if len(grid) < 32:
        return None
    zg = np.interp(grid, s, z)
    h = -(zg - zg[0])
    a, b, c0 = np.polyfit(grid - grid[0], h, 2)
    resid = h - np.polyval([a, b, c0], grid - grid[0])
    speed = float(np.polyfit(c["t"], c["s_meas"] if "s_meas" in c and np.isfinite(c["s_meas"]).all() else c["s"], 1)[0])
    return {"s": grid - grid[0], "h": h, "resid": resid, "speed": abs(speed),
            "radius_m": float(1.0 / abs(2 * a)) if abs(a) > 1e-9 else float("inf"),
            "rough_rms": float(np.std(resid)), "f_mean": float(c["f"].mean())}


def spectrum(profiles: list[dict]):
    """Mean PSD of the residuals over space [m^2 / (cycle/m)] and the time-frequency axis at the mean speed."""
    psds, kx = [], None
    n = min(len(p["resid"]) for p in profiles)
    nper = min(n, 1024)
    for p in profiles:
        kx, pw = welch(p["resid"] - p["resid"].mean(), fs=1.0 / GRID, nperseg=nper)
        psds.append(pw)
    psd = np.mean(psds, axis=0)
    speed = float(np.mean([p["speed"] for p in profiles]))
    f_hz = kx * speed
    cum = np.cumsum(psd[1:]) / max(np.sum(psd[1:]), 1e-30)
    f90 = float(f_hz[1:][np.searchsorted(cum, 0.9)]) if len(cum) else float("nan")
    f_peak = float(f_hz[1:][np.argmax(psd[1:])]) if len(psd) > 1 else float("nan")
    return kx, f_hz, psd, speed, f90, f_peak


def plot_profiles(profiles, names, path):
    fig, ax = P.fig(h=2.6, nrows=2, sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    for i, (p, nm) in enumerate(zip(profiles, names)):
        ax[0].plot(p["s"] * 1e3, p["h"] * 1e3, color=P.color(i), ls=P.STYLES[i % len(P.STYLES)], lw=0.9,
                   label=nm.split("_20")[0])
        ax[1].plot(p["s"] * 1e3, p["resid"] * 1e3, color=P.color(i), ls=P.STYLES[i % len(P.STYLES)], lw=0.7)
    ax[0].set_ylabel("surface height $h$ [mm]")
    ax[1].set_ylabel("residual [mm]")
    ax[1].set_xlabel("stroke position $s$ [mm]")
    ax[0].legend(loc="lower left", fontsize=5.5)
    P.save(fig, path)


def plot_psd(f_hz, psd, f90, path):
    fig, ax = P.fig(h=1.8)
    ax.loglog(f_hz[1:], psd[1:] * 1e6, color=P.color(0))
    if np.isfinite(f90):
        ax.axvline(f90, color=P.AXIS, ls="--", lw=0.8)
        ax.annotate(f"90 % below {f90:.2g} Hz", (f90, psd[1:].max() * 1e6), xytext=(3, -8),
                    textcoords="offset points", fontsize=6, color=P.INK2)
    ax.set_xlabel("time frequency at the stroke speed [Hz]")
    ax.set_ylabel(r"PSD [mm$^2$/(1/m)]")
    P.save(fig, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=Path)
    ap.add_argument("--model", type=Path, default=ROOT / "results" / "sysid" / "model.json")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "escan")
    a = ap.parse_args(argv)
    K = static_gain(a.model)
    files = sorted(p for p in a.runs.rglob(f"{PREFIX}*.csv"))
    profiles, names, rows = [], [], []
    for f in files:
        df = load_run(f)
        if "fault" in df and core.FAULTS[int(df["fault"].iloc[-1])] != "OK":
            continue
        pr = profile(df, K)
        if pr is None:
            continue
        profiles.append(pr)
        names.append(f.stem)
        rows.append({"run": f.stem, "f_mean": pr["f_mean"], "speed_mm_s": pr["speed"] * 1e3,
                     "length_mm": float(pr["s"][-1] * 1e3), "range_mm": float(np.ptp(pr["h"]) * 1e3),
                     "radius_mm": pr["radius_m"] * 1e3, "rough_rms_mm": pr["rough_rms"] * 1e3})
    if not profiles:
        raise SystemExit(f"no escan runs with a stroke in {a.runs}")
    kx, f_hz, psd, speed, f90, f_peak = spectrum(profiles)
    n = min(len(p["h"]) for p in profiles)
    mean_h = np.mean([p["h"][:n] for p in profiles], axis=0)
    step = max(1, int(round(0.0005 / GRID)))      # profile written every 0.5 mm
    figdir = a.out / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    plot_profiles(profiles, names, figdir / "escan_profile")
    plot_psd(f_hz, psd, f90, figdir / "escan_psd")
    out = {"source": f"E-scan ({len(profiles)} runs, {a.runs})", "K_N_per_m": K, "speed_mm_s": speed * 1e3,
           "profile_mm": [[round(float(sv) * 1e3, 2), round(float(hv) * 1e3, 4)]
                          for sv, hv in zip(profiles[0]["s"][:n:step], mean_h[::step])],
           "radius_mm": float(np.median([p["radius_m"] for p in profiles]) * 1e3),
           "rough_rms_mm": float(np.mean([p["rough_rms"] for p in profiles]) * 1e3),
           "f_hz": f_hz.tolist(), "k_per_m": kx.tolist(), "psd_m2_per_cyc_m": psd.tolist(),
           "f_peak_hz": f_peak, "f90_hz": f90, "runs": rows}
    (a.out / "spectrum.json").write_text(json.dumps(out, indent=1))
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print(f"\nspeed {speed * 1e3:.1f} mm/s, curvature radius {out['radius_mm']:.0f} mm, roughness "
          f"{out['rough_rms_mm']:.3f} mm rms, peak {f_peak:.2f} Hz, 90 % below {f90:.2f} Hz -> {a.out}/spectrum.json")


if __name__ == "__main__":
    main()
