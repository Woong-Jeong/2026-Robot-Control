"""Static vs sliding contact: identification from the peel_id_prbs runs.

    python -m mec799.sysid.peel_id data/runs --model results/sysid/model.json --out results/sysid_peel

Why: in the static E4-E6 runs every controller hunts at 1.2-2 Hz (the arm sticks while u integrates, then
jumps: joint stick-slip), and x_meas follows only 20-40 % of u at that frequency; during the peel strokes
x_meas follows u and the hunting stops. peel_id_prbs measures both plants in the same run and site:
PRBS (0.15 mm) added to u during the whole CONTROL phase, C0 keeps the force, 3 s static, then a
20 mm stroke at 10 mm/s.

Windows of each run: static = CONTROL from 0.5 s until the stroke starts (s = 0); sliding = cruise flag.
The loop is closed, so the frequency responses use the excitation e as instrument:
    G_uf = S_ef / S_eu,   G_ux = S_ex / S_eu   (unbiased by the feedback, noise uncorrelated with e)
Cross spectra are summed over the windows of all runs (1 s Hann segments, 50 % overlap).
Parametric: p2 (the nominal structure) fitted to G_uf in the frequency domain (1-25 Hz, coherence
weighted), delay scanned; validated in the time domain (fit %) on the high-passed windows, together
with the nominal (static PRBS) model.

Outputs: peel_id.json, frf.csv, figures/bode_static_sliding.{png,pdf}, figures/peel_id_traces.{png,pdf}
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.signal import butter, csd, sosfiltfilt, welch

from mec799 import core
from mec799.sysid import models as M
from mec799.sysid.data import load_run

ROOT = Path(__file__).resolve().parents[2]
SESSION = "peel_id_prbs"
STATIC_SKIP_S = 0.5          # controller / PRBS taper transient after CONTROL starts
SEG_S = 1.0                  # spectral segment length [s]
FIT_BAND = (1.0, 25.0)       # Hz, parametric fit band
COH_MIN = 0.5
HP_HZ = 0.5                  # time-domain validation: removes the surface trend (sliding) and relaxation
HUNT_BAND = (0.8, 3.0)       # Hz, the static hunting band
WINDOWS = ("static", "sliding")
PAR_LO = (1e2, 2 * np.pi * 0.5, 0.02)     # K [N/m], w [rad/s], zeta: search box of the FRF fit
PAR_HI = (1e6, 2 * np.pi * 200.0, 20.0)


def peel_id_runs(runs_dir: Path) -> list[pd.DataFrame]:
    out = []
    for p in sorted(Path(runs_dir).rglob(f"{SESSION}*.csv")):
        try:
            df = load_run(p)
        except Exception:  # noqa: BLE001
            continue
        if "phase" not in df or "cruise" not in df or "exc" not in df:
            continue
        if core.FAULTS[int(df["fault"].iloc[-1])] != "OK" or df.attrs.get("meta", {}).get("node_fault"):
            continue
        out.append(df)
    return out


def windows(df: pd.DataFrame) -> dict:
    c = df[df["phase"] == core.CONTROL]
    tp = c["t"].to_numpy() - c["t"].iloc[0]
    s = c["s"].to_numpy()
    moved = np.where(np.abs(s) > 1e-7)[0]
    i_move = moved[0] if len(moved) else len(s)
    static = (tp >= STATIC_SKIP_S) & (np.arange(len(s)) < i_move)
    sliding = c["cruise"].to_numpy() > 0
    return {"static": c[static], "sliding": c[sliding]}


def _spectra(wins: list[pd.DataFrame], ts: float):
    """Summed (cross) spectra of e (excitation), u, x_meas, f over the windows; segments of SEG_S."""
    nper = int(round(SEG_S / ts))
    acc = {}
    nseg = 0
    for w in wins:
        if len(w) < nper:
            continue
        sig = {k: w[col].to_numpy() for k, col in (("e", "exc"), ("u", "u"), ("x", "x_meas"), ("f", "f"))}
        kw = dict(fs=1.0 / ts, window="hann", nperseg=nper, noverlap=nper // 2, detrend="linear")
        k = 1 + (len(w) - nper) // (nper // 2)
        for a, b in (("e", "u"), ("e", "x"), ("e", "f")):
            fr, P = csd(sig[a], sig[b], **kw)
            acc[a + b] = acc.get(a + b, 0) + k * P
        for a in ("e", "u", "f"):
            fr, P = welch(sig[a], **kw)
            acc[a + a] = acc.get(a + a, 0) + k * P
        nseg += k
    if not nseg:
        return None
    return fr, acc, nseg


def frf(wins: list[pd.DataFrame], ts: float) -> pd.DataFrame | None:
    sp = _spectra(wins, ts)
    if sp is None:
        return None
    fr, a, nseg = sp
    G_uf = a["ef"] / a["eu"]
    G_ux = a["ex"] / a["eu"]
    coh = np.abs(a["ef"]) ** 2 / (a["ee"] * a["ff"])
    m = fr > 0
    return pd.DataFrame({"f_hz": fr[m], "uf_mag_N_per_mm": np.abs(G_uf[m]) * 1e-3,
                         "uf_phase_deg": np.degrees(np.unwrap(np.angle(G_uf[m]))),
                         "ux_mag": np.abs(G_ux[m]), "ux_phase_deg": np.degrees(np.unwrap(np.angle(G_ux[m]))),
                         "coh_ef": coh[m], "n_seg": nseg, "G_re": G_uf[m].real, "G_im": G_uf[m].imag})


def fit_frf(fr: pd.DataFrame, ts: float, x0: dict, d_grid=range(0, 16)) -> M.CtModel | None:
    """p2 fitted to the instrument-variable FRF: complex log error, sqrt(coherence) weights, delay scanned."""
    b = fr[(fr.f_hz >= FIT_BAND[0]) & (fr.f_hz <= FIT_BAND[1]) & (fr.coh_ef >= COH_MIN)]
    if len(b) < 4:
        return None
    f = b.f_hz.to_numpy()
    H = (b.G_re + 1j * b.G_im).to_numpy()
    wgt = np.sqrt(b.coh_ef.to_numpy())
    best = None
    for d in d_grid:
        def res(th):
            m = M.CtModel("p2", {"K": float(np.exp(th[0])), "w": float(np.exp(th[1])), "zeta": float(np.exp(th[2]))},
                          int(d), ts)
            r = np.log(m.freqresp(f) / H)
            r = np.angle(np.exp(1j * r.imag)) * 1j + r.real   # wrap the phase error
            return np.concatenate([wgt * r.real, wgt * r.imag])
        lo, hi = np.log(PAR_LO), np.log(PAR_HI)
        th0 = np.clip(np.log([abs(x0["K"]), x0["w"], x0["zeta"]]), lo + 1e-6, hi - 1e-6)
        sol = least_squares(res, th0, method="trf", x_scale="jac", max_nfev=2000, bounds=(lo, hi))
        cost = float(np.mean(sol.fun ** 2))
        if best is None or cost < best[0]:
            best = (cost, d, sol.x)
    cost, d, th = best
    m = M.CtModel("p2", {"K": float(np.exp(th[0])), "w": float(np.exp(th[1])), "zeta": float(np.exp(th[2]))}, int(d), ts)
    m.extra["cost"] = cost
    m.extra["at_bound"] = bool(np.any(np.isclose(th, np.log(PAR_LO), atol=1e-3) | np.isclose(th, np.log(PAR_HI), atol=1e-3))
                               or d == max(d_grid))
    return m


def hp_segments(wins: list[pd.DataFrame], ts: float):
    sos = butter(2, HP_HZ, btype="high", fs=1.0 / ts, output="sos")
    out = []
    for w in wins:
        if len(w) < int(1.0 / ts):
            continue
        u = sosfiltfilt(sos, w["u"].to_numpy() - w["u"].iloc[0])
        y = sosfiltfilt(sos, w["f"].to_numpy() - w["f"].iloc[0])
        out.append((u, y))
    return out


def time_fit(m: M.CtModel, segs) -> float:
    return float(np.mean([M.fit_percent(y, m.simulate(u)) for u, y in segs])) if segs else float("nan")


def hunting(wins: list[pd.DataFrame], ts: float) -> dict:
    """Force-error RMS in the hunting band (x sqrt 2 = sine amplitude) and the u -> x_meas following ratio."""
    sos = butter(2, HUNT_BAND, btype="band", fs=1.0 / ts, output="sos")
    amp, follow = [], []
    for w in wins:
        if len(w) < int(1.5 / ts):
            continue
        e = sosfiltfilt(sos, (w["f"] - w["r"]).to_numpy())
        amp.append(np.sqrt(2) * e.std())
        u = sosfiltfilt(sos, w["u"].to_numpy())
        x = sosfiltfilt(sos, w["x_meas"].to_numpy())
        follow.append(x.std() / max(u.std(), 1e-12))
    return {"hunt_amp_N": float(np.mean(amp)) if amp else float("nan"),
            "x_follow_ratio": float(np.mean(follow)) if follow else float("nan")}


def at(fr: pd.DataFrame | None, f0: float) -> dict:
    if fr is None:
        return {}
    r = fr.iloc[int(np.argmin(np.abs(fr.f_hz - f0)))]
    return {f"uf_mag_{f0:g}Hz": float(r.uf_mag_N_per_mm), f"uf_phase_{f0:g}Hz": float(r.uf_phase_deg),
            f"ux_mag_{f0:g}Hz": float(r.ux_mag), f"ux_phase_{f0:g}Hz": float(r.ux_phase_deg)}


def analyse(runs: list[pd.DataFrame], nominal: M.CtModel) -> tuple[dict, dict]:
    ts = nominal.ts
    per = {k: [] for k in WINDOWS}
    for df in runs:
        for k, w in windows(df).items():
            per[k].append(w)
    out, frfs = {"runs": [df.attrs["name"] for df in runs], "nominal": nominal.describe()}, {}
    x0 = dict(nominal.params)
    for k in WINDOWS:
        fr = frf(per[k], ts)
        frfs[k] = fr
        segs = hp_segments(per[k], ts)
        m = fit_frf(fr, ts, x0) if fr is not None else None
        row = {"n_windows": len(per[k]), "seconds": float(sum(len(w) for w in per[k]) * ts),
               "fit_nominal_pct": time_fit(nominal, segs), **hunting(per[k], ts), **at(fr, 1.5), **at(fr, 5.0)}
        if fr is not None:
            b = fr[(fr.f_hz >= 2) & (fr.f_hz <= 20)]
            row["coh_mean_2_20Hz"] = float(b.coh_ef.mean())
            row["uf_mag_mean_2_20Hz"] = float(b.uf_mag_N_per_mm.mean())
        if m is not None:
            row.update({"model": m.describe(), "K_N_per_mm": m.params["K"] * 1e-3,
                        "wn_hz": m.params["w"] / 2 / np.pi, "zeta": m.params["zeta"], "tau_ms": m.tau * 1e3,
                        "fit_own_pct": time_fit(m, segs), "params": {**m.params, "d": m.d},
                        "p2_at_bound": m.extra["at_bound"]})
        out[k] = row
    if "K_N_per_mm" in out.get("static", {}) and "K_N_per_mm" in out.get("sliding", {}):
        out["K_ratio_sliding_static"] = out["sliding"]["K_N_per_mm"] / out["static"]["K_N_per_mm"]
    if frfs.get("static") is not None and frfs.get("sliding") is not None:   # nonparametric: |G| ratio, 2-20 Hz
        a, b = (frfs[k][(frfs[k].f_hz >= 2) & (frfs[k].f_hz <= 20)] for k in WINDOWS)
        out["gain_ratio_sliding_static_2_20Hz"] = float(np.median(b.uf_mag_N_per_mm.to_numpy() / a.uf_mag_N_per_mm.to_numpy()))
        out["phase_diff_sliding_static_2_20Hz_deg"] = float(np.median(b.uf_phase_deg.to_numpy() - a.uf_phase_deg.to_numpy()))
    return out, frfs


def plot(frfs: dict, res: dict, nominal: M.CtModel, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 1, figsize=(6.5, 7), sharex=True, gridspec_kw={"height_ratios": [2, 2, 1.5]})
    f = np.logspace(np.log10(0.8), np.log10(40), 300)
    col = {"static": "tab:red", "sliding": "tab:blue"}
    Hn = nominal.freqresp(f)
    ax[0].semilogx(f, np.abs(Hn) * 1e-3, "k--", lw=1, label="nominal (static PRBS, id2)")
    ax[1].semilogx(f, np.degrees(np.unwrap(np.angle(Hn))), "k--", lw=1)
    for k, fr in frfs.items():
        if fr is None:
            continue
        b = fr[(fr.f_hz >= 0.8) & (fr.f_hz <= 40)]
        good = b.coh_ef >= COH_MIN
        ax[0].semilogx(b.f_hz[good], b.uf_mag_N_per_mm[good], "o", ms=3, color=col[k], label=f"{k} (IV FRF)")
        ax[1].semilogx(b.f_hz[good], b.uf_phase_deg[good], "o", ms=3, color=col[k])
        ax[2].semilogx(b.f_hz, b.ux_mag, "-", color=col[k], label=f"{k}: |x_meas / u|")
        p = res.get(k, {}).get("params")
        if p:
            m = M.CtModel("p2", {kk: p[kk] for kk in ("K", "w", "zeta")}, int(p["d"]), nominal.ts)
            Hm = m.freqresp(f)
            ax[0].semilogx(f, np.abs(Hm) * 1e-3, "-", color=col[k], lw=1)
            ax[1].semilogx(f, np.degrees(np.unwrap(np.angle(Hm))), "-", color=col[k], lw=1)
    ax[0].set_ylabel("|G| [N/mm]")
    ax[1].set_ylabel("phase [deg]")
    ax[2].set_ylabel("|x/u| [-]")
    ax[2].set_xlabel("frequency [Hz]")
    ax[2].axvspan(*HUNT_BAND, color="0.9")
    ax[0].legend(fontsize=7)
    ax[2].legend(fontsize=7)
    for a in ax:
        a.grid(True, which="both", lw=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix("." + ext), dpi=150)
    plt.close(fig)


def plot_traces(runs: list[pd.DataFrame], path: Path, n=3):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 1, figsize=(6.5, 6), sharex=True)
    for df in runs[:n]:
        c = df[df["phase"] == core.CONTROL]
        t = c["t"] - c["t"].iloc[0]
        ax[0].plot(t, c["f"], lw=0.7)
        ax[1].plot(t, (c["u"] - c["u"].iloc[0]) * 1e3, lw=0.7)
        ax[1].plot(t, (c["x_meas"] - c["u"].iloc[0]) * 1e3, lw=0.7, ls=":")
        ax[2].plot(t, c["s"] * 1e3, lw=0.7)
    ax[0].set_ylabel("f [N]")
    ax[1].set_ylabel("u (solid), x_meas (dotted) [mm]")
    ax[2].set_ylabel("s [mm]")
    ax[2].set_xlabel("t in CONTROL [s]")
    for a in ax:
        a.grid(True, lw=0.3)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix("." + ext), dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=Path)
    ap.add_argument("--model", type=Path, default=ROOT / "results" / "sysid" / "model.json")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "sysid_peel")
    a = ap.parse_args(argv)
    pm = json.loads(a.model.read_text())["plant"]
    nominal = M.CtModel(pm["structure"], pm["params"], int(pm["d"]), float(pm["ts"]))
    runs = peel_id_runs(a.runs)
    if not runs:
        raise SystemExit(f"no good {SESSION} runs in {a.runs}")
    res, frfs = analyse(runs, nominal)
    a.out.mkdir(parents=True, exist_ok=True)
    pd.concat([fr.assign(window=k) for k, fr in frfs.items() if fr is not None]).drop(columns=["G_re", "G_im"]).to_csv(
        a.out / "frf.csv", index=False, float_format="%.5g")
    (a.out / "peel_id.json").write_text(json.dumps(res, indent=2, default=float))
    plot(frfs, res, nominal, a.out / "figures" / "bode_static_sliding")
    plot_traces(runs, a.out / "figures" / "peel_id_traces")
    print(f"{len(runs)} {SESSION} runs -> {a.out}")
    keys = ["n_windows", "seconds", "K_N_per_mm", "wn_hz", "zeta", "tau_ms", "fit_own_pct", "fit_nominal_pct",
            "p2_at_bound", "hunt_amp_N", "x_follow_ratio", "ux_mag_1.5Hz", "ux_phase_1.5Hz", "coh_mean_2_20Hz",
            "uf_mag_mean_2_20Hz"]
    tab = pd.DataFrame({k: {kk: res[k].get(kk) for kk in keys} for k in WINDOWS if k in res})
    print(tab.to_string(float_format=lambda v: f"{v:.3g}"))
    for k in ("gain_ratio_sliding_static_2_20Hz", "phase_diff_sliding_static_2_20Hz_deg"):
        if k in res:
            print(f"{k}: {res[k]:.3g}")


if __name__ == "__main__":
    main()
