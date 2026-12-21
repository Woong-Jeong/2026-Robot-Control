"""Step 4 of the identification protocol: fit the models to the robot (or MuJoCo) runs.

    python -m mec799.sysid.cli data/runs --out results/sysid [--nominal auto] [--nominal-from prbs]
                                         [--tau-contact servo|<ms>] [--hp 0.05]

Runs are grouped by session (JSON snapshot `session_file`, else the file-name prefix):
  step 0  id0_noise_hold        15 N hold: sensor noise R_v (residual of the relaxation fit), relaxation tau
  step 1  id1_free_shake/bump   free space u -> x_meas: robot delay tau_r and servo G_r(s) (shake: estimation,
                                bump: validation)
  step 2  id2_contact_*         contact u -> f: G(s) = K wn^2/(s^2 + 2 zeta wn s + wn^2) e^{-s tau}
                                nominal from the 15 N PRBS runs only (--nominal-from prbs, default): first 67 %
                                estimation, last 33 % hold-out; bump runs and PRBS runs at other F0 (_f10/_f20)
                                are only simulated (compare). --nominal-from all: every id2 run is split 67/33.
                                order rule (--nominal auto): keep p2 if its PRBS hold-out fit >= 75 %, else take
                                p2z1r if that gains >= 5 points and its step does not creep upward (> x1.1
                                from 0.1 s to 2 s: servo creep, not tissue), else p2.
  step 3  id3_validate_bump     other potato: the step-2 model is only simulated (no refit) -> fit_id3

fit % is MATLAB's compare/NRMSE: 100 (1 - ||y - yhat|| / ||y - mean(y)||). PRBS runs are high-passed
(u and y alike, removes drift without changing u -> y); bump runs get a linear drift removal fitted on
the rest samples instead (a high-pass would turn 1 s steps into ramps).

Outputs in --out: model.json (G(s), state space, servo, noise, spread: input of the design and of the MuJoCo
plant), summary.json, fit_table.csv, order_table.csv, per_run.csv, static_fit.csv, figures/*,
matlab/ (data + tfest_check.m).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.signal import welch

from mec799 import core
from mec799.analysis import plots as P
from mec799.sysid import models as M
from mec799.sysid.data import Segment, excite_segment, load_run
from mec799.sysid.frf import Frf, h1

ROOT = Path(__file__).resolve().parents[2]
SESSION_DIR = ROOT / "sessions" / "identification"
RES_BLOCK = 5   # PRBS clock divider of the id1/id2 sessions (100 Hz clock at 500 Hz)
STRUCTURES = ["p1", "p2", "p2z1", "p3z1", "p2z1r"]
STRUCT_LABEL = {"p1": "1st order", "p2": "2nd order", "p2z1": "2nd + zero", "p3z1": "3rd + zero",
                "p2z1r": "2nd + zero + relax.", "arx221": "ARX(2,2)", "oe221": "OE(2,2)"}
# protocol step -> session-name prefix
NOISE, FREE_EST, FREE_VAL, CONTACT, VALID = "id0_", "id1_free_shake", "id1_free_bump", "id2_contact", "id3_"
PRBS_NOMINAL = "id2_contact_prbs"   # exact session: 15 N PRBS (the _f10/_f20 variants are validation only)
ORDER_RULE_FIT = 75.0               # keep p2 if its PRBS hold-out fit reaches this [%]
ORDER_ALT, ORDER_MIN_GAIN = "p2z1r", 5.0
CREEP_MAX = 1.10                    # admissible alt: step response at 2 s <= 1.10 x its value at 0.1 s
DIVERGED_W, DIVERGED_ZETA = 1e4, 50.0   # per-run fit with a pole beyond 1.6 kHz / zeta > 50: dynamics not identifiable


# ------------------------------------------------------------------ run discovery
def session_key(df: pd.DataFrame) -> str:
    meta = df.attrs.get("meta", {})
    if meta.get("session_file"):
        return Path(meta["session_file"]).stem
    stem = re.sub(r"_\d{8}_\d{6}$", "", df.attrs.get("name", ""))
    known = sorted((p.stem for p in SESSION_DIR.glob("*.cfg")), key=len, reverse=True)
    for k in known:
        if stem.startswith(k):
            return k
    return stem


def discover(folder: Path) -> list[pd.DataFrame]:
    runs = []
    for p in sorted(folder.rglob("*.csv")):
        try:
            df = load_run(p)
        except Exception as e:  # noqa: BLE001
            print(f"  skip {p.name}: {e}")
            continue
        if "phase" not in df.columns:
            continue
        df.attrs["session"] = session_key(df)
        df.attrs["path"] = str(p)
        fault = core.FAULTS[int(df["fault"].iloc[-1])] if "fault" in df else "?"
        node_fault = df.attrs.get("meta", {}).get("node_fault", "")
        df.attrs["ok"] = fault == "OK" and not node_fault
        runs.append(df)
    return runs


# ------------------------------------------------------------------ step 0: noise and relaxation
def relax_model(tt, finf, a, tau):
    return finf + a * np.exp(-tt / tau)


def analyse_noise(runs, figdir):
    """Per id0 run: f(t) in the hold = f_inf + df e^{-t/tau} + v; R_v = var(v)."""
    hold = [r for r in runs if r.attrs["session"].startswith(NOISE) and r.attrs["ok"]]
    if not hold:
        return {}
    rows, first = [], None
    for df in hold:
        s = df[df["phase"] == core.SETTLE]
        if len(s) < 100:
            continue
        ts = float(np.median(np.diff(df["t"])))
        t = s["t"].to_numpy() - s["t"].iloc[0]
        f = s["f"].to_numpy()
        fr = s["f_raw"].to_numpy() if "f_raw" in s else f
        try:
            p, _ = curve_fit(relax_model, t, f, p0=(f[-1], f[0] - f[-1], 1.0), maxfev=20000)
        except RuntimeError:
            p = np.array([f.mean(), 0.0, 1.0])
        v = f - relax_model(t, *p)
        vr = fr - relax_model(t, *p)
        rows.append({"run": df.attrs["name"], "duration_s": float(t[-1]), "f_start": float(f[0]),
                     "f_inf": float(p[0]), "delta_f": float(p[1]), "tau_s": float(p[2]),
                     "f_std": float(v.std()), "f_raw_std": float(vr.std()), "R_v": float(v.var()),
                     "drift_N_per_s": float(np.polyfit(t[len(t) // 2:], v[len(t) // 2:], 1)[0])})
        if first is None:
            first = (t, f, p, v, vr, ts, df.attrs["name"])
    if not rows:
        return {}
    tb = pd.DataFrame(rows)
    out = {"runs": rows, "R_v": float(tb["R_v"].mean()), "f_std": float(np.sqrt(tb["R_v"].mean())),
           "f_raw_std": float(tb["f_raw_std"].mean()),
           "relaxation": {"tau_s": float(tb["tau_s"].median()), "delta_f": float(tb["delta_f"].mean()),
                          "f_start": float(tb["f_start"].mean()), "f_inf": float(tb["f_inf"].mean()),
                          "ratio": float((tb["delta_f"] / tb["f_start"]).mean()), "n": len(tb)}}
    t, f, p, v, vr, ts, name = first
    fig, ax = P.fig(h=1.7)
    ax.plot(t, f, color=P.DATA, lw=0.6, label="measured")
    ax.plot(t, relax_model(t, *p), color=P.color(0), ls="--",
            label=rf"$f_\infty + \Delta f\,e^{{-t/\tau}}$, $\tau$={p[2]:.2f} s")
    ax.set_xlabel("time in hold [s]")
    ax.set_ylabel("$f$ [N]")
    ax.legend(loc="upper right")
    P.save(fig, figdir / "noise_hold")
    fq, pf = welch(v, fs=1 / ts, nperseg=min(len(v), 4096))
    _, pr = welch(vr, fs=1 / ts, nperseg=min(len(vr), 4096))
    fig, ax = P.fig(h=1.9)
    ax.semilogy(fq[1:], pr[1:], color=P.color(0), ls="--", label="raw")
    ax.semilogy(fq[1:], pf[1:], color=P.color(1), label="filtered (used by controller)")
    ax.set_xlabel("frequency [Hz]")
    ax.set_ylabel("PSD of $v$ [N$^2$/Hz]")
    ax.legend(loc="lower left")
    P.save(fig, figdir / "noise_psd")
    return out


# ------------------------------------------------------------------ helpers
def segments(runs, prefix, hp, phase=core.EXCITE, output="auto"):
    """Identification segments of the good runs whose session starts with prefix (bump: drift removal,
    otherwise high-pass)."""
    segs = []
    for r in runs:
        if not r.attrs["session"].startswith(prefix) or not r.attrs["ok"]:
            continue
        try:
            sg = excite_segment(r, output=output, name=r.attrs["name"], phase=phase, skip_s=0.0)
        except ValueError:
            continue
        sg.meta["session"] = r.attrs["session"]
        if "bump" in r.attrs["session"]:
            sg = sg.detrend_rest()
        elif hp > 0:
            sg = sg.highpass(hp)
        segs.append(sg)
    return segs


def model_eval(m, segs):
    fits = [M.fit_percent(s.y, m.simulate(s.u)) for s in segs]
    return float(np.mean(fits)) if fits else float("nan")


def model_dict(m: M.CtModel, extra=None):
    num, den = m.tf()
    d = {"structure": m.structure, "params": {k: float(v) for k, v in m.params.items()}, "d": int(m.d),
         "ts": float(m.ts), "tau_s": float(m.tau), "num": num.tolist(), "den": den.tolist(),
         "describe": m.describe()}
    if "w" in m.params:
        d["wn_hz"] = float(m.params["w"] / 2 / np.pi)
    d.update(extra or {})
    return d


def frf_of(segs, seg_s=10.24) -> Frf | None:
    if not segs:
        return None
    ts = segs[0].ts
    u = np.concatenate([s.u for s in segs])
    y = np.concatenate([s.y for s in segs])
    return h1(u, y, ts, seg_s=seg_s)


def plot_bode(fr: Frf | None, mods: list[tuple[str, M.CtModel]], path, ylabel, fmax=40.0, coh_min=0.6):
    fig, ax = P.fig(h=3.3, nrows=3, sharex=True, gridspec_kw={"height_ratios": [2, 2, 1]})
    f = np.logspace(-1, np.log10(fmax), 400)
    if fr is not None:
        b = fr.band(0.1, fmax)
        good = b.coh >= coh_min
        ax[0].loglog(b.f[good], np.abs(b.H[good]), ".", ms=2.0, color=P.DATA, label="ETFE (H1)")
        ax[1].semilogx(b.f[good], np.degrees(np.unwrap(np.angle(b.H)))[good], ".", ms=2.0, color=P.DATA)
        ax[2].semilogx(b.f, b.coh, color=P.DATA, lw=0.8)
        ax[2].axhline(coh_min, color=P.AXIS, lw=0.6)
    for i, (lab, m) in enumerate(mods):
        H = m.freqresp(f)
        ax[0].loglog(f, np.abs(H), color=P.color(i), ls=P.STYLES[i], label=lab)
        ax[1].semilogx(f, np.degrees(np.unwrap(np.angle(H))), color=P.color(i), ls=P.STYLES[i])
    ax[0].set_ylabel(ylabel)
    ax[1].set_ylabel("phase [deg]")
    ax[2].set_ylabel(r"$\gamma^2$")
    ax[2].set_ylim(0, 1.05)
    ax[2].set_xlabel("frequency [Hz]")
    ax[0].legend(loc="lower left", ncol=1)
    P.save(fig, path)


def plot_validation(seg: Segment, mods: list[tuple[str, M.CtModel]], path, ylabel, scale=1.0, window=None):
    t = seg.t
    sl = slice(None) if window is None else (t >= window[0]) & (t <= window[1])
    fig, ax = P.fig(h=2.6, nrows=2, sharex=True, gridspec_kw={"height_ratios": [1, 2]})
    ax[0].plot(t[sl], seg.u[sl] * 1e3, color=P.INK2, lw=0.7)
    ax[0].set_ylabel("$u$ [mm]")
    ax[1].plot(t[sl], seg.y[sl] * scale, color=P.DATA, lw=1.4, label="measured")
    for i, (lab, m) in enumerate(mods):
        yh = m.simulate(seg.u)
        fit = M.fit_percent(seg.y, yh)
        ax[1].plot(t[sl], yh[sl] * scale, color=P.color(i), ls=P.STYLES[i], label=f"{lab} (fit {fit:.1f} %)")
    ax[1].set_ylabel(ylabel)
    ax[1].set_xlabel("time [s]")
    fig.legend(*ax[1].get_legend_handles_labels(), loc="outside upper center", ncol=2)
    P.save(fig, path)


def plot_residuals(rt: dict, path):
    fig, ax = P.fig(h=2.2, nrows=2, sharex=True)
    for a, key, lab in ((ax[0], "ree", r"$R_{\varepsilon\varepsilon}(\ell)$"),
                        (ax[1], "reu", r"$R_{u\varepsilon}(\ell)$")):
        a.vlines(rt["lags"], 0, rt[key], color=P.color(0), lw=0.8)
        a.axhspan(-rt["band"], rt["band"], color=P.GRID, lw=0)
        a.set_ylabel(lab)
    ax[0].set_ylim(-0.3, 1.05)
    ax[1].set_xlabel(r"lag $\ell$ [PRBS clock periods, 10 ms]")
    P.save(fig, path)


def plot_delay_scan(tables: list[tuple[str, np.ndarray]], ts, path, marks: dict | None = None):
    """Normalised fit cost vs model delay; marks: label -> delay [ms] drawn as vertical lines
    (free-space servo delay, delay used by the contact model)."""
    fig, ax = P.fig(h=1.8)
    for i, (lab, tb) in enumerate(tables):
        c = tb[:, 1] / tb[:, 1].min()
        ax.plot(tb[:, 0] * ts * 1e3, c, color=P.color(i), ls=P.STYLES[i], marker="o", ms=2.5, label=lab)
    for j, (lab, ms) in enumerate((marks or {}).items()):
        if ms is not None:
            ax.axvline(ms, color=P.AXIS, lw=0.7, ls=P.STYLES[(j + 1) % len(P.STYLES)])
            ax.annotate(lab, (ms, 1.0), xytext=(3, 3 + 10 * j), textcoords="offset points", fontsize=6,
                        color=P.INK2)
    ax.set_xlabel(r"model delay $\tau = d\,T_s$ [ms]")
    ax.set_ylabel("normalised MSE")
    ax.legend(loc="upper center")
    P.save(fig, path)


def plot_step(mods: list[tuple[str, "M.CtModel"]], path, ylabel, t_end=0.5):
    """Unit-input step responses (the model's 1 mm step)."""
    fig, ax = P.fig(h=1.8)
    for i, (lab, m) in enumerate(mods):
        n = int(t_end / m.ts)
        y = m.simulate(np.full(n, 1e-3))
        ax.plot(np.arange(n) * m.ts * 1e3, y, color=P.color(i), ls=P.STYLES[i], label=lab)
    ax.set_xlabel("time [ms]")
    ax.set_ylabel(ylabel)
    ax.legend(loc="lower right")
    P.save(fig, path)


# ------------------------------------------------------------------ step 1: servo
def analyse_free(runs, hp, figdir, d_grid):
    est = segments(runs, FREE_EST, hp, output="x")
    val = segments(runs, FREE_VAL, hp, output="x")
    if not est and not val:
        return {}
    if not est:            # only bumps: estimate on their first 67 %
        est, val = val, []
    halves = [s.split() for s in est]
    e_u, e_y = [a.u for a, _ in halves], [a.y for a, _ in halves]
    val_all = [b for _, b in halves] + val
    best, table = M.delay_scan(e_u, e_y, est[0].ts, d_grid, "p2")
    rt = M.residual_tests(val_all[0].y - best.simulate(val_all[0].u), val_all[0].u, block=RES_BLOCK)
    res = model_dict(best, {"fit_val": model_eval(best, val_all), "fit_bump": model_eval(best, val) if val else None,
                            "n_val": len(val_all), "whiteness_out": rt["ree_out"], "indep_out": rt["reu_out"],
                            "delay_ms": best.tau * 1e3,
                            "est_runs": [s.name for s in est], "val_runs": [s.name for s in val]})
    plot_bode(frf_of(est), [("2nd order + delay", best)], figdir / "bode_free", "$|X/U|$ [m/m]")
    if val:
        plot_validation(val[0], [("2nd order + delay", best)], figdir / "compare_id1", "$x$ [mm]", scale=1e3)
    res["_scan"] = table
    return res


# ------------------------------------------------------------------ steps 2 and 3: contact plant
def fit_structure(e_u, e_y, ts, st, d_center, span, x0=None):
    grid = range(max(1, d_center - span), d_center + span + 1)
    return M.delay_scan(e_u, e_y, ts, grid, st, x0)


def creep_ratio(m) -> float:
    """Unit-step response at 2 s over its value at 0.1 s: > 1 means the force keeps rising under a held input.
    The tissue relaxes (step 0: force decays under a hold), so an upward creep is the robot servo slowly
    closing its sub-mm position error under load (contact_asym) -- a small-signal, nonlinear effect that a
    linear model would wrongly extend to the whole approach displacement."""
    n = int(2.0 / m.ts)
    y = m.simulate(np.ones(n))
    return float(y[-1] / y[int(0.1 / m.ts)])


def order_decision(table: pd.DataFrame, requested: str, fitted: dict | None = None) -> dict:
    """Order rule on the PRBS hold-out fit (fit_val): p2 if >= ORDER_RULE_FIT, else ORDER_ALT if it gains
    >= ORDER_MIN_GAIN points AND is physically admissible (step creep <= CREEP_MAX), else p2 (limitation).
    A structure given explicitly (--nominal p2 ...) overrides the rule."""
    fv = dict(zip(table.model, table.fit_val))
    p2, alt = float(fv.get("p2", np.nan)), float(fv.get(ORDER_ALT, np.nan))
    creep = creep_ratio(fitted[ORDER_ALT]) if fitted and ORDER_ALT in fitted else float("nan")
    if p2 >= ORDER_RULE_FIT:
        rule, why = "p2", f"p2 hold-out fit {p2:.1f} % >= {ORDER_RULE_FIT:.0f} %: 2nd order kept"
    elif alt - p2 < ORDER_MIN_GAIN:
        rule, why = "p2", (f"p2 hold-out fit {p2:.1f} % < {ORDER_RULE_FIT:.0f} %, but {ORDER_ALT} gains only "
                           f"{alt - p2:.1f} points: 2nd order kept (limitation)")
    elif not creep <= CREEP_MAX:
        rule, why = "p2", (f"p2 hold-out fit {p2:.1f} % < {ORDER_RULE_FIT:.0f} %; {ORDER_ALT} fits {alt:.1f} % "
                           f"(+{alt - p2:.1f}) but its step creeps x{creep:.2f} (> {CREEP_MAX:.2f}) between 0.1 s "
                           f"and 2 s: robot servo creep under load, not tissue (which relaxes): 2nd order kept "
                           f"(limitation, covered by the gain range and the DOB)")
    else:
        rule, why = ORDER_ALT, (f"p2 hold-out fit {p2:.1f} % < {ORDER_RULE_FIT:.0f} %; {ORDER_ALT} {alt:.1f} % "
                                f"(+{alt - p2:.1f} points >= {ORDER_MIN_GAIN:.0f}, creep x{creep:.2f})")
    chosen = rule if requested == "auto" else requested
    if chosen != rule:
        why += f"; overridden by --nominal {requested}"
    return {"rule_fit_pct": ORDER_RULE_FIT, "alt": ORDER_ALT, "alt_min_gain": ORDER_MIN_GAIN,
            "creep_max": CREEP_MAX, "alt_creep": creep, "p2_fit_val": p2, "alt_fit_val": alt,
            "rule": rule, "chosen": chosen, "requested": requested, "reason": why}


def static_fits(runs, prefixes=("id2_contact_bump", VALID)) -> pd.DataFrame:
    """Static check of the bump runs (raw, no detrend): least-squares f ~ u and f ~ x_meas over the whole
    excitation, push/pull gains from the settled hold levels (mean of the last 0.3 s of every 1 s hold, relative
    to the preceding rest level), and the largest command-to-measured lag |u - x_meas|."""
    rows = []
    for r in runs:
        if not r.attrs["ok"] or not r.attrs["session"].startswith(prefixes):
            continue
        s = r[r["phase"] == core.EXCITE]
        if s.empty or "x_meas" not in s or "exc" not in s:
            continue
        ts = float(np.median(np.diff(r["t"].to_numpy())))
        u = (s["u"] - s["u"].iloc[0]).to_numpy()
        x = (s["x_meas"] - s["x_meas"].iloc[0]).to_numpy()
        f = (s["f"] - s["f"].iloc[0]).to_numpy()
        row = {"run": r.attrs["name"], "session": r.attrs["session"]}
        for nm, v in (("u", u), ("x", x)):
            A = np.c_[v, np.ones_like(v)]
            c, *_ = np.linalg.lstsq(A, f, rcond=None)
            row[f"k_f{nm}_N_per_mm"] = c[0] * 1e-3
            row[f"fit_f{nm}"] = M.fit_percent(f, A @ c)
        exc = s["exc"].to_numpy()
        edges = np.flatnonzero(np.abs(np.diff(exc)) > 1e-9) + 1
        bounds = np.r_[0, edges, len(exc)]
        n_set = int(0.3 / ts)
        push, pull, back = [], [], []
        prev_rest = None
        for i0, i1 in zip(bounds[:-1], bounds[1:]):
            if i1 - i0 < n_set:
                continue
            lv, fm = exc[i0], float(f[i1 - n_set:i1].mean())
            if abs(lv) < 1e-9:
                if prev_rest is not None:
                    back.append(fm - prev_rest)
                prev_rest = fm
            elif prev_rest is not None:
                um = float(u[i1 - n_set:i1].mean())
                (push if lv > 0 else pull).append((fm - prev_rest) / um if abs(um) > 1e-6 else np.nan)
        row["k_push_N_per_mm"] = float(np.nanmean(push)) * 1e-3 if push else np.nan
        row["k_pull_N_per_mm"] = float(np.nanmean(pull)) * 1e-3 if pull else np.nan
        row["push_pull_ratio"] = row["k_push_N_per_mm"] / row["k_pull_N_per_mm"] if pull and push else np.nan
        row["rest_drift_N"] = float(np.sum(back)) if back else np.nan
        row["max_u_minus_x_mm"] = float(np.max(np.abs(u - x))) * 1e3
        rows.append(row)
    return pd.DataFrame(rows)


def plot_asym(runs, sf: pd.DataFrame, path):
    """u vs x_meas, the lag u - x_meas and f vs k u / k x (the run's own static least-squares gains) of the
    bump run with the best f~x fit: robot creep (x_meas trails u) and loading/unloading asymmetry."""
    if sf.empty:
        return
    best = sf.loc[sf["fit_fx"].idxmax()]
    name = best["run"]
    r = next(r for r in runs if r.attrs["name"] == name)
    s = r[r["phase"] == core.EXCITE]
    t = (s["t"] - s["t"].iloc[0]).to_numpy()
    u = (s["u"] - s["u"].iloc[0]).to_numpy() * 1e3
    x = (s["x_meas"] - s["x_meas"].iloc[0]).to_numpy() * 1e3
    f = (s["f"] - s["f"].iloc[0]).to_numpy()
    fig, ax = P.fig(h=3.4, nrows=3, sharex=True, gridspec_kw={"height_ratios": [1.2, 0.8, 1.6]})
    ax[0].plot(t, u, color=P.INK2, lw=0.8, label="$u$ (command)")
    ax[0].plot(t, x, color=P.color(0), lw=1.0, label="$x_{meas}$")
    ax[0].set_ylabel("[mm]")
    ax[0].legend(loc="upper right", ncol=2)
    ax[1].plot(t, u - x, color=P.color(1), lw=0.8)
    ax[1].set_ylabel("$u - x_{meas}$ [mm]")
    ku, kx = best["k_fu_N_per_mm"], best["k_fx_N_per_mm"]
    ax[2].plot(t, kx * x, color=P.color(2), lw=0.6, alpha=0.8, label=f"$k_x x_{{meas}}$ ({kx:.1f} N/mm)")
    ax[2].plot(t, ku * u, color=P.color(0), ls=P.STYLES[1], lw=1.0, label=f"$k_u u$ ({ku:.1f} N/mm)")
    ax[2].plot(t, f, color=P.DATA, lw=1.4, label="$f$ measured")
    ax[2].set_ylabel("$f$ [N]")
    ax[2].set_xlabel("time [s]")
    ax[2].legend(loc="lower left", ncol=3, fontsize=6)
    ax[0].set_title(name, fontsize=7)
    P.save(fig, path)


def analyse_contact(runs, hp, figdir, d_grid, nominal_struct="auto", nominal_from="prbs", d_fixed=None):
    """Steps 2-3. nominal_from='prbs': estimate on the 15 N PRBS runs only (67 % / 33 % hold-out), the bump
    runs and the other-F0 PRBS runs are validation (simulated, no refit); 'all': every id2 run split 67/33.
    d_fixed: delay [samples] imposed on every structure (the scan is still computed for the figure)."""
    contact = segments(runs, CONTACT, hp)
    if not contact:
        return {}
    ts = contact[0].ts
    prbs = [s for s in contact if s.meta["session"] == PRBS_NOMINAL]
    if nominal_from == "prbs" and prbs:
        est_all = prbs
        val_sets = {"bump": [s for s in contact if "bump" in s.meta["session"]],
                    "prbs_F0": [s for s in contact if "prbs" in s.meta["session"] and s.meta["session"] != PRBS_NOMINAL]}
    else:
        nominal_from = "all"
        est_all, val_sets = contact, {"bump": [], "prbs_F0": []}
    halves = [s.split() for s in est_all]
    e_u, e_y = [a.u for a, _ in halves], [a.y for a, _ in halves]
    e_n = sum(len(v) for v in e_y)
    val2 = [b for _, b in halves]
    val3 = segments(runs, VALID, hp)
    val_bump, val_f0 = val_sets["bump"], val_sets["prbs_F0"]
    val = val2 + val_bump + val_f0 + val3

    # delay scan with the reference 2nd-order structure, then local scans for the others
    p2_scan, scan = M.delay_scan(e_u, e_y, ts, d_grid, "p2")
    p2 = p2_scan if d_fixed is None else M.fit_ct(e_u, e_y, ts, "p2", int(d_fixed), dict(p2_scan.params))
    rows, fitted = [], {}

    def ev(m, segs):
        return model_eval(m, segs) if segs else np.nan

    def row(name, label, m, n_par, d, tau_ms, describe):
        e = np.concatenate([yy - m.simulate(uu) for uu, yy in zip(e_u, e_y)])
        rt = M.residual_tests(val[0].y - m.simulate(val[0].u), val[0].u, block=RES_BLOCK)
        return {"model": name, "label": label, "n_par": n_par, "d": d, "tau_ms": tau_ms,
                "fit_est": float(np.mean([M.fit_percent(yy, m.simulate(uu)) for uu, yy in zip(e_u, e_y)])),
                "fit_val": model_eval(m, val2), "fit_bump": ev(m, val_bump), "fit_F0": ev(m, val_f0),
                "fit_id3": ev(m, val3), "aic": M.aic(e, n_par), "fpe": M.fpe(e, n_par),
                "white_out": rt["ree_out"], "indep_out": rt["reu_out"], "describe": describe}

    for st in STRUCTURES:
        x0 = {"K": p2.params["K"], "w": p2.params["w"], "zeta": p2.params["zeta"]}
        if st == "p1":
            x0 = {"K": p2.params["K"], "p": p2.params["w"] / 2}
        if st == "p2":
            m = p2
        else:
            m, _ = fit_structure(e_u, e_y, ts, st, p2.d, 0 if d_fixed is not None else 6, x0)
        fitted[st] = m
        rows.append(row(st, STRUCT_LABEL[st], m, m.n_params + 1, m.d, m.tau * 1e3, m.describe()))
    # discrete black-box references at the p2 delay
    u_cat, y_cat = np.concatenate(e_u), np.concatenate(e_y)
    for name, dm in (("arx221", M.arx(u_cat, y_cat, 2, 2, p2.d, ts)), ("oe221", M.oe(u_cat, y_cat, 2, 2, p2.d, ts))):
        rows.append(row(name, STRUCT_LABEL[name], dm, dm.n_params + 1, dm.d, dm.d * ts * 1e3,
                        f"b={np.round(dm.b, 6).tolist()} a={np.round(dm.a, 6).tolist()}"))
    table = pd.DataFrame(rows)
    order = order_decision(table, nominal_struct, fitted)
    nominal_struct = order["chosen"]

    # per-run fits (spread across runs / sites / potatoes); a run fitted alone with a diverging pole is flagged
    nom = fitted[nominal_struct]
    x0 = dict(nom.params)
    per_run = []
    est_names = {s.name for s in est_all}
    for s in contact + val3:
        m = M.fit_ct(s.u, s.y, ts, nominal_struct, nom.d, x0)
        pr = {k: float(v) for k, v in m.params.items()}
        diverged = pr.get("w", 0.0) > DIVERGED_W or pr.get("zeta", 0.0) > DIVERGED_ZETA
        per_run.append({"run": s.name, "session": s.meta["session"],
                        "role": "estimation" if s.name in est_names else "validation",
                        "f_mean": s.meta["f_mean"], "d": m.d, **pr,
                        "K_ratio": pr["K"] / nom.params["K"],
                        "fit_own": M.fit_percent(s.y, m.simulate(s.u)),
                        "fit_nominal": M.fit_percent(s.y, nom.simulate(s.u)),
                        "flag": "diverged" if diverged else ""})
    per_run = pd.DataFrame(per_run)
    sf = static_fits(runs)

    # figures (compare = MATLAB compare: measured vs simulated model output, fit % in the legend)
    best_aic = table.loc[table[table.model.isin(STRUCTURES)]["aic"].idxmin(), "model"]
    show = list(dict.fromkeys([nominal_struct] + [s for s in ("p2", "p1", best_aic) if s != nominal_struct]))[:3]
    mods = [(STRUCT_LABEL[s], fitted[s]) for s in show]
    plot_bode(frf_of([s for s in contact if "prbs" in s.meta["session"]] or contact), mods,
              figdir / "bode_contact", "$|F/U|$ [N/m]")
    plot_validation(val2[0], mods, figdir / "compare_id2_prbs", "$f$ [N]", window=(0.0, min(8.0, val2[0].t[-1])))
    bump2 = val_bump or [s for s in val2 if "bump" in s.meta["session"]] or val2
    plot_validation(bump2[0], mods, figdir / "compare_id2", "$f$ [N]", window=(0.0, min(8.0, bump2[0].t[-1])))
    if val3:
        plot_validation(val3[0], mods, figdir / "compare_id3", "$f$ [N]", window=(0.0, min(16.0, val3[0].t[-1])))
    plot_step(mods, figdir / "step_contact", "$f$ [N] (1 mm step)")
    plot_asym(runs, sf, figdir / "contact_asym")
    rt = M.residual_tests(val[0].y - nom.simulate(val[0].u), val[0].u, block=RES_BLOCK)
    plot_residuals(rt, figdir / "residuals_contact")
    resid = np.concatenate([s.y - nom.simulate(s.u) for s in val])
    nrow = table.loc[table.model == nominal_struct].iloc[0]
    fin = lambda v: None if v is None or not np.isfinite(v) else float(v)  # noqa: E731
    return {"nominal": model_dict(nom, {"fit_est": float(nrow.fit_est), "fit_val": float(nrow.fit_val),
                                        "fit_bump": fin(nrow.fit_bump), "fit_F0": fin(nrow.fit_F0),
                                        "fit_id3": fin(nrow.fit_id3), "nominal_from": nominal_from,
                                        "delay_fixed": d_fixed is not None,
                                        "n_val": len(val), "n_est": e_n, "resid_var_val": float(np.var(resid)),
                                        "est_runs": [s.name for s in est_all],
                                        "val_runs": [s.name for s in val_bump + val_f0 + val3]}),
            "table": table, "per_run": per_run, "static": sf, "_scan": scan, "best_aic": best_aic,
            "order": order, "delay_scan_ms": p2_scan.tau * 1e3, "_segs": (est_all, val3), "_model": nom}


def spread_of(per_run: pd.DataFrame, nom_K: float, static: pd.DataFrame | None = None) -> dict:
    """Parameter spread over the per-run fits. K over every run (the static gain is identifiable even when a
    lone bump run lets the poles diverge), the other parameters over the non-diverged runs only.
    K.ratio_min/max: per-run K over the nominal K. static: push/pull gains of the bump runs over the nominal K
    (loading/unloading asymmetry). gate_K = the union of both: the stiffness range of the robustness gate."""
    out = {}
    if static is not None and not static.empty:
        ks = pd.concat([static["k_push_N_per_mm"], static["k_pull_N_per_mm"]]).dropna() * 1e3
        if not ks.empty:
            out["K_static"] = {"min": float(ks.min()), "max": float(ks.max()), "ratio_min": float(ks.min() / nom_K),
                               "ratio_max": float(ks.max() / nom_K), "n": int(len(static)),
                               "push_pull_ratio": float(static["push_pull_ratio"].mean())}
    if per_run.empty:
        return out
    ok = per_run[per_run["flag"] != "diverged"]
    for col in [c for c in ("K", "w", "zeta", "z", "zr", "pr") if c in per_run]:
        src = per_run if col == "K" else ok
        if src.empty:
            continue
        out[col] = {"mean": float(src[col].mean()), "std": float(src[col].std(ddof=0)),
                    "min": float(src[col].min()), "max": float(src[col].max()), "n": int(len(src))}
    if "K" in out:
        out["K"]["ratio_min"] = out["K"]["min"] / nom_K
        out["K"]["ratio_max"] = out["K"]["max"] / nom_K
        lo, hi = out["K"]["ratio_min"], out["K"]["ratio_max"]
        if "K_static" in out:
            lo, hi = min(lo, out["K_static"]["ratio_min"]), max(hi, out["K_static"]["ratio_max"])
        out["gate_K"] = [round(lo, 3), round(hi, 3)]
    out["n_diverged"] = int((per_run["flag"] == "diverged").sum())
    return out


# ------------------------------------------------------------------ state space + MATLAB cross-check
def state_space(plant: dict) -> dict:
    from mec799.design.plant import NominalPlant
    pl = NominalPlant(np.array(plant["num"], float), np.array(plant["den"], float), int(plant["d"]), float(plant["ts"]))
    Ac, Bc, Cc, Dc = pl.ss_c()
    Ad, Bd, Cd = pl.ss_d()
    return {"note": "x = [f, f'/w0, ...] (scaled observability form), y = f [N], u [m]; discrete: ZOH Ts, "
                    "input delay d samples (u[k-d])",
            "w0": pl.w0, "Ac": Ac.tolist(), "Bc": Bc.ravel().tolist(), "Cc": Cc.ravel().tolist(),
            "Dc": float(np.asarray(Dc).ravel()[0]), "Ad": Ad.tolist(), "Bd": Bd.ravel().tolist(),
            "Cd": Cd.ravel().tolist(), "d": pl.d, "ts": pl.ts,
            "poles_s": [[float(p.real), float(p.imag)] for p in np.roots(pl.den)],
            "poles_z": [[float(p.real), float(p.imag)] for p in np.linalg.eigvals(Ad)]}


MATLAB = """%% Cross-check of the step-4 fit with the System Identification Toolbox (generated by mec799.sysid.cli)
%% id2.csv: estimation runs (step 2), id3.csv: other potato (step 3). Columns: t [s], u [m], y = f [N], run.
Ts = {ts};
e = readtable('id2.csv'); v = readtable('id3.csv');
est = iddata(e.y, e.u, Ts);
opt = tfestOptions('InitialCondition', 'zero');
G = tfest(est, 2, 0, NaN, opt);            % 2 poles, no zero, delay estimated
disp(G); fprintf('delay %.1f ms\n', G.IODelay * 1e3);
% python result: K = {K:.6g} N/m, wn = {wn:.4g} rad/s, zeta = {zeta:.4g}, tau = {tau:.4g} s, fit_val = {fit:.2f} %
Gp = tf({K:.9g} * {wn:.9g}^2, [1, 2 * {zeta:.9g} * {wn:.9g}, {wn:.9g}^2], 'IODelay', {tau:.9g});
figure; compare(est, G, Gp);
if height(v) > 0
    val = iddata(v.y, v.u, Ts);
    figure; compare(val, G, Gp);
end
"""


def export_matlab(est, val3, nom, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    for name, segs in (("id2", est), ("id3", val3)):
        rows = [pd.DataFrame({"t": s.t, "u": s.u, "y": s.y, "run": s.name}) for s in segs]
        (pd.concat(rows) if rows else pd.DataFrame(columns=["t", "u", "y", "run"])).to_csv(
            out / f"{name}.csv", index=False, float_format="%.9g")
    p = nom.params
    (out / "tfest_check.m").write_text(MATLAB.format(ts=nom.ts, K=p["K"], wn=p.get("w", float("nan")),
                                                     zeta=p.get("zeta", float("nan")), tau=nom.tau,
                                                     fit=model_eval(nom, val3) if val3 else float("nan")))


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "sysid")
    ap.add_argument("--nominal", default="auto", choices=["auto"] + STRUCTURES,
                    help="auto: order rule (p2 if its PRBS hold-out fit >= 75 %%, else p2z1r if it gains >= 5 points)")
    ap.add_argument("--nominal-from", default="prbs", choices=["prbs", "all"],
                    help="prbs: estimate on the 15 N PRBS runs only, bump runs are validation; all: every id2 run")
    ap.add_argument("--tau-contact", default=None,
                    help="fix the contact delay: 'servo' (step-1 delay) or a value in ms (default: delay scan)")
    ap.add_argument("--hp", type=float, default=0.05, help="zero-phase high-pass on u and y of PRBS runs [Hz] (0: off)")
    ap.add_argument("--dmin", type=int, default=2)
    ap.add_argument("--dmax", type=int, default=30)
    a = ap.parse_args(argv)
    figdir = a.out / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    for old in figdir.glob("*"):
        old.unlink()
    runs = discover(a.runs)
    print(f"{len(runs)} runs in {a.runs}")
    for r in runs:
        print(f"  {r.attrs['name']:<48s} {r.attrs['session']:<20s} {'ok' if r.attrs['ok'] else 'FAULT'}")
    d_grid = range(a.dmin, a.dmax + 1)

    summary = {"runs": [{"name": r.attrs["name"], "session": r.attrs["session"], "ok": r.attrs["ok"]} for r in runs],
               "highpass_hz": a.hp}
    print("\n[step 0] noise (id0)")
    noise = analyse_noise(runs, figdir)
    summary["noise"] = noise
    if noise:
        print(f"  f std {noise['f_std']:.4f} N (raw {noise['f_raw_std']:.4f}), R_v {noise['R_v']:.3g} N^2, "
              f"relaxation tau {noise['relaxation']['tau_s']:.2f} s, df {noise['relaxation']['delta_f']:.2f} N")
    else:
        print("  no id0 runs")
    print("\n[step 1] robot delay / servo (id1)")
    free = analyse_free(runs, a.hp, figdir, d_grid)
    scans = []
    if free:
        scans.append(("free space ($u\\to x$)", free.pop("_scan")))
        summary["servo"] = free
        print(f"  {free['describe']}, delay {free['delay_ms']:.1f} ms, fit_val {free['fit_val']:.1f} %")
    else:
        print("  no id1 runs")
    print("\n[steps 2-3] contact model (id2, id3)")
    ts_run = float(runs[0]["t"].diff().median()) if runs else 0.002
    d_fixed = None
    if a.tau_contact:
        ms = free.get("delay_ms") if a.tau_contact == "servo" else float(a.tau_contact)
        if ms is None:
            raise SystemExit("--tau-contact servo needs the step-1 (id1) runs")
        d_fixed = max(1, int(round(ms * 1e-3 / ts_run)))
        print(f"  contact delay fixed to {d_fixed} samples ({d_fixed * ts_run * 1e3:.1f} ms, --tau-contact {a.tau_contact})")
    contact = analyse_contact(runs, a.hp, figdir, d_grid, a.nominal, a.nominal_from, d_fixed)
    if not contact:
        print("  no id2 runs: model.json is not written")
    else:
        scans.append(("contact ($u\\to f$)", contact.pop("_scan")))
        est, val3 = contact.pop("_segs")
        nom = contact.pop("_model")
        contact["table"].to_csv(a.out / "order_table.csv", index=False, float_format="%.6g")
        contact["per_run"].to_csv(a.out / "per_run.csv", index=False, float_format="%.6g")
        contact["static"].to_csv(a.out / "static_fit.csv", index=False, float_format="%.4g")
        pr = contact["per_run"]
        plant = contact["nominal"]
        spread = spread_of(pr, plant["params"]["K"], contact["static"])
        order = contact["order"]
        delay = {"servo_ms": free.get("delay_ms") if free else None, "contact_scan_ms": contact["delay_scan_ms"],
                 "contact_used_ms": plant["tau_s"] * 1e3, "fixed": d_fixed is not None,
                 "note": "free-space servo delay (step 1) vs contact delay (step 2 scan); the contact model "
                         "delay is the scan minimum unless --tau-contact fixes it"}
        ss = state_space(plant)
        pp = plant["params"]
        tf = {"K_N_per_mm": pp["K"] * 1e-3, "tau_ms": plant["tau_s"] * 1e3, "wn_hz": plant.get("wn_hz"),
              "wn_rad_s": pp.get("w"), "zeta": pp.get("zeta"), "fit_est": plant["fit_est"],
              "fit_val": plant["fit_val"], "fit_bump": plant["fit_bump"], "fit_F0": plant["fit_F0"],
              "fit_id3": plant["fit_id3"], "structure": plant["structure"], "nominal_from": plant["nominal_from"],
              "servo_delay_ms": free.get("delay_ms") if free else None,
              "servo_fit_val": free.get("fit_val") if free else None,
              "noise_std_N": noise.get("f_std") if noise else None}
        g = f"G(s) {plant['structure']}"
        src = "id2 15 N PRBS" if plant["nominal_from"] == "prbs" else "id2 all runs"
        fit_table = pd.DataFrame([
            {"step": 1, "model": "G_r(s) servo u->x", "data": "id1 (validation)", "fit_pct": free.get("fit_val") if free else None},
            {"step": 2, "model": g, "data": f"{src} estimation (first 67 %)", "fit_pct": plant["fit_est"]},
            {"step": 2, "model": g, "data": f"{src} hold-out (last 33 %)", "fit_pct": plant["fit_val"]},
            {"step": 2, "model": g, "data": "id2 bump runs (no refit)", "fit_pct": plant["fit_bump"]},
            {"step": 2, "model": g, "data": "id2 PRBS other F0 (no refit)", "fit_pct": plant["fit_F0"]},
            {"step": 3, "model": g, "data": "id3 other potato (no refit)", "fit_pct": plant["fit_id3"]}])
        fit_table.to_csv(a.out / "fit_table.csv", index=False, float_format="%.4g")
        summary["contact"] = {"nominal": plant, "best_aic": contact["best_aic"], "spread": spread, "order": order,
                              "delay": delay, "static_fit": contact["static"].to_dict("records"),
                              "order_table": contact["table"].drop(columns="describe").to_dict("records")}
        summary["tf"] = tf
        model = {"plant": plant, "tf": tf, "ss": ss, "R_v": noise.get("R_v") if noise else None,
                 "relaxation": noise.get("relaxation") if noise else None, "servo": summary.get("servo"),
                 "spread": spread, "order": order, "delay": delay, "source": str(a.runs)}
        (a.out / "model.json").write_text(json.dumps(model, indent=2, default=float))
        export_matlab(est, val3, nom, a.out / "matlab")
        print(contact["table"][["model", "n_par", "tau_ms", "fit_est", "fit_val", "fit_bump", "fit_F0", "fit_id3", "aic",
                                "white_out", "indep_out"]].to_string(index=False, float_format=lambda v: f"{v:.3g}"))
        nan = lambda v: float("nan") if v is None else v  # noqa: E731
        print(f"\norder rule: {order['reason']} -> nominal {order['chosen']}")
        print(f"G(s) [{plant['describe']}]: K = {tf['K_N_per_mm']:.3f} N/mm, tau = {tf['tau_ms']:.1f} ms "
              f"(scan {delay['contact_scan_ms']:.0f} ms, servo {nan(delay['servo_ms']):.0f} ms)")
        print(f"fit: estimation {plant['fit_est']:.1f} %, hold-out {plant['fit_val']:.1f} %, bump {nan(plant['fit_bump']):.1f} %, "
              f"other F0 {nan(plant['fit_F0']):.1f} %, other potato {nan(plant['fit_id3']):.1f} %")
        if "K" in spread:
            print(f"K spread: per-run {spread['K']['min'] * 1e-3:.1f}-{spread['K']['max'] * 1e-3:.1f} N/mm = "
                  f"{spread['K']['ratio_min']:.2f}-{spread['K']['ratio_max']:.2f} x nominal "
                  f"({spread['n_diverged']} diverged per-run fits); gate K range {spread['gate_K']}")
        if not pr.empty:
            print("\nper run:\n" + pr.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
        if not contact["static"].empty:
            print("\nstatic fits (bump runs):\n" + contact["static"].to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    if scans:
        marks = {}
        if free:
            marks[f"servo {free['delay_ms']:.0f} ms"] = free["delay_ms"]
        if contact:
            marks[f"contact model {contact['nominal']['tau_s'] * 1e3:.0f} ms"] = contact["nominal"]["tau_s"] * 1e3
        plot_delay_scan(scans, runs[0]["t"].diff().median(), figdir / "delay_scan", marks)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"\nwritten: {a.out}/model.json, summary.json, fit_table.csv, order_table.csv, per_run.csv, static_fit.csv, "
          f"figures/, matlab/")


if __name__ == "__main__":
    main()
