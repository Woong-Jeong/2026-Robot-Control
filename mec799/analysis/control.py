"""E4-E6 robot results: static-contact control sessions (ctl_*) per controller, next to the simulated prediction.

    python -m mec799.analysis.control data/runs --sim results/sim/gui --out results/control

Every controller hunts on the robot at 1.2-2 Hz (the arm sticks while u integrates, then jumps: joint
stick-slip; x_meas follows only part of u). Raw overshoot / 5 % settling then measure the hunting, not the
step, so the table carries hunting-aware metrics next to the raw ones:
  hunt_amp_N   sine amplitude of the force error in 0.8-3 Hz (sqrt 2 x band RMS), hunt_hz its peak
  x_follow     band RMS of x_meas / band RMS of u in 0.8-3 Hz (1 = the arm follows the command)
  level_err_N  mean |r - f| over the last 1 s of every reference level (steady-state error, hunting averaged)
  dist_mean_N  |mean error| while the 0.3 mm disturbance is on (from 0.5 s after the step), dist_peak_avg_N the
               peak of the error averaged over one hunting period (0.67 s)
  sine_rej     force error amplitude at the disturbance frequency / open-loop force (K x 0.1 mm)
Measured loop margins (margins.csv): the plant FRF u -> f measured on the static open-loop PRBS runs
(id2_contact_prbs, excitation as instrument, 4 s segments) replaces the nominal p2 in the loop gain
L = -P Ky / (1 - z^-1 Ka) of every session controller; crossover, phase margin and min |1 + L| from the model
and from the measured P are listed next to the robot hunting amplitude. The nominal p2 overestimates the
gain at 1-3 Hz (about 15 vs 11 N/mm) and misses 20-30 deg of lag there (the arm follows only 30-50 % of u
under the contact load), so the real crossovers fall to 1.3-1.8 Hz, the hunting frequency.
Outputs: control_runs.csv (one row per run, robot and sim), control_table.csv (scenario x controller,
robot mean / std / n and sim), margins.csv, control.json, figures/<scenario>.{png,pdf},
figures/ctl_hunting.{png,pdf}, figures/plant_measured.{png,pdf}
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, csd, sosfiltfilt, welch

from mec799 import config as C
from mec799 import core
from mec799.analysis import metrics as Mt

ROOT = Path(__file__).resolve().parents[2]
HUNT_BAND = (0.8, 3.0)
AVG_S = 0.67                 # one hunting period (1.5 Hz)
SCENARIOS = ("ctl_force_steps", "ctl_kalman", "ctl_dist_step", "ctl_dist_sine", "ctl_dist_sine2")
SCEN_KO = {"ctl_force_steps": "E4 힘 step", "ctl_kalman": "E5 칼만 튜닝", "ctl_dist_step": "E6 외란 step 0.3 mm",
           "ctl_dist_sine": "E6 외란 sine 0.5 Hz", "ctl_dist_sine2": "E6 외란 sine 2 Hz"}
TABLE_COLS = ["rmse", "hunt_amp_N", "hunt_hz", "x_follow", "level_err_N", "rise_s", "overshoot_pct", "settling_s",
              "dist_peak_e", "dist_peak_avg_N", "dist_mean_N", "sine_e_amp", "sine_rej", "sat_ratio"]


def parse_name(stem: str) -> tuple[str, str]:
    """ctl_force_steps__C4 / ctl_force_steps_C4_p6C_r1 / ctl_kalman__C4_hi -> (scenario, controller)."""
    stem = re.sub(r"_\d{8}_\d{6}$", "", stem)
    stem = re.sub(r"_(identified|physical|linear)$", "", stem)
    stem = re.sub(r"_p\d+[A-Z]_r\d+$", "", stem)
    if "__" in stem:
        sc, ctrl = stem.split("__", 1)
        return sc, ctrl
    for sc in sorted(SCENARIOS, key=len, reverse=True):
        if stem.startswith(sc + "_"):
            return sc, stem[len(sc) + 1:]
    return stem, ""


def _band(x, ts, band=HUNT_BAND):
    sos = butter(2, band, btype="band", fs=1.0 / ts, output="sos")
    return sosfiltfilt(sos, x)


def hunting(s: pd.DataFrame, ts: float, skip_s=1.0) -> dict:
    m = s["tc"].to_numpy() >= skip_s
    e = (s["f"] - s["r"]).to_numpy()[m]
    if len(e) < int(2.0 / ts):
        return {}
    eb = _band(e, ts)
    fq, p = welch(e - e.mean(), fs=1.0 / ts, nperseg=min(len(e), 2048))
    b = (fq >= HUNT_BAND[0]) & (fq <= HUNT_BAND[1])
    out = {"hunt_amp_N": float(np.sqrt(2) * eb.std()), "hunt_hz": float(fq[b][np.argmax(p[b])])}
    if "x_meas" in s:
        ub = _band(s["u"].to_numpy()[m], ts)
        xb = _band(s["x_meas"].to_numpy()[m], ts)
        out["x_follow"] = float(xb.std() / max(ub.std(), 1e-12))
    return out


def level_error(s: pd.DataFrame, last_s=1.0) -> float:
    t, r, f = s["tc"].to_numpy(), s["r"].to_numpy(), s["f"].to_numpy()
    edges = [0] + list(np.where(np.abs(np.diff(r)) > 0.5)[0] + 1) + [len(r)]
    errs = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = np.zeros(len(r), bool)
        m[a:b] = True
        m &= t >= t[b - 1] - last_s
        if m.sum() > 10:
            errs.append(abs(np.mean(r[m] - f[m])))
    return float(np.mean(errs)) if errs else float("nan")


def dist_step_avg(s: pd.DataFrame, ts: float) -> dict:
    d = s["dist"].to_numpy()
    jumps = np.where(np.abs(np.diff(d)) > 1e-5)[0] + 1
    if not len(jumps):
        return {}
    i0 = jumps[0]
    i1 = jumps[1] if len(jumps) > 1 else len(d)
    e = (s["r"] - s["f"]).to_numpy()
    n = max(1, int(round(AVG_S / ts)))
    ea = np.convolve(e, np.ones(n) / n, mode="same")
    k = i0 + int(round(0.5 / ts))
    return {"dist_peak_avg_N": float(np.max(np.abs(ea[i0:i1]))),
            "dist_mean_N": float(abs(np.mean(e[k:i1]))) if i1 > k else float("nan")}


def run_metrics(df: pd.DataFrame, kv: dict | None, K_nom: float) -> dict:
    out = {"fault": core.FAULTS[int(df["fault"].iloc[-1])]}
    if out["fault"] != "OK" or (df["phase"] == core.CONTROL).sum() < 500:
        return out
    ts = float(np.median(np.diff(df["t"])))
    m = Mt.control_metrics(df, kv)
    out.update({k: m.get(k) for k in ("rmse", "iae", "max_abs_e", "f_max", "sat_ratio", "dist_peak_e",
                                       "dist_recovery_s", "sine_e_amp", "sine_u_amp_mm")})
    steps = [st for st in m.get("steps", []) if abs(st.get("to", 0) - st.get("from", 0)) > 1]
    if steps:
        out["overshoot_pct"] = float(np.mean([st["overshoot_pct"] for st in steps]))
        out["rise_s"] = float(np.nanmean([st["rise_s"] for st in steps]))
        st_s = [st["settling_s"] for st in steps]
        out["settling_s"] = float(np.nanmean(st_s)) if np.isfinite(st_s).any() else float("nan")
        out["settled_frac"] = float(np.mean(np.isfinite(st_s)))
    if m.get("sine_e_amp") is not None and m.get("sine_dist_amp_mm"):
        out["sine_rej"] = m["sine_e_amp"] / (K_nom * m["sine_dist_amp_mm"])
    s = Mt.control_segment(df)
    out.update(hunting(s, ts))
    out["level_err_N"] = level_error(s)
    out.update(dist_step_avg(s, ts))
    return out


def collect(runs_dir: Path, sim_dir: Path | None, K_nom: float) -> pd.DataFrame:
    rows = []
    for src, folder in (("robot", runs_dir), ("sim", sim_dir)):
        if folder is None or not Path(folder).exists():
            continue
        files = sorted(Path(folder).rglob("ctl_*.csv"))
        if src == "sim":   # latest identified-plant run per session
            latest = {}
            for f in files:
                if "_identified_" in f.stem:
                    latest[f.stem.split("_identified_")[0]] = f
            files = list(latest.values())
        for f in files:
            df = pd.read_csv(f)
            jp = f.with_suffix(".json")
            meta = json.loads(jp.read_text()) if jp.exists() else {}
            kv = C.parse(meta["session_text"]) if meta.get("session_text") else None
            stem = Path(meta.get("session_file", "")).stem or f.stem
            sc, ctrl = parse_name(stem)
            pm = re.search(r"_p(\d+)([A-Z])_r(\d+)", f.stem)
            row = {"source": src, "run": f.stem, "scenario": sc, "controller": ctrl,
                   "potato": pm.group(1) if pm else "", "site": pm.group(2) if pm else ""}
            try:
                row.update(run_metrics(df, kv, K_nom))
            except Exception as e:  # noqa: BLE001
                row["error"] = str(e)
            rows.append(row)
    return pd.DataFrame(rows)


def table(runs: pd.DataFrame) -> pd.DataFrame:
    ok = runs[runs["fault"] == "OK"]
    out = []
    for (sc, ctrl), g in ok.groupby(["scenario", "controller"], sort=False):
        rb, sm = g[g.source == "robot"], g[g.source == "sim"]
        row = {"scenario": sc, "controller": ctrl, "n": len(rb)}
        for c in TABLE_COLS:
            if c in g and pd.to_numeric(g[c], errors="coerce").notna().any():
                v = pd.to_numeric(rb[c], errors="coerce")
                row[f"{c}_mean"], row[f"{c}_std"] = float(v.mean()), float(v.std())
                row[f"{c}_sim"] = float(pd.to_numeric(sm[c], errors="coerce").mean()) if len(sm) else np.nan
        out.append(row)
    tb = pd.DataFrame(out)
    order = {s: i for i, s in enumerate(SCENARIOS)}
    return tb.sort_values(["scenario", "controller"], key=lambda c: c.map(order) if c.name == "scenario" else c)


FRF_SESSION = "id2_contact_prbs"
FRF_SEG_S = 4.096
MARGIN_CTRLS = ("C0", "C2", "C3", "C4", "C5", "C4_lo", "C4_hi")


def measured_plant(runs_dir: Path, ts: float, session=FRF_SESSION, band=(0.4, 25.0)):
    """u -> f FRF over the EXCITE phase of the good open-loop PRBS runs: S_ef / S_eu summed over runs."""
    acc, n = {}, 0
    nper = int(round(FRF_SEG_S / ts))
    for f in sorted(Path(runs_dir).rglob(f"{session}_p*.csv")):
        d = pd.read_csv(f)
        s = d[d["phase"] == core.EXCITE]
        if int(d["fault"].iloc[-1]) != 0 or len(s) < 2 * nper:
            continue
        kw = dict(fs=1.0 / ts, window="hann", nperseg=nper, noverlap=nper // 2, detrend="linear")
        for k, col in (("eu", "u"), ("ef", "f"), ("ex", "x_meas")):
            fr, P = csd(s["exc"].to_numpy(), s[col].to_numpy(), **kw)
            acc[k] = acc.get(k, 0) + P
        n += 1
    if not n:
        return None
    m = (fr >= band[0]) & (fr <= band[1])
    return {"f": fr[m], "P": (acc["ef"] / acc["eu"])[m], "ux": (acc["ex"] / acc["eu"])[m], "runs": n}


def session_lti(sessions_dir: Path, name: str, ts: float):
    from mec799.design import controllers as K
    if name == "C0":
        from mec799.design.sessions import C0_PARAMS
        return K.Admittance(C0_PARAMS["adm.mass"], C0_PARAMS["adm.damping"], C0_PARAMS["adm.stiffness"], ts).lti()
    for p in sorted(Path(sessions_dir).glob(f"ctl_*__{name}.cfg")):
        kv = C.parse(p.read_text())
        n = int(kv["lti.n"][0])
        return (np.array(kv["lti.A"]).reshape(n, n), np.array(kv["lti.B"]).reshape(n, 4),
                np.array(kv["lti.C"]).reshape(n), np.array(kv["lti.D"]).reshape(4))
    return None


def measured_margins(runs_dir: Path, model_path: Path, sessions_dir: Path, hunt: dict) -> tuple[pd.DataFrame, dict | None]:
    from mec799.design import analysis as DA
    from mec799.design.cli import load_model
    pl, _ = load_model(str(model_path))
    ts = pl.ts
    meas = measured_plant(runs_dir, ts)
    if meas is None:
        return pd.DataFrame(), None
    f, P = meas["f"], meas["P"]
    z = np.exp(2j * np.pi * f * ts)
    fd = np.logspace(np.log10(f[0]), np.log10(f[-1]), 600)
    rows = []
    for nm in MARGIN_CTRLS:
        lti = session_lti(sessions_dir, nm, ts)
        if lti is None:
            continue
        L = -P * DA.lti_freq(lti, f, ts, 1) / (1.0 - DA.lti_freq(lti, f, ts, 2) / z)
        mm, me = DA.margins(DA.loop_gain(pl, lti, fd), fd), DA.margins(L, f)
        rows.append({"controller": nm, "fc_model_hz": mm["f_c"], "pm_model_deg": mm["pm_deg"],
                     "vm_model": mm["vector_margin"], "fc_meas_hz": me["f_c"], "pm_meas_deg": me["pm_deg"],
                     "vm_meas": me["vector_margin"], "hunt_amp_N": hunt.get(nm, np.nan)})
    meas["P_model"] = np.array([complex(v) for v in pl_freq(pl, f)])
    return pd.DataFrame(rows), meas


def pl_freq(pl, f):
    """Nominal plant (with the delay) at f, from the discrete augmented model used in the loop gain."""
    z = np.exp(2j * np.pi * np.asarray(f) * pl.ts)
    Aa, Ba, Ca = pl.augmented()
    I = np.eye(Aa.shape[0])
    return np.array([(Ca @ np.linalg.solve(zk * I - Aa, Ba))[0, 0] for zk in z])


def plot_plant(meas: dict, mg: pd.DataFrame, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.8))
    f = meas["f"]
    ax[0].semilogx(f, np.abs(meas["P"]) * 1e-3, "o", ms=2, label="measured (id2 PRBS)")
    ax[0].semilogx(f, np.abs(meas["P_model"]) * 1e-3, "k--", lw=1, label="nominal p2")
    ax[0].set_ylabel("|P| [N/mm]")
    ax[1].semilogx(f, np.degrees(np.unwrap(np.angle(meas["P"]))), "o", ms=2)
    ax[1].semilogx(f, np.degrees(np.unwrap(np.angle(meas["P_model"]))), "k--", lw=1)
    ax[1].set_ylabel("phase [deg]")
    for a in ax[:2]:
        a.set_xlabel("frequency [Hz]")
        a.grid(True, which="both", lw=0.3)
    ax[0].legend(fontsize=7)
    if not mg.empty:
        for _, r in mg.iterrows():
            ax[2].plot(r.pm_meas_deg, r.hunt_amp_N, "o")
            ax[2].annotate(r.controller, (r.pm_meas_deg, r.hunt_amp_N), fontsize=7, xytext=(3, 3),
                           textcoords="offset points")
        ax[2].set_xlabel("phase margin with measured P [deg]")
        ax[2].set_ylabel("robot hunting amplitude [N]")
        ax[2].grid(True, lw=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix("." + ext), dpi=150)
    plt.close(fig)


def plot_scenario(runs: pd.DataFrame, runs_dir: Path, sim_dir: Path | None, sc: str, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = runs[(runs.scenario == sc) & (runs.fault == "OK")]
    ctrls = list(dict.fromkeys(g.controller))
    if not ctrls:
        return
    fig, ax = plt.subplots(len(ctrls), 1, figsize=(6.5, 1.5 + 1.4 * len(ctrls)), sharex=True, squeeze=False)
    for i, c in enumerate(ctrls):
        a = ax[i, 0]
        for _, r in g[g.controller == c].iterrows():
            base = runs_dir if r.source == "robot" else sim_dir
            f = next(Path(base).rglob(r.run + ".csv"), None)
            if f is None:
                continue
            s = Mt.control_segment(pd.read_csv(f))
            if r.source == "robot":
                a.plot(s.tc, s.f, lw=0.6, alpha=0.8)
            else:
                a.plot(s.tc, s.f, "k--", lw=1.0, label="sim (identified)")
                a.plot(s.tc, s.r, ":", color="tab:red", lw=1.0, label="reference")
        a.set_ylabel(f"{c}\nf [N]")
        a.grid(True, lw=0.3)
    ax[0, 0].legend(fontsize=7, loc="lower right")
    ax[0, 0].set_title(f"{sc}: robot runs (colour), simulated prediction (dashed)", fontsize=9)
    ax[-1, 0].set_xlabel("t in CONTROL [s]")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix("." + ext), dpi=150)
    plt.close(fig)


def plot_hunting(runs: pd.DataFrame, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rb = runs[(runs.source == "robot") & (runs.fault == "OK") & runs.get("hunt_amp_N", pd.Series(dtype=float)).notna()]
    if rb.empty:
        return
    ctrls = sorted(rb.controller.unique(), key=lambda c: (c[:2], c))
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.6))
    for i, c in enumerate(ctrls):
        v = rb[rb.controller == c]
        ax[0].plot(np.full(len(v), i) + np.random.default_rng(i).uniform(-0.12, 0.12, len(v)), v.hunt_amp_N, "o", ms=3)
        ax[0].plot([i - 0.25, i + 0.25], [v.hunt_amp_N.mean()] * 2, "k-", lw=1.5)
        ax[1].plot(np.full(len(v), i) + np.random.default_rng(i).uniform(-0.12, 0.12, len(v)), v.x_follow, "o", ms=3)
    for a, yl in zip(ax, ("hunting amplitude [N]", "|x_meas| / |u| in 0.8-3 Hz")):
        a.set_xticks(range(len(ctrls)), ctrls, rotation=45, fontsize=7)
        a.set_ylabel(yl)
        a.grid(True, lw=0.3)
    ax[1].axhline(1.0, color="0.5", lw=0.8, ls="--")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix("." + ext), dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=Path)
    ap.add_argument("--sim", type=Path, default=ROOT / "results" / "sim" / "gui")
    ap.add_argument("--model", type=Path, default=ROOT / "results" / "sysid" / "model.json")
    ap.add_argument("--sessions", type=Path, default=ROOT / "sessions" / "control")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "control")
    a = ap.parse_args(argv)
    K_nom = json.loads(a.model.read_text())["plant"]["params"]["K"] * 1e-3 if a.model.exists() else 15.0  # N/mm
    runs = collect(a.runs, a.sim, K_nom)
    if runs.empty:
        raise SystemExit(f"no ctl_* runs in {a.runs}")
    tb = table(runs)
    a.out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(a.out / "control_runs.csv", index=False, float_format="%.5g")
    tb.to_csv(a.out / "control_table.csv", index=False, float_format="%.5g")
    rb = runs[(runs.source == "robot") & (runs.fault == "OK")]
    summary = {"K_nom_N_per_mm": K_nom, "robot_runs": int((runs.source == "robot").sum()),
               "robot_ok": int(len(rb)), "faults": runs[(runs.source == "robot") & (runs.fault != "OK")][
                   ["run", "fault"]].to_dict("records"),
               "hunting_by_controller": rb.groupby("controller")["hunt_amp_N"].mean().round(3).to_dict()
               if "hunt_amp_N" in rb else {},
               "x_follow_mean": float(rb["x_follow"].mean()) if "x_follow" in rb else None,
               "table": tb.to_dict("records")}
    if a.model.exists():
        mg, meas = measured_margins(a.runs, a.model, a.sessions, summary["hunting_by_controller"])
        if not mg.empty:
            mg.to_csv(a.out / "margins.csv", index=False, float_format="%.4g")
            summary["margins"] = mg.to_dict("records")
            ok = mg.dropna(subset=["pm_meas_deg", "hunt_amp_N"])
            if len(ok) >= 3:
                summary["spearman_pm_hunting"] = float(ok["pm_meas_deg"].rank().corr(ok["hunt_amp_N"].rank()))
            plot_plant(meas, mg, a.out / "figures" / "plant_measured")
            print("\nloop margins, nominal model vs measured plant (id2 PRBS FRF):\n"
                  + mg.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    (a.out / "control.json").write_text(json.dumps(summary, indent=2, default=float))
    for sc in SCENARIOS:
        plot_scenario(runs, a.runs, a.sim, sc, a.out / "figures" / sc)
    plot_hunting(runs, a.out / "figures" / "ctl_hunting")
    print(f"{summary['robot_ok']}/{summary['robot_runs']} robot runs OK -> {a.out}")
    show = ["scenario", "controller", "n"] + [f"{c}_{k}" for c in ("rmse", "hunt_amp_N", "x_follow", "level_err_N",
                                                                    "overshoot_pct", "dist_peak_avg_N", "dist_mean_N",
                                                                    "sine_rej") for k in ("mean", "sim")]
    print(tb[[c for c in show if c in tb]].to_string(index=False, float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    main()
