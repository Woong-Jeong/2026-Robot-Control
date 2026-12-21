"""Modelling, analysis and controller design from an identified model; writes the control sessions.

    python -m mec799.design.cli results/sysid/model.json --out results/design \
        --sessions sessions/control [--mujoco] [--surface-spectrum results/escan/spectrum.json]

Steps
  1. nominal model -> scaled-observability state space, ZOH (Ts), delay augmentation; poles, zeros,
     controllability / observability (rank, condition, Gramians, Hankel SV), Lyapunov certificates
  2. baseline C0 (admittance) closed-loop analysis vs damping D and delay (explains the oscillation);
     c0_reinterp.csv: predicted C0 mode / margins at the identified delay vs the earlier 35 ms reading and
     the C0 robot runs (ctl_force_steps__C0 in --runs, when present)
  3. C1-C5 design (pole placement + predictor, observer, LQR, Kalman/LQG, DOB) with margins,
     robustness maps (plant gain x delay), H2 noise propagation, step / disturbance metrics
  4. trade-off sweeps: LQR weight (Pareto), Kalman covariance (+ estimate vs true force in simulation),
     DOB Q-filter bandwidth; C5's f_Q from the surface spectrum of the E-scan (--surface-spectrum): the
     smallest f_Q in F_Q_GRID covering the band that holds 90 % of the surface power, among the robust ones
  5. control session files (design.sessions.PLAN), checked on the linear plant (nominal, K at the measured
     range ends from model.json spread.gate_K, +4 ms delay) and, with --mujoco, in MuJoCo: the identified-G(s)
     plant (sim.identified) and the physical contact plant with parameters mapped from model.json (nominal,
     K range ends, +4 ms delay). Every session must finish without a fault (simulation gate before the robot)
  6. targets.csv: the project targets on the linear nominal model (5 N step: overshoot <= 10 %, settling
     <= 0.5 s, steady-state error < 0.1 N; 0.3 mm disturbance: peak >= 30 % below C0, within +-1 N in 1 s;
     stable over the K range x +-4 ms)
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve_discrete_lyapunov

from mec799 import config as Cfg
from mec799.analysis import metrics as Mt
from mec799.analysis import plots as P
from mec799.design import analysis as A
from mec799.design import controllers as K
from mec799.design import sessions as S
from mec799.design.plant import NominalPlant, analysis as plant_analysis

ROOT = Path(__file__).resolve().parents[2]
GATE_K = [0.5, 0.75, 1.0, 1.25, 1.5]           # replaced by the measured range (model.json spread.gate_K)
GATE_D = [-2, -1, 0, 1, 2]                     # samples (+-4 ms)
F_Q_GRID = (1.0, 2.0, 4.0, 8.0)
C0_OBSERVED = {"f_hz": 4.9, "delay_ms": 35.0, "source": "earlier robot test of the admittance controller"}
TARGETS = {"os_pct": 10.0, "ts_s": 0.5, "ess_N": 0.1, "dist_reduction": 0.30, "dist_recover_s": 1.0}
FREQ = np.logspace(-2, np.log10(249.0), 2500)
GATE_F_MAX = 30.0
GATE_RMSE = 2.5


# ------------------------------------------------------------------ helpers
def load_model(path):
    m = json.loads(Path(path).read_text())
    p = m["plant"]
    return NominalPlant(np.array(p["num"], float), np.array(p["den"], float), int(p["d"]), float(p["ts"])), m


def sigma_w_from_residual(pl: NominalPlant, resid_var, R_v):
    """Input-referred process noise std from the validation residual: var(e) = R_v + s_w^2 sum h_k^2."""
    A, B, C = pl.ss_d()
    h, x = [], B[:, 0].copy()
    for _ in range(5000):
        h.append(float(C[0] @ x))
        x = A @ x
    e2 = float(np.sum(np.square(h)))
    return float(np.sqrt(max(resid_var - R_v, 0.0) / e2))


def worst_rho(pl, lti, ks=None, ds=None):
    """Worst spectral radius over the gain x delay set (module GATE_K x GATE_D at call time)."""
    R = A.sweep_gain_delay(pl, lti, GATE_K if ks is None else ks, GATE_D if ds is None else ds)
    return float(R.max()), R


def h2_rms(Acl, Bcl, rows, cov_in):
    """Stationary RMS of linear combinations `rows` of the closed-loop state/outputs for white inputs."""
    W = Bcl @ np.diag(cov_in) @ Bcl.T
    Sg = solve_discrete_lyapunov(Acl, W)
    return [float(np.sqrt(max(r @ Sg @ r, 0.0))) for r in rows]


def lti_of(c):
    return None if isinstance(c, K.FullState) else c.lti()


def cl_of(pl, c):
    return A.closed_loop_full_state(pl, c.K) if isinstance(c, K.FullState) else A.closed_loop(pl, c.lti())


def evaluate(pl: NominalPlant, name, c, spec: K.Spec, sigma_w_true):
    """Linear nominal metrics of one controller."""
    out = {"name": name}
    Acl, Bcl, Ccl, Dcl = cl_of(pl, c)
    out["n_states"] = int(Acl.shape[0] - pl.n - pl.d - (0 if isinstance(c, K.FullState) else 1))
    out["rho"] = A.spectral_radius(Acl)
    lmin, lmax, lres = A.lyapunov_certificate(Acl)
    out.update(lyap_min=lmin, lyap_max=lmax, lyap_res=lres)
    L = A.loop_gain_full_state(pl, c.K, FREQ) if isinstance(c, K.FullState) else A.loop_gain(pl, c.lti(), FREQ)
    out.update(A.margins(L, FREQ))
    t = np.arange(2000) * pl.ts
    ys = A.step_response(Acl, Bcl, Ccl, Dcl, 0, len(t), amp=5.0)       # 10 -> 15 N
    out.update({f"step_{k}": v for k, v in A.step_metrics(t, ys[:, 0], 5.0).items()})
    out["step_u_peak_mm"] = float(np.max(np.abs(ys[:, 1])) * 1e3)
    out["step_ss_error"] = float(abs(ys[-250:, 0].mean() - 5.0))      # last 0.5 s of the 4 s response
    out["step_du_peak_mm_s"] = float(np.max(np.abs(np.diff(ys[:, 1]))) / pl.ts * 1e3)
    yd = A.step_response(Acl, Bcl, Ccl, Dcl, 1, len(t), amp=3e-4)       # 0.3 mm input disturbance
    out["dist_peak_N"] = float(np.max(np.abs(yd[:, 0])))
    out["dist_iae"] = float(np.sum(np.abs(yd[:, 0])) * pl.ts)
    big = np.where(np.abs(yd[:, 0]) > 1.0)[0]
    out["dist_recovery_s"] = float(t[big[-1]]) if len(big) else 0.0
    for fz in (0.5, 2.0):
        out[f"PS_{fz}Hz"] = float(abs(A.freq(Acl, Bcl, Ccl, Dcl, [fz], pl.ts, 1, 0)[0]) / pl.dc_gain)
    PSc = np.abs(A.freq(Acl, Bcl, Ccl, Dcl, FREQ[::5], pl.ts, 1, 0)) / pl.dc_gain
    out["PS_peak"] = float(PSc.max())
    out["PS_peak_hz"] = float(FREQ[::5][np.argmax(PSc)])
    # stationary RMS for white input disturbance (sigma_w_true) and measurement noise (R_v)
    rows = [Ccl[0], Ccl[1]]
    if isinstance(c, K.ObserverFeedback):
        N = pl.n + pl.d
        e = np.zeros(Acl.shape[0])
        e[N:N + pl.n] = c.C[0]      # force estimate from the prior: C xbar - C x
        e[:pl.n] = -c.C[0]
        rows.append(e)
    rms = h2_rms(Acl, Bcl, rows, [0.0, sigma_w_true ** 2, spec.R_v])
    out["rms_y_noise"], out["rms_u_noise_mm"] = rms[0], rms[1] * 1e3
    if len(rms) > 2:
        out["rms_force_est_err"] = rms[2]
    rms_n = h2_rms(Acl, Bcl, [Ccl[1]], [0.0, 0.0, spec.R_v])
    out["rms_u_meas_noise_um"] = rms_n[0] * 1e6
    if not isinstance(c, K.FullState):
        wr, R = worst_rho(pl, c.lti())
        out["robust_worst_rho"] = wr
        out["robust_frac_stable"] = float(np.mean(R < 1.0))
    return out


def gate_k_grid(model: dict) -> list[float]:
    """K/K0 grid of the robustness map: the measured range ends (model.json spread.gate_K), 1 and midpoints."""
    gk = (model.get("spread") or {}).get("gate_K")
    if not gk:
        return list(GATE_K)
    lo, hi = float(min(gk[0], 1.0)), float(max(gk[1], 1.0))
    return sorted({round(v, 3) for v in (lo, (lo + 1) / 2, 1.0, (1 + hi) / 2, hi)})


def c0_reinterp(pl: NominalPlant, extra_delays_ms=(), observed: list[dict] | None = None) -> pd.DataFrame:
    """C0 (M 6, D 1000) on the identified G(s) at several delays: closed-loop mode and loop margins.
    Rows 'observed' carry the measured oscillation of the robot (earlier test, E4 runs)."""
    rows = []
    for ms in sorted({pl.d * pl.ts * 1e3, *extra_delays_ms}):
        d = max(1, int(round(ms * 1e-3 / pl.ts)))
        tp = NominalPlant(pl.num, pl.den, d, pl.ts)
        lti = K.Admittance(6.0, 1000.0, 0.0, pl.ts).lti()
        m = A.margins(A.loop_gain(tp, lti, FREQ), FREQ)
        loc = c0_locus(tp, [1000.0], [0]).iloc[0]
        rows.append({"kind": "model" if d == pl.d else "model, other delay", "delay_ms": d * pl.ts * 1e3,
                     "mode_hz": loc["f_hz"], "mode_zeta": loc["zeta"], "rho": loc["rho"], "pm_deg": m.get("pm_deg"),
                     "gm_db": m.get("gm_db"), "f_c": m.get("f_c"), "delay_margin_ms": (m.get("delay_margin_s") or 0) * 1e3})
    for o in observed or []:
        rows.append({"kind": "observed: " + o["source"], "delay_ms": o.get("delay_ms"), "mode_hz": o["f_hz"]})
    return pd.DataFrame(rows)


def c0_observed_runs(runs_dir: Path | None) -> list[dict]:
    """Dominant oscillation (1-20 Hz) of the force error in the CONTROL phase of the C0 robot runs (E4)."""
    if runs_dir is None or not Path(runs_dir).exists():
        return []
    from scipy.signal import welch
    from mec799.sysid.data import load_run
    out = []
    for f in sorted(Path(runs_dir).glob("ctl_force_steps__C0*.csv")):
        try:
            df = load_run(f)
            seg = Mt.control_segment(df)
        except Exception:  # noqa: BLE001
            continue
        e = (seg["f"] - seg["r"]).to_numpy()
        if len(e) < 1000:
            continue
        fr, pw = welch(e - e.mean(), fs=1.0 / 0.002, nperseg=1024)
        band = (fr >= 1.0) & (fr <= 20.0)
        out.append({"f_hz": float(fr[band][np.argmax(pw[band])]), "source": f"E4 robot run {f.stem}"})
    return out


# ------------------------------------------------------------------ tuning on the measured plant FRF
# The nominal model can be wrong exactly at the loop crossover (robot E4-E6: every p2-designed controller hunted
# at its measured crossover, 1.3-1.8 Hz). --tune-frf RUNS measures P(jw) = S_ef / S_eu on the open-loop PRBS
# identification runs (mec799.analysis.control.measured_plant) and picks, per design knob, the fastest value whose
# loop on the MEASURED P keeps the margins below; the model-based robustness check (worst rho < 1) still applies.
FRF_PM_MIN = 60.0          # deg, phase margin on the measured P
FRF_VM_MIN = 0.5           # min |1 + L| on the measured P
FRF_PM_K_MIN = 35.0        # deg, phase margin on the measured P scaled to the gate stiffness extremes
FC_GRID = (0.6, 0.8, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0)            # C2 dominant pair [Hz], slow -> fast
QMAX_GRID = (1.0, 0.5, 0.3, 0.2, 0.1, 0.05, 0.03, 0.02, 0.01)         # LQR integral-error bound, slow -> fast
SIGMA_W_GRID = (3e-7, 1e-6, 2e-6, 3e-6, 5e-6, 1e-5)
FOBS_GRID = (2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0)              # Luenberger observer pair [Hz], slow -> fast


def frf_margins(lti, meas: dict, ts: float, k_scales=(1.0,)) -> dict:
    """Margins of L = -k P Ky / (1 - z^-1 Ka) on the measured FRF; worst PM over the stiffness scales."""
    f, P = meas["f"], meas["P"]
    z = np.exp(2j * np.pi * f * ts)
    Lb = -P * A.lti_freq(lti, f, ts, 1) / (1.0 - A.lti_freq(lti, f, ts, 2) / z)
    m = A.margins(Lb, f)
    pk = [A.margins(k * Lb, f)["pm_deg"] for k in k_scales]
    pk = [v for v in pk if np.isfinite(v)]
    return {"fc_meas_hz": m["f_c"], "pm_meas_deg": m["pm_deg"], "vm_meas": m["vector_margin"],
            "pm_meas_k_min_deg": float(min(pk)) if pk else float("nan")}


def frf_ok(r: dict) -> bool:
    return bool(r["pm_meas_deg"] >= FRF_PM_MIN and r["vm_meas"] >= FRF_VM_MIN and r["pm_meas_k_min_deg"] >= FRF_PM_K_MIN
                and r.get("robust", True))


def tune_on_frf(pl, spec, meas: dict, k_ext) -> tuple:
    """Pick, in this order, f_c (C2 pole pair), q_max (LQR of C4/C5, checked on C4), f_obs (the Luenberger observer
    of C2/C3, checked on C2), q_max_c3 (C3's own LQR bound with that observer) and sigma_w (Kalman of C4/C5) on the
    measured FRF. Each knob: the fastest grid value that
    passes frf_ok on every checked controller (and worst rho < 1 on the model set); if none passes, the value with the
    largest worst-case measured phase margin. Rows of every candidate are returned for the report."""
    rows = []

    def check(knob, val, names, cs):
        rs = []
        for nm in names:
            r = {"knob": knob, "value": val, "controller": nm, **frf_margins(cs[nm].lti(), meas, pl.ts, k_ext),
                 "robust": bool(worst_rho(pl, cs[nm].lti())[0] < 1.0)}
            r["ok"] = frf_ok(r)
            rows.append(r)
            rs.append(r)
        score = min((r["pm_meas_k_min_deg"] if np.isfinite(r["pm_meas_k_min_deg"]) else -1e9) for r in rs)
        return all(r["ok"] for r in rs), score

    def pick(knob, grid, names, make, prefer="fastest"):
        res = [(v, *check(knob, v, names, make(v))) for v in grid]
        ok = [v for v, good, _ in res if good]
        if ok:
            if prefer == "fastest":
                return ok[-1], True
            return max((r for r in res if r[1]), key=lambda r: r[2])[0], True
        return max(res, key=lambda r: r[2])[0], False

    found = {}
    fc, found["f_c"] = pick("f_c", FC_GRID, ["C2"], lambda v: K.design_all(pl, replace(spec, f_c=v)))
    spec = replace(spec, f_c=fc)
    qm, found["q_max"] = pick("q_max", QMAX_GRID, ["C4"], lambda v: K.design_all(pl, replace(spec, q_max=v)))
    spec = replace(spec, q_max=qm)
    fo, found["f_obs"] = pick("f_obs", FOBS_GRID, ["C2"], lambda v: K.design_all(pl, replace(spec, f_obs=v)))
    spec = replace(spec, f_obs=fo)
    grid3 = [(fo3, q3) for fo3 in FOBS_GRID for q3 in QMAX_GRID]     # C3: observer x LQR bound, jointly
    res3 = []
    for fo3, q3 in grid3:
        good, score = check("C3 (f_obs_c3, q_max_c3)", f"{fo3:g}/{q3:g}", ["C3"],
                            K.design_all(pl, replace(spec, f_obs_c3=fo3, q_max_c3=q3)))
        res3.append((fo3, q3, good, score, rows[-1]["fc_meas_hz"]))
    ok3 = [r for r in res3 if r[2]]
    best3 = max(ok3, key=lambda r: (r[4] if np.isfinite(r[4]) else -1)) if ok3 else max(res3, key=lambda r: r[3])
    found["c3"] = bool(ok3)
    spec = replace(spec, f_obs_c3=best3[0], q_max_c3=best3[1])
    sw, found["sigma_w"] = pick("sigma_w", SIGMA_W_GRID, ["C4"], lambda v: K.design_all(pl, replace(spec, sigma_w=v)),
                                prefer="margin")
    spec = replace(spec, sigma_w=sw)
    chosen = {"f_c": spec.f_c, "q_max": spec.q_max, "f_obs": spec.f_obs, "q_max_c3": spec.q_max_c3, "f_obs_c3": spec.f_obs_c3,
              "sigma_w": spec.sigma_w, "found": found}
    return spec, pd.DataFrame(rows), chosen


def choose_fq(pl, ctrls_c5: dict, spectrum: dict | None):
    """C5 f_Q: the smallest grid value >= the 90 % surface-power frequency (scaled from the E-scan speed to the
    peeling speed) among the robust variants (worst spectral radius over the gain x delay set < 1); without a
    spectrum the default 2 Hz."""
    robust = {fq: worst_rho(pl, c.lti())[0] < 1.0 for fq, c in ctrls_c5.items()}
    if not spectrum:
        return 2.0, {"source": "default (no surface spectrum)", "robust": robust}
    need = float(spectrum.get("f90_hz") or spectrum.get("f_peak_hz"))
    if spectrum.get("speed_mm_s"):      # E-scan speed -> peeling (E7) speed: time frequency scales with speed
        need *= S.STROKE["stroke.speed"] * 1e3 / float(spectrum["speed_mm_s"])
    ok = [fq for fq in sorted(ctrls_c5) if robust[fq]]
    pick = next((fq for fq in ok if fq >= need), ok[-1] if ok else 2.0)
    return pick, {"source": spectrum.get("source", "surface spectrum"), "f90_hz": need, "robust": robust,
                  "covered": pick >= need}


def targets_table(ev: dict, gate_ok: dict | None = None) -> pd.DataFrame:
    """Project targets on the linear nominal metrics (C0 is the reference of the disturbance target)."""
    c0 = ev["C0"]["dist_peak_N"]
    rows = []
    for nm, r in ev.items():
        ess = abs(r.get("step_ss_error", 0.0) or 0.0)
        row = {"name": nm, "os_pct": r["step_overshoot_pct"], "ts_s": r["step_settling_s"], "ess_N": ess,
               "dist_peak_N": r["dist_peak_N"], "dist_reduction": 1.0 - r["dist_peak_N"] / c0,
               "dist_recovery_s": r["dist_recovery_s"], "robust_worst_rho": r.get("robust_worst_rho")}
        row["ok_step"] = bool(row["os_pct"] <= TARGETS["os_pct"] and row["ts_s"] <= TARGETS["ts_s"]
                              and ess < TARGETS["ess_N"])
        row["ok_dist"] = bool(nm != "C0" and row["dist_reduction"] >= TARGETS["dist_reduction"]
                              and row["dist_recovery_s"] <= TARGETS["dist_recover_s"])
        rw = row["robust_worst_rho"]
        row["ok_robust"] = bool(rw is not None and np.isfinite(rw) and rw < 1.0)
        rows.append(row)
    return pd.DataFrame(rows)


def targets_sim(g: pd.DataFrame, case="lin_nominal") -> pd.DataFrame:
    """Project targets on the simulated sessions (limiter, disturbance edges and reference steps as on the
    robot): ctl_force_steps (all 5 N steps: worst overshoot / settling / |steady-state error|) and
    ctl_dist_step (peak error vs C0, time back within +-1 N)."""
    g = g[g["case"] == case]
    rows = {}
    fs = g[g["session"].str.startswith("ctl_force_steps__")]
    for _, r in fs.iterrows():
        nm = r["session"].split("__")[1]
        st = [i for i in range(4) if f"step{i}_overshoot_pct" in r and np.isfinite(r[f"step{i}_overshoot_pct"])]
        if not st:
            continue
        rows.setdefault(nm, {"name": nm})
        rows[nm].update(os_pct=max(r[f"step{i}_overshoot_pct"] for i in st),
                        ts_s=max(r[f"step{i}_settling_s"] for i in st),
                        ess_N=max(abs(r[f"step{i}_ss_error"]) for i in st))
    ds = g[g["session"].str.startswith("ctl_dist_step__")]
    c0 = ds[ds["session"] == "ctl_dist_step__C0"]["dist_peak_e"]
    c0 = float(c0.iloc[0]) if len(c0) else float("nan")
    for _, r in ds.iterrows():
        nm = r["session"].split("__")[1]
        rows.setdefault(nm, {"name": nm})
        rows[nm].update(dist_peak_N=r["dist_peak_e"], dist_reduction=1.0 - r["dist_peak_e"] / c0,
                        dist_recovery_s=r["dist_recovery_s"])
    out = pd.DataFrame(rows.values())
    if out.empty:
        return out
    for c in ("os_pct", "ts_s", "ess_N", "dist_reduction", "dist_recovery_s"):
        if c not in out:
            out[c] = np.nan
    out["ok_step"] = (out["os_pct"] <= TARGETS["os_pct"]) & (out["ts_s"] <= TARGETS["ts_s"]) & (out["ess_N"] < TARGETS["ess_N"])
    out["ok_dist"] = (out["name"] != "C0") & (out["dist_reduction"] >= TARGETS["dist_reduction"]) & \
                     (out["dist_recovery_s"] <= TARGETS["dist_recover_s"])
    return out


def kf_truth(model_path, sessions: list[Path], mujoco: bool) -> tuple[pd.DataFrame, dict]:
    """Run the ctl_kalman sessions on the identified plant (same noise realisation for every variant): the
    controller's force estimate (first observer state, C = [1, 0, ..], one-step prior) vs the noise-free plant
    force and the measurement."""
    from mec799.sim.identified import IdentifiedPlant
    rows, traces = [], {}
    for i, sp in enumerate(sessions):
        df = run_session(sp, IdentifiedPlant(model_path, seed=300, robot=mujoco))   # same noise for every variant
        if "x0" not in df or df.attrs["fault"] != "OK":
            continue
        s = Mt.control_segment(df)
        from mec799 import core
        f0 = float(df[df["phase"] == core.SETTLE]["f"].tail(int(round(0.1 / 0.002))).mean())   # = core f_entry
        t0 = float(df.loc[s.index[0], "true_force"])
        # the controller sees y - f_entry: its absolute estimate is x0 + f_entry; everything relative to the true
        # force at the start of CONTROL
        est, true, meas = (s["x0"] + f0 - t0).to_numpy(), (s["true_force"] - t0).to_numpy(), (s["f"] - t0).to_numpy()
        hold = (s["tc"] > 0.5).to_numpy() & (s["tc"] < 3.9).to_numpy()
        name = Path(sp).stem.split("__")[1]
        rows.append({"name": name, "est_err_rms_N": float(np.sqrt(np.mean((est - true)[hold] ** 2))),
                     "meas_err_rms_N": float(np.sqrt(np.mean((meas - true)[hold] ** 2))),
                     "true_std_hold_N": float(np.std(true[hold]))})
        traces[name] = (s["tc"].to_numpy(), true, meas, est)
    return pd.DataFrame(rows), traces


def fig_kf_truth(traces: dict, path, window=(3.5, 4.6)):
    if not traces:
        return
    fig, ax = P.fig(w=P.COL_W, h=3.0, nrows=2, sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    first = True
    for j, (nm, (t, true, meas, est)) in enumerate(traces.items()):
        w = (t >= window[0]) & (t <= window[1])
        lab = nm.replace("_", " ")
        if first:
            ax[0].plot(t[w], meas[w], color=P.AXIS, lw=0.6, label="measured $f$")
            ax[0].plot(t[w], true[w], color=P.INK, lw=1.2, label="true $f$ (simulation)")
            ax[1].plot(t[w], (meas - true)[w], color=P.AXIS, lw=0.6)
            first = False
        ax[0].plot(t[w], est[w], color=P.color(4), ls=P.STYLES[j + 1], lw=0.9, label=f"{lab} estimate")
        ax[1].plot(t[w], (est - true)[w], color=P.color(4), ls=P.STYLES[j + 1], lw=0.9)
    ax[0].set_ylabel(r"$f - f_0$ [N]")
    ax[1].set_ylabel("error vs true [N]")
    ax[1].set_xlabel("time in CONTROL [s]")
    ax[0].legend(loc="upper left", fontsize=5.5)
    P.save(fig, path)


# ------------------------------------------------------------------ figures
def fig_poles(pl, ctrls, path):
    fig, ax = P.fig(w=P.COL_W, h=2.6)
    th = np.linspace(0, np.pi / 2, 200)
    ax.plot(np.cos(th), np.sin(th), color=P.AXIS, lw=0.8)
    Aa, _, _ = pl.augmented()
    ev = np.linalg.eigvals(pl.ss_d()[0])
    ax.plot(ev.real, ev.imag, "x", color=P.INK, ms=6, mew=1.2, label="open-loop plant")
    marks = {"C0": "o", "C2": "s", "C3": "^", "C4": "D", "C5": "v"}
    for nm, mk in marks.items():
        if nm not in ctrls:
            continue
        e = np.linalg.eigvals(cl_of(pl, ctrls[nm])[0])
        e = e[(np.abs(e) > 0.5) & (e.imag >= -1e-9)]
        i = P.CONTROLLERS.index(nm)
        ax.plot(e.real, e.imag, mk, ms=4, mfc="none", mew=0.9, color=P.color(i), label=nm)
    ax.set_xlim(0.55, 1.02)
    ax.set_ylim(-0.01, 0.35)
    ax.set_aspect("equal")
    ax.set_xlabel(r"Re $z$")
    ax.set_ylabel(r"Im $z$")
    ax.legend(loc="upper left", ncol=2)
    P.save(fig, path)


def c0_locus(pl: NominalPlant, D_grid, d_offsets):
    """Least-damped oscillatory closed-loop mode of the linearised admittance loop (below 20 Hz)."""
    rows = []
    for dd in d_offsets:
        tp = NominalPlant(pl.num, pl.den, max(1, pl.d + dd), pl.ts)
        for D in D_grid:
            c = K.Admittance(6.0, D, 0.0, pl.ts)
            Acl = A.closed_loop(tp, c.lti())[0]
            ev = np.linalg.eigvals(Acl)
            ev = ev[(np.abs(ev.imag) > 1e-9) & (np.abs(ev) > 1e-6)]
            s = np.log(ev) / pl.ts
            s = s[(np.abs(s.imag) / 2 / np.pi) < 20.0]
            if len(s):
                z = -s.real / np.abs(s)
                i = int(np.argmin(z))
                f_hz, zeta = float(abs(s[i].imag) / 2 / np.pi), float(z[i])
            else:
                f_hz, zeta = float("nan"), float("nan")
            rows.append({"delay_ms": tp.d * pl.ts * 1e3, "D": D, "rho": A.spectral_radius(Acl), "f_hz": f_hz,
                         "zeta": zeta})
    return pd.DataFrame(rows)


def fig_c0_locus(df, path, D0=1000.0):
    fig, ax = P.fig(w=P.COL_W, h=2.5, nrows=2, sharex=True)
    for i, (dl, g) in enumerate(df.groupby("delay_ms")):
        ax[0].semilogx(g["D"], g["f_hz"], color=P.color(i), ls=P.STYLES[i], label=f"$\\tau$ = {dl:.0f} ms")
        ax[1].semilogx(g["D"], g["zeta"], color=P.color(i), ls=P.STYLES[i])
    for a in ax:
        a.axvline(D0, color=P.INK2, lw=0.6)
    ax[1].axhline(0, color=P.AXIS, lw=0.6)
    ax[0].set_ylabel("mode freq. [Hz]")
    ax[1].set_ylabel(r"damping $\zeta$")
    ax[1].set_xlabel(r"admittance damping $D$ [N s/m]  ($M$ = 6 kg)")
    ax[0].legend(loc="upper right")
    P.save(fig, path)


def fig_steps(pl, ctrls, path, names=("C0", "C1", "C2", "C3", "C4", "C5")):
    t = np.arange(1000) * pl.ts
    fig, ax = P.fig(w=P.COL_W, h=2.9, nrows=2, sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    ax[0].plot(t, np.full_like(t, 5.0), color=P.AXIS, lw=0.8)
    for nm in names:
        ys = A.step_response(*cl_of(pl, ctrls[nm]), 0, len(t), amp=5.0)
        st = P.ctrl_style(nm)
        ax[0].plot(t, ys[:, 0], label=nm, **st)
        ax[1].plot(t, ys[:, 1] * 1e3, **st)
    ax[0].set_ylabel(r"$f - f_0$ [N]")
    ax[1].set_ylabel(r"$u$ [mm]")
    ax[1].set_xlabel("time [s]")
    ax[0].legend(loc="lower right", ncol=2)
    P.save(fig, path)


def fig_pareto(df, c2, path):
    fig, ax = P.fig(w=P.COL_W, h=2.0)
    ax.plot(df["rms_u_meas_noise_um"], df["step_settling_s"], "-o", ms=3, color=P.color(3), label="C3 LQR, $q_{max}$ sweep")
    for _, r in df.iterrows():
        ax.annotate(f"{r['q_max']:g}", (r["rms_u_meas_noise_um"], r["step_settling_s"]), textcoords="offset points",
                    xytext=(3, 2), fontsize=5.5, color=P.INK2)
    ax.plot([c2["rms_u_meas_noise_um"]], [c2["step_settling_s"]], "s", ms=4, color=P.color(2), label="C2 pole placement")
    ax.set_xlabel(r"input RMS from sensor noise [$\mu$m]")
    ax.set_ylabel("5 % settling, 5 N step [s]")
    ax.legend(loc="upper right")
    P.save(fig, path)


def fig_kf(df, sw_data, path):
    fig, ax = P.fig(w=P.COL_W, h=2.5, nrows=2, sharex=True)
    ax[0].semilogx(df["sigma_w"], df["rms_force_est_err"], "-o", ms=3, color=P.color(4))
    ax[0].set_ylabel("force estimate\nerror RMS [N]")
    ax[1].semilogx(df["sigma_w"], df["robust_worst_rho"], "-o", ms=3, color=P.color(4))
    ax[1].axhline(1.0, color=P.INK2, lw=0.6)
    ax[1].set_ylabel("worst spectral radius\n(gain x delay set)")
    ax[1].set_xlabel(r"Kalman design $\sigma_w$ [m]")
    for a in ax:
        if sw_data:
            a.axvline(sw_data, color=P.AXIS, lw=0.8, ls="--")
    P.save(fig, path)


def fig_dob(pl, ctrls, names, path):
    f = np.logspace(-1.5, np.log10(40), 400)
    fig, ax = P.fig(w=P.COL_W, h=2.7, nrows=2, sharex=True)
    for j, nm in enumerate(names):
        cl = cl_of(pl, ctrls[nm])
        ps = np.abs(A.freq(*cl, f, pl.ts, 1, 0)) / pl.dc_gain
        ks = np.abs(A.freq(*cl, f, pl.ts, 2, 1)) * 1e3
        lab = nm if nm == "C4" else f"C5, $f_Q$ = {ctrls[nm].dob['f_q']:g} Hz"
        col = P.color(4) if nm == "C4" else P.C5_RAMP[(j - 1) % len(P.C5_RAMP)]   # C5 family: ordinal green ramp
        ax[0].loglog(f, ps, color=col, ls=P.STYLES[j], label=lab)
        ax[1].loglog(f, ks, color=col, ls=P.STYLES[j])
    ax[0].axhline(1.0, color=P.AXIS, lw=0.6)
    ax[0].set_ylabel(r"$|F/D_u| / K$")
    ax[1].set_ylabel(r"$|U/N|$ [mm/N]")
    ax[1].set_xlabel("frequency [Hz]")
    ax[0].legend(loc="lower right", fontsize=5.5)
    P.save(fig, path)


def fig_robust(maps: dict, path):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    names = list(maps)
    fig, axs = P.fig(w=P.PAGE_W, h=1.6, ncols=len(names), sharey=True)
    cmap = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#519ced", "#1757ac", "#0e3d7e"])
    for a, nm in zip(np.atleast_1d(axs), names):
        R = maps[nm]
        a.imshow(np.where(R < 1, R, np.nan), origin="lower", cmap=cmap, vmin=0.95, vmax=1.0, aspect="auto",
                 extent=(GATE_D[0] - 0.5, GATE_D[-1] + 0.5, -0.5, len(GATE_K) - 0.5))
        iu = np.argwhere(R >= 1)
        a.plot([GATE_D[j] for _, j in iu], [i for i, _ in iu], "x", color=P.INK, ms=4, mew=0.9)
        a.set_title(nm)
        a.set_xticks(GATE_D[::2])
        a.set_xticklabels([f"{2 * d:+d}" for d in GATE_D[::2]])
        a.set_xlabel(r"$\Delta\tau$ [ms]")
        a.grid(False)
    np.atleast_1d(axs)[0].set_yticks(range(len(GATE_K)))
    np.atleast_1d(axs)[0].set_yticklabels([f"{k:g}" for k in GATE_K])
    np.atleast_1d(axs)[0].set_ylabel(r"$K/K_0$")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0.95, 1.0))
    fig.colorbar(sm, ax=axs, shrink=0.9, label=r"spectral radius ($\times$: unstable)")
    P.save(fig, path)


# ------------------------------------------------------------------ simulation gate
def run_session(cfg_path, plant, t_max=60.0):
    from mec799.sim.run import run
    return run(str(cfg_path), plant=plant, t_max=t_max)


# default stroke surface before the E-scan: the curvature of the scanned sites (straight 20 mm line on a convex
# potato, R ~ 60 mm: 3.3 mm drop); no ripple, its amplitude is what the E-scan measures
GATE_SURFACE = {"radius_m": 0.060, "ripple_m": 0.0, "ripple_period_m": 0.005,
                "source": "default: convex R 60 mm, no ripple (no E-scan profile yet)"}


def gate_surface(spectrum: dict | None):
    """Surface height toward the tool along the stroke for the gate (Pwl in s): the E-scan profile when the
    spectrum file carries one, else a convex potato (falls away as s^2 / 2R) plus GATE_SURFACE ripple."""
    from mec799.core import Pwl
    if spectrum and spectrum.get("profile_mm"):
        prof = np.array([[a, b] for a, b in spectrum["profile_mm"] if b is not None], float) * 1e-3
        return Pwl(list(prof[:, 0] - prof[0, 0]), list(prof[:, 1] - prof[0, 1])), {"source": "E-scan profile"}
    g = GATE_SURFACE
    sg = np.arange(0.0, 0.0405, 0.0005)
    h = -sg ** 2 / (2 * g["radius_m"]) + g["ripple_m"] * np.sin(2 * np.pi * sg / g["ripple_period_m"])
    return Pwl(list(sg), list(h)), dict(g)


def gate(session_paths, pl: NominalPlant, mujoco=False, model_path=None, surface=None):
    from mec799.sim.linear import LinearParams, LinearPlant
    klo, khi, dd = GATE_K[0], GATE_K[-1], GATE_D[-1]
    surf = surface if surface is not None else gate_surface(None)[0]
    cases = [("lin_nominal", lambda s: LinearPlant(pl, LinearParams(seed=s))),
             (f"lin_K{klo:g}", lambda s: LinearPlant(NominalPlant(pl.num * klo, pl.den, pl.d, pl.ts), LinearParams(seed=s))),
             (f"lin_K{khi:g}", lambda s: LinearPlant(NominalPlant(pl.num * khi, pl.den, pl.d, pl.ts), LinearParams(seed=s))),
             (f"lin_d+{dd}", lambda s: LinearPlant(NominalPlant(pl.num, pl.den, pl.d + dd, pl.ts), LinearParams(seed=s)))]
    if mujoco:
        from mec799.sim.identified import IdentifiedPlant
        from mec799.sim.plant import Plant, PlantParams
        mp = PlantParams.from_model(model_path)

        def phys(s, **kw):
            return Plant(replace(mp, seed=s, **kw))
        cases += [("mj_identified", lambda s: IdentifiedPlant(model_path, seed=s)),
                  ("mj_physical", lambda s: phys(s)),
                  (f"mj_phys_K{klo:g}", lambda s: phys(s, k_e=mp.k_e * klo, k_relax=mp.k_relax * klo)),
                  (f"mj_phys_K{khi:g}", lambda s: phys(s, k_e=mp.k_e * khi, k_relax=mp.k_relax * khi)),
                  (f"mj_phys_delay+{2 * dd}ms", lambda s: phys(s, cmd_delay_s=mp.cmd_delay_s + dd * pl.ts))]
    # stroke sessions also run over a curved / rippled surface (the input disturbance of peeling)
    stroke_cases = [("lin_surface", lambda s: LinearPlant(pl, LinearParams(seed=s, surface_s=surf))),
                    (f"lin_surface_K{khi:g}", lambda s: LinearPlant(NominalPlant(pl.num * khi, pl.den, pl.d, pl.ts),
                                                                    LinearParams(seed=s, surface_s=surf)))]
    if mujoco:
        stroke_cases += [("mj_phys_surface", lambda s: phys(s, surface_s=surf))]
    rows, runs = [], {}
    for i, sp in enumerate(session_paths):
        kv = Cfg.load(sp)
        is_stroke = (kv.get("stroke.length") or [0.0])[0] > 0.0
        for case, mk in cases + (stroke_cases if is_stroke else []):
            df = run_session(sp, mk(100 + i))
            row = {"session": Path(sp).stem, "case": case, "fault": df.attrs["fault"]}
            try:
                row.update(Mt.flat(Mt.control_metrics(df, kv)))
            except ValueError as e:
                row["error"] = str(e)
            rows.append(row)
            if case in ("lin_nominal", "mj_identified", "lin_surface", "mj_phys_surface"):
                runs[(Path(sp).stem, case)] = df
    return pd.DataFrame(rows), runs


def fig_sim_compare(runs, scenario, case, names, path, what="f"):
    fig, ax = P.fig(w=P.COL_W, h=2.6, nrows=2, sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    first = True
    for nm in names:
        df = runs.get((f"{scenario}__{nm}", case))
        if df is None:
            continue
        s = Mt.control_segment(df)
        if first:
            ax[0].plot(s["tc"], s["r"], color=P.AXIS, lw=0.8, label="reference")
            first = False
        base = nm.split("_")[0]
        st = P.ctrl_style(base)
        lab = nm.replace("_f", r", $f_Q$=").replace("C4_", "C4 ") + (" Hz" if "_f" in nm else "")
        ax[0].plot(s["tc"], s["f"], label=lab, **{**st, "lw": 0.8})
        ax[1].plot(s["tc"], (s["u"] - s["u"].iloc[0]) * 1e3, **{**st, "lw": 0.8})
    ax[0].set_ylabel("$f$ [N]")
    ax[1].set_ylabel(r"$u - u_0$ [mm]")
    ax[1].set_xlabel("time in CONTROL [s]")
    ax[0].legend(loc="best", ncol=2, fontsize=5.5)
    P.save(fig, path)


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "design")
    ap.add_argument("--sessions", type=Path, default=ROOT / "sessions" / "control")
    ap.add_argument("--mujoco", action="store_true", help="also gate every session on the MuJoCo plant")
    ap.add_argument("--no-gate", action="store_true")
    ap.add_argument("--surface-spectrum", type=Path, default=None,
                    help="E-scan result (mec799.analysis.escan): f90_hz selects the C5 DOB bandwidth")
    ap.add_argument("--runs", type=Path, default=ROOT / "data" / "runs",
                    help="robot runs: C0 oscillation of ctl_force_steps__C0 for the C0 reinterpretation")
    ap.add_argument("--gate-model", type=Path, default=None,
                    help="plant model of the time-domain gate (default: the design model). With a p2z1r design model "
                         "use the p2 robot model here: the p2z1r creep pole is small-signal only (on the robot a held "
                         "u does not creep, joint friction locks it), so over the approach it would raise the force "
                         "to the abort; the small-signal loop is checked on the measured FRF instead (--tune-frf)")
    ap.add_argument("--tune-frf", action="store_true",
                    help="tune f_c, q_max, sigma_w and f_Q on the plant FRF measured from the id2 PRBS runs in --runs")
    a = ap.parse_args(argv)
    global GATE_K
    figdir = a.out / "figures"
    figdir.mkdir(parents=True, exist_ok=True)

    pl, model = load_model(a.model)
    GATE_K = gate_k_grid(model)
    spectrum = json.loads(a.surface_spectrum.read_text()) if a.surface_spectrum and a.surface_spectrum.exists() else None
    R_v = model.get("R_v") or 4.6e-5
    resid_var = model["plant"].get("resid_var_val")
    sw_data = sigma_w_from_residual(pl, resid_var, R_v) if resid_var else None
    spec = K.Spec(R_v=R_v, f_c=2.0, f_obs=8.0, q_max=0.05, rho=1.0, sigma_w=1e-6, f_q=2.0)
    meas, frf_k = None, (1.0,)
    if a.tune_frf:
        from mec799.analysis.control import measured_plant
        meas = measured_plant(a.runs, pl.ts)
        if meas is None:
            raise SystemExit(f"--tune-frf: no id2_contact_prbs runs in {a.runs}")
        frf_k = (min(GATE_K), 1.0, max(GATE_K))
        spec, tune_rows, chosen = tune_on_frf(pl, spec, meas, frf_k)
        tune_rows.to_csv(a.out / "frf_tuning.csv", index=False, float_format="%.4g")
        print(f"tuned on the measured FRF ({meas['runs']} PRBS runs): {chosen}")
    sw_true = sw_data or spec.sigma_w
    report = {"model": model["plant"]["describe"], "spec": asdict(spec), "sigma_w_data": sw_data,
              "gate_K": GATE_K, "gate_D": GATE_D, "gate_K_source": "model.json spread.gate_K"
              if (model.get("spread") or {}).get("gate_K") else "default"}
    print(f"robustness set: K/K0 {GATE_K}, delay {[2 * d for d in GATE_D]} ms ({report['gate_K_source']})")

    # 1. plant analysis ---------------------------------------------------------------
    an = plant_analysis(pl)
    Ad, Bd, Cd = pl.ss_d()
    wb = float(np.max(np.abs(an["poles_s"])))
    report["plant"] = {
        "n": pl.n, "d": pl.d, "ts": pl.ts, "tau_ms": pl.d * pl.ts * 1e3, "dc_gain": pl.dc_gain, "w0": pl.w0,
        "Ac": pl.ss_c()[0].tolist(), "Bc": pl.ss_c()[1].ravel().tolist(), "Ad": Ad.tolist(), "Bd": Bd.ravel().tolist(),
        "Cd": Cd.ravel().tolist(),
        "poles_s": [str(np.round(p, 3)) for p in an["poles_s"]], "poles_z": [str(np.round(p, 5)) for p in an["poles_z"]],
        "zeros_s": [str(np.round(p, 3)) for p in an["zeros_s"]],
        "pole_hz": [float(abs(p) / 2 / np.pi) for p in an["poles_s"]],
        "nyquist_over_fastest_pole": float(np.pi / pl.ts / wb),
        "rank_ctrb": int(an["rank_ctrb"]), "rank_obsv": int(an["rank_obsv"]),
        "cond_ctrb": float(an["cond_ctrb"]), "cond_obsv": float(an["cond_obsv"]),
        "rank_ctrb_aug": int(an["rank_ctrb_aug"]), "rank_obsv_aug": int(an["rank_obsv_aug"]), "n_aug": pl.n + pl.d,
        "hsv": an["hsv"].tolist(), "gram_ctrb_eig": an["gram_ctrb_eig"].tolist(), "gram_obsv_eig": an["gram_obsv_eig"].tolist(),
        "lyap_P_eig": an["lyap_P_eig"].tolist(), "lyap_Pc_eig": an["lyap_Pc_eig"].tolist(),
        "lyap_aug_min": an["lyap_P_aug_eig_min"], "zoh_check": an["zoh_check"]}

    # 2. controllers -------------------------------------------------------------------
    ctrls = K.design_all(pl, spec)
    ctrls["C4_lo"] = replace_kf(pl, spec, ctrls["C4"], spec.sigma_w / 10, "C4_lo")
    hi = None
    for cand in (sw_data, 1e-5, 5e-6, 3e-6, 2e-6):
        if cand is None or cand <= spec.sigma_w:
            continue
        c = replace_kf(pl, spec, ctrls["C4"], cand, "C4_hi")
        if worst_rho(pl, c.lti())[0] < 1.0:
            hi = c
            break
    if hi is not None:
        ctrls["C4_hi"] = hi
    for fq in F_Q_GRID:
        ctrls[f"C5_f{fq:g}"] = K.ObserverFeedback(f"C5_f{fq:g}", pl, ctrls["C4"].K, ctrls["C4"].M, spec.aw_beta,
                                                  dob={"f_q": fq, "order": spec.q_order})
    fq, why = choose_fq(pl, {fq: ctrls[f"C5_f{fq:g}"] for fq in F_Q_GRID}, spectrum)
    if meas is not None:     # the chosen f_Q must also keep the margins on the measured plant: step down if not
        fr = {g: frf_margins(ctrls[f"C5_f{g:g}"].lti(), meas, pl.ts, frf_k) for g in F_Q_GRID}
        why["frf"] = {f"{g:g}": v for g, v in fr.items()}
        while fq > min(F_Q_GRID) and not frf_ok(fr[fq]):
            fq = max(g for g in F_Q_GRID if g < fq)
        why["frf_pick"] = fq
    ctrls["C5"] = K.ObserverFeedback("C5", pl, ctrls["C4"].K, ctrls["C4"].M, spec.aw_beta,
                                     dob={"f_q": fq, "order": spec.q_order})
    report["dob_choice"] = {"f_q": fq, **{k: v for k, v in why.items() if k != "robust"},
                            "robust": {f"{k:g}": bool(v) for k, v in why["robust"].items()}}
    print(f"C5 DOB f_Q = {fq:g} Hz ({why['source']})")
    ev = {}
    for nm, c in ctrls.items():
        ev[nm] = evaluate(pl, nm, c, spec, sw_true)
        if hasattr(c, "K"):
            ev[nm]["K_x"] = np.asarray(c.K[:pl.n]).tolist()
            ev[nm]["K_q"] = float(c.K[-1])
        if isinstance(c, K.ObserverFeedback):
            ev[nm]["M"] = c.M.tolist()
            ev[nm]["obs_poles_z"] = [str(np.round(z, 5)) for z in np.linalg.eigvals(c.A - np.outer(c.A @ c.M, c.C[0]))]
            ev[nm]["sigma_w"] = c.info.get("sigma_w")
    if meas is not None:
        report["frf_tuning"] = {"chosen": chosen, "criteria": {"pm_min": FRF_PM_MIN, "vm_min": FRF_VM_MIN,
                                                                "pm_k_min": FRF_PM_K_MIN, "k_scales": list(frf_k)},
                                "measured_margins": {nm: frf_margins(c.lti(), meas, pl.ts, frf_k)
                                                     for nm, c in ctrls.items() if hasattr(c, "lti") and nm != "C1"}}
        print("\nmargins on the measured FRF:\n" + pd.DataFrame(report["frf_tuning"]["measured_margins"]).T.to_string(
            float_format=lambda v: f"{v:.3g}"))
    report["controllers"] = ev
    report["C1_char_poly_error"] = float(np.max(np.abs(np.poly(cl_of(pl, ctrls["C1"])[0])
                                                         - np.array(ctrls["C1"].info["char_poly"]))))
    table = pd.DataFrame(ev.values())
    cols = ["name", "n_states", "rho", "pm_deg", "gm_db", "delay_margin_s", "vector_margin", "f_c", "step_overshoot_pct",
            "step_settling_s", "step_u_peak_mm", "dist_peak_N", "dist_iae", "dist_recovery_s", "PS_0.5Hz", "PS_2.0Hz",
            "PS_peak", "rms_u_meas_noise_um", "rms_force_est_err", "robust_worst_rho", "robust_frac_stable", "lyap_min"]
    table[[c for c in cols if c in table]].to_csv(a.out / "controllers.csv", index=False, float_format="%.5g")
    print(table[[c for c in cols if c in table]].to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    # 3. sweeps ------------------------------------------------------------------------
    d35 = int(round(C0_OBSERVED["delay_ms"] * 1e-3 / pl.ts)) - pl.d
    c0 = c0_locus(pl, np.logspace(np.log10(200), np.log10(2500), 40), sorted({0, 4, d35}))
    c0.to_csv(a.out / "c0_locus.csv", index=False, float_format="%.5g")
    c0n = c0[(c0["D"] - 1000).abs() == (c0["D"] - 1000).abs().min()]
    report["C0_locus_at_D1000"] = c0n.to_dict("records")
    c0r = c0_reinterp(pl, (pl.d * pl.ts * 1e3 + 8.0, C0_OBSERVED["delay_ms"]),
                      [C0_OBSERVED] + c0_observed_runs(a.runs))
    c0r.to_csv(a.out / "c0_reinterp.csv", index=False, float_format="%.4g")
    report["C0_reinterp"] = c0r.to_dict("records")
    print("\nC0 reinterpretation:\n" + c0r.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    par = []
    for qm in (0.02, 0.03, 0.05, 0.1, 0.2, 0.5):
        sp = replace(spec, q_max=qm)
        c = K.design_all(pl, sp)["C3"]
        r = evaluate(pl, "C3", c, sp, sw_true)
        par.append({"q_max": qm, **{k: r[k] for k in ("step_settling_s", "step_overshoot_pct", "rms_u_meas_noise_um",
                                                     "step_u_peak_mm", "pm_deg", "delay_margin_s", "robust_worst_rho")}})
    par = pd.DataFrame(par)
    par.to_csv(a.out / "lqr_sweep.csv", index=False, float_format="%.5g")
    kf = []
    for sw in np.logspace(-7, -4.5, 11):
        c = replace_kf(pl, spec, ctrls["C4"], sw, "C4")
        r = evaluate(pl, "C4", c, spec, sw_true)
        kf.append({"sigma_w": sw, **{k: r[k] for k in ("rms_force_est_err", "rms_y_noise", "rms_u_noise_mm", "robust_worst_rho",
                                                     "vector_margin", "dist_iae")}})
    kf = pd.DataFrame(kf)
    kf.to_csv(a.out / "kf_sweep.csv", index=False, float_format="%.5g")
    tg = targets_table(ev)
    tg.to_csv(a.out / "targets.csv", index=False, float_format="%.4g")
    report["targets"] = {"spec": TARGETS, "rows": tg.to_dict("records")}
    print("\ntargets (linear nominal):\n" + tg.to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    # 4. figures -----------------------------------------------------------------------
    fig_poles(pl, ctrls, figdir / "pole_map")
    fig_c0_locus(c0, figdir / "c0_locus")
    fig_steps(pl, ctrls, figdir / "step_linear")
    fig_pareto(par, ev["C2"], figdir / "lqr_pareto")
    fig_kf(kf, sw_data, figdir / "kf_tradeoff")
    fig_dob(pl, ctrls, ["C4", "C5_f1", "C5_f2", "C5_f4", "C5_f8"], figdir / "dob_sweep")
    maps = {nm: worst_rho(pl, ctrls[nm].lti())[1] for nm in ("C0", "C2", "C3", "C4", "C4_hi", "C5_f2", "C5_f8")
            if nm in ctrls}
    fig_robust(maps, figdir / "robust_maps")

    # 5. sessions + gate ---------------------------------------------------------------
    for old in a.sessions.glob("*.cfg"):
        old.unlink()
    model_hash = hashlib.sha256(Path(a.model).read_bytes()).hexdigest()[:12]
    written = S.write_all(a.sessions, ctrls, header_extra=f"designed from {a.model} (sha256 {model_hash}) "
                                                           f"by mec799.design.cli")
    report["sessions"] = [{"path": str(Path(p).relative_to(ROOT)) if Path(p).is_relative_to(ROOT) else p,
                           "sha256": d} for p, d in written]
    print(f"\n{len(written)} control sessions -> {a.sessions}")
    kt, traces = kf_truth(a.gate_model or a.model, [Path(p) for p, _ in written if Path(p).stem.startswith("ctl_kalman__")], a.mujoco)
    if not kt.empty:
        kt.to_csv(a.out / "kf_truth.csv", index=False, float_format="%.4g")
        report["kf_truth"] = kt.to_dict("records")
        fig_kf_truth(traces, figdir / "kf_truth")
        print("\nKalman estimate vs true force (identified plant, 15 N hold):\n" + kt.to_string(index=False))
    if not a.no_gate:
        surf, surf_src = gate_surface(spectrum)
        report["gate_surface"] = surf_src
        gpl, gpath = pl, a.model
        if a.gate_model:
            gpl, gmodel = load_model(a.gate_model)
            gpath = a.gate_model
            GATE_K = gate_k_grid(gmodel)
            report["gate_model"] = {"path": str(a.gate_model), "describe": gmodel["plant"]["describe"], "gate_K": GATE_K}
            print(f"time-domain gate on {a.gate_model}: {gmodel['plant']['describe']}, K/K0 {GATE_K}")
        g, runs = gate([p for p, _ in written], gpl, mujoco=a.mujoco, model_path=gpath, surface=surf)
        # pass: no session fault, force below 30 N (5 N under the abort), no sustained oscillation
        g["pass"] = (g["fault"] == "OK") & (g["f_max"] < GATE_F_MAX) & (g["rmse"] < GATE_RMSE)
        g.to_csv(a.out / "gate.csv", index=False, float_format="%.5g")
        bad = g[~g["pass"]]
        report["gate"] = {"runs": len(g), "f_max": GATE_F_MAX, "rmse": GATE_RMSE,
                          "failed": bad[["session", "case", "fault", "f_max", "rmse"]].to_dict("records")}
        print(g[["session", "case", "fault", "rmse", "max_abs_e", "f_max", "sat_ratio", "pass"]].to_string(
            index=False, float_format=lambda v: f"{v:.3g}"))
        print(f"gate: {len(g) - len(bad)}/{len(g)} runs pass (no fault, f_max < {GATE_F_MAX} N, RMSE < {GATE_RMSE} N)")
        ts_ = targets_sim(g)
        if not ts_.empty:
            ts_.to_csv(a.out / "targets_sim.csv", index=False, float_format="%.4g")
            report["targets_sim"] = ts_.to_dict("records")
            print("\ntargets (simulated sessions, linear nominal plant):\n"
                  + ts_.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
        if len(bad):
            print("FAILED:\n" + bad[["session", "case", "fault", "f_max", "rmse"]].to_string(index=False))
        for case in ("lin_nominal", "mj_identified", "lin_surface", "mj_phys_surface"):
            if any(k[1] == case for k in runs):
                for sc, names in S.PLAN.items():
                    if any((f"{sc}__{nm}", case) in runs for nm in names):
                        fig_sim_compare(runs, sc, case, names, figdir / f"sim_{sc}_{case}")
    (a.out / "design.json").write_text(json.dumps(report, indent=2, default=lambda o: o.tolist()
                                                  if isinstance(o, np.ndarray) else float(o)))
    print(f"written: {a.out}/design.json, controllers.csv, *_sweep.csv, figures/")


def replace_kf(pl, spec, base: K.ObserverFeedback, sigma_w, name):
    M, _, _ = K.kalman(pl, sigma_w, spec.R_v)
    return K.ObserverFeedback(name, pl, base.K, M, spec.aw_beta, dob=base.dob, info={"sigma_w": sigma_w, "R_v": spec.R_v})


if __name__ == "__main__":
    main()
