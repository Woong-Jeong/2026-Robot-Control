"""Peeling experiments E7 (controller comparison) and E8 (force-thickness): force metrics from the logs joined
with the manual measurements of the peel.

    python -m mec799.analysis.peel data/runs --meas data/peel/measurements.csv --out results/peel

Measurements (one row per stroke, entered in the GUI or by hand) in data/peel/measurements.csv:
    label                  run label (as in data/runs/notes.csv, without the time stamp)
    skin_length_mm         length of the continuous peel strip
    stroke_length_mm       commanded stroke length (default 20)
    thickness_mm           5-10 caliper readings separated by ';'
    weight_before_g / weight_after_g, photo (file name under data/peel/photos/), note
Derived: continuity = skin_length / stroke_length (<= 1), thickness mean / std, removed mass.

Outputs: peel_runs.csv (per stroke: controller, potato, site, peel_* force metrics, measurements),
peel_table.csv (per controller: mean +- std over strokes; improvement vs C0 inside the same potato, then
averaged over potatoes), e8_fit.json (thickness = a + b f over the E8 strokes; per controller the force std
converted to a thickness std, b * std(f)), figures/peel_force, figures/e8_fit.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from mec799 import core
from mec799.analysis import metrics as Mt
from mec799.analysis import plots as P
from mec799.sysid.data import load_run

ROOT = Path(__file__).resolve().parents[2]
MEAS = ROOT / "data" / "peel" / "measurements.csv"
MEAS_COLS = ["time", "label", "skin_length_mm", "stroke_length_mm", "thickness_mm", "weight_before_g",
             "weight_after_g", "photo", "note"]
METRICS = ["peel_hold_ratio", "peel_rmse", "peel_f_std", "peel_bias", "peel_f_mean", "peel_slope_deg", "peel_loss_n",
           "peel_over_n", "continuity",
           "thickness_std_mm", "removed_g"]
HIGHER_BETTER = {"peel_hold_ratio", "continuity"}
_STAMP = re.compile(r"_\d{8}_\d{6}$")


def label_of(stem: str) -> str:
    return _STAMP.sub("", stem)


def parse_thickness(text) -> list[float]:
    vals = [v for v in re.split(r"[;,\s]+", str(text or "").strip()) if v]
    out = []
    for v in vals:
        x = float(v)
        if not 0.0 < x < 10.0:
            raise ValueError(f"두께 {x} mm: 0–10 mm 범위 밖")
        out.append(x)
    return out


def derive(row: dict) -> dict:
    """Continuity, thickness statistics and removed mass of one measurement row."""
    out = {}
    try:
        skin, stroke = float(row.get("skin_length_mm") or "nan"), float(row.get("stroke_length_mm") or 20.0)
        out["continuity"] = float(min(1.0, skin / stroke)) if np.isfinite(skin) and stroke > 0 else np.nan
    except ValueError:
        out["continuity"] = np.nan
    th = parse_thickness(row.get("thickness_mm"))
    out["thickness_n"] = len(th)
    out["thickness_mean_mm"] = float(np.mean(th)) if th else np.nan
    out["thickness_std_mm"] = float(np.std(th, ddof=1)) if len(th) > 1 else np.nan
    try:
        out["removed_g"] = float(row["weight_before_g"]) - float(row["weight_after_g"])
    except (KeyError, TypeError, ValueError):
        out["removed_g"] = np.nan
    return out


def add_measurement(row: dict, path: Path = MEAS) -> dict:
    """Append (or replace, same label) one measurement row; returns the stored row with the derived values."""
    import time
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", str(row.get("label", ""))):
        raise ValueError("label이 비었거나 형식이 잘못되었습니다")
    clean = {k: str(row.get(k, "") if row.get(k) is not None else "").strip() for k in MEAS_COLS}
    clean["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    derive(clean)                                   # validates the numbers
    rows = read_measurements(path)
    rows = [r for r in rows if r.get("label") != clean["label"]] + [clean]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=MEAS_COLS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in MEAS_COLS})
    return {**clean, **derive(clean)}


def read_measurements(path: Path = MEAS) -> list[dict]:
    if not Path(path).is_file():
        return []
    with Path(path).open(newline="") as fh:
        return list(csv.DictReader(fh))


def notes_index(runs_dir: Path) -> dict:
    """label -> notes.csv row (potato, site, ...)."""
    p = Path(runs_dir) / "notes.csv"
    if not p.is_file():
        return {}
    with p.open(newline="") as fh:
        return {r.get("label", ""): r for r in csv.DictReader(fh)}


def peel_runs(runs_dir: Path, meas_path: Path = MEAS) -> pd.DataFrame:
    """One row per peel stroke (sessions peel_*): force metrics + manual measurements."""
    notes = notes_index(runs_dir)
    meas = {r["label"]: r for r in read_measurements(meas_path)}
    rows = []
    for f in sorted(Path(runs_dir).rglob("peel_*.csv")):
        try:
            df = load_run(f)
        except Exception:  # noqa: BLE001
            continue
        if "phase" not in df:
            continue
        lab = label_of(f.stem)
        stem = Path(df.attrs.get("meta", {}).get("session_file", "") or lab).stem
        scen, _, ctrl = stem.partition("__")
        ctrl = re.split(r"_p\d|_sim|_r\d", ctrl)[0] if ctrl else ""
        nt = notes.get(lab) or notes.get(f.stem) or {}
        m = re.search(r"_p(\d+)([A-Z])", lab)
        row = {"run": f.stem, "label": lab, "scenario": scen, "controller": ctrl,
               "potato": nt.get("potato") or (m.group(1) if m else ""), "site": nt.get("site") or (m.group(2) if m else ""),
               "fault": core.FAULTS[int(df["fault"].iloc[-1])] if "fault" in df else "?",
               "target_N": float(df.loc[df["phase"] == core.CONTROL, "r"].median()) if (df["phase"] == core.CONTROL).any() else np.nan}
        row.update(Mt.peel_metrics(df))
        if lab in meas:
            row.update({k: meas[lab].get(k, "") for k in MEAS_COLS if k not in ("time", "label")})
            row.update(derive(meas[lab]))
        rows.append(row)
    return pd.DataFrame(rows)


def controller_table(pr: pd.DataFrame, scenario="peel_e7") -> pd.DataFrame:
    """Per controller mean +- std over strokes, and the improvement vs C0 inside each potato (averaged)."""
    d = pr[(pr["scenario"] == scenario) & (pr["fault"] == "OK")] if len(pr) else pr
    if d.empty:
        return pd.DataFrame()
    cols = [c for c in METRICS if c in d]
    rows = []
    for ctrl, g in d.groupby("controller"):
        row = {"controller": ctrl, "n": len(g), "potatoes": g["potato"].nunique()}
        for c in cols:
            v = pd.to_numeric(g[c], errors="coerce")
            row[f"{c}_mean"], row[f"{c}_std"] = float(v.mean()), float(v.std(ddof=1)) if v.count() > 1 else np.nan
            imp = []
            for pot, gp in g.groupby("potato"):
                ref = pd.to_numeric(d[(d["controller"] == "C0") & (d["potato"] == pot)][c], errors="coerce").mean()
                val = pd.to_numeric(gp[c], errors="coerce").mean()
                if ctrl != "C0" and np.isfinite(ref) and abs(ref) > 1e-12 and np.isfinite(val):
                    sgn = 1.0 if c in HIGHER_BETTER else -1.0
                    imp.append(sgn * (val - ref) / abs(ref))
            row[f"{c}_vs_C0_pct"] = float(np.mean(imp) * 100) if imp else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def e8_fit(pr: pd.DataFrame, table: pd.DataFrame | None = None) -> dict:
    """thickness_mean = a + b f_mean over the E8 strokes; force std of each E7 controller -> thickness std."""
    d = pr[pr["scenario"].str.startswith("peel_e8") & (pr["fault"] == "OK")] if len(pr) else pr
    if d.empty or "thickness_mean_mm" not in d:
        return {}
    d = d[np.isfinite(pd.to_numeric(d["thickness_mean_mm"], errors="coerce")) & np.isfinite(d["peel_f_mean"])]
    if len(d) < 2 or d["peel_f_mean"].nunique() < 2:
        return {"n": int(len(d))}
    b, a = np.polyfit(d["peel_f_mean"], d["thickness_mean_mm"].astype(float), 1)
    out = {"n": int(len(d)), "a_mm": float(a), "b_mm_per_N": float(b),
           "points": d[["label", "peel_f_mean", "thickness_mean_mm"]].to_dict("records")}
    if table is not None and not table.empty and "peel_f_std_mean" in table:
        out["thickness_std_from_force_mm"] = {r["controller"]: float(abs(b) * r["peel_f_std_mean"])
                                              for _, r in table.iterrows()}
    return out


def plot_force(pr: pd.DataFrame, runs_dir: Path, path, scenario="peel_e7"):
    d = pr[(pr["scenario"] == scenario) & (pr["fault"] == "OK")]
    if d.empty:
        return
    fig, ax = P.fig(h=2.2)
    done = set()
    for _, r in d.iterrows():
        if r["controller"] in done:
            continue
        f = next(Path(runs_dir).rglob(f"{r['run']}.csv"), None)
        if f is None:
            continue
        df = load_run(f)
        c = df[df["cruise"] > 0] if "cruise" in df else df.iloc[0:0]
        if c.empty:
            continue
        st = P.ctrl_style(r["controller"]) if r["controller"] in P.CONTROLLERS else {}
        x = (c["s_meas"] if "s_meas" in c and np.isfinite(c["s_meas"]).all() else c["s"]) * 1e3
        ax.plot(x, c["f"], label=r["controller"], **{**st, "lw": 0.8})
        done.add(r["controller"])
    ax.axhline(float(d["target_N"].median()), color=P.AXIS, lw=0.8)
    ax.set_xlabel("stroke position $s$ [mm]")
    ax.set_ylabel("$f$ [N]")
    ax.legend(loc="lower left", ncol=3, fontsize=6)
    P.save(fig, path)


def plot_e8(fit: dict, path):
    if not fit.get("points"):
        return
    pts = pd.DataFrame(fit["points"])
    fig, ax = P.fig(h=1.9)
    ax.plot(pts["peel_f_mean"], pts["thickness_mean_mm"], "o", ms=3, color=P.color(0))
    if "b_mm_per_N" in fit:
        x = np.linspace(pts["peel_f_mean"].min(), pts["peel_f_mean"].max(), 10)
        ax.plot(x, fit["a_mm"] + fit["b_mm_per_N"] * x, color=P.color(1), ls="--",
                label=f"{fit['b_mm_per_N']:.3f} mm/N")
        ax.legend(loc="upper left")
    ax.set_xlabel("mean normal force [N]")
    ax.set_ylabel("peel thickness [mm]")
    P.save(fig, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=Path)
    ap.add_argument("--meas", type=Path, default=MEAS)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "peel")
    ap.add_argument("--same-potato", default="",
                    help="comma list of potato numbers that are one potato turned to other faces (e.g. 3,4,5): "
                         "grouped as the first one, so the within-potato C0 comparison spans them")
    a = ap.parse_args(argv)
    pr = peel_runs(a.runs, a.meas)
    same = [p.strip() for p in a.same_potato.split(",") if p.strip()]
    if same and len(pr):
        pr["potato_label"] = pr["potato"]
        pr.loc[pr["potato"].astype(str).isin(same), "potato"] = same[0]
    if pr.empty:
        raise SystemExit(f"no peel_* runs in {a.runs}")
    (a.out / "figures").mkdir(parents=True, exist_ok=True)
    pr.to_csv(a.out / "peel_runs.csv", index=False, float_format="%.5g")
    tb = controller_table(pr)
    if not tb.empty:
        tb.to_csv(a.out / "peel_table.csv", index=False, float_format="%.4g")
        print(tb.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    fit = e8_fit(pr, tb)
    (a.out / "e8_fit.json").write_text(json.dumps(fit, indent=1, default=float))
    plot_force(pr, a.runs, a.out / "figures" / "peel_force")
    plot_e8(fit, a.out / "figures" / "e8_fit")
    print(f"{len(pr)} peel runs -> {a.out}")


if __name__ == "__main__":
    main()
