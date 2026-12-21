"""Quick post-run check for the operator (one line per run).

    python -m mec799.analysis.check data/runs [--last 5]

Shows session, final state, faults, duration, force range, timing (period / input age) and
limiter saturation, so a bad run is noticed at the robot, not during the analysis.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mec799 import core


def summarize(csv: Path) -> dict:
    df = pd.read_csv(csv)
    meta_p = csv.with_suffix(".json")
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    out = {"run": csv.stem, "session": Path(meta.get("session_file", csv.stem)).stem,
           "enabled": meta.get("command_enabled", "?"), "state": meta.get("final_state", "?"),
           "fault": core.FAULTS[int(df["fault"].iloc[-1])], "node_fault": meta.get("node_fault", "") or "-",
           "dur_s": float(df["t"].iloc[-1] - df["t"].iloc[0]), "f_min": float(df["f"].min()), "f_max": float(df["f"].max())}
    phases = sorted(set(df["phase"].astype(int)))
    out["phases"] = "".join(core.PHASES[p][0] for p in phases)
    if "period_ms" in df:
        out["period_max_ms"] = float(df["period_ms"].max())
        out["period_p99_ms"] = float(np.percentile(df["period_ms"], 99))
    if "f_age_ms" in df:
        out["f_age_max_ms"] = float(df["f_age_ms"].max())
    if "limiter_sat" in df:
        out["sat_%"] = float(df["limiter_sat"].mean() * 100)
    if "newton_res_mm" in df:
        out["ik_res_max_mm"] = float(df["newton_res_mm"].max())
    ctl = df[df["phase"] == core.CONTROL]
    if not ctl.empty:
        out["ctl_rmse"] = float(np.sqrt(np.mean((ctl["r"] - ctl["f"]) ** 2)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, nargs="?", default=Path("data/runs"))
    ap.add_argument("--last", type=int, default=0, help="only the N most recent runs")
    a = ap.parse_args(argv)
    files = sorted(a.folder.rglob("*.csv"), key=lambda p: p.stat().st_mtime)
    if a.last:
        files = files[-a.last:]
    rows = []
    for f in files:
        try:
            rows.append(summarize(f))
        except Exception as e:  # noqa: BLE001
            rows.append({"run": f.stem, "fault": f"unreadable: {e}"})
    if not rows:
        print(f"no runs in {a.folder}")
        return
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    bad = df[(df.get("fault", "OK") != "OK") | (df.get("node_fault", "-") != "-")]
    if len(bad):
        print(f"\n!! {len(bad)} run(s) with a fault: repeat them (same label + _rN) before moving on")


if __name__ == "__main__":
    main()
