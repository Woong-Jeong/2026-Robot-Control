"""Consistency check: does the simulation reproduce the identified G(s)?

Runs the step-2 sessions (id2_contact_prbs, id2_contact_bump) on the identified MuJoCo plant, identifies
the model again from those simulated runs with the same CLI as for the robot, and compares the parameters
and the fit of the robot model on the simulated data.

    python -m mec799.sim.consistency results/sysid/model.json --out results/sim/consistency
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from mec799.sim.cli import make_plant, save_run
from mec799.sim.run import run

ROOT = Path(__file__).resolve().parents[2]
SESSIONS = ["id2_contact_prbs", "id2_contact_bump"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "sim" / "consistency")
    ap.add_argument("--repeat", type=int, default=2)
    a = ap.parse_args(argv)
    if a.out.exists():
        shutil.rmtree(a.out)
    runs = a.out / "runs"
    i = 0
    for name in SESSIONS:
        cfg = ROOT / "sessions" / "identification" / f"{name}.cfg"
        for rep in range(a.repeat):
            plant, desc = make_plant("identified", a.model, 200 + i)
            i += 1
            df = run(str(cfg), plant=plant)
            save_run(df, cfg, runs, f"{name}_sim_r{rep + 1}", desc)
            print(f"{name} r{rep + 1}: {df.attrs['fault']}", flush=True)
    from mec799.sysid import cli as sysid
    robot = json.loads(Path(a.model).read_text())
    sysid.main([str(runs), "--out", str(a.out / "sysid"), "--nominal", robot["plant"]["structure"]])
    sim = json.loads((a.out / "sysid" / "model.json").read_text())
    rows = []
    for key, lab in (("K_N_per_mm", "K [N/mm]"), ("tau_ms", "tau [ms]"), ("wn_hz", "wn [Hz]"), ("zeta", "zeta")):
        r, s = robot["tf"].get(key), sim["tf"].get(key)
        rows.append({"param": lab, "robot": r, "sim": s,
                     "rel_err_pct": None if not r or s is None else 100.0 * (s - r) / r})
    out = {"params": rows, "sim_fit_est": sim["tf"]["fit_est"], "sim_fit_val": sim["tf"]["fit_val"],
           "robot_model": robot["plant"]["describe"], "sim_model": sim["plant"]["describe"],
           "note": "sim runs: identified plant (force = G(s) of the robot model, noise R_v); "
                   "parameters re-identified with mec799.sysid.cli"}
    (a.out / "consistency.json").write_text(json.dumps(out, indent=2))
    print("\nrobot vs simulation (re-identified):")
    for r in rows:
        print(f"  {r['param']:<9s} robot {r['robot']:.4g}  sim {r['sim']:.4g}  ({r['rel_err_pct']:+.2f} %)")


if __name__ == "__main__":
    main()
