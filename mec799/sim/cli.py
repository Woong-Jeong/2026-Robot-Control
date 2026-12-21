"""Run session files in simulation; write CSV + JSON in the force_lab_node format.

    python -m mec799.sim.cli sessions/identification/id2_contact_prbs.cfg --out results/sim/x
    python -m mec799.sim.cli sessions/control/*.cfg --plant identified --model results/sysid/model.json
    python -m mec799.sim.cli sessions/identification/id*.cfg --plant physical --set k_e=25000 cmd_delay_s=0.034

Plants (--plant):
  identified  (default when --model is given) force = identified G(s) e^{-s tau} (model.json), MuJoCo robot follows
              the identified servo for motion and display (sim.identified)
  physical    MuJoCo contact model (spring + damping + relaxation) with parameters mapped from model.json
              (PlantParams.from_model), or the built-in defaults without --model
  linear      identified G(s) only, no MuJoCo (fast)
--set overrides PlantParams fields of the physical plant. --seed sets the sensor-noise seed (each run gets
seed + index). The CSV carries the logged columns plus the simulator truth (true_*).
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import time
from pathlib import Path

from mec799 import core
from mec799.sim.plant import PlantParams

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "results" / "sysid" / "model.json"


def parse_set(items: list[str]) -> dict:
    fields = {f.name: f for f in dataclasses.fields(PlantParams)}
    out = {}
    for it in items:
        k, v = it.split("=", 1)
        if k not in fields:
            raise SystemExit(f"unknown plant parameter {k}; known: {', '.join(fields)}")
        out[k] = tuple(float(x) for x in v.split(",")) if "," in v else (int(v) if k in ("seed", "lpf_order")
                                                                           else float(v))
    return out


def params_json(p) -> dict:
    d = {}
    for f in dataclasses.fields(p):
        v = getattr(p, f.name)
        d[f.name] = v if isinstance(v, (int, float, tuple, list, str)) else repr(v)
    return d


def make_plant(kind: str, model: Path | None, seed: int, over: dict | None = None, robot=True):
    """(plant, description dict) for kind identified | physical | linear."""
    over = over or {}
    if kind in ("identified", "linear"):
        if model is None or not Path(model).exists():
            raise SystemExit(f"--plant {kind} needs the identified model (results/sysid/model.json): run the identification first")
        from mec799.sim.identified import IdentifiedPlant
        pl = IdentifiedPlant(model, seed=seed, robot=robot and kind == "identified")
        return pl, {"kind": kind, "model": str(model), "G": pl.model_json["plant"].get("describe"),
                    "tau_s": pl.model_json["plant"].get("tau_s"), "servo": (pl.model_json.get("servo") or {}).get("describe")}
    if kind == "physical":
        from mec799.sim.plant import Plant
        p = PlantParams.from_model(model, seed=seed, **over) if model and Path(model).exists() \
            else PlantParams(**{**over, "seed": seed})
        return Plant(p), {"kind": "physical", "model": str(model) if model else None,
                          "mapped": getattr(p, "source", {}), "params": params_json(p)}
    raise SystemExit(f"unknown plant {kind}")


def save_run(df, session: Path, out: Path, label: str, plant_desc: dict) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    text = session.read_text()
    csv = out / f"{label}.csv"
    df.to_csv(csv, index=False, float_format="%.9g")
    meta = {"label": label, "session_file": str(session), "session_text": text,
            "session_sha256": hashlib.sha256(text.encode()).hexdigest(), "command_enabled": True,
            "simulated": True, "plant": plant_desc, "node_fault": "",
            "final_state": "FINISHED" if df.attrs["fault"] == "OK" else "FAULTED",
            "phase_end": core.PHASES[int(df["phase"].iloc[-1])], "fault": df.attrs["fault"], "rows": len(df)}
    csv.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return csv


def main(argv=None):
    from mec799.sim.run import run
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/sim/runs"))
    ap.add_argument("--plant", choices=["identified", "physical", "linear"], default=None)
    ap.add_argument("--model", type=Path, default=None, help=f"identified model (default {DEFAULT_MODEL.relative_to(ROOT)} if it exists)")
    ap.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repeat", type=int, default=1, help="runs per session (independent noise seeds)")
    ap.add_argument("--t-max", type=float, default=180.0)
    a = ap.parse_args(argv)
    model = a.model or (DEFAULT_MODEL if DEFAULT_MODEL.exists() else None)
    kind = a.plant or ("identified" if a.model else "physical")
    over = parse_set(a.set)
    i = 0
    for path in a.sessions:
        for rep in range(a.repeat):
            plant, desc = make_plant(kind, model, a.seed + i, over)
            i += 1
            label = path.stem if a.repeat == 1 else f"{path.stem}_r{rep + 1}"
            t0 = time.time()
            df = run(str(path), plant=plant, t_max=a.t_max)
            save_run(df, path, a.out, label, desc)
            f = df["f"]
            print(f"{label:<34s} {df.attrs['fault']:<14s} {len(df) * 0.002:6.1f} s sim in {time.time() - t0:5.1f} s"
                  f"  f [{f.min():6.2f}, {f.max():6.2f}] N  ({kind})")


if __name__ == "__main__":
    main()
