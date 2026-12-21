"""Run a session config against a plant (MuJoCo, identified, linear); log with the same columns as force_lab_node."""
from __future__ import annotations

import pandas as pd

from mec799 import config as C
from mec799 import core
from mec799.sim.plant import Plant, PlantParams

LOG_COLS = ["k", "t", "phase", "fault", "f", "f_raw", "u_target", "u", "u_ctrl", "r", "exc", "dist", "x_meas",
            "limiter_sat", "s", "s_meas", "ft", "cruise"]
TRUTH_COLS = ["true_force", "true_delta", "true_relax", "true_servo_x", "true_servo_v"]


def run(cfg: dict | str, plant_params: PlantParams | None = None, plant=None,
        t_max: float = 120.0, frames=None, frame_every: int = 17, tick=None) -> pd.DataFrame:
    """cfg: dict (as for config.dump) or session file path. frames: callable(plant, k) for video capture.
    tick: callable(plant, k, out, meas) after every control tick (viewer, live telemetry); return False to abort."""
    kv = C.load(cfg) if isinstance(cfg, str) else C.parse(C.dump(cfg))
    scfg = core.SessionConfig.from_kv(kv)
    sess = core.Session(scfg)
    plant = plant or Plant(plant_params)
    rows = []
    n_max = int(t_max / scfg.ts)
    for k in range(n_max):
        m = plant.measure()
        o = sess.step(m["f"], m.get("ft", 0.0))
        tr = plant.truth()
        x = list(sess.lti.x) if sess.lti is not None else []
        rows.append([k, k * scfg.ts, o.phase, o.fault_code, m["f"], m["f_raw"], o.u_target, o.u, o.u_ctrl, o.r,
                     o.exc, o.dist, m["x"], int(o.sat), o.s, m.get("s", o.s), m.get("ft", 0.0), int(o.cruise),
                     tr["contact_force"], tr["delta"], tr["F_relax"], tr["servo_x"],
                     tr["servo_v"], *x])
        if frames is not None and k % frame_every == 0:
            frames(plant, k)
        if tick is not None and tick(plant, k, o, m) is False:
            sess.abort(core.EXTERNAL)   # stop button: retract as on the robot
            tick = None
        if o.done:
            break
        plant.advance(o.u, o.s)
    n_x = len(rows[0]) - len(LOG_COLS) - len(TRUTH_COLS)
    df = pd.DataFrame(rows, columns=LOG_COLS + TRUTH_COLS + [f"x{i}" for i in range(n_x)])
    df.attrs["plant"] = plant.p
    df.attrs["fault"] = core.FAULTS[int(df["fault"].iloc[-1])]
    return df
