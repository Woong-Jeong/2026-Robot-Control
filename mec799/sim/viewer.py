"""One simulated run for the GUI: optional MuJoCo window, real-time pacing, live telemetry on stdout.

    python -m mec799.sim.viewer sessions/control/ctl_force_steps__C4.cfg --plant identified \
        --model results/sysid/model.json --out results/sim/gui --label ctl_force_steps__C4_sim1 [--no-viewer]

stdout: `TELEM t phase f r u_mm x_mm` every 10 ticks (50 Hz, same as /force_lab/telemetry), `RESULT {json}` at
the end. The window needs a display (DISPLAY / X11 socket); without one the run continues headless.
SIGTERM / SIGINT: abort -> retract, the run is still written.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

from mec799 import core
from mec799.sim.cli import DEFAULT_MODEL, make_plant, save_run
from mec799.sim.run import run


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", type=Path)
    ap.add_argument("--plant", choices=["identified", "physical", "linear"], default="identified")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-viewer", action="store_true")
    ap.add_argument("--speed", type=float, default=1.0, help="real-time factor with the window (0: as fast as possible)")
    ap.add_argument("--t-max", type=float, default=180.0)
    a = ap.parse_args(argv)

    stop = {"flag": False}
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.update(flag=True))

    plant, desc = make_plant(a.plant, a.model, a.seed)
    viewer = None
    if not a.no_viewer and a.plant != "linear" and plant.model is not None:
        if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
            print("viewer: no DISPLAY, running headless", flush=True)
        else:
            try:
                import mujoco.viewer
                viewer = mujoco.viewer.launch_passive(plant.model, plant.data, show_left_ui=False, show_right_ui=False)
                viewer.cam.lookat[:] = plant.mj.p0 if hasattr(plant, "mj") else plant.p0
                viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 0.45, 135.0, -20.0
            except Exception as e:  # noqa: BLE001  (no GL / no X access: keep running headless)
                print(f"viewer: cannot open the window ({e}); running headless", flush=True)
                viewer = None
    ts = 0.002
    t_wall0 = time.monotonic()

    def tick(pl, k, o, m):
        if k % 10 == 0:
            print(f"TELEM {k * ts:.3f} {o.phase} {m['f']:.4f} {o.r:.4f} {o.u * 1e3:.5f} "
                  f"{(m['x'] if m['x'] == m['x'] else 0.0) * 1e3:.5f}", flush=True)
        if viewer is not None:
            if not viewer.is_running():
                stop["flag"] = True
            elif k % 8 == 0:
                viewer.sync()
            if a.speed > 0:
                lag = k * ts / a.speed - (time.monotonic() - t_wall0)
                if lag > 0:
                    time.sleep(lag)
        return not stop["flag"]

    t0 = time.time()
    df = run(str(a.session), plant=plant, t_max=a.t_max, tick=tick)
    csv = save_run(df, a.session, a.out, a.label, desc)
    if viewer is not None:
        try:
            viewer.close()
        except Exception:  # noqa: BLE001
            pass
    res = {"csv": str(csv), "fault": df.attrs["fault"], "phase_end": core.PHASES[int(df["phase"].iloc[-1])],
           "sim_s": len(df) * ts, "wall_s": time.time() - t0, "f_max": float(df["f"].max()), "plant": a.plant}
    print("RESULT " + json.dumps(res), flush=True)
    return 0 if df.attrs["fault"] == "OK" else 1


if __name__ == "__main__":
    sys.exit(main())
