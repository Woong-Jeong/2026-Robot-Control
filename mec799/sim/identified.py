"""MuJoCo plant driven by the identified transfer function (default simulation plant).

The contact force is the identified model itself: f = G(s) e^{-s tau} (u - gap), realised as the discrete
state space of design.plant.NominalPlant (ZOH, Ts) with the input-delay shift register (sim.linear.LinearPlant),
plus the step-0 sensor noise through the ATI 100 Hz filter. So u -> f in this simulation IS the G(s) of
results/sysid/model.json.

The MuJoCo UR5e follows the same command u through the identified servo of step 1 (delay tau_r, wr, zeta_r)
and shows the blade pressing into the potato (surface at `gap` below the start TCP, so the visible indentation
is x - gap); its TCP position along the normal is logged as x_meas, as on the robot.
MuJoCo's own contact force is switched off here (k_e = k_relax = c_e = 0), so the robot model only moves and
displays; the force never depends on the MuJoCo contact parameters.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from mec799.design.plant import NominalPlant
from mec799.sim.linear import LinearParams, LinearPlant
from mec799.sim.plant import Plant, PlantParams


def load_nominal(model) -> tuple[NominalPlant, dict]:
    m = json.loads(Path(model).read_text()) if not isinstance(model, dict) else model
    p = m["plant"]
    return NominalPlant(np.array(p["num"], float), np.array(p["den"], float), int(p["d"]), float(p["ts"])), m


def raw_noise_std(R_v, ts=0.002, lpf_hz=100.0):
    """Raw white-noise std whose 100 Hz-filtered version has variance R_v (sampling 1/ts)."""
    return float(np.sqrt(R_v) / np.sqrt(min(1.0, 2 * lpf_hz * ts)))


class IdentifiedPlant:
    """measure / advance / truth interface of sim.plant.Plant; force from G(s), motion from MuJoCo."""

    def __init__(self, model, seed=0, gap=0.004, robot=True, gain=1.0, extra_delay=0, noise=True, surface_s=None):
        nom, m = load_nominal(model)
        if gain != 1.0 or extra_delay:
            nom = NominalPlant(nom.num * gain, nom.den, nom.d + int(extra_delay), nom.ts)
        self.nominal, self.model_json = nom, m
        R_v = m.get("R_v") or 0.0
        lp = LinearParams(gap=gap, seed=seed, noise_std=raw_noise_std(R_v, nom.ts) if noise and R_v else 0.0)
        if surface_s is not None:
            lp.surface_s = surface_s
        self.lin = LinearPlant(nom, lp)
        self.mj = None
        if robot:
            pp = PlantParams.from_model(m, k_e=0.0, k_relax=0.0, c_e=0.0, noise_std=0.0, surface_gap=gap, seed=seed)
            self.mj = Plant(pp)
        self.p = self.mj.p if self.mj else LinearParams(gap=gap)
        self.K = float(nom.dc_gain)

    # MuJoCo handles for the viewer
    @property
    def model(self):
        return self.mj.model if self.mj else None

    @property
    def data(self):
        return self.mj.data if self.mj else None

    def measure(self):
        m = self.lin.measure()
        if self.mj is not None:
            m["x"] = self.mj.normal_position()
        return m

    def advance(self, u, s=0.0):
        self.lin.advance(u, s)
        if self.mj is not None:
            self.mj.advance(u, s)

    def truth(self):
        t = self.lin.truth()
        if self.mj is not None:
            mt = self.mj.truth()
            t.update(servo_x=mt["servo_x"], servo_v=mt["servo_v"], delta=float("nan"))
        return t
