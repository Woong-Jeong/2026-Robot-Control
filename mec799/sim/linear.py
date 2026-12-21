"""Linear plant with the session interface of mec799.sim.plant.Plant (measure / advance / truth).

The identified model y = G(s) e^{-s tau} (u - gap), made unilateral (f = max(0, y)) so that the
same session files (approach, settle, control, retract) run unchanged. Measurement: f plus white
noise through the ATI 4th-order 100 Hz Butterworth. The filter acts on the noise only: G(s) was identified
from the filtered force, so it already contains the filter's lag (filter_signal=True would count it twice). Used for fast design checks and Monte-Carlo
runs; the MuJoCo plant remains the higher-fidelity check (robot dynamics, relaxation, contact).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import butter, sosfilt_zi

from mec799.core import Pwl
from mec799.design.plant import NominalPlant


@dataclass
class LinearParams:
    gap: float = 0.004          # surface distance along n at u = 0 [m]
    noise_std: float = 0.015    # raw sensor noise before the ATI filter [N]
    lpf_hz: float = 100.0
    lpf_order: int = 4
    seed: int = 0
    filter_signal: bool = False   # True: filter f + noise (only for a G(s) identified from unfiltered force)
    surface_s: Pwl = field(default_factory=Pwl)   # surface height toward the tool vs stroke position s [m]
    mu: float = 0.3               # display friction: ft = mu f (the force model is normal only)


class LinearPlant:
    def __init__(self, model: NominalPlant, params: LinearParams | None = None):
        self.m = model
        self.p = params or LinearParams()
        self.A, self.B, self.C = model.ss_d()
        self.rng = np.random.default_rng(self.p.seed)
        self.sos = butter(self.p.lpf_order, self.p.lpf_hz, fs=1.0 / model.ts, output="sos")
        self.reset()

    def reset(self):
        n, d = self.m.n, self.m.d
        # equilibrium for the constant input -gap (robot at u = 0, surface `gap` away)
        self.x = np.linalg.solve(np.eye(n) - self.A, self.B[:, 0] * (-self.p.gap))
        self.buf = [0.0] * d
        self.zi = sosfilt_zi(self.sos) * 0.0
        self.f_true = 0.0

    def _force(self):
        return max(0.0, float(self.C[0] @ self.x))

    def measure(self):
        self.f_true = self._force()
        noise = self.p.noise_std * self.rng.standard_normal()
        raw = self.f_true + noise
        f = raw if self.p.filter_signal else noise
        zi = self.zi
        for s in range(self.sos.shape[0]):
            b0, b1, b2, _, a1, a2 = self.sos[s]
            y = b0 * f + zi[s, 0]
            zi[s, 0] = b1 * f - a1 * y + zi[s, 1]
            zi[s, 1] = b2 * f - a2 * y
            f = y
        if not self.p.filter_signal:
            f += self.f_true
        return {"f": f, "f_raw": raw, "x": float("nan"), "wrench": None, "ft": self.p.mu * self.f_true}

    def advance(self, u, s=0.0):
        """u: normal command, s: stroke position; the surface profile under the blade adds to the penetration
        (both delayed with the robot motion)."""
        u = u + self.p.surface_s.eval(s)
        u_del = self.buf.pop(0) if self.m.d > 0 else u
        self.buf.append(u)
        self.x = self.A @ self.x + self.B[:, 0] * (u_del - self.p.gap)

    def truth(self):
        # x in design coordinates, relative to the contact-free equilibrium
        return {"contact_force": self._force(), "delta": float("nan"), "F_relax": float("nan"),
                "servo_x": float(self.x[0]), "servo_v": float(self.x[1]) if len(self.x) > 1 else float("nan"),
                "x": self.x.copy()}
