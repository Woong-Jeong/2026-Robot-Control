"""Load runs (force_lab_node CSV/JSON or MuJoCo DataFrame) and cut identification segments."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from mec799 import core


@dataclass
class Segment:
    name: str
    ts: float
    u: np.ndarray            # input deviation [m]
    y: np.ndarray            # output deviation [N] (contact) or [m] (free space)
    output: str              # "f" or "x"
    meta: dict = field(default_factory=dict)

    @property
    def t(self):
        return np.arange(len(self.u)) * self.ts

    def highpass(self, fc=0.05, order=2) -> "Segment":
        """Same zero-phase high-pass on u and y: removes drift (relaxation, bias) without changing u->y."""
        sos = butter(order, fc, btype="high", fs=1.0 / self.ts, output="sos")
        return Segment(self.name, self.ts, sosfiltfilt(sos, self.u), sosfiltfilt(sos, self.y), self.output,
                       {**self.meta, "highpass_hz": fc})

    def detrend_rest(self) -> "Segment":
        """Remove a linear drift of y fitted on the rest samples (excitation 0) — for step ('bump') sessions,
        where a high-pass would turn 1 s steps into ramps. The relaxation drift then no longer counts as error."""
        rest = self.meta.get("rest")
        if rest is None or rest.sum() < 10:
            return self
        t = self.t
        c = np.polyfit(t[rest], self.y[rest], 1)
        return Segment(self.name, self.ts, self.u, self.y - np.polyval(c, t), self.output,
                       {**self.meta, "detrend": c.tolist()})

    def split(self, frac=0.67):
        n = int(len(self.u) * frac)
        ma, mb = dict(self.meta), dict(self.meta)
        if "rest" in self.meta:
            ma["rest"], mb["rest"] = self.meta["rest"][:n], self.meta["rest"][n:]
        a = Segment(self.name + ":est", self.ts, self.u[:n], self.y[:n], self.output, ma)
        b = Segment(self.name + ":val", self.ts, self.u[n:], self.y[n:], self.output, mb)
        return a, b


def load_run(path) -> pd.DataFrame:
    path = Path(path)
    df = pd.read_csv(path)
    meta_path = path.with_suffix(".json")
    df.attrs["meta"] = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    df.attrs["name"] = path.stem
    return df


def excite_segment(df: pd.DataFrame, output: str = "auto", name: str | None = None, skip_s: float = 0.0,
                   phase: int = core.EXCITE) -> Segment:
    """Input u - u(start), output f - f(start) or x_meas - x_meas(start) over the EXCITE (or CONTROL) phase."""
    s = df[df["phase"] == phase]
    if s.empty:
        raise ValueError("run has no rows in phase " + core.PHASES[phase])
    ts = float(np.median(np.diff(df["t"].to_numpy())))
    s = s.iloc[int(round(skip_s / ts)):]
    if output == "auto":
        output = "f" if s["f"].abs().mean() > 1.0 else "x"
    u = s["u"].to_numpy() - s["u"].iloc[0]
    col = "f" if output == "f" else "x_meas"
    y = s[col].to_numpy() - s[col].iloc[0]
    meta = {"rows": len(s), "f_mean": float(s["f"].mean()), "u_entry": float(s["u"].iloc[0])}
    if "exc" in s:   # samples where the excitation is at rest (bump sessions: baseline for drift removal)
        meta["rest"] = (s["exc"].abs() < 1e-9).to_numpy()
    return Segment(name or df.attrs.get("name", "run"), ts, u, y, output, meta)
