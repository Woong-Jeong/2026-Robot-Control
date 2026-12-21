"""Nonparametric frequency response: Welch H1 estimate with coherence."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import csd, welch


@dataclass
class Frf:
    f: np.ndarray
    H: np.ndarray
    coh: np.ndarray

    def band(self, fmin, fmax, coh_min=0.0):
        m = (self.f >= fmin) & (self.f <= fmax) & (self.coh >= coh_min)
        return Frf(self.f[m], self.H[m], self.coh[m])


def h1(u, y, ts, seg_s=10.24, overlap=0.5) -> Frf:
    nper = int(round(seg_s / ts))
    nper = min(nper, len(u))
    kw = dict(fs=1.0 / ts, window="hann", nperseg=nper, noverlap=int(overlap * nper), detrend="constant")
    f, Puu = welch(u, **kw)
    _, Pyy = welch(y, **kw)
    _, Puy = csd(u, y, **kw)
    H = Puy / Puu   # scipy csd(x, y) = E[conj(X) Y] -> Puy / Puu = Y/U
    coh = np.abs(Puy) ** 2 / (Puu * Pyy)
    return Frf(f[1:], H[1:], coh[1:])


def avg(frfs: list[Frf]) -> Frf:
    """Average several H1 estimates on the same grid (complex mean)."""
    f = frfs[0].f
    for x in frfs:
        assert np.allclose(x.f, f)
    return Frf(f, np.mean([x.H for x in frfs], axis=0), np.mean([x.coh for x in frfs], axis=0))
