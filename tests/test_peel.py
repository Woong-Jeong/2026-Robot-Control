"""Peel analysis (E7 / E8): measurements file, per-controller table with in-potato improvement, E8 fit."""
import numpy as np
import pandas as pd
import pytest

from mec799 import core
from mec799.analysis import peel


def _run(path, f_std, target=15.0, seed=0):
    rng = np.random.default_rng(seed)
    n = 800
    t = np.arange(n) * 0.002
    f = target + f_std * rng.standard_normal(n)
    df = pd.DataFrame({"t": t, "phase": core.CONTROL, "fault": core.OK, "f": f, "r": target, "u": 0.004,
                       "cruise": 1, "s": t * 0.015, "s_meas": t * 0.015, "ft": 4.0, "x_meas": 0.004})
    df.to_csv(path, index=False)


def test_measurement_rows_and_derived(tmp_path):
    m = tmp_path / "meas.csv"
    r = peel.add_measurement({"label": "peel_e7__C4_p1A_r1", "skin_length_mm": "18", "stroke_length_mm": "20",
                              "thickness_mm": "1.0; 1.2;1.1", "weight_before_g": "150", "weight_after_g": "147.5"}, m)
    assert r["continuity"] == pytest.approx(0.9) and r["removed_g"] == pytest.approx(2.5)
    assert r["thickness_mean_mm"] == pytest.approx(1.1) and r["thickness_n"] == 3
    peel.add_measurement({"label": "peel_e7__C4_p1A_r1", "skin_length_mm": "25", "thickness_mm": "1"}, m)
    rows = peel.read_measurements(m)
    assert len(rows) == 1 and peel.derive(rows[0])["continuity"] == 1.0     # replaced, clipped at 1
    with pytest.raises(ValueError):
        peel.add_measurement({"label": "x", "thickness_mm": "12"}, m)


def test_controller_table_and_e8(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    meas = tmp_path / "meas.csv"
    for pot in ("1", "2"):
        for ctrl, sd in (("C0", 1.0), ("C4", 0.5)):
            lab = f"peel_e7__{ctrl}_p{pot}A_r1"
            _run(runs / f"{lab}_20261212_120000.csv", sd, seed=int(pot))
            peel.add_measurement({"label": lab, "skin_length_mm": "10" if ctrl == "C0" else "16",
                                  "thickness_mm": "1;1.1"}, meas)
    for i, (F, th) in enumerate(((5.0, "0.6;0.6"), (10.0, "0.9;0.9"), (15.0, "1.2;1.2"))):
        lab = f"peel_e8_f{F:g}__C5_p3A_r{i}"
        _run(runs / f"{lab}_20261212_120000.csv", 0.3, target=F, seed=10 + i)
        peel.add_measurement({"label": lab, "skin_length_mm": "20", "thickness_mm": th}, meas)
    pr = peel.peel_runs(runs, meas)
    assert set(pr["controller"]) == {"C0", "C4", "C5"} and set(pr["potato"]) == {"1", "2", "3"}
    tb = peel.controller_table(pr).set_index("controller")
    assert tb.loc["C4", "peel_f_std_mean"] < tb.loc["C0", "peel_f_std_mean"]
    assert tb.loc["C4", "continuity_vs_C0_pct"] == pytest.approx(60.0)       # 0.8 vs 0.5
    assert tb.loc["C4", "peel_f_std_vs_C0_pct"] > 30.0                       # lower std = improvement
    fit = peel.e8_fit(pr, tb.reset_index())
    assert fit["b_mm_per_N"] == pytest.approx(0.06, rel=0.05)
    assert fit["thickness_std_from_force_mm"]["C4"] < fit["thickness_std_from_force_mm"]["C0"]
