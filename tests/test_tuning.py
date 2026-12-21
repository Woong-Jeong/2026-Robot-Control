"""Tuning on a measured plant FRF (design.cli --tune-frf) and the v1/v2 comparison helpers."""
import numpy as np

import mec799.design.cli as D
from mec799.analysis.control import pl_freq
from mec799.design import analysis as A
from mec799.design import controllers as K
from mec799.design.plant import NominalPlant

TS = 0.002


def _plant():
    w, z, Kp = 65.2, 0.576, 15392.5
    return NominalPlant(np.array([Kp]), np.array([1 / w ** 2, 2 * z / w, 1.0]), 4, TS)


def test_frf_margins_equal_model_margins_on_the_model_frf():
    pl = _plant()
    c = K.design_all(pl, K.Spec())["C4"]
    f = np.logspace(np.log10(0.3), np.log10(25), 800)
    meas = {"f": f, "P": pl_freq(pl, f)}
    m_frf = D.frf_margins(c.lti(), meas, TS)
    m_mod = A.margins(A.loop_gain(pl, c.lti(), f), f)
    assert abs(m_frf["pm_meas_deg"] - m_mod["pm_deg"]) < 0.5
    assert abs(m_frf["fc_meas_hz"] - m_mod["f_c"]) < 0.02


def test_tune_on_frf_meets_the_criteria():
    pl = _plant()
    f = np.logspace(np.log10(0.3), np.log10(25), 400)
    meas = {"f": f, "P": pl_freq(pl, f)}
    D.GATE_K = [0.74, 1.0, 2.045]
    spec, rows, chosen = D.tune_on_frf(pl, K.Spec(sigma_w=1e-6), meas, (0.74, 1.0, 2.045))
    assert set(chosen["found"]) == {"f_c", "q_max", "f_obs", "c3", "sigma_w"}
    assert len(rows) > 20
    for nm in ("C2", "C3", "C4"):
        ok_knob = {"C2": "f_obs", "C3": "c3", "C4": "sigma_w"}[nm]
        if chosen["found"][ok_knob]:
            c = K.design_all(pl, spec)[nm]
            assert D.frf_ok({**D.frf_margins(c.lti(), meas, TS, (0.74, 1.0, 2.045)), "robust": True})


def test_c3_own_knobs_change_only_c3():
    pl = _plant()
    a = K.design_all(pl, K.Spec())
    b = K.design_all(pl, K.Spec(q_max_c3=0.3, f_obs_c3=4.0))
    assert not np.allclose(a["C3"].K, b["C3"].K) and not np.allclose(a["C3"].M, b["C3"].M)
    assert np.allclose(a["C4"].K, b["C4"].K) and np.allclose(a["C2"].M, b["C2"].M)
