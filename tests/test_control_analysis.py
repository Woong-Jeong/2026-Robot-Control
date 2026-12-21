"""E4-E6 analysis (hunting-aware metrics) and the static / sliding identification (peel_id_prbs)."""
import numpy as np
import pandas as pd

from mec799 import core
from mec799.analysis import control as Ctl
from mec799.design import sessions as S
from mec799.sysid import models as M
from mec799.sysid import peel_id as PI

TS = 0.002


def test_parse_name():
    assert Ctl.parse_name("ctl_force_steps__C4") == ("ctl_force_steps", "C4")
    assert Ctl.parse_name("ctl_kalman__C4_hi") == ("ctl_kalman", "C4_hi")
    assert Ctl.parse_name("ctl_dist_sine2_C5_p6F_r2_20261212_104526") == ("ctl_dist_sine2", "C5")
    assert Ctl.parse_name("ctl_kalman_C4_lo_p6C_r1_20261212_104616") == ("ctl_kalman", "C4_lo")
    assert Ctl.parse_name("ctl_dist_sine__C0_identified_20261212_172004") == ("ctl_dist_sine", "C0")


def test_hunting_amplitude_and_follow_ratio():
    t = np.arange(0, 8, TS)
    hunt = 2.0 * np.sin(2 * np.pi * 1.5 * t)
    u = 1e-3 + 3e-4 * np.sin(2 * np.pi * 1.5 * t)
    s = pd.DataFrame({"tc": t, "r": 15.0, "f": 15.0 + hunt, "u": u, "x_meas": 1e-3 + 0.3 * (u - 1e-3)})
    h = Ctl.hunting(s, TS)
    assert abs(h["hunt_amp_N"] - 2.0) < 0.1
    assert abs(h["hunt_hz"] - 1.5) < 0.3
    assert abs(h["x_follow"] - 0.3) < 0.02


def test_level_error_averages_the_hunting():
    t = np.arange(0, 6, TS)
    r = np.where(t < 3, 10.0, 15.0)
    f = r - 0.4 + 2.0 * np.sin(2 * np.pi * 2.0 * t)      # 0.4 N below each level, 2 N hunting
    assert abs(Ctl.level_error(pd.DataFrame({"tc": t, "r": r, "f": f})) - 0.4) < 0.05


def test_peel_id_session():
    cfg, note = S.session("peel_id_prbs", "C0", None)
    assert cfg["controller"] == "admittance" and cfg["excite_in_control"] == 1
    assert cfg["exc.type"] == "prbs" and cfg["exc.amplitude"] == 0.00015
    assert cfg["stroke.start_s"] == 3.0 and cfg["stroke.speed"] == 0.010
    assert cfg["control_s"] >= 3.0 + 0.020 / 0.010
    assert "peel_id_prbs" in S.STROKE_SCENARIOS and S.PLAN["peel_id_prbs"] == ["C0"]


def _synthetic_run(model_static, model_sliding, seed):
    """CONTROL phase: 3 s static then 2 s sliding; u = excitation (open loop), f = G u + noise."""
    rng = np.random.default_rng(seed)
    n_st, n_sl = int(3.0 / TS), int(2.0 / TS)
    exc = np.repeat(rng.choice([-1.5e-4, 1.5e-4], size=(n_st + n_sl) // 5 + 1), 5)[: n_st + n_sl]
    f = np.concatenate([model_static.simulate(exc[:n_st]), model_sliding.simulate(exc[n_st:])])
    f = 15.0 + f + rng.normal(0, 0.1, len(f))
    s = np.concatenate([np.zeros(n_st), np.linspace(0, 0.02, n_sl)])
    cruise = np.concatenate([np.zeros(n_st), np.ones(n_sl)])
    return pd.DataFrame({"t": np.arange(n_st + n_sl) * TS, "phase": core.CONTROL, "fault": 0, "exc": exc,
                         "u": exc, "x_meas": exc, "f": f, "r": 15.0, "s": s, "cruise": cruise})


def test_peel_id_recovers_two_plants():
    static = M.CtModel("p2", {"K": 15000.0, "w": 65.0, "zeta": 0.6}, 4, TS)
    sliding = M.CtModel("p2", {"K": 9000.0, "w": 80.0, "zeta": 0.5}, 4, TS)
    runs = []
    for i in range(6):
        df = _synthetic_run(static, sliding, i)
        df.attrs["name"] = f"peel_id_prbs_C0_p1A_r{i}"
        runs.append(df)
    res, frfs = PI.analyse(runs, static)
    assert abs(res["static"]["K_N_per_mm"] / 15.0 - 1) < 0.1
    assert abs(res["sliding"]["K_N_per_mm"] / 9.0 - 1) < 0.1
    assert abs(res["K_ratio_sliding_static"] - 0.6) < 0.08
    assert abs(res["static"]["ux_mag_1.5Hz"] - 1.0) < 0.05
