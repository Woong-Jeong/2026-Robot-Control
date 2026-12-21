"""Order rule, gain spread and static fits of the step-4 identification (mec799.sysid.cli)."""
import numpy as np
import pandas as pd

from mec799 import core
from mec799.sysid import cli
from mec799.sysid import models as M

TS = 0.002


def _table(p2, alt):
    return pd.DataFrame([{"model": "p2", "fit_val": p2}, {"model": cli.ORDER_ALT, "fit_val": alt}])


def _p2():
    return M.CtModel("p2", {"K": 15000.0, "w": 65.0, "zeta": 0.6}, 4, TS)


def test_order_rule_keeps_p2_when_fit_is_high():
    od = cli.order_decision(_table(80.0, 90.0), "auto", {"p2": _p2()})
    assert od["chosen"] == "p2" and od["rule"] == "p2"


def test_order_rule_takes_alt_only_if_admissible():
    relax = M.CtModel("p2z1r", {"K": 15000.0, "w": 65.0, "zeta": 0.6, "z": 500.0, "zr": 0.5, "pr": 0.7}, 4, TS)
    creep = M.CtModel("p2z1r", {"K": 30000.0, "w": 40.0, "zeta": 0.6, "z": 12.5, "zr": 12.5, "pr": 2.6}, 8, TS)
    assert cli.creep_ratio(relax) <= cli.CREEP_MAX < cli.creep_ratio(creep)
    assert cli.order_decision(_table(58.0, 66.0), "auto", {"p2z1r": relax})["chosen"] == "p2z1r"
    od = cli.order_decision(_table(58.0, 66.0), "auto", {"p2z1r": creep})
    assert od["chosen"] == "p2" and "creep" in od["reason"]
    assert cli.order_decision(_table(58.0, 60.0), "auto", {"p2z1r": relax})["chosen"] == "p2"   # gain < 5 points
    assert cli.order_decision(_table(58.0, 66.0), "p2z1r", {"p2z1r": creep})["chosen"] == "p2z1r"  # explicit


def test_spread_gate_is_union_of_run_and_static_gains():
    pr = pd.DataFrame({"K": [10e3, 20e3, 30e3], "w": [60.0, 70.0, 1e6], "zeta": [0.5, 0.6, 1e4],
                       "flag": ["", "", "diverged"]})
    st = pd.DataFrame({"k_push_N_per_mm": [8.0], "k_pull_N_per_mm": [24.0], "push_pull_ratio": [1 / 3]})
    sp = cli.spread_of(pr, 20e3, st)
    assert sp["K"]["ratio_min"] == 0.5 and sp["K"]["ratio_max"] == 1.5
    assert sp["gate_K"] == [0.4, 1.5]
    assert sp["w"]["max"] == 70.0 and sp["n_diverged"] == 1


def _bump_run(k_push, k_pull, lag=0.0):
    """Synthetic bump run in the EXCITE phase: +0.1/-0.1 mm holds, force with different push/pull gains."""
    n = int(1.0 / TS)
    levels = [0.0, 1e-4, 0.0, -1e-4, 0.0]
    exc = np.concatenate([np.full(n, v) for v in levels])
    u = exc.copy()
    f = 15.0 + np.where(exc > 0, k_push * exc, k_pull * exc)
    df = pd.DataFrame({"t": np.arange(len(u)) * TS, "phase": core.EXCITE, "u": u, "exc": exc,
                       "x_meas": u - lag, "f": f})
    df.attrs.update(name="id2_contact_bump_syn", session="id2_contact_bump", ok=True)
    return df


def test_static_fits_push_pull():
    sf = cli.static_fits([_bump_run(20e3, 30e3)])
    r = sf.iloc[0]
    assert abs(r["k_push_N_per_mm"] - 20.0) < 1e-6 and abs(r["k_pull_N_per_mm"] - 30.0) < 1e-6
    assert abs(r["push_pull_ratio"] - 2 / 3) < 1e-9
