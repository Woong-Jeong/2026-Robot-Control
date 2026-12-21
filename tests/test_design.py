"""Design checks: pole placement, observer, DARE, Lyapunov, exported LTI = reference step function,
DOB disturbance estimate, and C++/Python parity of generated control sessions."""
import numpy as np
import pytest

from mec799 import config as C
from mec799.design import analysis as A
from mec799.design import controllers as K
from mec799.design import sessions as S
from mec799.design.plant import NominalPlant, analysis



@pytest.fixture(scope="module")
def plant():
    # second-order contact model of the size identified on the MuJoCo plant (K ~ 19 kN/m, 8.5 Hz, 30 ms)
    return NominalPlant.from_params(K=19280.0, wn=53.55, zeta=0.751, tau=0.030)


@pytest.fixture(scope="module")
def ctrls(plant):
    return K.design_all(plant, K.Spec(R_v=0.0068 ** 2, f_obs=8.0, q_max=0.05, sigma_w=1e-6))


def test_plant_analysis(plant):
    an = analysis(plant)
    assert an["rank_ctrb"] == an["rank_obsv"] == plant.n
    assert an["rank_ctrb_aug"] == an["rank_obsv_aug"] == plant.n + plant.d
    assert np.all(an["lyap_P_eig"] > 0) and np.all(an["lyap_Pc_eig"] > 0)
    assert an["zoh_check"] < 1e-12
    A_, B_, C_ = plant.ss_d()
    assert np.allclose(C_, [[1.0, 0.0]])                      # scaled observability coordinates
    # DC gain of the discrete realisation equals K
    assert np.isclose((C_ @ np.linalg.solve(np.eye(2) - A_, B_))[0, 0], plant.dc_gain, rtol=1e-9)


def test_pole_placement_char_poly(plant, ctrls):
    Acl = A.closed_loop_full_state(plant, ctrls["C1"].K)[0]
    np.testing.assert_allclose(np.poly(Acl), ctrls["C1"].info["char_poly"], atol=1e-8)


def test_separation_principle(plant, ctrls):
    """C2 closed loop = controller poles (C1) x observer poles x {0} (u_{k-1} state)."""
    c = ctrls["C2"]
    Acl = A.closed_loop(plant, c.lti())[0]
    Aa = c.A - np.outer(c.A @ c.M, c.C[0])
    want = np.polymul(np.polymul(ctrls["C1"].info["char_poly"], np.poly(Aa)), [1.0, 0.0])
    # the observer-chain duplicates are uncontrollable/unobservable modes at z = 0
    got = np.poly(Acl)
    n = len(want)
    np.testing.assert_allclose(got[:n], want, atol=1e-7)
    np.testing.assert_allclose(got[n:], 0.0, atol=1e-7)


def test_observer_poles(plant, ctrls):
    c = ctrls["C2"]
    ev = np.sort_complex(np.linalg.eigvals(c.A - np.outer(c.A @ c.M, c.C[0])))
    want = np.sort_complex(K.to_z(K.obs_poles(plant, K.Spec(f_obs=8.0)), plant.ts))
    np.testing.assert_allclose(ev, want, atol=1e-10)


def test_lqr_dare_and_kalman(plant):
    Q, R = K.bryson(plant, q_max=0.05)
    _, P, res = K.lqr_gain(plant, Q, R)
    assert res < 1e-9 and np.all(np.linalg.eigvalsh(0.5 * (P + P.T)) > -1e-9)
    M, Pk, _ = K.kalman(plant, 1e-6, 0.0068 ** 2)
    A_, _, C_ = plant.ss_d()
    assert np.max(np.abs(np.linalg.eigvals(A_ @ (np.eye(2) - np.outer(M, C_[0]))))) < 1


@pytest.mark.parametrize("name", ["C0", "C2", "C3", "C4", "C5"])
def test_closed_loop_stable_with_lyapunov(plant, ctrls, name):
    Acl = A.closed_loop(plant, ctrls[name].lti())[0]
    lmin, _, res = A.lyapunov_certificate(Acl)
    assert A.spectral_radius(Acl) < 1 and lmin > 0 and res < 1e-9


@pytest.mark.parametrize("name", ["C2", "C5"])
def test_exported_lti_equals_step(plant, ctrls, name):
    c = ctrls[name]
    Ac, Bc, Cc, Dc = c.lti()
    rng = np.random.default_rng(1)
    x1 = x2 = np.zeros(c.nx)
    for _ in range(300):
        v = rng.standard_normal(4) * [1, 1, 1e-4, 1e-5]
        x1, u1 = c.step(x1, v)
        u2 = Cc @ x2 + Dc @ v
        x2 = Ac @ x2 + Bc @ v
        assert np.isclose(u1, u2, rtol=1e-10, atol=1e-15)
    np.testing.assert_allclose(x1, x2, rtol=1e-9, atol=1e-15)


def test_dob_estimates_input_disturbance(plant):
    """DOB alone (no feedback): constant input disturbance is cancelled exactly in steady state."""
    c = K.ObserverFeedback("dob", plant, np.zeros(plant.n + plant.d + 1), np.zeros(plant.n), 0.0,
                           dob={"f_q": 4.0, "order": 3})
    cl = A.closed_loop(plant, c.lti())
    ys = A.step_response(*cl, 1, 3000, amp=1e-4)
    assert abs(ys[-1, 0]) < 1e-9                     # force deviation removed
    assert np.isclose(ys[-1, 1], -1e-4, rtol=1e-9)   # u = -d^ = -d



def test_gate_grid_from_model_spread():
    from mec799.design import cli as D
    assert D.gate_k_grid({"spread": {"gate_K": [0.56, 1.37]}}) == [0.56, 0.78, 1.0, 1.185, 1.37]
    assert D.gate_k_grid({}) == D.GATE_K
    assert D.GATE_D == [-2, -1, 0, 1, 2]          # +-4 ms at 2 ms


def test_dob_bandwidth_from_surface_spectrum(plant):
    from mec799.design import cli as D
    spec = K.Spec(R_v=0.0068 ** 2, f_obs=8.0, q_max=0.05, sigma_w=1e-6)
    c4 = K.design_all(plant, spec)["C4"]
    c5 = {fq: K.ObserverFeedback(f"C5_f{fq:g}", plant, c4.K, c4.M, spec.aw_beta, dob={"f_q": fq, "order": spec.q_order})
          for fq in D.F_Q_GRID}
    assert D.choose_fq(plant, c5, None)[0] == 2.0
    fq, why = D.choose_fq(plant, c5, {"f90_hz": 1.5})
    robust = sorted(f for f, ok in why["robust"].items() if ok)
    assert fq == next((f for f in robust if f >= 1.5), robust[-1])


def test_targets_from_simulated_sessions():
    import pandas as pd
    from mec799.design import cli as D
    g = pd.DataFrame([
        {"session": "ctl_force_steps__C4", "case": "lin_nominal", **{f"step{i}_overshoot_pct": 4.0 for i in range(4)},
         **{f"step{i}_settling_s": 0.2 for i in range(4)}, **{f"step{i}_ss_error": 0.01 for i in range(4)}},
        {"session": "ctl_dist_step__C0", "case": "lin_nominal", "dist_peak_e": 4.0, "dist_recovery_s": 0.2},
        {"session": "ctl_dist_step__C4", "case": "lin_nominal", "dist_peak_e": 2.0, "dist_recovery_s": 0.1}])
    t = D.targets_sim(g).set_index("name")
    assert bool(t.loc["C4", "ok_step"]) and bool(t.loc["C4", "ok_dist"])
    assert np.isclose(t.loc["C4", "dist_reduction"], 0.5) and not bool(t.loc["C0", "ok_dist"])


def test_peel_metrics_on_cruise_window():
    import pandas as pd
    from mec799.analysis import metrics as Mt
    n = 1000
    t = np.arange(n) * 0.002
    f = np.full(n, 15.0)
    f[300:320] = 0.5                     # one contact loss of 40 ms
    f[500:505] = 21.0                    # one over-force
    df = pd.DataFrame({"t": t, "f": f, "r": 15.0, "u": 0.0, "cruise": 1, "s": t * 0.015, "ft": 4.0})
    m = Mt.peel_metrics(df)
    assert m["peel_loss_n"] == 1 and abs(m["peel_loss_s"] - 0.04) < 1e-9 and m["peel_over_n"] == 1
    assert abs(m["peel_hold_ratio"] - (n - 25) / n) < 1e-12
    assert abs(m["peel_speed_mm_s"] - 15.0) < 1e-9
    assert Mt.peel_metrics(df.assign(cruise=0)) == {}


def test_escan_profile_recovers_curvature():
    import pandas as pd
    from mec799 import core
    from mec799.analysis import escan
    K, R, v = 15000.0, 0.06, 0.010
    t = np.arange(0, 2.0, 0.002)
    s = v * t
    surf_depth = s ** 2 / (2 * R)                          # surface falls away from the tool
    f = 3.0 + 0.2 * np.sin(2 * np.pi * 2.5 * t)
    x = surf_depth + f / K                                # blade = surface + compression
    df = pd.DataFrame({"t": t, "phase": core.CONTROL, "cruise": 1, "f": f, "x_meas": x, "s_meas": s, "s": s, "u": x})
    pr = escan.profile(df, K)
    assert abs(pr["radius_m"] - R) / R < 0.02 and pr["rough_rms"] < 1e-6
    assert abs(pr["speed"] - v) < 1e-9
