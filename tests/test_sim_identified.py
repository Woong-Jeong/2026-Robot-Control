"""The simulation plant driven by the identified model: u -> f must be exactly G(s) e^{-s tau}."""
import math

import numpy as np
import pytest

from mec799.design.plant import NominalPlant
from mec799.sim.linear import LinearParams, LinearPlant
from mec799.sim.plant import PlantParams


def model_dict(K=19000.0, wn=2 * math.pi * 8.5, zeta=0.75, tau=0.030, R_v=1.8e-4):
    pl = NominalPlant.from_params(K, wn, zeta, tau)
    return {"plant": {"num": pl.num.tolist(), "den": pl.den.tolist(), "d": pl.d, "ts": pl.ts,
                      "params": {"K": K, "w": wn, "zeta": zeta}, "tau_s": tau, "describe": "test"},
            "R_v": R_v, "relaxation": {"ratio": 0.2, "tau_s": 1.5},
            "servo": {"params": {"K": 1.0, "w": 2 * math.pi * 9.0, "zeta": 0.85}, "tau_s": 0.032, "describe": "servo"}}


def test_from_model_maps_identification_to_mujoco():
    p = PlantParams.from_model(model_dict())
    assert p.cmd_delay_s == pytest.approx(0.032)
    assert p.servo_wn_hz == pytest.approx(9.0)
    assert p.servo_zeta == pytest.approx(0.85)
    assert p.k_e + p.k_relax == pytest.approx(19000.0)       # instantaneous stiffness = identified K
    assert p.k_relax == pytest.approx(0.2 * 19000.0)
    assert p.tau_relax == pytest.approx(1.5)
    # raw noise through the 100 Hz filter at 1 kHz has the measured std
    assert p.noise_std * math.sqrt(2 * p.lpf_hz * p.physics_dt) == pytest.approx(math.sqrt(1.8e-4))
    assert set(p.source) == {"servo", "contact", "noise"}


def test_from_model_keeps_defaults_without_identification():
    p = PlantParams.from_model({})
    assert p == PlantParams()


def response(plant, u):
    f = []
    for uk in u:
        f.append(plant.measure()["f"])
        plant.advance(uk)
    return np.array(f)


def test_identified_plant_force_is_the_identified_tf():
    from mec799.sim.identified import IdentifiedPlant
    m = model_dict()
    nom = NominalPlant(np.array(m["plant"]["num"]), np.array(m["plant"]["den"]), m["plant"]["d"], 0.002)
    gap = 0.004
    u = np.concatenate([np.full(300, gap), np.full(300, gap + 1e-4), np.full(300, gap - 1e-4)])
    ref = LinearPlant(nom, LinearParams(gap=gap, noise_std=0.0))
    ident = IdentifiedPlant(m, robot=False, noise=False, gap=gap)
    f_ref, f_id = response(ref, u), response(ident, u)
    np.testing.assert_allclose(f_id, f_ref, atol=1e-9)
    # the input delay is d samples, and 0.1 mm gives K * 0.1 mm at steady state
    k0 = 300
    first = np.argmax(np.abs(f_id[k0:] - f_id[k0 - 1]) > 1e-9)
    assert first == nom.d + 1      # measured before advance: one extra tick
    assert f_id[599] - f_id[299] == pytest.approx(19000.0 * 1e-4, rel=2e-3)


def test_sensor_filter_is_not_applied_twice():
    """G(s) came from the filtered force: the simulation filters the noise only."""
    m = model_dict()
    nom = NominalPlant(np.array(m["plant"]["num"]), np.array(m["plant"]["den"]), m["plant"]["d"], 0.002)
    a = LinearPlant(nom, LinearParams(gap=0.0, noise_std=0.0))
    b = LinearPlant(nom, LinearParams(gap=0.0, noise_std=0.0, filter_signal=True))
    u = np.full(200, 1e-4)
    fa, fb = response(a, u), response(b, u)
    lag = lambda f: np.argmax(f > 0.5 * f[-1])
    assert lag(fb) > lag(fa)        # the filtered variant lags (double counting the sensor filter)
