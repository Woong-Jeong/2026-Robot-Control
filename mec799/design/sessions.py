"""Control-experiment session files: the designed LTI matrices travel inside the session file,
so the robot (force_lab_node), the MuJoCo simulation and the linear plant run byte-identical controllers.

  ctl_force_steps   reference steps 10 -> 15 -> 20 -> 15 N (tracking)          C0, C2, C3, C4, C5
  ctl_dist_step     15 N, +0.3 mm surface/input disturbance from 2 s to 6 s     C0, C3, C4, C5
  ctl_dist_sine     15 N, 0.1 mm input disturbance sine 0.5 Hz                  C0, C4, C5
  ctl_dist_sine2    15 N, 0.1 mm input disturbance sine 2 Hz (E6)               C0, C4, C5
  ctl_kalman        15 N hold, step to 20 N at 4 s (E5: Kalman tuning)          C4_lo, C4, C4_hi
  escan             1.5 N, 10 mm/s stroke: surface profile (E-scan)              C5
  peel_e8_f5/10/15  5 / 10 / 15 N, 15 mm/s stroke: force-thickness (E8)          C5
  peel_e7           15 N, 15 mm/s stroke: controller comparison (E7)             C0, C2, C3, C4, C5
  peel_air          no contact (contact 0), u = 0, the same 20 mm stroke in the air   none (zero LTI)
  peel_id_prbs      15 N, PRBS 0.15 mm added to u all along the CONTROL phase: 3 s static contact, then
                    a 20 mm / 10 mm/s stroke -> u -> f of the static and the sliding contact, same site and run  C0
                    first robot check of the stroke direction, lift and return; contact > 3 N -> FREE_CONTACT
Stroke sessions: stroke.length 20 mm along tool +x (the blade's cutting direction; sites.json gives the
feasible length and whether the tool must approach turned by 180 deg), du_max 4 mm (the normal loop follows
the surface drop of a straight line on a convex potato, about L^2 / 2R), tangential force abort 25 N.
C1 (pole placement with the true state) is simulation-only; the DOB bandwidth variants stay in the design
analysis and figures (C5 is the chosen f_Q).

Session limiter (safety layer, same for every controller): 10 mm/s as the existing admittance
controller, 2 m/s^2. The admittance's own 0.32 m/s^2 would saturate on sub-micrometre sensor-noise
jitter of the observer-based controllers (second difference > a_max Ts^2 = 1.3 um), which would turn the
comparison into a comparison of limiter nonlinearity; C0 keeps its internal 10 mm/s, 0.32 m/s^2.
"""
from __future__ import annotations

import numpy as np

from mec799 import config as Cfg
from mec799.sessions import prbs

COMMON = {"ts": 0.002, "init_s": 0.5, "f_abort": 35.0, "retract_v_max": 0.010, "contact": 1,
          "approach.v_fast": 0.005, "approach.v_slow": 0.001, "approach.slow_force": 0.5, "approach.hold_s": 0.03,
          "approach.max_travel": 0.015, "f_loss": 0.5, "loss_s": 0.1, "du_max": 0.002, "settle_s": 2.0,
          "v_max": 0.010, "a_max": 2.0}

C0_PARAMS = {"adm.mass": 6.0, "adm.damping": 1000.0, "adm.stiffness": 0.0, "adm.deadband": 0.2,
             "adm.max_force_error": 20.0, "adm.v_max": 0.010, "adm.a_max": 0.32, "adm.filter_alpha": 0.0}


def step_ref(times, levels):
    """Piecewise-constant reference with 1 ms edges."""
    t, v = [0.0], [levels[0]]
    for ti, lv in zip(times, levels[1:]):
        t += [ti - 0.001, ti]
        v += [v[-1], lv]
    return {"ref.t": t, "ref.v": v}


SCENARIOS = {
    "ctl_force_steps": ({"approach.target_force": 10.0, "control_s": 12.0,
                         **step_ref([2.0, 5.0, 8.0], [10, 15, 20, 15])},
                        "approach 10 N; reference 10 -> 15 (2 s) -> 20 (5 s) -> 15 N (8 s)"),
    "ctl_dist_step": ({"approach.target_force": 15.0, "control_s": 9.0, "ref.t": [0.0], "ref.v": [15.0],
                       "dist.t": [0.0, 1.999, 2.0, 5.999, 6.0], "dist.v": [0.0, 0.0, 3e-4, 3e-4, 0.0]},
                      "15 N; input disturbance +0.3 mm from 2 s to 6 s"),
    "ctl_dist_sine": ({"approach.target_force": 15.0, "control_s": 13.0, "ref.t": [0.0], "ref.v": [15.0],
                       "dist.sine.amp": 1e-4, "dist.sine.freq_hz": 0.5, "dist.sine.t_on": 1.0,
                       "dist.sine.t_off": 13.0, "dist.sine.ramp_s": 1.0},
                      "15 N; input disturbance 0.1 mm sine 0.5 Hz"),
    "ctl_dist_sine2": ({"approach.target_force": 15.0, "control_s": 13.0, "ref.t": [0.0], "ref.v": [15.0],
                        "dist.sine.amp": 1e-4, "dist.sine.freq_hz": 2.0, "dist.sine.t_on": 1.0,
                        "dist.sine.t_off": 13.0, "dist.sine.ramp_s": 1.0},
                       "15 N; input disturbance 0.1 mm sine 2 Hz"),
    "ctl_kalman": ({"approach.target_force": 15.0, "control_s": 8.0, **step_ref([4.0], [15, 20])},
                   "15 N hold 4 s (noise), then step to 20 N (Kalman tuning lo / nominal / hi)"),
}
STROKE = {"stroke.length": 0.020, "stroke.speed": 0.015, "stroke.accel": 0.1, "stroke.start_s": 1.0,
          "stroke.lift": 0.010, "stroke.dir": [1.0, 0.0, 0.0], "ft_abort": 25.0, "du_max": 0.004}


def stroke_session(force, speed=0.015, length=0.020, extra=None, start_s=1.0):
    """Constant force reference, stroke after start_s, 0.5 s hold after the stroke."""
    st = {**STROKE, "stroke.speed": speed, "stroke.length": length, "stroke.start_s": start_s}
    t_stroke = length / speed + speed / st["stroke.accel"]
    return {"approach.target_force": force, "control_s": round(st["stroke.start_s"] + t_stroke + 0.5, 3),
            "ref.t": [0.0], "ref.v": [force], **st, **(extra or {})}


SCENARIOS.update({
    "escan": (stroke_session(1.5, speed=0.010, extra={"f_loss": 0.2, "loss_s": 0.2}),
              "E-scan: 1.5 N, 10 mm/s, 20 mm stroke (surface profile = x_n - f/K)"),
    "peel_e8_f5": (stroke_session(5.0), "E8: 5 N, 15 mm/s, 20 mm stroke (force-thickness)"),
    "peel_e8_f10": (stroke_session(10.0), "E8: 10 N, 15 mm/s, 20 mm stroke (force-thickness)"),
    "peel_e8_f15": (stroke_session(15.0), "E8: 15 N, 15 mm/s, 20 mm stroke (force-thickness)"),
    "peel_e7": (stroke_session(15.0), "E7: 15 N, 15 mm/s, 20 mm stroke (controller comparison)"),
    "peel_air": (stroke_session(0.0, extra={"contact": 0}),
                 "air stroke: no contact, u = 0, 20 mm at 15 mm/s, lift 10 mm and return (direction check)"),
    # identification while sliding (closed loop, C0 keeps the force on the curved surface; the PRBS added to u is
    # the instrument): the static E4-E6 runs hunt at 1.2-2 Hz (joint stick-slip), the peel strokes do not
    "peel_id_prbs": (stroke_session(15.0, speed=0.010, start_s=3.0,
                                    extra={"excite_in_control": 1, **prbs(0.00015, seed=13)}),
                     "sliding identification: 15 N, PRBS 0.15 mm on u, 3 s static then 20 mm at 10 mm/s"),
})
STROKE_SCENARIOS = ("peel_air", "escan", "peel_e8_f5", "peel_e8_f10", "peel_e8_f15", "peel_e7", "peel_id_prbs")

SCENARIO_KO = {"ctl_force_steps": "힘 추종 10→15→20→15 N", "ctl_dist_step": "외란 계단 +0.3 mm (2–6 s)",
               "ctl_dist_sine": "외란 사인 0.1 mm, 0.5 Hz", "ctl_dist_sine2": "외란 사인 0.1 mm, 2 Hz",
               "ctl_kalman": "칼만 튜닝 3종: 15 N 유지 후 20 N step",
               "escan": "표면 스캔 1.5 N, 10 mm/s", "peel_e8_f5": "E8 힘–두께 5 N", "peel_e8_f10": "E8 힘–두께 10 N",
               "peel_e8_f15": "E8 힘–두께 15 N", "peel_e7": "E7 박피 스트로크 15 N, 15 mm/s",
               "peel_air": "공중 스트로크(접촉 없음): 방향·들어올림·복귀 확인",
               "peel_id_prbs": "박피 중 식별: 15 N + PRBS 0.15 mm, 3 s 정지 → 20 mm 스트로크 10 mm/s"}


def lti_keys(lti) -> dict:
    A, B, C, D = (np.asarray(m, float) for m in lti)
    return {"controller": "lti", "lti.n": A.shape[0], "lti.A": A, "lti.B": B, "lti.C": C, "lti.D": D}


NULL_CONTROLLER = "none"    # zero LTI (u = 0): the air stroke has nothing to control


def controller_keys(name, ctrl) -> dict:
    if name == NULL_CONTROLLER:
        return lti_keys((np.zeros((1, 1)), np.zeros((1, 4)), np.zeros((1, 1)), np.zeros((1, 4))))
    if name == "C0":
        return {"controller": "admittance", **C0_PARAMS}
    return lti_keys(ctrl.lti())


def session(scenario: str, name: str, ctrl) -> tuple[dict, str]:
    sc, note = SCENARIOS[scenario]
    cfg = {**COMMON, **sc, **controller_keys(name, ctrl)}
    return cfg, f"{scenario} / {name}: {note}"


# which controllers run in which scenario (keys of the controller dict built by the design CLI)
PLAN = {
    "ctl_force_steps": ["C0", "C2", "C3", "C4", "C5"],
    "ctl_dist_step": ["C0", "C3", "C4", "C5"],
    "ctl_dist_sine": ["C0", "C4", "C5"],
    "ctl_dist_sine2": ["C0", "C4", "C5"],
    "ctl_kalman": ["C4_lo", "C4", "C4_hi"],
    # E-scan / E8 run with C5: on the curved-surface gate C3 lost contact at 1.5 / 5 N and exceeded the
    # RMSE limit at 10 / 15 N, C5 passed every case (user decision 2026-12-12); C3 stays in the E7 comparison
    "escan": ["C5"],
    "peel_e8_f5": ["C5"], "peel_e8_f10": ["C5"], "peel_e8_f15": ["C5"],
    "peel_e7": ["C0", "C2", "C3", "C4", "C5"],
    "peel_air": [NULL_CONTROLLER],
    "peel_id_prbs": ["C0"],
}
REPEATS = {"ctl_force_steps": 3, "ctl_dist_step": 2, "ctl_dist_sine": 2, "ctl_dist_sine2": 2, "ctl_kalman": 2,
           "escan": 3, "peel_e8_f5": 2, "peel_e8_f10": 2, "peel_e8_f15": 2, "peel_e7": 3, "peel_air": 1,
           "peel_id_prbs": 10}


def write_all(out_dir, controllers: dict, plan=PLAN, header_extra="") -> list[tuple[str, str]]:
    written = []
    for sc, names in plan.items():
        for nm in names:
            if nm not in ("C0", NULL_CONTROLLER) and nm not in controllers:
                continue
            cfg, note = session(sc, nm, controllers.get(nm))
            path = f"{out_dir}/{sc}__{nm}.cfg"
            digest = Cfg.write(path, cfg, header=note + ("\n" + header_extra if header_extra else ""))
            written.append((path, digest))
    return written
