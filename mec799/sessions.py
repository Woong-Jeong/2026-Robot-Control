"""Write the identification session files to sessions/identification/ (one file per protocol step).

    step 0  id0_noise_hold      press the potato to 15 N and hold 30 s       -> sensor noise R_v, relaxation
    step 1  id1_free_bump       blade in the air, step pushes                  -> robot delay / servo response (validation)
            id1_free_shake      blade in the air, PRBS shaking                 -> robot delay / servo response (estimation)
    step 2  id2_contact_bump    15 N contact, step pushes                      -> K, tau, wn, zeta
            id2_contact_prbs    15 N contact, PRBS                              -> K, tau, wn, zeta (nominal model)
            id2_contact_prbs_f10/_f20  same PRBS at 10 / 20 N                  -> K range vs force (validation)
    step 3  id3_validate_bump   same pushes as id2_contact_bump, OTHER potato  -> validation of the step-2 model
    step 4  (offline) python -m mec799.sysid.cli data/runs                     -> G(s), state space, fit %

Each file is the single source for both the real robot (force_lab_node) and the MuJoCo plant
(mec799.sim). The logged u is the motion-limiter output, i.e. the input actually sent to the robot,
so the limiter rounding the PRBS edges does not bias the identification.

  python -m mec799.sessions
"""
from pathlib import Path

from mec799 import config as C

OUT = Path(__file__).resolve().parents[1] / "sessions" / "identification"
F0 = 15.0   # operating force [N]

COMMON = {"ts": 0.002, "init_s": 0.5, "f_abort": 35.0, "retract_v_max": 0.010}
FREE = {**COMMON, "contact": 0, "f_free_abort": 5.0, "settle_s": 1.0, "v_max": 0.030, "a_max": 1.5}
CONTACT = {**COMMON, "contact": 1, "approach.v_fast": 0.005, "approach.v_slow": 0.001,
           "approach.slow_force": 0.5, "approach.hold_s": 0.03, "approach.max_travel": 0.015,
           "approach.target_force": F0, "f_loss": 0.5, "loss_s": 0.1, "du_max": 0.002, "settle_s": 2.0,
           "v_max": 0.020, "a_max": 1.0}


def prbs(amplitude, seed, bits=10, div=5):
    # clock 100 Hz (div 5 at 500 Hz) -> flat input spectrum to ~44 Hz, period 10.23 s
    return {"exc.type": "prbs", "exc.amplitude": amplitude, "exc.prbs_bits": bits, "exc.prbs_clock_div": div,
            "exc.prbs_seed": seed, "exc.taper_s": 0.2}


def steps(levels, hold):
    """Step ('bump') sequence: each level held `hold` seconds, 1 ms edges (the limiter shapes them)."""
    t, v = [0.0], [0.0]
    for i, lv in enumerate(levels):
        t += [hold * (i + 1) - 1e-3, hold * (i + 1)]
        v += [v[-1], lv]
    return {"exc.type": "steps", "exc.steps.t": t, "exc.steps.v": v}


FREE_BUMPS = [0.0005, 0.0, -0.0005, 0.0, 0.001, 0.0]                       # +-0.5 / 1 mm
CONTACT_BUMPS = [0.0001, 0.0, -0.0001, 0.0, 0.0002, 0.0, -0.0002, 0.0] * 2  # +-0.1 / 0.2 mm, twice

# name -> (config, step, description shown in the GUI); NOTE_EN goes into the .cfg header (ASCII only)
SESSIONS = {
    "id0_noise_hold": ({**CONTACT, "settle_s": 30.0}, 0,
                       "감자를 15 N으로 누른 채 30 s 유지 → 센서 노이즈, 이완"),
    "id1_free_bump": ({**FREE, "excite_s": len(FREE_BUMPS) * 1.0, **steps(FREE_BUMPS, 1.0)}, 1,
                      "공중(감자 없음)에서 칼날 툭 밀기 ±0.5/1 mm → 로봇 지연·응답 (검증)"),
    "id1_free_shake": ({**FREE, "excite_s": 31.0, **prbs(0.0005, seed=11)}, 1,
                       "공중(감자 없음)에서 PRBS 흔들기 ±0.5 mm, 31 s → 로봇 지연·응답 (추정)"),
    "id2_contact_bump": ({**CONTACT, "excite_s": len(CONTACT_BUMPS) * 1.0, **steps(CONTACT_BUMPS, 1.0)}, 2,
                         "감자 15 N 접촉 후 툭 밀기 ±0.1/0.2 mm → K, τ, ωn, ζ"),
    "id2_contact_prbs": ({**CONTACT, "excite_s": 31.0, **prbs(0.00015, seed=7)}, 2,
                         "감자 15 N 접촉 후 PRBS ±0.15 mm, 31 s → K, τ, ωn, ζ"),
    "id2_contact_prbs_f10": ({**CONTACT, "approach.target_force": 10.0, "excite_s": 31.0, **prbs(0.00015, seed=7)}, 2,
                             "감자 10 N 접촉 후 PRBS ±0.15 mm, 31 s → 힘에 따른 K 범위 (검증)"),
    "id2_contact_prbs_f20": ({**CONTACT, "approach.target_force": 20.0, "excite_s": 31.0, **prbs(0.00015, seed=7)}, 2,
                             "감자 20 N 접촉 후 PRBS ±0.15 mm, 31 s → 힘에 따른 K 범위 (검증)"),
    "id3_validate_bump": ({**CONTACT, "excite_s": len(CONTACT_BUMPS) * 1.0, **steps(CONTACT_BUMPS, 1.0)}, 3,
                          "다른 감자에서 같은 툭 밀기 → 모델 검증"),
}

# GUI / protocol: per step, what to do and how many good robot runs are planned
STEPS = [
    {"step": 0, "title": "센서 노이즈", "sessions": ["id0_noise_hold"], "planned": {"id0_noise_hold": 2},
     "get": "R_v (노이즈 분산), 이완 시간상수", "how": "감자를 고정하고 TCP를 감자 3–5 mm 위에 둔다. 감자마다 1회."},
    {"step": 1, "title": "로봇 지연·응답", "sessions": ["id1_free_bump", "id1_free_shake"],
     "planned": {"id1_free_bump": 2, "id1_free_shake": 2},
     "get": "지연 τ_r, 서보 ωr, ζr", "how": "감자를 치우거나 50 mm 이상 띄운다. 칼날이 아무것도 닿지 않아야 한다."},
    {"step": 2, "title": "접촉 모델 G(s)",
     "sessions": ["id2_contact_prbs", "id2_contact_bump", "id2_contact_prbs_f10", "id2_contact_prbs_f20"],
     "planned": {"id2_contact_prbs": 3, "id2_contact_bump": 3, "id2_contact_prbs_f10": 2, "id2_contact_prbs_f20": 2},
     "get": "K, τ, ωn, ζ (핵심 결과). 공칭은 15 N PRBS만, bump·10/20 N은 검증과 K 범위",
     "how": "감자 #1. 같은 부위 최대 4회, 이후 부위를 바꾼다. 10/20 N PRBS는 15 N과 같은 부위에서."},
    {"step": 3, "title": "다른 감자로 검증", "sessions": ["id3_validate_bump"], "planned": {"id3_validate_bump": 3},
     "get": "검증 일치율 (fit %)", "how": "감자 #2 (단계 2와 다른 감자)."},
]
FREE_SPACE = ("id1_",)
NOTE_EN = {
    "id0_noise_hold": "contact 15 N, hold 30 s (sensor noise, relaxation)",
    "id1_free_bump": "free space, step pushes +-0.5/1 mm (servo delay/response, validation)",
    "id1_free_shake": "free space, PRBS +-0.5 mm, 3 periods (servo delay/response, estimation)",
    "id2_contact_bump": "contact 15 N, step pushes +-0.1/0.2 mm (contact model G(s))",
    "id2_contact_prbs": "contact 15 N, PRBS +-0.15 mm, 3 periods (contact model G(s), nominal)",
    "id2_contact_prbs_f10": "contact 10 N, PRBS +-0.15 mm, 3 periods (K range vs force, validation)",
    "id2_contact_prbs_f20": "contact 20 N, PRBS +-0.15 mm, 3 periods (K range vs force, validation)",
    "id3_validate_bump": "contact 15 N, step pushes as id2_contact_bump on ANOTHER potato (validation)",
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.cfg"):
        if old.stem not in SESSIONS:
            old.unlink()
    for name, (cfg, step, note) in SESSIONS.items():
        digest = C.write(OUT / f"{name}.cfg", cfg,
                         header=f"{name}: step {step}: {NOTE_EN[name]}\ngenerated by mec799.sessions")
        print(f"{name:20s} {digest[:12]}  {NOTE_EN[name]}")


if __name__ == "__main__":
    main()
