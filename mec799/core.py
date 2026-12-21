"""Python mirror of ros2/mec799_force_control/src/core.cpp.

Same algorithms and tick logic; used by the MuJoCo plant and the offline
analysis. tests/test_parity.py replays force traces through both versions.

Convention: u [m] normal offset from the start pose (+ = into the potato),
f [N] normal contact force (+ = pressing).

Stroke mode (stroke.length > 0, peeling): in CONTROL, from stroke.start_s on, the tangential position s [m]
along the fixed TCP direction stroke.dir moves 0 -> stroke.length with a trapezoidal profile (stroke.speed,
stroke.accel: the second-order limiter); the normal controller is unchanged. cruise = s at constant speed.
RETRACT after a stroke: lift the blade to u = -stroke.lift (s brakes), return s to 0 in the air, then u -> 0.
stroke.return 0 (path peeling, force_lab_node trajectory mode): RETRACT always lifts to -stroke.lift and ends there.
ft [N] (second step() input, |tangential force|) above ft_abort aborts (TANGENT_ABORT).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

INIT, APPROACH, SETTLE, EXCITE, CONTROL, RETRACT, DONE, FAULT = range(8)
PHASES = ["INIT", "APPROACH", "SETTLE", "EXCITE", "CONTROL", "RETRACT", "DONE", "FAULT",
          "TRAVEL"]   # TRAVEL: path-peeling logs only (joint-space travel between cuts)
OK, FORCE_ABORT, FREE_CONTACT, CONTACT_LOSS, APPROACH_TRAVEL, RANGE, NONFINITE, EXTERNAL, TANGENT_ABORT = range(9)
TRAVEL_FORCE, TRANSFER = 9, 10    # path peeling (force_lab_node trajectory mode) only
FAULTS = ["OK", "FORCE_ABORT", "FREE_CONTACT", "CONTACT_LOSS", "APPROACH_TRAVEL", "RANGE", "NONFINITE",
          "EXTERNAL", "TANGENT_ABORT", "TRAVEL_FORCE", "TRANSFER"]
EXC_NONE, EXC_PRBS, EXC_CHIRP, EXC_STEPS, EXC_MULTISINE = range(5)
CTRL_NONE, CTRL_LTI, CTRL_ADMITTANCE = range(3)

_TAPS = {7: (7, 6), 8: (8, 6, 5, 4), 9: (9, 5), 10: (10, 7), 11: (11, 9), 12: (12, 6, 4, 1),
         13: (13, 4, 3, 1), 14: (14, 5, 3, 1), 15: (15, 14)}


def _clamp(v, lo, hi):
    return min(max(v, lo), hi)


@dataclass
class Pwl:
    t: list = field(default_factory=list)
    v: list = field(default_factory=list)

    def eval(self, tt):
        t, v = self.t, self.v
        if not t:
            return 0.0
        if tt <= t[0]:
            return v[0]
        if tt >= t[-1]:
            return v[-1]
        i = int(np.searchsorted(t, tt, side="right"))
        w = (tt - t[i - 1]) / (t[i] - t[i - 1])
        return v[i - 1] + w * (v[i] - v[i - 1])


@dataclass
class Sine:
    amp: float = 0.0
    freq_hz: float = 0.0
    phase: float = 0.0
    t_on: float = 0.0
    t_off: float = 0.0
    ramp_s: float = 0.0

    def eval(self, tt):
        if self.amp == 0.0 or tt < self.t_on or tt > self.t_off:
            return 0.0
        env = 1.0
        if self.ramp_s > 0.0:
            a = min(tt - self.t_on, self.t_off - tt) / self.ramp_s
            if a < 1.0:
                env = 0.5 * (1.0 - math.cos(math.pi * a))
        return self.amp * env * math.sin(2.0 * math.pi * self.freq_hz * (tt - self.t_on) + self.phase)


@dataclass
class Signal:
    pwl: Pwl = field(default_factory=Pwl)
    sine: Sine = field(default_factory=Sine)

    def eval(self, tt):
        return self.pwl.eval(tt) + self.sine.eval(tt)


class Prbs:
    def __init__(self, bits=9, clock_div=1, seed=1):
        if bits not in _TAPS:
            raise ValueError("prbs bits must be 7..15")
        self.bits, self.div = bits, max(1, int(clock_div))
        self.mask = sum(1 << (bits - p) for p in _TAPS[bits])
        self.full = (1 << bits) - 1
        self.state = int(seed) & self.full or 1
        self.count, self.value = 0, 1.0

    def next(self):
        if self.count == 0:
            self.value = 1.0 if self.state & 1 else -1.0
            fb = bin(self.state & self.mask).count("1") & 1
            self.state = ((self.state >> 1) | (fb << (self.bits - 1))) & self.full
        self.count = (self.count + 1) % self.div
        return self.value


@dataclass
class ExcitationSpec:
    type: int = EXC_NONE
    amplitude: float = 0.0
    prbs_bits: int = 9
    prbs_clock_div: int = 1
    prbs_seed: int = 1
    f0: float = 0.1
    f1: float = 20.0
    log_sweep: bool = True
    taper_s: float = 0.5
    steps: Pwl = field(default_factory=Pwl)
    ms_freqs: list = field(default_factory=list)
    ms_phases: list = field(default_factory=list)


class Excitation:
    def __init__(self, spec: ExcitationSpec):
        self.spec = spec
        self.reset()

    def reset(self):
        s = self.spec
        self.prbs = Prbs(s.prbs_bits, s.prbs_clock_div, s.prbs_seed) if s.type == EXC_PRBS else None

    def next(self, t, duration):
        s = self.spec
        if s.type == EXC_NONE:
            return 0.0
        if s.type == EXC_STEPS:
            return s.steps.eval(t)
        raw = 0.0
        if s.type == EXC_PRBS:
            raw = self.prbs.next()
        elif s.type == EXC_CHIRP:
            T = max(duration, 1e-9)
            if s.log_sweep:
                k = math.log(s.f1 / s.f0)
                phi = 2.0 * math.pi * s.f0 * T / k * (math.exp(t * k / T) - 1.0)
            else:
                phi = 2.0 * math.pi * (s.f0 * t + 0.5 * (s.f1 - s.f0) * t * t / T)
            raw = math.sin(phi)
        elif s.type == EXC_MULTISINE:
            n = len(s.ms_freqs)
            for i in range(n):
                ph = s.ms_phases[i] if i < len(s.ms_phases) else 0.0
                raw += math.sin(2.0 * math.pi * s.ms_freqs[i] * t + ph)
            if n > 0:
                raw /= float(n)
        if t < 0.0 or t > duration:
            return 0.0
        env = 1.0
        if s.taper_s > 0.0:
            a = min(t, duration - t) / s.taper_s
            if a < 1.0:
                env = 0.5 * (1.0 - math.cos(math.pi * a))
        return s.amplitude * env * raw


class MotionLimiter:
    def __init__(self, v_max=0.01, a_max=0.32, ts=0.002):
        self.v_max, self.a_max, self.ts = v_max, a_max, ts
        self.reset(0.0)

    def reset(self, x, v=0.0):
        self.x, self.v, self.target_prev, self.saturated = x, v, x, False

    def step(self, target):
        ts, a = self.ts, self.a_max
        e = target - self.x
        w = (target - self.target_prev) / ts
        self.target_prev = target
        v_track = e / ts
        v_brake = a * (-0.5 * ts + math.sqrt(0.25 * ts * ts + 2.0 * abs(e) / a))
        v_des = v_track
        if e > 0.0:
            v_des = min(v_track, w + v_brake)
        elif e < 0.0:
            v_des = max(v_track, w - v_brake)
        dv = a * ts
        v = _clamp(v_des, self.v - dv, self.v + dv)
        sat = v != v_des
        if abs(v) > self.v_max:
            v = _clamp(v, -self.v_max, self.v_max)
            sat = True
        self.saturated = sat
        self.v = v
        self.x += v * ts
        return self.x


class LtiController:
    """v = [r, y, u_applied_prev, u_applied_prev - u_cmd_prev]; u = Cx + Dv; x+ = Ax + Bv."""

    def __init__(self, A, B, C, D):
        self.A = np.asarray(A, float)
        self.n = int(round(np.sqrt(self.A.size)))
        if self.n * self.n != self.A.size:
            raise ValueError("lti: A is not square")
        self.A = self.A.reshape(self.n, self.n)
        self.B = np.asarray(B, float).reshape(self.n, 4)
        self.C = np.asarray(C, float).reshape(self.n)
        self.D = np.asarray(D, float).reshape(4)
        for m in (self.A, self.B, self.C, self.D):
            if not np.all(np.isfinite(m)):
                raise ValueError("lti: non-finite matrix entry")
        self.reset()

    def reset(self):
        self.x = np.zeros(self.n)
        self.u_cmd_prev = 0.0

    def step(self, r, y, u_applied_prev):
        v = np.array([r, y, u_applied_prev, u_applied_prev - self.u_cmd_prev])
        u = float(self.D @ v + self.C @ self.x)
        self.x = self.A @ self.x + self.B @ v
        self.u_cmd_prev = u
        return u


@dataclass
class AdmittanceParams:
    mass: float = 6.0
    damping: float = 1000.0
    stiffness: float = 0.0
    deadband: float = 0.2
    max_force_error: float = 20.0
    v_max: float = 0.010
    a_max: float = 0.32
    filter_alpha: float = 0.0


class Admittance:
    def __init__(self, p: AdmittanceParams):
        self.p = p
        self.reset()

    def reset(self):
        self.x = self.v = self.a = self.e = self.ff = 0.0
        self.filt_init = False

    def step(self, fd, f, ts):
        p = self.p
        if not self.filt_init:
            self.ff, self.filt_init = f, True
        else:
            self.ff = p.filter_alpha * self.ff + (1.0 - p.filter_alpha) * f
        e = _clamp(fd - self.ff, -p.max_force_error, p.max_force_error)
        self.e = 0.0 if abs(e) < p.deadband else e
        self.a = _clamp((self.e - p.damping * self.v - p.stiffness * self.x) / p.mass, -p.a_max, p.a_max)
        self.v = _clamp(self.v + self.a * ts, -p.v_max, p.v_max)
        self.x += self.v * ts
        return self.x


@dataclass
class SessionConfig:
    ts: float = 0.002
    init_s: float = 0.5
    contact: bool = False
    approach_v_fast: float = 0.005
    approach_v_slow: float = 0.001
    approach_slow_force: float = 0.5
    approach_target_force: float = 2.0
    approach_hold_s: float = 0.03
    approach_max_travel: float = 0.015
    settle_s: float = 1.0
    excite_s: float = 0.0
    exc: ExcitationSpec = field(default_factory=ExcitationSpec)
    controller: int = CTRL_NONE
    control_s: float = 0.0
    reference: Signal = field(default_factory=Signal)
    disturbance: Signal = field(default_factory=Signal)
    excite_in_control: bool = False
    admittance: AdmittanceParams = field(default_factory=AdmittanceParams)
    lti: tuple | None = None  # (A, B, C, D)
    v_max: float = 0.010
    a_max: float = 0.32
    retract_v_max: float = 0.010
    f_abort: float = 35.0
    f_free_abort: float = 3.0
    f_loss: float = 0.3
    loss_s: float = 0.1
    du_max: float = 0.003
    u_abs_max: float = 0.020
    stroke_length: float = 0.0     # [m]; 0: no stroke
    stroke_speed: float = 0.015
    stroke_accel: float = 0.1
    stroke_start_s: float = 1.0    # stroke start after CONTROL entry
    stroke_lift: float = 0.010     # blade lift for the return in the air [m]
    stroke_return: bool = True     # False: end lifted at the stroke end (path peeling)
    stroke_dir: tuple = (1.0, 0.0, 0.0)   # TCP frame (used by the node / simulation only)
    ft_abort: float = 25.0         # |tangential force| abort [N]

    @classmethod
    def from_kv(cls, kv: dict) -> "SessionConfig":
        def num(k, d):
            v = kv.get(k)
            return v[0] if v else d

        def pwl(prefix):
            t, v = list(kv.get(prefix + ".t", [])), list(kv.get(prefix + ".v", []))
            if len(t) != len(v):
                raise ValueError(prefix + ": t/v size mismatch")
            if any(b <= a for a, b in zip(t, t[1:])):
                raise ValueError(prefix + ".t must increase")
            return Pwl(t, v)

        def sine(prefix):
            return Sine(num(prefix + ".amp", 0.0), num(prefix + ".freq_hz", 0.0), num(prefix + ".phase", 0.0),
                        num(prefix + ".t_on", 0.0), num(prefix + ".t_off", 0.0), num(prefix + ".ramp_s", 0.0))

        c = cls()
        c.ts = num("ts", c.ts)
        c.init_s = num("init_s", c.init_s)
        c.contact = num("contact", 0.0) != 0.0
        c.approach_v_fast = num("approach.v_fast", c.approach_v_fast)
        c.approach_v_slow = num("approach.v_slow", c.approach_v_slow)
        c.approach_slow_force = num("approach.slow_force", c.approach_slow_force)
        c.approach_target_force = num("approach.target_force", c.approach_target_force)
        c.approach_hold_s = num("approach.hold_s", c.approach_hold_s)
        c.approach_max_travel = num("approach.max_travel", c.approach_max_travel)
        c.settle_s = num("settle_s", c.settle_s)
        c.excite_s = num("excite_s", c.excite_s)
        c.exc = ExcitationSpec(
            type=int(num("exc.type", 0)), amplitude=num("exc.amplitude", 0.0),
            prbs_bits=int(num("exc.prbs_bits", 9)), prbs_clock_div=int(num("exc.prbs_clock_div", 1)),
            prbs_seed=int(num("exc.prbs_seed", 1)), f0=num("exc.f0", 0.1), f1=num("exc.f1", 20.0),
            log_sweep=num("exc.log_sweep", 1.0) != 0.0, taper_s=num("exc.taper_s", 0.5),
            steps=pwl("exc.steps"), ms_freqs=list(kv.get("exc.ms_freqs", [])),
            ms_phases=list(kv.get("exc.ms_phases", [])))
        c.controller = int(num("controller", 0))
        c.control_s = num("control_s", 0.0)
        c.reference = Signal(pwl("ref"), sine("ref.sine"))
        c.disturbance = Signal(pwl("dist"), sine("dist.sine"))
        c.excite_in_control = num("excite_in_control", 0.0) != 0.0
        c.admittance = AdmittanceParams(
            num("adm.mass", 6.0), num("adm.damping", 1000.0), num("adm.stiffness", 0.0), num("adm.deadband", 0.2),
            num("adm.max_force_error", 20.0), num("adm.v_max", 0.010), num("adm.a_max", 0.32),
            num("adm.filter_alpha", 0.0))
        n = int(num("lti.n", 0))
        if n > 0:
            c.lti = (kv["lti.A"], kv["lti.B"], kv["lti.C"], kv["lti.D"])
        for k in ("v_max", "a_max", "retract_v_max", "f_abort", "f_free_abort", "f_loss", "loss_s", "du_max",
                  "u_abs_max", "ft_abort"):
            setattr(c, k, num(k, getattr(c, k)))
        for k in ("length", "speed", "accel", "start_s", "lift"):
            setattr(c, "stroke_" + k, num("stroke." + k, getattr(c, "stroke_" + k)))
        c.stroke_return = num("stroke.return", 1.0) != 0.0
        if "stroke.dir" in kv:
            dv = list(kv["stroke.dir"])
            if len(dv) != 3 or not math.isfinite(sum(dv)) or math.sqrt(sum(x * x for x in dv)) < 1e-9:
                raise ValueError("stroke.dir must be a non-zero 3-vector")
            nrm = math.sqrt(sum(x * x for x in dv))
            c.stroke_dir = tuple(x / nrm for x in dv)
        if not (c.ts > 0 and c.v_max > 0 and c.a_max > 0 and c.retract_v_max > 0):
            raise ValueError("ts, v_max, a_max, retract_v_max must be positive")
        if c.f_abort > 60.0:
            raise ValueError("f_abort above 60 N is not allowed")
        if c.v_max > 0.05 or c.retract_v_max > 0.05:
            raise ValueError("v_max above 50 mm/s")
        if c.a_max > 5.0:
            raise ValueError("a_max above 5 m/s^2")
        if c.du_max > 0.010 or c.u_abs_max > 0.030:
            raise ValueError("offset range too large")
        if c.contact and c.approach_target_force >= c.f_abort:
            raise ValueError("approach target force must be below f_abort")
        if c.controller == CTRL_LTI and c.lti is None:
            raise ValueError("lti controller without matrices")
        if c.exc.type == EXC_CHIRP and not (c.exc.f0 > 0 and c.exc.f1 > 0):
            raise ValueError("chirp frequencies must be positive")
        if c.stroke_length < 0.0 or c.stroke_length > 0.080:
            raise ValueError("stroke.length must be in [0, 80 mm]")
        if c.stroke_length > 0.0:
            if not (0.0 < c.stroke_speed <= 0.030 and 0.0 < c.stroke_accel <= 1.0):
                raise ValueError("stroke speed must be in (0, 30 mm/s], accel in (0, 1 m/s^2]")
            if not (0.0 <= c.stroke_lift <= 0.015 and c.stroke_start_s >= 0.0):
                raise ValueError("stroke.lift must be in [0, 15 mm], stroke.start_s >= 0")
            if not (0.0 < c.ft_abort <= 40.0):
                raise ValueError("ft_abort must be in (0, 40 N]")
            if c.controller == CTRL_NONE or c.control_s <= 0.0:
                raise ValueError("a stroke needs a controller and control_s")
        return c


@dataclass
class SessionOutput:
    phase: int = INIT
    u_target: float = 0.0
    u: float = 0.0
    u_ctrl: float = 0.0
    r: float = 0.0
    exc: float = 0.0
    dist: float = 0.0
    t_phase: float = 0.0
    fault_code: int = OK
    done: bool = False
    sat: bool = False
    s: float = 0.0          # tangential stroke position [m]
    s_v: float = 0.0
    cruise: bool = False    # stroke at constant speed (metric window)


class Session:
    def __init__(self, cfg: SessionConfig):
        self.cfg = cfg
        self.lim = MotionLimiter(cfg.v_max, cfg.a_max, cfg.ts)
        self.exc = Excitation(cfg.exc)
        self.lti = LtiController(*cfg.lti) if cfg.controller == CTRL_LTI else None
        self.adm = Admittance(cfg.admittance)
        self.k = 0
        self.fault = OK
        self.u_entry = self.f_entry = self.f_sum = self.u_ctrl_applied_prev = 0.0
        self.f_count = self.hold_ticks = 0
        self.loss_timer = self.u_hold = 0.0
        self.slim = MotionLimiter(max(cfg.stroke_speed, 1e-6), max(cfg.stroke_accel, 1e-6), cfg.ts)
        self.s_target = 0.0
        self.retract_stage = 0    # stroke return: 0 lift, 1 tangential return, 2 lower to u = 0
        self.last = SessionOutput()
        self._enter(INIT)

    def ticks(self, seconds):
        return max(1, int(math.floor(seconds / self.cfg.ts + 0.5)))  # = C++ lround for positive values

    def _enter(self, p):
        self.phase, self.k_phase, self.hold_ticks, self.loss_timer = p, 0, 0, 0.0
        if p == SETTLE:
            self.f_sum, self.f_count = 0.0, 0
        if p in (EXCITE, CONTROL):
            self.exc.reset()
        if p == CONTROL:
            if self.lti is not None:
                self.lti.reset()
            self.adm.reset()
            self.u_ctrl_applied_prev = 0.0
        if p == RETRACT:
            x, v = self.lim.x, self.lim.v
            self.lim = MotionLimiter(self.cfg.retract_v_max, self.cfg.a_max, self.cfg.ts)
            self.lim.reset(x, v)
            sv = self.slim.v
            # stop the stroke where the limiter can (braking distance), the return follows in the air
            self.s_target = self.slim.x + sv * abs(sv) / (2.0 * self.slim.a_max)
            self.retract_stage = 0 if (self.stroke_moved() or (self.cfg.stroke_length > 0.0
                                                               and not self.cfg.stroke_return)) else 2

    def stroke_moved(self):
        return self.cfg.stroke_length > 0.0 and (abs(self.slim.x) > 1e-9 or abs(self.slim.v) > 1e-12)

    def abort(self, code):
        if self.phase in (DONE, FAULT):
            return
        if self.fault == OK:
            self.fault = code
        if self.phase != RETRACT:
            self._enter(RETRACT)

    def hold(self, code):
        if self.fault == OK:
            self.fault = code
        self.u_hold = self.lim.x
        self.last.u = self.u_hold
        self._enter(FAULT)

    def step(self, f, ft=0.0) -> SessionOutput:
        cfg = self.cfg
        if self.phase not in (DONE, FAULT) and not (math.isfinite(f) and math.isfinite(ft)):
            self.hold(NONFINITE)
        if self.phase in (DONE, FAULT):
            o = SessionOutput(**vars(self.last))
            o.phase, o.done, o.fault_code = self.phase, True, self.fault
            if self.phase == FAULT:
                o.u = self.u_hold
            return o
        out = SessionOutput()
        ts = cfg.ts
        tp = self.k_phase * ts
        u_target = self.lim.x
        control_tick = False
        d = e_exc = 0.0

        if f > cfg.f_abort:
            self.abort(FORCE_ABORT)
        if cfg.stroke_length > 0.0 and abs(ft) > cfg.ft_abort:
            self.abort(TANGENT_ABORT)
        engaged = self.phase in (SETTLE, EXCITE, CONTROL)
        if engaged and cfg.contact:
            self.loss_timer = self.loss_timer + ts if f < cfg.f_loss else 0.0
            if self.loss_timer + 0.5 * ts >= cfg.loss_s:
                self.abort(CONTACT_LOSS)
        if not cfg.contact and self.phase != RETRACT and abs(f) > cfg.f_free_abort:
            self.abort(FREE_CONTACT)

        ph = self.phase
        if ph == INIT:
            u_target = 0.0
            if self.k_phase + 1 >= self.ticks(cfg.init_s):
                self.u_entry, self.f_entry = 0.0, f
                self._enter(APPROACH if cfg.contact else SETTLE)
        elif ph == APPROACH:
            u_target = self.last.u_target
            if f >= cfg.approach_target_force:
                self.hold_ticks += 1
                if self.hold_ticks >= self.ticks(cfg.approach_hold_s):
                    self.u_entry = self.lim.x
                    u_target = self.u_entry
                    self._enter(SETTLE)
            else:
                self.hold_ticks = 0
                u_target += (cfg.approach_v_fast if f < cfg.approach_slow_force else cfg.approach_v_slow) * ts
                if u_target > cfg.approach_max_travel:
                    self.abort(APPROACH_TRAVEL)
        elif ph == SETTLE:
            u_target = self.u_entry
            n = self.ticks(cfg.settle_s)
            if self.k_phase >= n - self.ticks(0.1):
                self.f_sum += f
                self.f_count += 1
            if self.k_phase + 1 >= n:
                self.f_entry = self.f_sum / self.f_count if self.f_count > 0 else f
                if cfg.excite_s > 0.0 and not cfg.excite_in_control and cfg.exc.type != EXC_NONE:
                    self._enter(EXCITE)
                elif cfg.controller != CTRL_NONE and cfg.control_s > 0.0:
                    self._enter(CONTROL)
                else:
                    self._enter(RETRACT)
        elif ph == EXCITE:
            e_exc = self.exc.next(tp, cfg.excite_s)
            u_target = self.u_entry + e_exc
            if self.k_phase + 1 >= self.ticks(cfg.excite_s):
                self._enter(CONTROL if cfg.controller != CTRL_NONE and cfg.control_s > 0.0 else RETRACT)
        elif ph == CONTROL:
            control_tick = True
            out.r = cfg.reference.eval(tp)
            d = cfg.disturbance.eval(tp)
            e_exc = self.exc.next(tp, cfg.control_s) if cfg.excite_in_control else 0.0
            uc = 0.0
            if cfg.controller == CTRL_LTI:
                uc = self.lti.step(out.r - self.f_entry, f - self.f_entry, self.u_ctrl_applied_prev)
            elif cfg.controller == CTRL_ADMITTANCE:
                uc = self.adm.step(out.r, f, ts)
            out.u_ctrl = uc
            u_target = self.u_entry + uc + d + e_exc
            if cfg.stroke_length > 0.0 and tp + 0.5 * ts >= cfg.stroke_start_s:
                self.s_target = cfg.stroke_length
            if self.k_phase + 1 >= self.ticks(cfg.control_s):
                self._enter(RETRACT)
        if self.phase == RETRACT:
            u_target = 0.0
            if self.retract_stage == 0:          # lift (s brakes meanwhile)
                u_target = -cfg.stroke_lift
                if abs(self.lim.x + cfg.stroke_lift) < 1e-7 and abs(self.lim.v) < 1e-6 and abs(self.slim.v) < 1e-6:
                    if cfg.stroke_return:
                        self.retract_stage, self.s_target = 1, 0.0
                    else:
                        self.retract_stage = 3
            if self.retract_stage == 1:          # tangential return in the air
                u_target = -cfg.stroke_lift
                if abs(self.slim.x) < 1e-7 and abs(self.slim.v) < 1e-6:
                    self.retract_stage = 2

        if self.phase in (EXCITE, CONTROL) and abs(u_target - self.u_entry) > cfg.du_max:
            self.abort(RANGE)
            u_target = 0.0
        if abs(u_target) > cfg.u_abs_max:
            self.abort(RANGE)
            u_target = 0.0

        u = self.lim.step(u_target)
        sx = self.slim.step(self.s_target) if cfg.stroke_length > 0.0 else 0.0
        if control_tick:
            self.u_ctrl_applied_prev = u - self.u_entry - d - e_exc
        if self.phase == RETRACT and self.retract_stage == 2 and abs(u) < 1e-7 and abs(self.lim.v) < 1e-6:
            self.phase = DONE if self.fault == OK else FAULT
        if self.phase == RETRACT and self.retract_stage == 3:    # stroke.return 0: lifted, stroke stopped
            self.phase = DONE if self.fault == OK else FAULT
        out.s, out.s_v = sx, self.slim.v if cfg.stroke_length > 0.0 else 0.0
        out.cruise = bool(control_tick and cfg.stroke_length > 0.0
                          and abs(self.slim.v) >= cfg.stroke_speed * (1.0 - 1e-9))

        out.phase, out.u_target, out.u, out.exc, out.dist, out.t_phase = self.phase, u_target, u, e_exc, d, tp
        out.fault_code, out.done = self.fault, self.phase in (DONE, FAULT)
        out.sat = self.lim.saturated
        self.u_hold = u
        self.k += 1
        self.k_phase += 1
        self.last = out
        return out
