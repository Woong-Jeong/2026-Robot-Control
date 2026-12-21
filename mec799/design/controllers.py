"""Controllers C0-C5 on the nominal delayed plant, exported as the generic discrete LTI map run by
force_lab_node and the MuJoCo/Python session (deviation variables around the contact entry point):

    v_k = [r_k, y_k, ua_{k-1}, w_{k-1}],   u_k = Cc xc_k + Dc v_k,   xc_{k+1} = Ac xc_k + Bc v_k
    ua = control part actually applied after the motion limiter, w = ua - u_cmd (anti-windup signal)

Design model (plant.py):  x_{k+1} = A x_k + B u_{k-d},  y_k = C x_k
Augmented design state:   Z_k = [x_k; u_{k-d} .. u_{k-1}; q_k],  q_{k+1} = q_k + Ts (r_k - y_k)

  C0  admittance M s^2 + D s (linearised, no deadband)                     -- baseline
  C1  pole placement on Z (finite spectrum: d poles at z = 0), full state   -- benchmark (simulation)
  C2  C1 gain + Luenberger current estimator of x (delay chain is known exactly)
  C3  LQR (DARE on Z, Bryson weights) + the C2 observer
  C4  LQR + steady-state Kalman current estimator (LQG)
  C5  C4 + time-delay disturbance observer  d^ = Q [P~^-1 y - z^-(d+1) u]

Every controller is written once as a linear `step(xc, v)`; its matrices are extracted by probing with
unit vectors (exact for a linear map), so the exported matrices and the reference implementation are
the same object.
"""
from __future__ import annotations

from dataclasses import replace, dataclass, field

import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.signal import place_poles

from mec799.design.plant import NominalPlant, ctrb


# ------------------------------------------------------------------ pole helpers
def pair(zeta, wn):
    wd = wn * np.sqrt(max(0.0, 1.0 - zeta ** 2))
    return [complex(-zeta * wn, wd), complex(-zeta * wn, -wd)]


def to_z(s_poles, ts):
    return np.exp(np.asarray(s_poles, complex) * ts)


def poly_from_roots(roots):
    return np.real_if_close(np.poly(roots), tol=1e6).astype(float)


# ------------------------------------------------------------------ design model
def design_model(plant: NominalPlant):
    """(Az, Bz, Er, Cz) for Z = [x; u_{k-d}..u_{k-1}; q]."""
    Aa, Ba, Ca = plant.augmented()
    N = Aa.shape[0]
    Az = np.zeros((N + 1, N + 1))
    Az[:N, :N] = Aa
    Az[N, :N] = -plant.ts * Ca[0]
    Az[N, N] = 1.0
    Bz = np.vstack([Ba, [[0.0]]])
    Er = np.zeros((N + 1, 1))
    Er[N, 0] = plant.ts
    Cz = np.hstack([Ca, [[0.0]]])
    return Az, Bz, Er, Cz


def ackermann(A, B, char_poly):
    """State feedback u = -K x with det(zI - A + BK) = char_poly (monic, descending)."""
    N = A.shape[0]
    Mc = ctrb(A, B)
    phi = np.zeros_like(A)
    Ap = np.eye(N)
    for c in char_poly[::-1]:          # sum c_i A^(N-i), accumulated from the constant term
        phi += c * Ap
        Ap = Ap @ A
    eN = np.zeros((1, N))
    eN[0, -1] = 1.0
    return eN @ np.linalg.solve(Mc, phi)


def pp_gain(plant: NominalPlant, s_poles):
    """Finite-spectrum pole placement: n+1 poles from s_poles (mapped by z = e^{s Ts}), d poles at z = 0."""
    Az, Bz, _, _ = design_model(plant)
    zp = list(to_z(s_poles, plant.ts)) + [0.0] * plant.d
    if len(zp) != Az.shape[0]:
        raise ValueError(f"need {Az.shape[0] - plant.d} physical poles, got {len(s_poles)}")
    poly = poly_from_roots(zp)
    K = ackermann(Az, Bz, poly)
    return K.ravel(), poly


def bryson(plant: NominalPlant, e_max=1.0, u_max=1e-3, q_max=0.5, rho=1.0):
    """Q = Cz'Cz/e_max^2 + e_q e_q'/q_max^2, R = rho/u_max^2 (output error [N], integral [N s], offset [m])."""
    Az, Bz, _, Cz = design_model(plant)
    N = Az.shape[0]
    Q = Cz.T @ Cz / e_max ** 2
    Q[N - 1, N - 1] += 1.0 / q_max ** 2
    R = np.array([[rho / u_max ** 2]])
    return Q, R


def lqr_gain(plant: NominalPlant, Q, R):
    Az, Bz, _, _ = design_model(plant)
    P = solve_discrete_are(Az, Bz, Q, R)
    K = np.linalg.solve(R + Bz.T @ P @ Bz, Bz.T @ P @ Az)
    res = Az.T @ P @ Az - P - Az.T @ P @ Bz @ K + Q
    return K.ravel(), P, float(np.max(np.abs(res)) / max(1.0, np.max(np.abs(P))))


def observer_pp(plant: NominalPlant, s_poles):
    """Current-estimator gain M with eig(A - A M C) = e^{s Ts}."""
    A, B, C = plant.ss_d()
    zp = to_z(s_poles, plant.ts)
    L = place_poles(A.T, C.T, zp).gain_matrix.T
    return np.linalg.solve(A, L).ravel()


def kalman(plant: NominalPlant, sigma_w, R_v, q_state=0.0):
    """Steady-state Kalman current-estimator gain for x_{k+1} = A x + B (u_{k-d} + w), y = C x + v.

    Qw = sigma_w^2 B B' (+ q_state I for unmodelled state noise), R = R_v. Returns (M, P_prior, Qw).
    """
    A, B, C = plant.ss_d()
    Qw = sigma_w ** 2 * (B @ B.T) + q_state * np.eye(A.shape[0])
    R = np.array([[R_v]])
    P = solve_discrete_are(A.T, C.T, Qw + 1e-30 * np.eye(A.shape[0]), R)
    M = P @ C.T @ np.linalg.inv(C @ P @ C.T + R)
    return M.ravel(), P, Qw


# ------------------------------------------------------------------ DOB filters
def binomial_q(f_q, ts, order=3):
    """Q(q^-1) = ((1-a)/(1 - a q^-1))^order, unit DC gain; returns (b, a) polynomials in q^-1."""
    al = np.exp(-2 * np.pi * f_q * ts)
    b, a = np.array([1.0]), np.array([1.0])
    for _ in range(order):
        b = np.polymul(b, [1.0 - al])
        a = np.polymul(a, [1.0, -al])
    return b, a


def plant_inverse_poly(plant: NominalPlant):
    """Discrete plant y_k = b(q^-1)/a(q^-1) u_{k-d-1}; returns (a, b_eq) with the sampling zeros of b
    (roots with negative real part, near -1) replaced by their DC gain, so a/b_eq is a stable causal
    approximate inverse that is exact at DC."""
    A, B, C = plant.ss_d()
    from scipy.signal import ss2tf
    num, den = ss2tf(A, B, C, np.zeros((1, 1)))
    num = np.trim_zeros(np.atleast_1d(np.squeeze(num)), "f")   # z^-1 b(z^-1) form: drop leading zero
    b = num / den[0]
    a = den / den[0]
    roots = np.roots(b)
    keep = [r for r in roots if np.real(r) > 0 and abs(r) < 0.95]
    gain = b[0] * np.prod([1 - r for r in roots if r not in keep])
    b_eq = np.real(gain * np.poly(keep)) if keep else np.array([np.real(gain)])
    return a, b_eq, roots


def tf_to_ss(b, a):
    """Controllable-canonical realisation of b(q^-1)/a(q^-1) (proper), returns (A, B, C, D)."""
    b = np.asarray(b, float)
    a = np.asarray(a, float)
    b, a = b / a[0], a / a[0]
    n = max(len(a), len(b)) - 1
    b = np.concatenate([b, np.zeros(n + 1 - len(b))])
    a = np.concatenate([a, np.zeros(n + 1 - len(a))])
    if n == 0:
        return np.zeros((0, 0)), np.zeros((0, 1)), np.zeros((1, 0)), np.array([[b[0]]])
    A = np.zeros((n, n))
    A[0, :] = -a[1:]
    A[1:, :-1] = np.eye(n - 1)
    Bm = np.zeros((n, 1))
    Bm[0, 0] = 1.0
    D = b[0]
    Cm = (b[1:] - D * a[1:]).reshape(1, n)
    return A, Bm, Cm, np.array([[D]])


# ------------------------------------------------------------------ the controller object
@dataclass
class ObserverFeedback:
    """u_fb = -Kx x^_{k|k} - Kc [u_{k-d}..u_{k-1}] - Kq q,  with optional DOB: u = u_fb - d^.

    State: [xbar (n) | u_fb chain (d-1) | q | (DOB) u chain (d) | y history | 1/b_iir | Q(y) | Q(u) | d^_{k-1}]
    """
    name: str
    plant: NominalPlant
    K: np.ndarray                  # (n + d + 1,)
    M: np.ndarray                  # (n,) current-estimator gain
    aw_beta: float = 0.5           # back-calculation: integrator moves u by beta * (ua - u_cmd)
    dob: dict | None = None        # {"f_q": Hz, "order": 3}
    info: dict = field(default_factory=dict)

    def __post_init__(self):
        p = self.plant
        self.A, self.B, self.C = p.ss_d()
        self.n, self.d = p.n, p.d
        if self.d < 1:
            raise ValueError("design assumes at least one sample of input delay")
        self.Kx = self.K[:self.n]
        self.Kc = self.K[self.n:self.n + self.d]
        self.Kq = float(self.K[-1])
        self.gamma = -self.aw_beta / self.Kq if self.Kq != 0 else 0.0
        if self.dob:
            a, b_eq, roots = plant_inverse_poly(p)
            self.q_alpha = float(np.exp(-2 * np.pi * self.dob["f_q"] * p.ts))
            self.q_order = int(self.dob.get("order", 3))
            self.a_fir = a / b_eq[0]                          # FIR part of a / b_eq  (y history in N)
            self.b_iir = b_eq / b_eq[0]                       # monic remainder 1 / b_iir (kept zeros)
            self.Fb = tf_to_ss([1.0], self.b_iir)
            qb, qa = binomial_q(self.dob["f_q"], p.ts, self.q_order)
            self.info.update(dob_q=(qb.tolist(), qa.tolist()), dob_b_roots=np.round(roots, 6).tolist(),
                             dob_b_eq=b_eq.tolist())
        sizes = [self.n, self.d - 1, 1]
        if self.dob:
            sizes += [self.d, len(self.a_fir) - 1, self.Fb[0].shape[0], self.q_order, self.q_order, 1]
        self.slices = []
        o = 0
        for s in sizes:
            self.slices.append(slice(o, o + s))
            o += s
        self.nx = o

    # linear step: xc (nx,), v = [r, y, ua_prev, w_prev]
    def step(self, xc, v):
        r, y, a, w = v
        sl = self.slices
        xbar, chain_fb, q = xc[sl[0]], xc[sl[1]], xc[sl[2]][0]
        if self.dob:
            chain_u, dprev = xc[sl[3]], xc[sl[8]][0]
            ufb_prev = a + dprev
        else:
            ufb_prev = a
        H = np.concatenate([chain_fb, [ufb_prev]])           # u_fb_{k-d} .. u_fb_{k-1}
        xhat = xbar + self.M * (y - self.C[0] @ xbar)
        u_fb = -(self.Kx @ xhat) - (self.Kc @ H) - self.Kq * q
        nxt = [self.A @ xhat + self.B[:, 0] * H[0], H[1:], np.array([q + self.plant.ts * (r - y) + self.gamma * w])]
        u = u_fb
        if self.dob:
            # y path: Q(q) a(q)/b_eq(q) y  as FIR (past y, newtons) -> 1/b_iir -> unit-DC first-order cascade
            # u path: Q(q) u_{k-d-1}; every DOB state carries newtons or metres (well scaled)
            ypast, sb, sqy, squ = xc[sl[4]], xc[sl[5]], xc[sl[6]], xc[sl[7]]
            Hu = np.concatenate([chain_u, [a]])               # u_{k-d-1} .. u_{k-1}
            yh = np.concatenate([[y], ypast])                 # y_k, y_{k-1}, ..
            g = self.a_fir @ yh
            Ab, Bb, Cb, Db = self.Fb
            gb = ((Cb @ sb)[0] if len(sb) else 0.0) + Db[0, 0] * g
            yq, sqy_n = self._cascade(sqy, gb)
            uq, squ_n = self._cascade(squ, Hu[0])
            dhat = yq - uq
            u = u_fb - dhat
            nxt += [Hu[1:], yh[:-1], Ab @ sb + Bb[:, 0] * g, sqy_n, squ_n, np.array([dhat])]
        return np.concatenate(nxt), float(u)

    def _cascade(self, s, x):
        al = self.q_alpha
        out = np.empty_like(s)
        for i in range(len(s)):
            x = al * s[i] + (1.0 - al) * x
            out[i] = x
        return x, out

    def lti(self):
        return probe(self.step, self.nx)


@dataclass
class Admittance:
    """Linearised C0 exactly as core.Admittance.step without deadband/limits (semi-implicit Euler)."""
    mass: float
    damping: float
    stiffness: float
    ts: float
    name: str = "C0"
    info: dict = field(default_factory=dict)
    nx: int = 2

    def step(self, xc, v):
        r, y, _, _ = v
        x, vel = xc
        acc = (r - y - self.damping * vel - self.stiffness * x) / self.mass
        vel = vel + acc * self.ts
        x = x + vel * self.ts
        return np.array([x, vel]), float(x)

    def lti(self):
        return probe(self.step, self.nx)


def probe(step, nx):
    """Exact matrices of a linear map (xc, v) -> (xc+, u)."""
    A = np.zeros((nx, nx))
    Bm = np.zeros((nx, 4))
    Cm = np.zeros(nx)
    Dm = np.zeros(4)
    for i in range(nx):
        e = np.zeros(nx)
        e[i] = 1.0
        A[:, i], Cm[i] = step(e, np.zeros(4))
    for j in range(4):
        e = np.zeros(4)
        e[j] = 1.0
        Bm[:, j], Dm[j] = step(np.zeros(nx), e)
    return A, Bm, Cm, Dm


# ------------------------------------------------------------------ design entry points
@dataclass
class Spec:
    zeta_c: float = 0.8
    f_c: float = 2.0           # dominant closed-loop pair [Hz]
    alpha: float = 4.0         # remaining physical poles at -alpha * w_c
    f_obs: float = 12.0        # Luenberger observer pair [Hz]
    zeta_obs: float = 0.7
    e_max: float = 1.0         # Bryson: force error [N]
    u_max: float = 1.0e-3      # offset [m]
    q_max: float = 0.5         # integral of error [N s]
    q_max_c3: float | None = None   # C3's own LQR bound (None: the shared q_max of C3/C4/C5)
    f_obs_c3: float | None = None   # C3's own Luenberger observer pair [Hz] (None: f_obs, shared with C2)
    rho: float = 1.0
    sigma_w: float = 2.0e-5    # input-disturbance std per sample [m]
    R_v: float = 4.6e-5        # measurement noise variance [N^2] (E0)
    f_q: float = 2.0           # DOB Q-filter bandwidth [Hz]
    q_order: int = 3
    aw_beta: float = 0.5
    adm_mass: float = 6.0
    adm_damping: float = 1000.0
    adm_stiffness: float = 0.0


def pp_poles(plant: NominalPlant, spec: Spec):
    wc = 2 * np.pi * spec.f_c
    return pair(spec.zeta_c, wc) + [-spec.alpha * wc * (1 + 0.1 * i) for i in range(plant.n - 1)]


def obs_poles(plant: NominalPlant, spec: Spec):
    wo = 2 * np.pi * spec.f_obs
    poles = pair(spec.zeta_obs, wo)
    poles += [-1.5 * wo * (1 + 0.1 * i) for i in range(plant.n - 2)]
    return poles[:plant.n] if plant.n >= 2 else [-wo]


def design_all(plant: NominalPlant, spec: Spec = Spec()):
    """Return dict name -> controller object (C1 is the full-state gain, kept as ObserverFeedback with
    M = None semantics handled by the simulator)."""
    out = {}
    out["C0"] = Admittance(spec.adm_mass, spec.adm_damping, spec.adm_stiffness, plant.ts,
                           info={"mass": spec.adm_mass, "damping": spec.adm_damping})
    s_pp = pp_poles(plant, spec)
    K_pp, poly = pp_gain(plant, s_pp)
    M_pp = observer_pp(plant, obs_poles(plant, spec))
    out["C1"] = FullState("C1", plant, K_pp, info={"s_poles": s_pp, "char_poly": poly.tolist()})
    out["C2"] = ObserverFeedback("C2", plant, K_pp, M_pp, spec.aw_beta,
                                 info={"s_poles": s_pp, "obs_s_poles": obs_poles(plant, spec)})
    Q, R = bryson(plant, spec.e_max, spec.u_max, spec.q_max, spec.rho)
    K_lq, P_lq, dare_res = lqr_gain(plant, Q, R)
    Q3, R3, K_3, res3 = Q, R, K_lq, dare_res
    if spec.q_max_c3 is not None and spec.q_max_c3 != spec.q_max:
        Q3, R3 = bryson(plant, spec.e_max, spec.u_max, spec.q_max_c3, spec.rho)
        K_3, _, res3 = lqr_gain(plant, Q3, R3)
    M_3 = M_pp
    if spec.f_obs_c3 is not None and spec.f_obs_c3 != spec.f_obs:
        M_3 = observer_pp(plant, obs_poles(plant, replace(spec, f_obs=spec.f_obs_c3)))
    out["C3"] = ObserverFeedback("C3", plant, K_3, M_3, spec.aw_beta,
                                 info={"Q_diag_nonzero": float(Q3[-1, -1]), "R": float(R3[0, 0]), "dare_res": res3})
    M_kf, P_kf, Qw = kalman(plant, spec.sigma_w, spec.R_v)
    out["C4"] = ObserverFeedback("C4", plant, K_lq, M_kf, spec.aw_beta,
                                 info={"sigma_w": spec.sigma_w, "R_v": spec.R_v, "M": M_kf.tolist()})
    out["C5"] = ObserverFeedback("C5", plant, K_lq, M_kf, spec.aw_beta, dob={"f_q": spec.f_q, "order": spec.q_order},
                                 info={"sigma_w": spec.sigma_w, "R_v": spec.R_v, "f_q": spec.f_q})
    return out


@dataclass
class FullState:
    """C1: u = -K Z with the true plant state (simulation benchmark; not exportable to the robot)."""
    name: str
    plant: NominalPlant
    K: np.ndarray
    info: dict = field(default_factory=dict)
