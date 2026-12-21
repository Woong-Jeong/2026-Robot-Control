"""MuJoCo plant: UR5e + ATI Axia80 + peeler blade pressing on a potato along one normal axis.

The simulation is treated as the "real" plant with the non-idealities of the cell:
  - UR servoJ: command transport delay + 2nd-order smoothing, then stiff joint PD with
    gravity/Coriolis compensation (finite arm compliance under contact load)
  - contact: local plane on the potato surface, Hertz-type elastic term + damping +
    Maxwell branch (stress relaxation of potato tissue), unilateral (no adhesion);
    the surface can move (shape / thickness disturbance)
  - ATI: MuJoCo F/T sensor at the ATI site (tool inertia included), gravity compensation,
    tare, white noise, bias drift, 4th-order 100 Hz Butterworth, 500 Hz sampling

Scene construction (Menagerie UR5e with nominal-DH fixes, simple tool shapes, torque servo)
follows an earlier potato simulator (scene.py, robot.py, sensor.py).

world = ROS base_link. Normal convention: n = TCP +z (into the potato); u > 0 moves along n.

Tool / TCP: read from the robot's own tool.yaml (base workspace potato_description/config/tool.yaml, the file the
robot URDF builds tool0 -> blade_tcp from), so the simulated blade frame is the robot's; MEC799_TOOL_YAML overrides.
Start pose: as the scan-based approach places the robot, TCP +z points straight down (top of the potato), the TCP
at START_TCP; the joints are solved by IK from a seed. The visual potato's top is put on the contact plane under
the blade (the contact itself is the plane + surface profile model below, not the mesh).
"""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
from scipy.signal import butter
from scipy.spatial.transform import Rotation as Rot

from mec799.core import Pwl, Signal

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint",
          "wrist_3_joint"]
TAU_LIM = np.array([150, 150, 150, 28, 28, 28], float)
GRAVITY = 9.81
ATI_THICKNESS = 0.0653
# Menagerie link offsets -> ur_description nominal kinematics (as in potato_sim/robot.py)
DH_FIX = (
    ('name="shoulder_link" pos="0 0 0.163"', 'name="shoulder_link" pos="0 0 0.1625"'),
    ('name="wrist_1_link" pos="0 0 0.392"', 'name="wrist_1_link" pos="0 0 0.3922"'),
    ('name="wrist_2_link" pos="0 0.127 0"', 'name="wrist_2_link" pos="0 0.1263 0"'),
    ('name="wrist_3_link" pos="0 0 0.1"', 'name="wrist_3_link" pos="0 0 0.0997"'),
    ('name="attachment_site" pos="0 0.1 0"', 'name="attachment_site" pos="0 0.0996 0"'),
)
# the robot's tool.yaml (URDF: $(find potato_description)/config/tool.yaml); first existing path wins
TOOL_YAML_PATHS = [
    os.environ.get("MEC799_TOOL_YAML", ""),
    str(Path(os.environ.get("MEC799_BASE_WS", "/nonexistent")) / "src/potato_description/config/tool.yaml"),
]
# used only when no tool.yaml is found (a copy of the robot file, 2026-12-12)
TOOL_FALLBACK = dict(tcp_xyz=(0.005, 0.0, 0.152), tcp_rpy=(0.0, 0.5235987755982988, 0.7853981633974483),
                     mass=1.08, cog=(0.0, 0.001, 0.044), source="built-in copy of the robot tool.yaml (2026-12-12)")


def load_tool(path=None) -> dict:
    """TCP (tool0 -> blade_tcp, URDF rpy) and payload from the robot's tool.yaml."""
    import yaml
    for cand in ([path] if path else TOOL_YAML_PATHS):
        if cand and Path(cand).is_file():
            tl = yaml.safe_load(Path(cand).read_text())["tool"]
            pay = tl.get("payload") or {}
            return dict(tcp_xyz=tuple(float(v) for v in tl["tcp"]["xyz"]),
                        tcp_rpy=tuple(float(v) for v in tl["tcp"]["rpy"]),
                        mass=float(pay.get("mass") or TOOL_FALLBACK["mass"]),
                        cog=tuple(float(v) for v in (pay.get("cog") or TOOL_FALLBACK["cog"])), source=str(cand))
    return dict(TOOL_FALLBACK)


TOOL = load_tool()
# start pose: TCP here with TCP +z straight down (solved by IK at Plant(), seeded from Q_SEED)
START_TCP = (-0.097, 0.314, 0.249)
Q_SEED = (1.4553, -2.0326, 2.1410, -1.6806, -1.5744, 0.7395)


@dataclass
class PlantParams:
    physics_dt: float = 0.001
    ctrl_dt: float = 0.002
    # UR servo emulation (defaults: placeholders; from_model() takes them from identification step 1)
    cmd_delay_s: float = 0.030
    servo_wn_hz: float = 9.0
    servo_zeta: float = 0.85
    joint_kp: tuple = (40000.0, 40000.0, 20000.0, 4000.0, 4000.0, 4000.0)
    joint_kd: tuple = (800.0, 800.0, 400.0, 60.0, 60.0, 60.0)
    # contact (defaults: placeholders; from_model() takes them from identification steps 0 and 2)
    k_e: float = 20000.0        # long-term secant stiffness at delta_ref [N/m]
    hertz_exp: float = 1.0      # 1 = linear, 1.5 = Hertz
    delta_ref: float = 0.001
    c_e: float = 30.0           # contact damping [N s/m]
    k_relax: float = 5000.0     # Maxwell branch stiffness [N/m]
    tau_relax: float = 1.5      # Maxwell time constant [s]
    surface_gap: float = 0.004  # surface distance below the start TCP along n [m]
    surface: Signal = field(default_factory=Signal)  # surface motion toward the tool [m]
    surface_s: Pwl = field(default_factory=Pwl)      # surface height toward the tool vs stroke position [m]
    stroke_dir: tuple = (1.0, 0.0, 0.0)              # TCP frame (as the session's stroke.dir)
    mu: float = 0.3                                  # display friction ft = mu f (contact force is normal only)
    # ATI
    noise_std: float = 0.015
    bias_drift_n_per_s: float = 0.0
    lpf_hz: float = 100.0
    lpf_order: int = 4
    seed: int = 0


    @classmethod
    def from_model(cls, model, **over) -> "PlantParams":
        """Physical MuJoCo plant parameters from the identification result (model.json path or dict).

        step 1 (servo u -> x):  cmd_delay_s = tau_r, servo_wn_hz = wr / 2 pi, servo_zeta = zeta_r
        step 2 (contact u -> f): instantaneous stiffness K = k_e + k_relax (the high-passed fit sees the
                                 unrelaxed tissue), split by the relaxation ratio of step 0:
                                 k_relax = ratio K, k_e = (1 - ratio) K, tau_relax from step 0
        step 0 (noise):          raw noise std so that the 100 Hz ATI filter output has the measured std
        Missing parts keep the defaults; the mapping used is returned in `.source`."""
        import json
        m = json.loads(Path(model).read_text()) if not isinstance(model, dict) else model
        kw, src = {}, {}
        sv = (m.get("servo") or {})
        if sv.get("params", {}).get("w"):
            kw["cmd_delay_s"] = float(sv["tau_s"])
            kw["servo_wn_hz"] = float(sv["params"]["w"]) / 2 / math.pi
            kw["servo_zeta"] = float(sv["params"]["zeta"])
            src["servo"] = "id1"
        pl = m.get("plant") or {}
        K = (pl.get("params") or {}).get("K")
        if K:
            rel = m.get("relaxation") or {}
            ratio = float(np.clip(rel.get("ratio") or 0.0, 0.0, 0.8))
            kw["k_relax"] = ratio * float(K)
            kw["k_e"] = (1.0 - ratio) * float(K)
            kw["hertz_exp"] = 1.0
            if rel.get("tau_s"):
                kw["tau_relax"] = float(np.clip(rel["tau_s"], 0.05, 60.0))
            src["contact"] = "id2" + (" + id0 relaxation" if ratio else "")
        if m.get("R_v"):
            p0 = cls()
            kw["noise_std"] = float(np.sqrt(m["R_v"]) / np.sqrt(min(1.0, 2 * p0.lpf_hz * p0.physics_dt)))
            src["noise"] = "id0"
        kw.update(over)
        out = cls(**kw)
        out.source = src
        return out


def _f(v):
    return " ".join("%.9g" % x for x in np.atleast_1d(v))


def _quat_wxyz(R):
    q = Rot.from_matrix(R).as_quat()
    return np.array([q[3], q[0], q[1], q[2]])


def tcp_matrix():
    T = np.eye(4)
    T[:3, :3] = Rot.from_euler("xyz", TOOL["tcp_rpy"]).as_matrix()
    T[:3, 3] = TOOL["tcp_xyz"]
    return T


def build_xml(p: PlantParams, potato_pose=None):
    xml = (ASSETS / "ur5e/ur5e.xml").read_text()
    for a, b in DH_FIX:
        assert a in xml, a
        xml = xml.replace(a, b)
    xml = xml.replace('meshdir="assets"', "")
    assets = {fn.name: fn.read_bytes() for fn in (ASSETS / "ur5e/assets").iterdir()}
    ur_default = re.search(r"<default>(.*)</default>", xml, re.S).group(1)
    ur_asset = re.search(r"<asset>(.*?)</asset>", xml, re.S).group(1)
    ur_body = re.search(r"<worldbody>(.*)</worldbody>", xml, re.S).group(1)
    site = '<site name="attachment_site" pos="0 0.0996 0" quat="-1 1 0 0"/>'
    assert site in ur_body
    Tt = tcp_matrix()
    R, o = Tt[:3, :3], Tt[:3, 3]
    m = TOOL["mass"]
    I = m * 0.0012
    # red line: the TCP blade edge (TCP y) of the robot's tool.yaml; sensor and peeler are plain shapes (visual only)
    blade = '<geom type="capsule" fromto="%s %s" size="0.0004" rgba="0.85 0.1 0.1 1"/>' % (
        _f(o + R[:, 1] * 0.025), _f(o - R[:, 1] * 0.025))
    tool = f"""
      <body name="ft_tool" pos="0 0.0996 0" quat="-1 1 0 0">
        <inertial pos="{_f(TOOL['cog'])}" mass="{_f(m)}" diaginertia="{_f(I)} {_f(I)} {_f(0.6 * I)}"/>
        <site name="ati" pos="0 0 0" size="0.002"/>
        <site name="tcp" pos="{_f(o)}" quat="{_f(_quat_wxyz(R))}" size="0.002" rgba="1 0 0 0"/>
        <geom type="cylinder" pos="0 0 {_f(ATI_THICKNESS / 2)}" size="0.041 {_f(ATI_THICKNESS / 2)}" material="m_ati" contype="0" conaffinity="0" group="1"/>
        <geom type="capsule" fromto="0 0 {_f(ATI_THICKNESS)} {_f(o - R[:, 2] * 0.024)}" size="0.007" material="m_steel" contype="0" conaffinity="0" group="1"/>
        <geom type="box" pos="{_f(o - R[:, 2] * 0.012)}" quat="{_f(_quat_wxyz(R))}" size="0.0015 0.025 0.012" material="m_steel" contype="0" conaffinity="0" group="1"/>
        {blade.replace('<geom ', '<geom contype="0" conaffinity="0" group="1" ')}
      </body>"""
    ur_body = ur_body.replace(site, site + tool)
    pp, pq = (np.zeros(3), np.array([1, 0, 0, 0])) if potato_pose is None else potato_pose
    motors = "\n    ".join(f'<motor name="m_{j}" joint="{j}" ctrlrange="-{l:.0f} {l:.0f}"/>'
                           for j, l in zip(JOINTS, TAU_LIM))
    model = f"""<mujoco model="mec799_potato_force">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{_f(p.physics_dt)}" integrator="implicitfast"><flag contact="disable"/></option>
  <visual>
    <global offwidth="1280" offheight="720" azimuth="135" elevation="-20"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.45 0.45 0.45" specular="0.1 0.1 0.1"/>
    <quality shadowsize="4096" offsamples="4"/>
    <map znear="0.002"/>
  </visual>
  <default>
    {ur_default}
  </default>
  <asset>
    {ur_asset}
    <mesh name="potato" scale="0.001 0.001 0.001" vertex="15.3 0.0 23.1 28.3 0.0 17.7 37.0 0.0 9.6 40.0 0.0 0.0 37.0 0.0 -9.6 28.3 0.0 -17.7 15.3 0.0 -23.1 14.1 4.4 23.1 26.1 8.1 17.7 34.1 10.6 9.6 37.0 11.5 0.0 34.1 10.6 -9.6 26.1 8.1 -17.7 14.1 4.4 -23.1 10.8 8.1 23.1 20.0 15.0 17.7 26.1 19.6 9.6 28.3 21.2 0.0 26.1 19.6 -9.6 20.0 15.0 -17.7 10.8 8.1 -23.1 5.9 10.6 23.1 10.8 19.6 17.7 14.1 25.6 9.6 15.3 27.7 0.0 14.1 25.6 -9.6 10.8 19.6 -17.7 5.9 10.6 -23.1 0.0 11.5 23.1 0.0 21.2 17.7 0.0 27.7 9.6 0.0 30.0 0.0 0.0 27.7 -9.6 0.0 21.2 -17.7 0.0 11.5 -23.1 -5.9 10.6 23.1 -10.8 19.6 17.7 -14.1 25.6 9.6 -15.3 27.7 0.0 -14.1 25.6 -9.6 -10.8 19.6 -17.7 -5.9 10.6 -23.1 -10.8 8.1 23.1 -20.0 15.0 17.7 -26.1 19.6 9.6 -28.3 21.2 0.0 -26.1 19.6 -9.6 -20.0 15.0 -17.7 -10.8 8.1 -23.1 -14.1 4.4 23.1 -26.1 8.1 17.7 -34.1 10.6 9.6 -37.0 11.5 0.0 -34.1 10.6 -9.6 -26.1 8.1 -17.7 -14.1 4.4 -23.1 -15.3 0.0 23.1 -28.3 0.0 17.7 -37.0 0.0 9.6 -40.0 0.0 0.0 -37.0 0.0 -9.6 -28.3 0.0 -17.7 -15.3 0.0 -23.1 -14.1 -4.4 23.1 -26.1 -8.1 17.7 -34.1 -10.6 9.6 -37.0 -11.5 0.0 -34.1 -10.6 -9.6 -26.1 -8.1 -17.7 -14.1 -4.4 -23.1 -10.8 -8.1 23.1 -20.0 -15.0 17.7 -26.1 -19.6 9.6 -28.3 -21.2 0.0 -26.1 -19.6 -9.6 -20.0 -15.0 -17.7 -10.8 -8.1 -23.1 -5.9 -10.6 23.1 -10.8 -19.6 17.7 -14.1 -25.6 9.6 -15.3 -27.7 0.0 -14.1 -25.6 -9.6 -10.8 -19.6 -17.7 -5.9 -10.6 -23.1 -0.0 -11.5 23.1 -0.0 -21.2 17.7 -0.0 -27.7 9.6 -0.0 -30.0 0.0 -0.0 -27.7 -9.6 -0.0 -21.2 -17.7 -0.0 -11.5 -23.1 5.9 -10.6 23.1 10.8 -19.6 17.7 14.1 -25.6 9.6 15.3 -27.7 0.0 14.1 -25.6 -9.6 10.8 -19.6 -17.7 5.9 -10.6 -23.1 10.8 -8.1 23.1 20.0 -15.0 17.7 26.1 -19.6 9.6 28.3 -21.2 0.0 26.1 -19.6 -9.6 20.0 -15.0 -17.7 10.8 -8.1 -23.1 14.1 -4.4 23.1 26.1 -8.1 17.7 34.1 -10.6 9.6 37.0 -11.5 0.0 34.1 -10.6 -9.6 26.1 -8.1 -17.7 14.1 -4.4 -23.1 0.0 0.0 25.0 0.0 0.0 -25.0"/>
    <texture type="skybox" builtin="gradient" rgb1="0.30 0.36 0.44" rgb2="0.05 0.06 0.08" width="256" height="1536"/>
    <texture name="floor_tx" type="2d" builtin="checker" rgb1="0.27 0.29 0.31" rgb2="0.24 0.26 0.28" width="256" height="256"/>
    <material name="m_floor" texture="floor_tx" texrepeat="6 6" reflectance="0.05"/>
    <material name="m_table" rgba="0.62 0.64 0.66 1"/>
    <material name="m_ati" rgba="0.70 0.71 0.73 1" specular="0.6"/>
    <material name="m_steel" rgba="0.80 0.82 0.85 1" specular="0.9"/>
    <material name="m_potato" rgba="0.76 0.60 0.38 1" specular="0.2"/>
  </asset>
  <worldbody>
    <light name="key" pos="0.3 0.9 1.6" dir="-0.3 -0.4 -1" diffuse="0.6 0.6 0.58" castshadow="true"/>
    <geom name="floor" type="plane" pos="0 0 -0.78" size="3 3 0.1" material="m_floor"/>
    <geom name="table" type="box" pos="-0.05 0.30 -0.01" size="0.40 0.48 0.01" material="m_table"/>
    <body name="potato" mocap="true" pos="{_f(pp)}" quat="{_f(pq)}">
      <geom name="potato" type="mesh" mesh="potato" material="m_potato" contype="0" conaffinity="0"/>
    </body>
    <body name="ur_mount" quat="0 0 0 1">
    {ur_body}
    </body>
  </worldbody>
  <actuator>
    {motors}
  </actuator>
  <sensor>
    <force name="ati_force" site="ati"/>
    <torque name="ati_torque" site="ati"/>
  </sensor>
</mujoco>
"""
    return model, assets


def _cross(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


class _Butter:
    """Direct-form II transposed IIR per channel, initialised at a constant input."""

    def __init__(self, order, fc, fs, nch):
        self.b, self.a = butter(order, fc / (0.5 * fs))
        self.z = None
        self.nch = nch

    def step(self, x):
        x = np.asarray(x, float)
        if self.z is None:  # steady state for constant x
            from scipy.signal import lfilter_zi
            self.z = np.outer(lfilter_zi(self.b, self.a), x)
        y = self.b[0] * x + self.z[0]
        for i in range(1, len(self.b)):
            nxt = self.z[i] if i < len(self.b) - 1 else 0.0
            self.z[i - 1] = self.b[i] * x - self.a[i] * y + nxt
        return y


class Plant:
    """One control tick = ctrl_dt. Call measure() -> controller -> advance(u)."""

    def __init__(self, p: PlantParams | None = None, q_start=None):
        self.p = p or PlantParams()
        xml, assets = build_xml(self.p)
        self.model = mujoco.MjModel.from_xml_string(xml, assets)
        self.data = mujoco.MjData(self.model)
        m = self.model
        nid = lambda t, n: mujoco.mj_name2id(m, t, n)
        self.site_tcp = nid(mujoco.mjtObj.mjOBJ_SITE, "tcp")
        self.site_ati = nid(mujoco.mjtObj.mjOBJ_SITE, "ati")
        self.body_tool = nid(mujoco.mjtObj.mjOBJ_BODY, "ft_tool")
        self.body_potato = nid(mujoco.mjtObj.mjOBJ_BODY, "potato")
        self.qadr = np.array([m.jnt_qposadr[nid(mujoco.mjtObj.mjOBJ_JOINT, j)] for j in JOINTS])
        self.dadr = np.array([m.jnt_dofadr[nid(mujoco.mjtObj.mjOBJ_JOINT, j)] for j in JOINTS])
        self.sadr_f = int(m.sensor_adr[nid(mujoco.mjtObj.mjOBJ_SENSOR, "ati_force")])
        self.sadr_t = int(m.sensor_adr[nid(mujoco.mjtObj.mjOBJ_SENSOR, "ati_torque")])
        self.kp, self.kd = np.array(self.p.joint_kp), np.array(self.p.joint_kd)
        T = tcp_matrix()
        self.R_s2t, self.p_s2t = T[:3, :3], T[:3, 3]
        self.n_sub = int(round(self.p.ctrl_dt / self.p.physics_dt))
        self.q_start = np.array(q_start, float) if q_start is not None else self.start_pose()
        self.reset()

    # ------------------------------------------------------------ kinematics
    def _fk(self, q):
        d = mujoco.MjData(self.model)
        d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)
        jp, jr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, d, jp, jr, self.site_tcp)
        J = np.vstack([jp[:, self.dadr], jr[:, self.dadr]])
        return d.site_xpos[self.site_tcp].copy(), d.site_xmat[self.site_tcp].reshape(3, 3).copy(), J

    def _ik(self, q, p_t, R_t, iters=50):
        """Damped Newton on the TCP site Jacobian (position + orientation)."""
        q = np.array(q, float)
        for _ in range(iters):
            pos, R, J = self._fk(q)
            e = np.concatenate([p_t - pos, Rot.from_matrix(R_t @ R.T).as_rotvec()])
            if np.linalg.norm(e) < 1e-10:
                break
            q = q + J.T @ np.linalg.solve(J @ J.T + 1e-8 * np.eye(6), e)
        return q, float(np.linalg.norm(e))

    def start_pose(self):
        """TCP at START_TCP with TCP +z = -world z; the yaw of the TCP x axis is kept from the seed (smallest
        rotation that turns the seed's TCP z down)."""
        _, R_s, _ = self._fk(np.array(Q_SEED))
        z, down = R_s[:, 2], np.array([0.0, 0.0, -1.0])
        axis = np.cross(z, down)
        ang = math.atan2(np.linalg.norm(axis), float(z @ down))
        R_t = (Rot.from_rotvec(axis / np.linalg.norm(axis) * ang) if np.linalg.norm(axis) > 1e-9 else Rot.identity()
               ).as_matrix() @ R_s
        q, err = self._ik(Q_SEED, np.array(START_TCP), R_t)
        if err > 1e-6:
            raise RuntimeError(f"sim start pose: IK residual {err:.2e} (TCP {TOOL['tcp_xyz']}, {TOOL['source']})")
        return q

    def _place_potato(self):
        """Visual potato: its highest point along -n right under the TCP, on the contact plane."""
        m, d = self.model, self.data
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "potato")
        mid = int(m.geom_dataid[g])
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        d.mocap_pos[0] = 0.0
        mujoco.mj_kinematics(m, d)
        w = d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T
        top = w[np.argmax(w @ -self.n)]
        d.mocap_pos[0] = self.surface0 - top

    # ------------------------------------------------------------ reset
    def reset(self):
        p, m, d = self.p, self.model, self.data
        mujoco.mj_resetData(m, d)
        d.qpos[self.qadr] = self.q_start
        mujoco.mj_forward(m, d)
        self.p0, self.R0, J0 = self._fk(self.q_start)
        self.n = self.R0[:, 2].copy()
        # joint increment per metre along n with fixed orientation
        self.dq_dn = np.linalg.solve(J0, np.concatenate([self.n, np.zeros(3)]))
        d_t = self.R0 @ np.asarray(p.stroke_dir, float)
        d_t = d_t - self.n * (self.n @ d_t)
        self.tdir = d_t / np.linalg.norm(d_t) if np.linalg.norm(d_t) > 1e-9 else self.R0[:, 0].copy()
        self._stroke_tab = None    # q(s) along the stroke line, built on the first tangential command
        self.surface0 = self.p0 + self.n * p.surface_gap
        self._place_potato()
        self.rng = np.random.default_rng(p.seed)
        self.q_cmd = self.q_start.copy()
        n_delay = int(round(p.cmd_delay_s / p.ctrl_dt))
        self.delay_buf = [(0.0, 0.0)] * n_delay
        self.servo_x = np.zeros(2)  # filtered normal offset [x, xdot]
        self.servo_s = np.zeros(2)  # filtered stroke position [s, sdot]
        self.F_m = 0.0
        self.t = 0.0
        self.k = 0
        self.u_applied = 0.0
        self.contact_force = 0.0
        self.delta = 0.0
        self.bias = np.zeros(6)
        self.drift = 0.0
        self.lpf = _Butter(p.lpf_order, p.lpf_hz, 1.0 / p.physics_dt, 6)
        for _ in range(400):
            self._physics()
        self.bias = self._compensated()
        self.lpf = _Butter(p.lpf_order, p.lpf_hz, 1.0 / p.physics_dt, 6)
        self.meas = np.zeros(6)
        self.meas_raw = np.zeros(6)
        for _ in range(50):
            self._physics()

    # ------------------------------------------------------------ sensor
    def _compensated(self):
        d = self.data
        F = -d.sensordata[self.sadr_f:self.sadr_f + 3]
        T = -d.sensordata[self.sadr_t:self.sadr_t + 3]
        Rs = d.site_xmat[self.site_ati].reshape(3, 3)
        g = Rs.T @ np.array([0.0, 0.0, -GRAVITY * TOOL["mass"]])
        return np.concatenate([F - g, T - _cross(np.array(TOOL["cog"]), g)])

    def _sensor_update(self):
        w = self._compensated() - self.bias
        F, T = w[:3], w[3:]
        Ft = self.R_s2t.T @ F
        Tt = self.R_s2t.T @ (T - _cross(self.p_s2t, F))
        w = np.concatenate([Ft, Tt])
        w[2] += self.drift
        if self.p.noise_std > 0:
            w = w + self.rng.standard_normal(6) * np.array([1, 1, 1, 0.03, 0.03, 0.03]) * self.p.noise_std
        self.meas_raw = w
        self.meas = self.lpf.step(w)

    # ------------------------------------------------------------ contact
    def _contact(self, pos, vel):
        p = self.p
        s = p.surface.eval(self.t)
        sdot = (p.surface.eval(self.t + 1e-4) - p.surface.eval(self.t - 1e-4)) / 2e-4
        if len(p.surface_s.t):
            s += p.surface_s.eval(float((pos - self.p0) @ self.tdir))
        delta = float((pos - self.surface0) @ self.n) + s
        ddot = float(vel @ self.n) + sdot
        h = p.physics_dt
        if delta > 0.0:
            # Maxwell branch: F_m' = k_r ddot - F_m/tau (exact for constant ddot over h)
            e = math.exp(-h / p.tau_relax)
            self.F_m = e * self.F_m + p.k_relax * p.tau_relax * (1.0 - e) * ddot
            el = p.k_e * p.delta_ref * (delta / p.delta_ref) ** p.hertz_exp
            F = max(0.0, el + p.c_e * ddot + self.F_m)
        else:
            self.F_m = 0.0
            F = 0.0
        self.delta, self.contact_force = delta, F
        return F

    # ------------------------------------------------------------ physics
    def _physics(self):
        m, d, p = self.model, self.data, self.p
        mujoco.mj_step1(m, d)
        pos = d.site_xpos[self.site_tcp].copy()
        vel6 = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, self.site_tcp, vel6, 0)
        F = self._contact(pos, vel6[3:])
        f_vec = -F * self.n  # potato pushes the tool back along -n
        com = d.xipos[self.body_tool]
        d.xfrc_applied[self.body_tool, :3] = f_vec
        d.xfrc_applied[self.body_tool, 3:] = _cross(pos - com, f_vec)
        q, dq = d.qpos[self.qadr], d.qvel[self.dadr]
        dq_cmd = self.dq_dn * self.servo_x[1] + self._dq_dt(self.servo_s[0]) * self.servo_s[1]
        tau = self.kp * (self.q_cmd - q) + self.kd * (dq_cmd - dq) + d.qfrc_bias[self.dadr]
        d.ctrl[:6] = np.clip(tau, -TAU_LIM, TAU_LIM)
        mujoco.mj_step2(m, d)
        self.t += p.physics_dt
        self.drift += p.bias_drift_n_per_s * p.physics_dt
        self._sensor_update()

    # ------------------------------------------------------------ public API
    def measure(self):
        """Signals the controller sees at this tick."""
        Fz = self.meas[2]
        return dict(f=-Fz, f_raw=-self.meas_raw[2], x=self.normal_position(), wrench=self.meas.copy(),
                    ft=self.p.mu * max(0.0, -Fz), s=self.stroke_position())

    def stroke_position(self):
        return float((self.data.site_xpos[self.site_tcp] - self.p0) @ self.tdir)

    # ------------------------------------------------------------ stroke kinematics
    S_GRID = np.arange(-0.010, 0.0905, 0.0025)

    def _build_stroke(self):
        """Joint positions along p0 + t s with the start orientation (Newton on the site Jacobian), every 2.5 mm."""
        qs, q = [], self.q_start.copy()
        for sv in self.S_GRID:
            for _ in range(20):
                pos, R, J = self._fk(q)
                e = np.concatenate([self.p0 + self.tdir * sv - pos, Rot.from_matrix(self.R0 @ R.T).as_rotvec()])
                if np.linalg.norm(e) < 1e-10:
                    break
                q = q + np.linalg.solve(J, e)
            qs.append(q.copy())
        self._stroke_tab = np.array(qs)

    def _q_stroke(self, sv):
        if self._stroke_tab is None:
            self._build_stroke()
        return np.array([np.interp(sv, self.S_GRID, self._stroke_tab[:, j]) for j in range(6)])

    def _dq_dt(self, sv):
        if self._stroke_tab is None:
            return np.zeros(6)
        i = int(np.clip(np.searchsorted(self.S_GRID, sv) - 1, 0, len(self.S_GRID) - 2))
        return (self._stroke_tab[i + 1] - self._stroke_tab[i]) / (self.S_GRID[i + 1] - self.S_GRID[i])

    def normal_position(self):
        return float((self.data.site_xpos[self.site_tcp] - self.p0) @ self.n)

    def truth(self):
        return dict(t=self.t, contact_force=self.contact_force, delta=self.delta, F_relax=self.F_m,
                    servo_x=self.servo_x[0], servo_v=self.servo_x[1], x=self.normal_position(),
                    s=self.stroke_position(), q=self.data.qpos[self.qadr].copy())

    def advance(self, u, s=0.0):
        """Apply the normal offset command u [m] and the stroke position s [m] for one control tick
        (same transport delay and servo filter on both)."""
        p = self.p
        self.u_applied = u
        if self.delay_buf:
            self.delay_buf.append((u, s))
            u_del, s_del = self.delay_buf.pop(0)
        else:
            u_del, s_del = u, s
        stroke = self._stroke_tab is not None or s_del != 0.0 or self.servo_s[0] != 0.0
        wn, z, h = 2 * math.pi * p.servo_wn_hz, p.servo_zeta, p.physics_dt
        for _ in range(self.n_sub):
            x, v = self.servo_x
            a = wn * wn * (u_del - x) - 2 * z * wn * v
            v += a * h
            x += v * h
            self.servo_x[:] = (x, v)
            if stroke:
                xs, vs = self.servo_s
                a = wn * wn * (s_del - xs) - 2 * z * wn * vs
                vs += a * h
                xs += vs * h
                self.servo_s[:] = (xs, vs)
                self.q_cmd = self._q_stroke(xs) + self.dq_dn * x
            else:
                self.q_cmd = self.q_start + self.dq_dn * x
            self._physics()
        self.k += 1
