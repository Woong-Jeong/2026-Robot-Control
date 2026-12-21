# Identification and Model-Based Normal-Force Control for Robotic Potato Peeling

MEC799 Robot Control, term project · Woong Jeong (Korea University) · project page: https://woong-jeong.github.io/2026-Robot-Control/

A UR5e with an ATI Axia80 sensor presses a peeler blade on a potato. The force plant (position
servo + viscoelastic contact + sensor) is dominated by its input delay. This repository holds the
reusable core of the project:

1. **identify** the plant from open-loop experiments (PRBS, steps), including the delay, with order
   selection and residual tests;
2. **model** it as a delay-augmented state-space system (stability, controllability, observability);
3. **design** six controllers in one exported LTI format: C0 baseline admittance, C1/C2 pole
   placement with a finite-spectrum predictor (C2: with observer), C3 LQR, C4 LQG, C5 LQG with a
   time-delay disturbance observer, and tune them on the margins of the measured plant response;
4. **gate** every control session in simulation (linear plant and MuJoCo contact plant) before it runs
   on the robot;
5. **analyse** robot runs (force metrics, hunting, disturbance rejection).

On the robot, in whole-potato path peeling (37 cuts, 15 N, 15 mm/s), C5 lowered the force RMSE of the
baseline from 1.87 N to 1.46 N (−22 %). Videos, figures and the report are on the project page.

## Quick start

```bash
make venv                  # Python >= 3.10: numpy, scipy, control, mujoco, ...
make test                  # unit tests
make sim S=control/peel_e7__C5   # one session on the identified plant -> results/sim/
make design                # C0-C5 from models/model.json (default knobs) + simulation gate -> results/design/
make sim-pipeline          # identify -> model -> design -> gate, all on the MuJoCo contact plant
```

## Layout

```text
mec799/core.py, config.py   session state machine, motion limiter, excitation, LTI controller runtime
                            (Python mirror of the real-time C++ core), session file parser
mec799/sessions.py          identification sessions id0-id3
mec799/sysid/               noise, servo delay, continuous-time G(s)e^{-s tau} fit, FRF, order selection,
                            residual tests, held vs sliding identification
mec799/design/              state-space analysis, C0-C5 design, robustness, measured-FRF tuning,
                            session export, simulation gate
mec799/sim/                 plants: identified G(s), linear, MuJoCo contact model; same log format as the robot
mec799/analysis/            control metrics, run checks, plots
sessions/identification/    identification experiments (excitation, safety limits)
sessions/control/           the control sessions run on the robot (C0-C5)
models/model.json           identified nominal model (design); models/sim_model.json: second-order model
                            for time-domain simulation and the gate
```

The controllers run on the robot (`sessions/control/`) were tuned on the measured plant frequency
response (`python -m mec799.design.cli --tune-frf`), which needs the robot PRBS logs; `make design`
without them uses default knobs.

Not included: robot logs, the ROS 2 real-time node, the web GUI, perception, MESH generation and path
planning.
