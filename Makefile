# MEC799 term project: identification, design and simulation core (no robot needed).
PY ?= .venv/bin/python
S  ?= control/ctl_force_steps__C5
L  ?= $(notdir $(S))
export MPLCONFIGDIR ?= $(CURDIR)/.cache/mpl

.PHONY: help venv test sim design sim-ident sysid-sim design-sim sim-pipeline

help:
	@echo "make venv          create .venv and install the package"
	@echo "make test          unit tests (identification, design, simulation, analysis)"
	@echo "make sim S=<dir/session>   run one session on the identified plant (models/sim_model.json)"
	@echo "make design        design C0-C5 from models/model.json (default knobs) and gate them in simulation"
	@echo "make sim-pipeline  whole workflow on the MuJoCo contact plant: identify -> model -> design -> gate"

venv:
	python3 -m venv .venv
	$(PY) -m pip install -e . pytest

test:
	$(PY) -m pytest -q tests

# one session (e.g. S=control/peel_e7__C5) on the identified plant G(s)e^{-s tau}. The time-domain model is the
# plain second-order fit: the relaxation pole of models/model.json is small-signal only (a held command does not creep
# on the robot), so over a whole session it would drive the force to the abort limit.
sim:
	$(PY) -m mec799.sim.cli sessions/$(S).cfg --plant identified --model models/sim_model.json --out results/sim/$(L)

# controllers from the identified model with default knobs; time-domain gate on the linear and MuJoCo plants.
# The controllers run on the robot (sessions/control/) were tuned on the measured plant frequency response
# (design.cli --tune-frf), which needs the robot PRBS logs that are not in this repository.
design:
	$(PY) -m mec799.design.cli models/model.json --out results/design --sessions results/design/sessions \
	  --gate-model models/sim_model.json --mujoco

# the same workflow on the simulated contact plant (identification steps 0-3 -> step 4 -> design + gate)
sim-ident:
	rm -rf results/sim/ident
	$(PY) -m mec799.sim.cli sessions/identification/id0_*.cfg sessions/identification/id1_*.cfg \
	  sessions/identification/id2_*.cfg --plant physical --repeat 2 --out results/sim/ident --seed 100
	$(PY) -m mec799.sim.cli sessions/identification/id3_*.cfg --plant physical --repeat 2 \
	  --set k_e=22000 --out results/sim/ident --seed 200

sysid-sim:
	$(PY) -m mec799.sysid.cli results/sim/ident --out results/sysid_sim

design-sim:
	$(PY) -m mec799.design.cli results/sysid_sim/model.json --out results/design_sim \
	  --sessions results/design_sim/sessions --mujoco

sim-pipeline: sim-ident sysid-sim design-sim
