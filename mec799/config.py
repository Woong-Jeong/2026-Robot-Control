"""Session config files: 'key v1 v2 ...' per line (same parser as core.cpp)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

EXC = {"none": 0, "prbs": 1, "chirp": 2, "steps": 3, "multisine": 4}
CTRL = {"none": 0, "lti": 1, "admittance": 2}


def parse(text: str) -> dict[str, list[float]]:
    kv: dict[str, list[float]] = {}
    for lineno, line in enumerate(text.splitlines(), 1):
        line = line.split("#", 1)[0].split()
        if not line:
            continue
        key, vals = line[0], line[1:]
        if key in kv:
            raise ValueError(f"duplicate key {key}")
        try:
            kv[key] = [float(v) for v in vals]
        except ValueError as exc:
            raise ValueError(f"line {lineno}: {exc}") from None
    return kv


def load(path) -> dict[str, list[float]]:
    return parse(Path(path).read_text())


def _fmt(v) -> str:
    return repr(float(v))


def dump(cfg: dict, header: str = "") -> str:
    """dict -> text. Values: scalars, bools, sequences or numpy arrays (flattened row-major)."""
    lines = [f"# {h}" for h in header.splitlines()] if header else []
    for key, val in cfg.items():
        if isinstance(val, str):
            table = EXC if key == "exc.type" else CTRL if key == "controller" else None
            if table is None:
                raise ValueError(f"string value for {key}")
            val = table[val]
        arr = np.atleast_1d(np.asarray(val, dtype=float)).ravel()
        lines.append(key + " " + " ".join(_fmt(v) for v in arr))
    return "\n".join(lines) + "\n"


def write(path, cfg: dict, header: str = "") -> str:
    text = dump(cfg, header)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()
