"""Margin table (every check, sorted by MS) and the motor envelope.

Which motor quantity drives each check ("driver"):
  a — LC1 (boost: thrust, acceleration) and LC3 (rail exit: a_max with a crosswind)  → loads ∝ a
  q — LC2 (max q with gust: normal force, bending, coast deceleration)               → loads ∝ q
  v — fin flutter (criterion V_f ≥ 1.5 V_max)                                       → q ∝ v², so k_q = (1+MS)²
  None — not set by the motor: recovery (LC5, opening speed), assembly preloads.
Scaling every motor-driven load by k: MS(k) = allowable / (SF · k · load) − 1, so the largest k with all MS ≥ 0 is
  k = min (1 + MS) over the a- and q-driven checks, and (1 + MS)² over the flutter checks; a constant part of a
  load (the bar preload) is kept constant: k = (allowable/SF − fixed) / (load − fixed).
(The gust angle α = atan(9 / v) gets smaller when v grows, so scaling the LC2 loads by k is conservative.)

Envelope: the G154 design values multiplied by the per-driver factors give the largest peak acceleration, q and
speed the airframe accepts. `sweep()` runs Sim.java on scaled G154 curves (scale_curve.py) to find which total
impulse / average thrust stays inside them.
"""
from __future__ import annotations

import math
import re
import subprocess
import tempfile
from pathlib import Path

from . import fins, joints, recovery, rods
from . import inputs as I
from .joints import Check

REPO = Path(__file__).resolve().parents[3]


def all_checks() -> list[Check]:
    cs = joints.all_joint_checks() + rods.all_checks() + fins.fin_checks() + recovery.recovery_checks()
    return sorted(cs, key=lambda c: c.ms)


def driver(c: Check) -> str | None:
    if c.unit == "m/s":
        return "v"
    return {"LC1": "a", "LC3": "a", "LC2": "q"}.get(c.lc)


def scaled_ms(c: Check, k: float) -> float:
    """MS when the motor-driven loads are k times the design case (k on q → √k on speed)."""
    d = driver(c)
    if d is None or c.load <= 0:
        return c.ms
    f = math.sqrt(k) if d == "v" else k
    return c.allowable / (c.sf * (c.fixed + f * (c.load - c.fixed))) - 1


def factor(c: Check) -> float:
    """Largest k with MS(k) ≥ 0 (a constant part `fixed` of the load does not scale)."""
    if c.load <= c.fixed:
        return math.inf
    k = (c.allowable / c.sf - c.fixed) / (c.load - c.fixed)
    return k * k if driver(c) == "v" else k


def factors() -> dict[str, tuple[float, Check]]:
    """Per driver: the smallest scale factor and the check that sets it."""
    out: dict[str, tuple[float, Check]] = {}
    for c in all_checks():
        d = driver(c)
        if d and (d not in out or factor(c) < out[d][0]):
            out[d] = (factor(c), c)
    return out


def max_load_factor() -> float:
    return min(k for k, _ in factors().values())


def envelope() -> dict[str, float]:
    f = factors()
    cfg = [I.CONFIGS[c] for c in I.DESIGN_CONFIGS]
    a = max(c.a_max.v for c in cfg)
    q = max(c.q_max.v for c in cfg)
    v = max(c.v_max.v for c in cfg)
    return {
        "k_a": f["a"][0], "k_q": f["q"][0], "k_v": f["v"][0],
        "a_max": f["a"][0] * a, "q_max": f["q"][0] * q, "v_max": math.sqrt(f["v"][0]) * v,
        "peak_thrust": f["a"][0] * max(c.peak_thrust.v for c in cfg),
    }


# ------------------------------------------------------------------------------------------- Sim.java sweep
def read_eng(path):
    hdr, t, f = None, [0.0], [0.0]
    for line in open(path):
        s = line.strip()
        if not s or s.startswith(";"):
            continue
        if hdr is None:
            hdr = s.split()
        else:
            a, b = map(float, s.split()[:2])
            t.append(a), f.append(b)
    return t, f, hdr


_LOADS = re.compile(r"a_max\s+([\d.]+) m/s2.*q_max\s+(\d+) Pa.*Mach_max ([\d.]+)")
_MAIN = re.compile(r"stab@rod ([\d.]+) cal.*apogee\s+([\d.]+) m.*vmax\s+([\d.]+) m/s")


def simulate(impulse: float, average: float, extra_g=200, ballast_g=50) -> dict[str, float]:
    with tempfile.TemporaryDirectory() as d:
        eng = Path(d) / "s.eng"
        subprocess.run(["python3", str(REPO / "scripts/motor_data/scale_curve.py"),
                        str(REPO / "scripts/motor_data/EXP_G154.eng"), str(eng),
                        "--impulse", str(impulse), "--average", str(average)], check=True)
        r = subprocess.run(["java", "-Djava.awt.headless=true", "-cp",
                            str(Path.home() / "OpenRocket/jar/OpenRocket-24.12.jar"),
                            str(REPO / "scripts/openrocket/Sim.java"), str(REPO / "lyskamm.ork"), str(eng),
                            "2.0", "0", "plugged", str(extra_g), str(ballast_g)],
                           capture_output=True, text=True, check=True)
    m, l = _MAIN.search(r.stdout), _LOADS.search(r.stdout)
    return {"impulse": impulse, "average": average, "stab": float(m[1]), "apogee": float(m[2]),
            "v_max": float(m[3]), "a_max": float(l[1]), "q_max": float(l[2]), "mach": float(l[3])}


def verdict(r: dict, env: dict) -> list[str]:
    """Drivers whose limit a flown curve exceeds: 'a' (acceleration), 'q' (dynamic pressure), 'v' (flutter speed)."""
    return [k for k, key in (("a", "a_max"), ("q", "q_max"), ("v", "v_max")) if r[key] > env[key]]


def sweep(impulses, averages) -> list[dict]:
    env = envelope()
    rows = []
    for imp in impulses:
        for avg in averages:
            r = simulate(imp, avg)
            r["ok"] = not verdict(r, env)
            rows.append(r)
    return rows
