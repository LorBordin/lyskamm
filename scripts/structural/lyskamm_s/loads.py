"""Load cases LC1-LC3: axial force P(x), shear V(x) and bending moment M(x) along the rocket.

Method: the rocket is a rigid body in equilibrium with its inertia forces (d'Alembert). Every load is unfactored
here; the safety factor 1.5 is applied in the checks.

Axial (compression positive). For a cut at x, the part ahead of the cut needs a push
    P(x) = Σ_ahead [ m_i (a + g) + D_i ]  −  F_b·[x_b < x]
a = axial acceleration (forward positive), g = 9.81 m/s² (vertical flight), D_i = drag of the pieces ahead.
F_b = T − m_motor (a + g) is what the motor case pushes on the upper_retainer bulkhead at x_b (H2): the motor
carries its own inertia. T follows from equilibrium of the whole rocket: T = m_tot (a + g) + D_tot.

Lateral. Aerodynamic normal forces N_i (aero.normal_forces) give a lateral acceleration a_y = ΣN/m and an angular
acceleration θ̈ = Σ N_i (x_i − x_cg) / I_cg. Each mass element dm at x needs a lateral force dm·(a_y + θ̈ (x − x_cg)):
    V(x) = Σ_{x_i < x} N_i − ∫_0^x μ(ξ) [a_y + θ̈ (ξ − x_cg)] dξ,      M(x) = ∫_0^x V dξ
(μ = mass per unit length). Both are zero at the tail by construction (free-free body).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import aero
from . import inputs as I

G0 = 9.80665
DX = 0.001                                  # grid step (m)
X = np.arange(0.0, I.GEOMETRY.length.v + DX / 2, DX)  # cell boundaries, 0 … 868 mm


@dataclass(frozen=True)
class LoadCase:
    name: str
    config: str
    a: float          # axial acceleration, forward positive (m/s²)
    q: float          # dynamic pressure (Pa)
    v: float          # airspeed (m/s)
    alpha: float      # angle of attack (rad)
    drag_q: float     # dynamic pressure used for drag (Pa)
    text: str
    burnout: bool = False   # motor mass without propellant (LC2, max q at burnout)


def load_case(name: str, config: str) -> LoadCase:
    c = I.CONFIGS[config]
    gust = I.GUST.v
    m = I.total_mass(config, burnout=(name == "LC2"))
    if name == "LC1":   # boost, peak acceleration; drag at max q (conservative), no angle of attack
        return LoadCase(name, config, c.a_max.v, 0.0, c.v_max.v, 0.0, c.q_max.v,
                        "Boost: peak axial acceleration, drag at its maximum (conservative), α = 0")
    if name == "LC2":   # max q at burnout, gust; coasting (thrust 0): the rocket decelerates by drag + gravity
        k = I.GUST_OVERSHOOT.v
        return LoadCase(name, config, -c.drag_max.v / m - G0, c.q_max.v, c.v_max.v, k * math.atan(gust / c.v_max.v),
                        c.q_max.v, f"Max q at burnout + {gust:.0f} m/s gust (α × {k:g} overshoot); coasting (thrust 0), "
                        "motor case empty", burnout=True)
    if name == "LC3":   # rail exit in crosswind; axial acceleration taken = peak (conservative)
        rho = aero.isa(0.0)[0]
        q = aero.dynamic_pressure(rho, c.v_rail.v)
        return LoadCase(name, config, c.a_max.v, q, c.v_rail.v, math.atan(gust / c.v_rail.v), q,
                        f"Rail exit + {gust:.0f} m/s crosswind; axial acceleration = peak (conservative)")
    raise ValueError(name)


def _mu(items) -> np.ndarray:
    """Mass per cell (kg) on the grid: each item spread uniformly over its extent."""
    m = np.zeros(len(X) - 1)
    for it in items:
        x0, x1 = it.x_start.v, it.x_start.v + it.length.v
        i0, i1 = int(math.floor(x0 / DX)), int(math.ceil(x1 / DX))
        i0, i1 = max(i0, 0), min(i1, len(m))
        m[i0:i1] += it.mass.v / max(i1 - i0, 1)
    return m


def _point(forces) -> np.ndarray:
    f = np.zeros(len(X) - 1)
    for x, v in forces:
        f[min(int(x / DX), len(f) - 1)] += v
    return f


def _airframe_items(config, burnout: bool = False):
    return [it for it in I.mass_items(config, burnout) if not it.name.startswith("motor")]


def thrust_on_airframe(lc: LoadCase) -> float:
    """F_b: force of the motor case on the bulkhead = Σ_airframe [m (a+g)] + D_tot (equilibrium)."""
    m_af = sum(it.mass.v for it in _airframe_items(lc.config))
    d_tot = sum(d for _, d in aero.drag_forces(lc.drag_q))
    return m_af * (lc.a + G0) + d_tot


def lateral_forces(lc: LoadCase):
    return aero.normal_forces(lc.q, lc.alpha) if lc.alpha else []


def distribution(lc: LoadCase) -> dict[str, np.ndarray]:
    """P, V, M at the grid points X (cell boundaries). P compression +, V and M in the plane of α."""
    c = I.CONFIGS[lc.config]
    # axial
    m_af = _mu(_airframe_items(lc.config, lc.burnout))
    drag = _point(aero.drag_forces(lc.drag_q))
    fb = _point([(c.motor_x_start.v, -thrust_on_airframe(lc))])
    P = np.concatenate([[0.0], np.cumsum(m_af * (lc.a + G0) + drag + fb)])
    # lateral
    mu = _mu(I.mass_items(lc.config, lc.burnout))
    xc = 0.5 * (X[:-1] + X[1:])
    m_tot = mu.sum()
    x_cg = (mu * xc).sum() / m_tot
    i_cg = (mu * (xc - x_cg) ** 2).sum()
    nf = lateral_forces(lc)
    n = _point(nf)
    n_tot = n.sum()
    mom = sum(f * (x - x_cg) for x, f in nf)
    a_y, th = n_tot / m_tot, mom / i_cg
    V = np.concatenate([[0.0], np.cumsum(n - mu * (a_y + th * (xc - x_cg)))])
    M = np.concatenate([[0.0], np.cumsum(0.5 * (V[:-1] + V[1:]) * DX)])
    return {"x": X.copy(), "P": P, "V": V, "M": M, "x_cg": x_cg, "a_y": a_y, "theta_dd": th, "N": n_tot}


def coast_halves(config: str) -> dict[str, dict[str, float]]:
    """Coast at max q (LC2, burnout): mass m, drag D and free deceleration a = D/m + g of the parts ahead of / behind
    the separation joint J6, if each flew alone (why J6 is in tension, review C5.5)."""
    lc = load_case("LC2", config)
    x6 = next(j for j in I.JOINTS if j.name == "J6").x.v
    mu = _mu(I.mass_items(config, burnout=True))
    xc = 0.5 * (X[:-1] + X[1:])
    out = {}
    for name, sel in (("front", xc < x6), ("aft", xc >= x6)):
        m = float(mu[sel].sum())
        D = sum(d for x, d in aero.drag_forces(lc.drag_q) if (x < x6) == (name == "front"))
        out[name] = {"m": m, "D": D, "a": D / m + G0}
    return out


@dataclass(frozen=True)
class AtJoint:
    P: float   # compression +
    V: float
    M: float


def joint_station(j) -> float:
    """Where a joint's load is read: the screw row (the screws carry it), or the joint plane for the sliding fit."""
    return (j.screw_x or j.x).v


def joint_loads(lc: LoadCase) -> dict[str, AtJoint]:
    d = distribution(lc)
    out = {}
    for j in I.JOINTS:
        i = int(round(joint_station(j) / DX))
        out[j.name] = AtJoint(float(d["P"][i]), float(d["V"][i]), float(d["M"][i]))
    return out


@dataclass(frozen=True)
class JointLoad:
    P_comp: float     # max compression over the design configs (≥ 0)
    P_tens: float     # max tension (≥ 0)
    V: float          # max |shear|
    M: float          # max |bending moment|
    worst_M: str      # config giving the max moment


def design_joint_loads(cases=("LC1", "LC2", "LC3")) -> dict[tuple[str, str], JointLoad]:
    """Per load case and joint: the worst value of each quantity over DESIGN_CONFIGS (unfactored)."""
    out = {}
    for lc_name in cases:
        per = {cfg: joint_loads(load_case(lc_name, cfg)) for cfg in I.DESIGN_CONFIGS}
        for j in I.JOINTS:
            vals = {cfg: per[cfg][j.name] for cfg in per}
            worst = max(vals, key=lambda c: abs(vals[c].M))
            out[(lc_name, j.name)] = JointLoad(
                P_comp=max(max(v.P, 0.0) for v in vals.values()),
                P_tens=max(max(-v.P, 0.0) for v in vals.values()),
                V=max(abs(v.V) for v in vals.values()),
                M=max(abs(v.M) for v in vals.values()),
                worst_M=worst,
            )
    return out
