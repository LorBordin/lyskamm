"""Recovery: parachute opening shock (LC5) through the shock-cord anchors and the joints.

Opening force (Knacke):   F = ½ ρ v² · Cd · S · Ck,   S = π/4 (D² − D_spill²)
  v = speed at line stretch / inflation, Cd ≈ 0.8 (flat canopy), Ck ≈ 1.8 opening-shock factor (infinite-mass case:
  the rocket does not slow down during inflation — an upper bound for a light rocket), ρ = 1.225 (sea level).

Load path (H7): the rocket opens in two at J6; the cord ties both halves to the canopy.
  - Upper half (nose … lower_closure_v2): eye screw in a heat-set insert in lower_closure_v2, pulled aft.
  - Lower half (parachute seat … rear_transition): eye screw through low_chute_ret with a nut, pulled forward.
  Each anchor is checked for the **full** F (the canopy may snatch on one half while the other cord is slack).
  Rigid-body d'Alembert: the half accelerates at a = F / m_half; a joint between the anchor and the far end of the
  half carries the inertia of the mass beyond it, T = F · m_beyond / m_half (tension); joints on the other side of
  the anchor are pushed (compression). Gravity and drag are neglected (small against F).
  E-bay (J2-J5): the screws are checked as if they carried the tension alone (conservative). In parallel, the 2
  preloaded aluminium bars per bay tie the closures together: they carry the tension first (the shell contacts only
  unload), so the bar path is checked too — per bar T/2 on the M3 head bearing on the printed closure.
  Rods carry no tension: they are captured between closed end holes, compression only → the M2 screws take it all.
  Motor (burnt case) lags inside the lower half: m_motor · a pushes it aft onto the G10 aft retainer (2 × M2).
Washers (Lorenzo 2026-11-21): Ø9 under the eye nut, Ø7 under the bar-screw heads.
Masses: propellant burnt; parachute and piston leave with the canopy (not part of either half).
Speed limit of a check: F ∝ v² → v_lim = v · sqrt(allowable / (SF · load)) (where MS = 0).
"""
from __future__ import annotations

import math

from . import inputs as I
from . import joints as Jt
from . import loads as Ld
from .joints import Check

R = {k: v.v for k, v in I.RECOVERY.items()}
X_SEP = next(j for j in I.JOINTS if j.name == "J6").x.v        # 352.5 mm: the separation plane
X_EYE_UPPER = 0.3775                                            # bottom face of lower_closure_v2
X_EYE_LOWER = 0.595                                             # forward face of low_chute_ret's plate
_LEAVE = ("parachute", "piston")


def opening_force(v: float, ck: float = R["ck"], cd: float = R["cd"], d: float = R["d"],
                  d_spill: float = R["d_spill"], rho: float = R["rho"]) -> float:
    S = math.pi / 4 * (d * d - d_spill * d_spill)
    return 0.5 * rho * v * v * cd * S * ck


def mass_ratio(m: float, cd: float = R["cd"], d: float = R["d"], d_spill: float = R["d_spill"],
               rho: float = R["rho"]) -> float:
    """Knacke's canopy-to-payload mass ratio R_m = ρ (C_D S)^1.5 / m: ≪ 1 infinite-mass regime (C_k ≈ 1.5-2),
    ≳ 1 finite-mass regime (C_k < 1)."""
    S = math.pi / 4 * (d * d - d_spill * d_spill)
    return rho * (cd * S) ** 1.5 / m


def halves(config: str) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]]]:
    """(x_start, x_end, mass) items of the upper and lower half after separation (motor at burnout)."""
    c = I.CONFIGS[config]
    up, low = [], []
    for it in I.mass_items(config):
        if it.name in _LEAVE:
            continue
        m = it.mass.v - (c.prop_mass.v if it.name.startswith("motor") else 0.0)
        row = (it.x_start.v, it.x_start.v + it.length.v, m)
        (up if it.x_start.v < X_SEP else low).append(row)
    return up, low


def _mass_fwd(items, x: float) -> float:
    """Mass forward of station x (items spread uniformly over their extent)."""
    tot = 0.0
    for x0, x1, m in items:
        if x1 <= x:
            tot += m
        elif x0 < x:
            tot += m * (x - x0) / (x1 - x0)
    return tot


def joint_axial(config: str, F: float) -> dict[str, tuple[float, float]]:
    """Per joint (except J6): (compression, tension) from an anchor force F on its half."""
    up, low = halves(config)
    m_up, m_low = sum(m for *_, m in up), sum(m for *_, m in low)
    out = {}
    for j in I.JOINTS:
        if j.hole == "fit":
            continue
        x = Ld.joint_station(j)
        if x < X_SEP:      # upper half, anchor aft: everything forward of the joint hangs from it
            out[j.name] = (0.0, F * _mass_fwd(up, x) / m_up)
        else:              # lower half, anchor at X_EYE_LOWER pulled forward
            fwd = _mass_fwd(low, x)
            out[j.name] = (F * fwd / m_low, 0.0) if x < X_EYE_LOWER else (0.0, F * (m_low - fwd) / m_low)
    return out


def speed_limit(c: Check, v_ref: float) -> float:
    """Opening speed at which this check reaches MS = 0 (load ∝ v²)."""
    return v_ref * math.sqrt(c.allowable / (c.sf * c.load))


def _anchor_checks(F: float, v: float) -> list[Check]:
    g = I.GEOMETRY
    det = f"F = {F:.0f} N (v = {v:.0f} m/s, Cd {R['cd']}, Ck {R['ck']}, S = π/4(1² − 0.065²) m²)"
    m3 = I.MATERIALS["m2_screw"]                   # same A2-70 assumption for the M3 eye screws
    dw = I.WASHERS["eye_nut"].v
    nut_area = math.pi / 4 * (dw ** 2 - I.M3_CLEAR_D.v ** 2)                # Ø9 washer under the nut
    t = I.LOW_CHUTE_RET_PLATE_T.v
    sk = I.PLATE_SKINS.v
    t_eff = 2 * sk + (t - 2 * sk) * I.PRINT["infill"].v
    punch_perim = math.pi * dw
    hyp = ("H7",)
    return [
        Check("upper eye screw (lower_closure_v2)", "M3 insert pull-out (glue not counted)", "LC5", F,
              I.INSERT_PULLOUT["m3_eye_lower_closure"].v, hyp=hyp, formula=r"F \le F_{pull-out}",
              detail=det + "; pull-out 500 N assumed → test"),
        Check("eye screws (M3)", "thread tension", "LC5", F / g.m3_stress_area.v, m3.sigma_t_xy.v, unit="Pa",
              hyp=hyp, formula=r"\sigma = F / A_s", detail=det + "; A_s = 5.03 mm², A2-70 yield 450 MPa assumed"),
        Check("lower eye screw (low_chute_ret)", "nut washer bearing on the printed plate", "LC5",
              F / nut_area, Jt.bear_z(), unit="Pa", hyp=hyp, formula=r"p = F / (\tfrac{\pi}{4}(d_w^2 - d_h^2))",
              detail=det + f"; Ø9 washer on Ø3.5 hole → {nut_area * 1e6:.1f} mm²"),
        Check("lower eye screw (low_chute_ret)", "nut punching through the plate", "LC5", F,
              Jt.tau_z() * punch_perim * t_eff, hyp=hyp, formula=r"F \le \tau\, \pi d_w\, t_{eff}",
              detail=det + f"; plate {t * 1e3:.1f} mm, skins 2 × {sk * 1e3:.1f} + 15 % core → t_eff = "
                           f"{t_eff * 1e3:.2f} mm"),
    ]


def recovery_checks(v: float = R["v_open"]) -> list[Check]:
    F = opening_force(v)
    out = _anchor_checks(F, v)
    # joints: worst tension / compression over the design configs
    worst: dict[str, tuple[float, float]] = {}
    for cfg in I.DESIGN_CONFIGS:
        for name, (Pc, Pt) in joint_axial(cfg, F).items():
            a, b = worst.get(name, (0.0, 0.0))
            worst[name] = (max(a, Pc), max(b, Pt))
    for j in I.JOINTS:
        if j.name not in worst:
            continue
        Pc, Pt = worst[j.name]
        jl = Ld.JointLoad(P_comp=Pc, P_tens=Pt, V=0.0, M=0.0, worst_M="")
        out += [c for c in Jt.joint_checks(j, "LC5", jl) if c.load > 0]
    # e-bay bar path: J5 tension (largest in the upper half) shared by the 2 bars of the lower bay
    from .rods import preload_limits
    T5 = worst["J5"][1]
    out.append(Check("e-bay bars as tension path (lower bay)", "M3 head + Ø7 washer pulling through lower_closure",
                     "LC5", T5 / 2, preload_limits()["lower_closure_head"], hyp=("H7", "H8"),
                     formula=r"T/2 \le A \sigma_{bear}",
                     detail=f"T(J5) = {T5:.0f} N on 2 bars; washer side of the lower_closure floor (3-wall annulus, "
                            f"closure pulled aft: the bar-end contact unloads)"))
    # motor on the aft retainer
    m_mot, a = 0.0, 0.0
    for cfg in I.CONFIGS:          # include the F35 (lightest lower half → highest a)
        _, low = halves(cfg)
        c = I.CONFIGS[cfg]
        mm_ = c.motor_mass.v - c.prop_mass.v
        F_m = F * mm_ / sum(m for *_, m in low)
        if F_m > m_mot * a or not a:
            m_mot, a, worst_cfg = mm_, F / sum(m for *_, m in low), cfg
    out.append(Check("G10 aft motor retainer", "2 × M2 holding the burnt motor case", "LC5", m_mot * a,
                     I.AFT_RETAINER_SCREWS.v * I.INSERT_PULLOUT["m2"].v, hyp=("H7",), formula=r"F = m_{motor} F / m_{half}",
                     detail=f"{worst_cfg}: case {m_mot * 1e3:.0f} g, a = {a / 9.80665:.0f} g; each M2 at the 150 N "
                            f"insert pull-out (orientation unknown)"))
    return out


def speed_limits(v: float = R["v_open"]) -> list[tuple[str, float, str]]:
    """Per item (joint, anchor, retainer): the opening speed at which its weakest mode reaches MS = 0, ascending."""
    best: dict[str, tuple[float, str]] = {}
    for c in recovery_checks(v):
        vl = speed_limit(c, v)
        if c.item not in best or vl < best[c.item][0]:
            best[c.item] = (vl, c.mode)
    return sorted(((k, *val) for k, val in best.items()), key=lambda r: r[1])
