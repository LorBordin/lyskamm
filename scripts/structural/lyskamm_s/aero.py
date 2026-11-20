"""Aerodynamic normal force along the rocket (Barrowman + body lift), in the CAD frame.

Normal force of a component at angle of attack α (rad):   N_i = q · A_ref · CN_i(α)
  linear part (Barrowman):   CN_i = CNα_i · α         nose, fin sets, boat-tail
  body lift (Galejs, as in OpenRocket):   CN_body = K · (A_plan / A_ref) · sin²α,  K = 1.1
q = ½ ρ v² is the dynamic pressure, A_ref = π (Ø60/2)² the reference area.

Fin planforms are the design values of lyskamm.ork (the CAD fins are enlarged on purpose); their root chord is
centred on the CAD fin root. Positions x are metres from the nose tip, CAD frame (868 mm stack).
"""
from __future__ import annotations

import math

D = 0.060                      # body diameter (m)
R = D / 2
REF_AREA = math.pi * R ** 2
K_BODY = 1.1                   # body-lift coefficient (Galejs), as in OpenRocket

# nose: power series r ∝ x^n, n = 0.4, outer length 120 mm (parameters nose_len; CAD frame)
NOSE_L, NOSE_N = 0.120, 0.4
# fin sets (4 fins each): root chord, tip chord, sweep (root LE → tip LE), span, root LE x (CAD)
FINS = {
    "upper_fins": dict(cr=0.090, ct=0.040, sweep=0.050, span=0.050, x_le=0.6098, n=4),  # CAD root 607.1-702.5
    "lower_fins": dict(cr=0.060, ct=0.030, sweep=0.020, span=0.050, x_le=0.75975, n=4),  # CAD root 758.0-821.5
}
# boat-tail (rear_transition): fore Ø60 at x823, aft Ø40 at x868
BT_X0, BT_L, BT_D1, BT_D2 = 0.823, 0.045, 0.060, 0.040
BODY_X0, BODY_X1 = NOSE_L, BT_X0          # cylindrical body between nose and boat-tail


def dynamic_pressure(rho: float, v: float) -> float:
    """q = ½ ρ v² (Pa)."""
    return 0.5 * rho * v * v


def isa(alt_m: float) -> tuple[float, float, float]:
    """ISA troposphere: density (kg/m³), temperature (K), speed of sound (m/s)."""
    T = 288.15 - 0.0065 * alt_m
    p = 101325.0 * (T / 288.15) ** 5.25588
    return p / (287.05 * T), T, math.sqrt(1.4 * 287.05 * T)


def fin_cna(cr, ct, sweep, span, n=4) -> float:
    """Barrowman fin-set CNα with body interference K_fb = 1 + R/(s+R)."""
    xt = sweep + ct / 2 - cr / 2                      # axial offset of the mid-chord line
    lm = math.hypot(span, xt)                         # mid-chord line length
    cna = 4 * n * (span / D) ** 2 / (1 + math.sqrt(1 + (2 * lm / (cr + ct)) ** 2))
    return (1 + R / (span + R)) * cna


def fin_cp(cr, ct, sweep, x_le) -> float:
    """Barrowman fin CP: x_LE + sweep/3·(cr+2ct)/(cr+ct) + [cr+ct − cr·ct/(cr+ct)]/6."""
    return x_le + sweep / 3 * (cr + 2 * ct) / (cr + ct) + (cr + ct - cr * ct / (cr + ct)) / 6


def components_cna() -> list[tuple[str, float, float]]:
    """(name, x_cp, CNα per rad) for the Barrowman (linear) components."""
    out = [("nose", NOSE_L * 2 * NOSE_N / (2 * NOSE_N + 1), 2.0)]   # power law: x_cp = L·2n/(2n+1)
    for name, f in FINS.items():
        out.append((name, fin_cp(f["cr"], f["ct"], f["sweep"], f["x_le"]),
                    fin_cna(f["cr"], f["ct"], f["sweep"], f["span"], f["n"])))
    r = BT_D1 / BT_D2
    bt_cp = BT_X0 + BT_L / 3 * (1 + (1 - r) / (1 - r * r))           # conical transition
    out.append(("boattail", bt_cp, 2 * ((BT_D2 / D) ** 2 - (BT_D1 / D) ** 2)))
    return out


def cp_location() -> float:
    """Low-α CP of the whole rocket (m from the tip)."""
    c = components_cna()
    return sum(x * k for _, x, k in c) / sum(k for _, _, k in c)


def body_lift_cn(alpha: float, dx: float = 0.005) -> list[tuple[float, float]]:
    """Body lift K·(A_plan/A_ref)·sin²α, split in dx strips: [(x, CN)]. Nose + body tube + boat-tail."""
    s2 = math.sin(alpha) ** 2
    out = []
    x = 0.0
    while x < BT_X0 + BT_L - 1e-12:
        x1 = min(x + dx, BT_X0 + BT_L)
        xm = 0.5 * (x + x1)
        if xm < NOSE_L:
            d = D * (xm / NOSE_L) ** NOSE_N
        elif xm < BT_X0:
            d = D
        else:
            d = BT_D1 + (BT_D2 - BT_D1) * (xm - BT_X0) / BT_L
        out.append((xm, K_BODY * d * (x1 - x) / REF_AREA * s2))
        x = x1
    return out


def normal_forces(q: float, alpha: float) -> list[tuple[float, float]]:
    """Normal forces (x, N) at angle of attack alpha (rad) and dynamic pressure q (Pa)."""
    f = [(x, q * REF_AREA * cna * alpha) for _, x, cna in components_cna()]
    f += [(x, q * REF_AREA * cn) for x, cn in body_lift_cn(alpha)]
    return f


# Drag breakdown from OpenRocket (scripts/openrocket/Aero.java, Mach 0.39, α = 0): component CD and the CAD x where
# that drag is applied (centre of the component; base drag of the boat-tail at its aft end). The rocket-level
# remainder (CD_TOTAL − Σ components: thickness/interference corrections) is spread in proportion to the components.
CD_TOTAL = 0.4612
DRAG_CD = [  # (component, x CAD (m), CD)
    ("nose cone", 0.070, 0.0371), ("nose base ring", 0.125, 0.0016), ("upper closure ring", 0.130, 0.0016),
    ("e-bay upper", 0.185, 0.0328), ("mid closure ring", 0.240, 0.0016), ("e-bay lower", 0.295, 0.0328),
    ("lower closure ring", 0.350, 0.0016), ("parachute bay", 0.474, 0.0760), ("lower chute ret ring", 0.5975, 0.0016),
    ("mid fuselage", 0.6525, 0.0329), ("upper fins", 0.6486, 0.0135), ("upper motor ret ring", 0.7075, 0.0016),
    ("lower fuselage", 0.7665, 0.0353), ("lower fins", 0.7803, 0.0116),
    ("rear transition (press+fric)", 0.845, 0.1043 - 0.0621), ("rear transition (base)", 0.868, 0.0621),
]


def drag_forces(q: float) -> list[tuple[float, float]]:
    """Axial drag forces (x, D) in N, pointing aft, total = q·A_ref·CD_TOTAL."""
    s = sum(cd for _, _, cd in DRAG_CD)
    return [(x, q * REF_AREA * cd * CD_TOTAL / s) for _, x, cd in DRAG_CD]
