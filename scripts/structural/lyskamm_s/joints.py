"""Joint failure modes and margins of safety.

Margin of safety:  MS = allowable / (SF × load) − 1,  SF = 1.5.   MS ≥ 0 passes; 0–0.25 is tight.

Printed-material allowables:  σ_allow = (mean − n_σ · scatter) × k_print   (inputs.KNOCKDOWN)
  τ_allow = 0.58 σ_allow (von Mises),   bearing_allow = 1.2 σ_allow.
Body parts are printed standing (axis = Z): axial bearing, tear-out shear planes (which run along the axis, across
the layers) and axial tension use the Z (layer-adhesion) values; radial contact pressure in the sliding fit acts in
the layer plane (X-Y values).

Screwed joint (8 radial M2 screws, H1): compression goes through the contact faces, so the screws see only
  F_screw = P_tension / n  +  2 M / (n r)      (bolt circle: the most loaded screw of n on radius r under moment M)
The transverse shear V goes through the sliding-fit contact of the coupler (checked as fit pressure).
"""
from __future__ import annotations

from dataclasses import dataclass

from . import inputs as I
from . import loads as Ld

SF = I.SAFETY_FACTOR.v
ASA = I.MATERIALS["asa_cf"]
KD = {k: v.v for k, v in I.KNOCKDOWN.items()}


@dataclass(frozen=True)
class Check:
    item: str                 # e.g. "J9 mid_fuselage/upper_retainer"
    mode: str                 # failure mode
    lc: str                   # load case giving `load`
    load: float               # unfactored load (N, or the unit of `allowable`)
    allowable: float
    unit: str = "N"
    hyp: tuple[str, ...] = ()
    formula: str = ""         # LaTeX, for the report
    detail: str = ""          # numbers plugged in
    sf: float = SF            # safety factor on the load (1.0 for assembly preloads, which are not flight loads)
    fixed: float = 0.0        # part of `load` that does not scale with the motor (e.g. a preload), envelope only

    @property
    def ms(self) -> float:
        return self.allowable / (self.sf * self.load) - 1 if self.load > 0 else float("inf")


# ---------------------------------------------------------------------------------------------- allowables
def allow(val: I.Value) -> float:
    """Design allowable of a printed-material property: (mean − n_σ·tol) × k_print."""
    return (val.v - KD["n_sigma"] * val.tol) * KD["k_print"]


def asa_z() -> float:
    return allow(ASA.sigma_t_z)


def asa_xy() -> float:
    return allow(ASA.sigma_t_xy)


def tau_z() -> float:
    return KD["shear_ratio"] * asa_z()


def bear_z() -> float:
    return KD["bearing_ratio"] * asa_z()


def bear_xy() -> float:
    return KD["bearing_ratio"] * asa_xy()


# ---------------------------------------------------------------------------------------------- formulas
def screw_force_bending(M: float, n: int, r: float) -> float:
    """Most loaded screw of a bolt circle under moment M: Σ r_i² = n r²/2 → F = M r / (n r²/2) = 2M/(n r)."""
    return 2 * M / (n * r)


def tearout(e: float, d: float, t: float, tau: float) -> float:
    """Shear-out of a hole at edge distance e: two shear planes of length (e − d/2), thickness t."""
    return 2 * (e - d / 2) * t * tau


def fit_pressure(M: float, V: float, D: float, L: float) -> float:
    """Peak contact pressure of a rigid spigot of diameter D, length L in a bore: 6M/(D L²) + V/(D L)."""
    return 6 * M / (D * L * L) + V / (D * L)


def insert_allowables(j: I.Joint) -> dict[str, float]:
    """Insert bearing and tear-out in the coupler wall (per screw)."""
    D = I.GEOMETRY.insert_od.v
    L = min(I.GEOMETRY.insert_len.v, j.insert_depth.v)        # engaged length (J11: 2.0 of 3 mm)
    k = KD["ins31"] if j.hole == "ins31" else 1.0
    return {
        "insert bearing": k * D * L * bear_z(),
        "insert tear-out": k * tearout(j.edge_dist.v, D, L, tau_z()),
    }


def outer_allowables(j: I.Joint) -> dict[str, float]:
    """Outer wall at the Ø2.2 countersunk clearance hole (per screw)."""
    d = I.GEOMETRY.m2_clear_d.v
    t_b = I.GEOMETRY.outer_bearing_t.v                         # straight part only (0.8 mm), conservative
    t_to = t_b + 0.5 * I.GEOMETRY.countersink_depth.v          # tear-out: straight part + half the cone
    return {
        "outer wall bearing": I.GEOMETRY.m2_d.v * t_b * bear_z(),
        "outer wall tear-out": tearout(j.edge_dist.v, d, t_to, tau_z()),
    }


def screw_shear_allowable() -> float:
    m = I.MATERIALS["m2_screw"]
    return KD["screw_shear"] * m.sigma_t_xy.v * I.GEOMETRY.m2_stress_area.v


# ---------------------------------------------------------------------------------------------- checks
_F_SCREW = r"F = \frac{P_t}{n} + \frac{2M}{n r}"


def joint_checks(j: I.Joint, lc: str, jl: Ld.JointLoad) -> list[Check]:
    item = f"{j.name} {j.upper.split()[0]}/{j.lower.split()[0]}"
    out = [Check(item, "contact bearing (compression)", lc, jl.P_comp, j.contact_area.v * bear_z(),
                 hyp=("H1",), formula=r"\sigma = P_c / A_{contact}",
                 detail=f"A = {j.contact_area.v * 1e6:.0f} mm², bearing_z = {bear_z() / 1e6:.1f} MPa")]
    if j.hole == "fit":
        D, L = I.GEOMETRY.body_od.v - 2 * I.GEOMETRY.body_wall.v, j.fit_length.v
        p = fit_pressure(jl.M, jl.V, D, L)
        out.append(Check(item, "sliding-fit contact pressure (bending)", lc, p, bear_xy(), unit="Pa", hyp=("H5",),
                         formula=r"p = \frac{6M}{D L^2} + \frac{V}{D L}", detail=f"D = {D * 1e3:.0f} mm, L = 25 mm"))
        out.append(Check(item, "separation by tension (friction of the fit)", lc, jl.P_tens,
                         I.SEPARATION_FRICTION.v, hyp=("H5",), formula=r"P_t \le F_{friction}",
                         detail="friction assumed (test it)"))
        return out
    n, r = j.n_screws, j.screw_r.v
    F = jl.P_tens / n + screw_force_bending(jl.M, n, r)
    det = f"P_t = {jl.P_tens:.1f} N, M = {jl.M:.3f} N·m, n = {n}, r = {r * 1e3:.0f} mm → F = {F:.1f} N"
    allowables = {"M2 screw shear": screw_shear_allowable(), **outer_allowables(j), **insert_allowables(j)}
    hyps = {"M2 screw shear": ("H1",), "outer wall bearing": ("H1",), "outer wall tear-out": ("H1",),
            "insert bearing": ("H1",), "insert tear-out": ("H1",)}
    for mode, a in allowables.items():
        out.append(Check(item, mode, lc, F, a, hyp=hyps[mode], formula=_F_SCREW, detail=det))
    # transverse shear through the coupler's sliding fit (7.5 mm engagement)
    D, L = I.GEOMETRY.body_od.v - 2 * I.GEOMETRY.body_wall.v, 0.0075
    out.append(Check(item, "coupler fit pressure (shear + bending)", lc, fit_pressure(jl.M, jl.V, D, L), bear_xy(),
                     unit="Pa", hyp=("H1",), formula=r"p = \frac{6M}{D L^2} + \frac{V}{D L}",
                     detail="L = 7.5 mm coupling; screws not counted (conservative)"))
    return out


def all_joint_checks(cases=("LC1", "LC2", "LC3")) -> list[Check]:
    w = Ld.design_joint_loads(cases)
    return [c for lc in cases for j in I.JOINTS for c in joint_checks(j, lc, w[(lc, j.name)])]


def worst_per_mode(checks: list[Check]) -> list[Check]:
    """Keep, for each (item, mode), the load case with the smallest MS."""
    best: dict[tuple[str, str], Check] = {}
    for c in checks:
        k = (c.item, c.mode)
        if k not in best or c.ms < best[k].ms:
            best[k] = c
    return sorted(best.values(), key=lambda c: c.ms)
