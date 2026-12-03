"""All inputs of the structural analysis, each with its source and confidence.

Internal units are SI: m, kg, N, Pa, s. x = distance from the nose tip (m), positive toward the tail.
Helpers mm(), g(), MPa() convert the values as they are usually written.

Confidence levels:
  measured   - weighed / measured by Lorenzo
  CAD        - read from the CAD model (docs/projects/S_structural/load_path.md, lyskamm_s/data/)
  datasheet  - manufacturer data sheet (mean value; the tolerance is kept in Value.tol)
  literature - typical value from published tests or handbooks
  simulation - OpenRocket run (docs/analysis/flight_loads.md)
  assumed    - engineering assumption, stated in the report; replace by a test when it matters
  test       - Lorenzo's physical tests (approach C)
  derived    - computed from other inputs
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

DATA = Path(__file__).parent / "data"


@dataclass(frozen=True)
class Value:
    v: float                 # value in SI units
    unit: str                # SI unit of v
    source: str
    confidence: str
    tol: float = 0.0         # ± tolerance in the same unit (data-sheet scatter), 0 if unknown
    note: str = ""


def mm(x, source, confidence="CAD", **kw):
    return Value(x / 1000.0, "m", source, confidence, tol=kw.pop("tol", 0.0) / 1000.0, **kw)


def mm2(x, source, confidence="CAD", **kw):
    return Value(x * 1e-6, "m2", source, confidence, **kw)


def g(x, source, confidence="measured", **kw):
    return Value(x / 1000.0, "kg", source, confidence, **kw)


def MPa(x, source, confidence="datasheet", tol=0.0, **kw):
    return Value(x * 1e6, "Pa", source, confidence, tol=tol * 1e6, **kw)


def N(x, source, confidence="assumed", **kw):
    return Value(float(x), "N", source, confidence, **kw)


def num(x, source, confidence="assumed", unit="-", **kw):
    return Value(float(x), unit, source, confidence, **kw)


# --------------------------------------------------------------------------------------------------
# Geometry shared by many checks
# --------------------------------------------------------------------------------------------------
_P = "parameters.FCStd / docs/proposal/parameters.md"
_LP = "docs/projects/S_structural/load_path.md (CAD survey)"
GEOMETRY = SimpleNamespace(
    body_od=mm(60, _P),
    body_wall=mm(2, _P),
    ref_area=Value(3.14159265 * 0.030 ** 2, "m2", "π·(Ø60/2)², OpenRocket reference area", "derived"),
    length=mm(868, "assembly lyskamm_asm (CAD, nose tip to rear_transition end)"),
    rod_r=mm(23.4279, _P),
    rod_od=mm(5, _P), rod_id=mm(3, _P),                      # carbon tubes and aluminium bars, both 5/3
    m2_d=mm(2.0, "ISO M2 nominal", "literature"),
    m2_stress_area=mm2(2.07, "ISO 898-1 stress area M2", "literature"),
    m2_clear_d=mm(2.2, _P),
    countersink_depth=mm(1.2, _P + "; CAD: straight hole r 28.0-28.8"),
    outer_bearing_t=mm(0.8, _LP + ": straight part of the Ø2.2 hole in the 2 mm wall"),
    insert_od=mm(3.2, "M2 heat-set insert (hardware list, docs/inventory/masses.md)", "literature"),
    insert_len=mm(2.5, "Lorenzo 2026-11-24: M2 inserts are 2.5, 3 or 4 mm long, not recorded per part → shortest (2.5 mm) assumed everywhere (review C2.2)", "assumed"),
    m3_stress_area=mm2(5.03, "ISO 898-1 stress area M3", "literature"),
    eye_wire_d=mm(3.0, "Lorenzo 2026-11-20 (answer C)", "measured"),
    eye_inner_d=mm(7.3, "Lorenzo 2026-11-20 (answer C)", "measured"),
    eye_engagement_lower_closure=mm(20, "Lorenzo 2026-11-20 (answer C)", "measured"),
    eye_engagement_low_chute_ret=mm(15, "Lorenzo 2026-11-20 (answer C)", "measured"),
    sep_fit_length=mm(25, "Lorenzo (answer A) + CAD x352.5-377.5"),
    bulkhead_t=mm(5, _LP + ": upper_retainer bulkhead x705-710"),
    bulkhead_support_r=mm(25.0, _LP + ": bulkhead face r < 24.95, rim on mid_fuselage", "CAD"),
    motor_case_od=mm(35, "Lorenzo 2026-11-20 (answer F)", "measured"),
    motor_case_id=mm(31, "Lorenzo 2026-11-20 (answer F)", "measured"),
)

# --------------------------------------------------------------------------------------------------
# Print settings and knock-downs
# --------------------------------------------------------------------------------------------------
_MASSES = "docs/inventory/masses.md (Lorenzo-confirmed print settings)"
PRINT = {
    "line_w": mm(0.42, "Bambu Studio default line width, 0.4 mm nozzle", "assumed"),
    "walls_asa": num(2, _MASSES + ": 2 walls in most ASA-CF parts", "measured"),
    "walls_fin": num(6, _MASSES + ": fins 6 walls", "measured"),
    "infill": num(0.15, _MASSES + ": 15 % infill", "measured"),
}

# Print orientation (Lorenzo, 2026-11-20): body parts (tubes, rings, closures) printed standing, rocket axis
# vertical -> axial stress and bending stress act ACROSS the layers (Z values). Fins printed standing up; assumed
# on the root edge (span vertical) -> root bending acts across the layers (Z values, conservative).
ORIENTATION = {"body": "z_along_axis", "fins": "z_along_span"}

KNOCKDOWN = {
    # Data-sheet specimens are 100 % infill (ASA-CF08 dried 90 °C 6 h, not annealed; PETG-CF annealed 65 °C 8 h).
    # Lorenzo's parts are not annealed and use his own settings: strengths and moduli are multiplied by this factor.
    "k_print": num(0.8, "assumption: no annealing, real settings vs data-sheet specimens"),
    # Allowable = (mean - n_sigma * tol) * k_print: the data-sheet ± is treated as one standard deviation.
    "n_sigma": num(2, "assumption: mean - 2 x data-sheet scatter"),
    # Shear strength of printed plastic from its tensile strength (von Mises: τ = σ/√3 ≈ 0.58 σ).
    "shear_ratio": num(0.58, "von Mises τ = σ/√3", "literature"),
    # Bearing strength (hole loaded by a pin) relative to tensile strength, unreinforced plastics.
    "bearing_ratio": num(1.2, "assumption (plastics: bearing ≈ compressive ≈ 1.0-1.5 × tensile)"),
    # v1 Ø3.1 insert holes (should be Ø2.6): the knurls of a Ø3.2 insert barely bite -> reduced insert allowables.
    "ins31": num(0.6, "assumption: oversized Ø3.1 insert hole (v1 mistake); replace by test T2"),
    # screw shear strength relative to yield
    "screw_shear": num(0.6, "τ ≈ 0.6 × yield (ductile metals)", "literature"),
}

# E-bay bar M3 screws. The bars bottom in the closure pockets (Lorenzo 2026-11-25): the screw preload squeezes the
# closure floor between the washer and the bar end, and the half-shells by S ≤ F (slightly longer than the gap).
# The floor under the bar end limits the preload (≈ 210 N, review C6.7) → assembly rule "snug".
BAR_PRELOAD = N(150, "assembly rule (review C6.7/C6.8, Lorenzo 2026-11-25): snug, ≈ 0.09 N·m (F ≈ T/(0.2 d)); "
                     "real preload unknown")
BAR_PRELOAD_FIRM = N(500, "sensitivity: M3 hand-tightened 'firmly' (≈ 0.3 N·m → F ≈ T/(0.2 d) ≈ 500 N), v1 assumption")
# Bar line through mid_closure (Lorenzo 2026-11-24): M3 stainless threaded rods joined by an aluminium hex standoff.
THREADED_ROD = {
    "length": mm(25, "Lorenzo 2026-11-24: stainless M3 threaded rod, 25 mm", "measured"),
    "engagement_bar": mm(12.5, "Lorenzo 2026-11-24: screwed ≈ 12.5 mm into each aluminium bar", "measured"),
}
STANDOFF = {
    "length": mm(5, "Lorenzo 2026-11-24: aluminium hex standoff M3, 5 mm", "measured"),
    "engagement": mm(2.5, "derived: 5 mm standoff shared by the two rods → 2.5 mm each", "derived"),
}
LOWER_CLOSURE_WALLS = num(3, "components/e-bay/lower_closure.3mf (3 walls) + Lorenzo 2026-11-25: under the bar-screw "
                               "washer only 3 top layers and the solid perimeters around the Ø3.5 hole", "measured")
EBAY_SHELL_CONTACT = mm2(151.5, "CAD (load_path.md): end face of one e-bay half-shell on its closure")
# Washers (Lorenzo 2026-11-21: "I can insert washers under every piece", some parts redesigned) → design baseline.
WASHERS = {
    "bar_screw": mm(7.0, "Lorenzo 2026-11-21: washers everywhere; DIN 125 M3 (Ø7 × 0.5) under the bar-screw heads",
                    "assumed"),
    "eye_nut": mm(9.0, "Lorenzo 2026-11-21: washers everywhere; DIN 9021 M3 (Ø9 × 0.8) under the eye-screw nut",
                  "assumed"),
}
M3_HEAD_BEARING_AREA_NO_WASHER = mm2(3.14159 / 4 * (5.5 ** 2 - 3.5 ** 2),
                                     "M3 socket head Ø5.5 on Ø3.5 clearance (as built, no washer)", "derived")
M3_HEAD_BEARING_AREA = mm2(3.14159 / 4 * (7.0 ** 2 - 3.5 ** 2),
                           "Ø7 washer on Ø3.5 clearance (washer assumed stiff enough to bear over its whole face)",
                           "derived")
# Thin walls: local buckling of a thin cylinder σ_cr = 0.6 E t / R × knock-down (imperfections, NASA SP-8007 style)
BUCKLING_KNOCKDOWN = num(0.3, "assumption (thin printed cylinders, imperfect): 0.3 on the classical value",
                         "literature")
FIN_SECTION_SHELL_T = mm(1.0, "CLAUDE.md: fin sections have a 1 mm outer shell (Ø58 inner)")
# How the body walls are printed (Lorenzo 2026-11-25, slicer): parachute seat and e-bay half-shells fully solid
# (5 perimeters, no infill); mid_fuselage / lower_fuselage_v1 solid ≈ 20 mm at each end, 2 walls in the middle.
WALL_ZONES = {
    "body_perimeters": num(5, "Lorenzo 2026-11-25 (slicer): fuselage walls 5 perimeters, no infill", "measured"),
    "fuselage_solid_end_len": mm(20, "Lorenzo 2026-11-25 (slicer): mid/lower fuselage ends solid over ≈ 20 mm",
                                 "measured"),
    "fuselage_mid_walls": num(2, "Lorenzo 2026-11-25 (slicer): mid/lower fuselage middle zone 2 walls", "measured"),
}
BULKHEAD_HOLE_R = mm(7.5, "CAD upper_retainer.step (checked 2026-11-25): bulkhead z 0-5 is an annulus r 7.5 → rim")
MOTOR_TUBE_T = mm(0.9, _P + ": motor tube Ø37/35.2")
BULKHEAD_SKINS = {"top": mm(0.6, _MASSES + ": upper_retainer 3 top layers × 0.2", "measured"),
                  "bottom": mm(0.6, _MASSES + ": 3 bottom layers × 0.2", "measured")}

# Holding force of the 25 mm separation fit (friction only) — unknown.
SEPARATION_FRICTION = N(5, "assumption; simple test: hang weights from the aft half until the fit slides")


def effective_thickness(t: float, n_walls: float, line_w: float, infill: float) -> float:
    """Load-carrying thickness of a printed wall of total thickness t (m).

    The perimeters (n_walls on each face) are solid; the core between them is filled at `infill`.
    """
    solid = min(t, 2 * n_walls * line_w)
    return solid + (t - solid) * infill


# --------------------------------------------------------------------------------------------------
# Materials (data-sheet means, ± in Value.tol)
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Material:
    name: str
    E_xy: Value          # Young's modulus in the layer plane
    E_z: Value           # Young's modulus across layers
    sigma_t_xy: Value    # tensile strength in the layer plane
    sigma_t_z: Value     # tensile strength across layers (layer adhesion)
    sigma_b_xy: Value    # bending strength
    sigma_b_z: Value
    nu: Value            # Poisson's ratio
    density: Value
    G: Value | None = None   # shear modulus (fins: flutter); None = E/(2(1+ν))


_ASA = ("Fiberon ASA-CF08 Technical Data Sheet V1.0 (Polymaker), www.fiberon3d.com, local copy "
        "docs/references/Fiberon_ASA_CF_Technical_Data_Sheet.pdf (2026-12-03; ISO 527 / ISO 178, 100 % infill, "
        "dried 90 °C 6 h, not annealed)")
# Until 2026-12-03 the parts were planned in Bambu ASA-CF (out of production). Its TDS V1.0 values, for
# traceability: E_xy 4200±270, E_z 2290±260, σ_t_xy 34±3, σ_t_z 30±4, σ_b_xy 72±5, σ_b_z 33±3 MPa, 1020 kg/m3.
# Fiberon ASA-CF08 (8 % CF) also lists: elongation 1.8 % (XY) / 2.7 % (Z), Tg 106.6 °C, HDT 97.3 °C @ 1.8 MPa
# (103.0 °C @ 0.45 MPa), surface resistivity > 1e12 Ω (insulating).
_PETG = ("Bambu PETG-CF Technical Data Sheet V3.0, https://store.bblcdn.com/626e4f424bf345ae965ad0ddfcaf2459.pdf "
         "(accessed 2026-11-24; ISO 527 / ISO 178, 100 % infill, annealed + dried 65 °C 8 h)")
_CF = "typical pultruded carbon tube (UD, ~60 % fibre); supplier unknown"
_AL = ("Ø5 tube with M3 threaded ends, AliExpress, 'anodized aluminium, RoHS', alloy not stated (Lorenzo "
       "2026-11-25) → lower bound of common tube alloys (6063-T5 class)")
MATERIALS = {
    "asa_cf": Material(
        "ASA-CF08 (Fiberon)",
        E_xy=MPa(3611.7, _ASA, tol=181.1), E_z=MPa(1903.8, _ASA, tol=71.0),
        sigma_t_xy=MPa(43.5, _ASA, tol=0.7), sigma_t_z=MPa(25.0, _ASA, tol=0.4),
        sigma_b_xy=MPa(69.1, _ASA, tol=1.62), sigma_b_z=MPa(46.5, _ASA, tol=0.8),
        nu=num(0.35, "typical for amorphous thermoplastics", "literature"),
        density=Value(1090.0, "kg/m3", _ASA, "datasheet"),
    ),
    "petg_cf": Material(
        "PETG-CF (Bambu)",
        E_xy=MPa(2460, _PETG, tol=230), E_z=MPa(1340, _PETG, tol=150),
        sigma_t_xy=MPa(35, _PETG, tol=5), sigma_t_z=MPa(29, _PETG, tol=4),
        sigma_b_xy=MPa(70, _PETG, tol=5), sigma_b_z=MPa(48, _PETG, tol=4),
        nu=num(0.38, "typical for PETG", "literature"),
        density=Value(1250.0, "kg/m3", _PETG, "datasheet"),
        G=MPa(1340 * 0.8 / (2 * 1.38), "derived E_z × k_print / (2(1+ν)): fins printed standing, so torsion shears "
              "across the layers; to be replaced by test T4", "derived",
              note="E_xy-based value would be 2460/(2·1.38) = 891 MPa (shown as sensitivity)"),
    ),
    "carbon_tube": Material(
        "Carbon tube Ø5/3 (pultruded)",
        E_xy=MPa(115000, _CF, "literature"), E_z=MPa(115000, _CF, "literature"),
        sigma_t_xy=MPa(1000, _CF + " (conservative vs 1500-2000 typical)", "literature"),
        sigma_t_z=MPa(1000, _CF, "literature"),
        sigma_b_xy=MPa(1000, _CF, "literature"), sigma_b_z=MPa(1000, _CF, "literature"),
        nu=num(0.3, _CF, "literature"), density=Value(1500.0, "kg/m3", _CF, "literature"),
    ),
    "aluminium": Material(
        "Aluminium bar Ø5, M3 threaded",
        E_xy=MPa(68900, _AL, "literature"), E_z=MPa(68900, _AL, "literature"),
        sigma_t_xy=MPa(110, _AL + " (yield Rp0.2)", "assumed"), sigma_t_z=MPa(110, _AL, "assumed"),
        sigma_b_xy=MPa(110, _AL, "assumed"), sigma_b_z=MPa(110, _AL, "assumed"),
        nu=num(0.33, _AL, "literature"), density=Value(2700.0, "kg/m3", _AL, "literature"),
    ),
    "m2_screw": Material(
        "M2 screw, stainless A2-70 (assumed)",
        E_xy=MPa(193000, "AISI 304", "literature"), E_z=MPa(193000, "AISI 304", "literature"),
        sigma_t_xy=MPa(450, "ISO 3506-1 A2-70 yield Rp0.2", "assumed"),
        sigma_t_z=MPa(450, "ISO 3506-1 A2-70 yield Rp0.2", "assumed"),
        sigma_b_xy=MPa(450, "ISO 3506-1", "assumed"), sigma_b_z=MPa(450, "ISO 3506-1", "assumed"),
        nu=num(0.29, "AISI 304", "literature"), density=Value(7900.0, "kg/m3", "AISI 304", "literature"),
    ),
}

# Fin root section (CAD survey: tab r 18/19 → 30 mm, root airfoil at the body surface r = 30 mm)
FIN_ROOT = {
    "upper_fins": dict(tab_depth=mm(12.0, _LP + " (fin tab r 18 → 30 mm)"), tab_chord=mm(80.0, _LP + " (at r 18.3)")),
    "lower_fins": dict(tab_depth=mm(11.0, _LP + " (fin tab r 19 → 30 mm)"), tab_chord=mm(60.0, _LP + " (at r 19.3)")),
}
FIN_T = mm(3.0, "lyskamm.ork fin thickness = CAD max thickness")
# Torsion of the NACA 00xx fins vs a flat plate of the same max thickness: J = ⅓∫t³dx = FIN_J_RATIO · c t³/3.
FIN_J_RATIO = num(0.472, "CAD upper_fin.FCStd (Rocket WB airfoil, NACA 00xx, max t at 30 %): ∫t³dx / (c t³) on "
                         "sections z 0-49 mm (checked 2026-11-25, review C7.2)", "CAD")
# FEM: stresses averaged over a sphere of one extrusion line (critical-distance idea; a judgement, review C9.4)
FEM_AVG_R = mm(0.4, "assumption: one 0.4 mm extrusion line (run_fem.py R_AVG)", "assumed")
AIRFOIL_I_COEF = num(0.036, "I ≈ 0.036 c t³ for a thin symmetric airfoil (NACA 00xx); rectangle would be 0.083",
                     "literature")

# Pull-out (axial) strength of heat-set inserts in the printed part — no data for ASA-CF at 15 % infill.
INSERT_PULLOUT = {
    "m2": N(150, "assumption from published M2/M3 insert tests in PLA/PETG (several hundred N at 100 % "
                 "walls), reduced for ASA-CF, 2 walls, 15 % infill; replace by test T2"),
    "m3_eye_lower_closure": N(500, "assumption: M3 heat-set insert, ≈20 mm engagement (glue not counted); "
                                   "replace by a pull test"),
}

# Recovery (LC5): parachute opening shock, F = ½ ρ v² Cd S Ck
_REC = "design.md LC5 / docs/analysis/flight_loads.md (opening-load table)"
RECOVERY = {
    "v_open": Value(30.0, "m/s", "placeholder (design.md): late deployment, ≈3 s / ≈45 m below apogee "
                    "(Sim.java chute-delay sweep); final value from project D", "assumed"),
    "d": Value(1.0, "m", "CLAUDE.md: parachute Ø1 m", "measured"),
    "d_spill": Value(0.065, "m", "lyskamm.ork parachute spill hole", "measured"),
    "cd": num(0.8, "flat circular canopy, typical Cd (Knacke)", "literature"),
    "ck": num(1.8, "opening-shock factor, solid flat canopy, infinite-mass case (Knacke) — upper bound", "literature"),
    "rho": Value(1.225, "kg/m3", "ISA sea level (conservative: 1.16 at 600 m)", "literature"),
}
M3_NUT_AF = mm(5.5, "ISO 4032 M3 nut, width across flats", "literature")
M3_CLEAR_D = mm(3.5, "CLAUDE.md: M3 clearance Ø3.5 (eye-screw hole in low_chute_ret 'larger': assumed Ø3.5)", "assumed")
LOW_CHUTE_RET_PLATE_T = mm(12.5, _LP + ": low_chute_ret full disc x595-607.5 (sections.json)", "CAD")
PLATE_SKINS = mm(0.6, _MASSES + ": 3 top / 3 bottom layers × 0.2 (as the bulkhead)", "assumed")
# G10 aft motor retainer (answer B): 2 × M2 screws; orientation unknown → each taken at the M2 insert pull-out
AFT_RETAINER_SCREWS = num(2, "Lorenzo 2026-11-20 (answer B)", "measured")

# --------------------------------------------------------------------------------------------------
# Joints (station table, load_path.md)
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Joint:
    name: str
    x: Value                 # joint plane (end face of the outer part)
    upper: str               # part on the nose side
    lower: str               # part on the tail side
    hole: str                # "ins26" | "ins31" | "fit" (separation joint, no screws)
    contact_area: Value      # axial bearing contact between the two parts
    n_screws: int = 8
    screw_x: Value | None = None
    hole_d: Value | None = None        # insert hole Ø in the inner (coupler) part
    insert_depth: Value | None = None  # radial length of the insert hole
    edge_dist: Value | None = None     # screw axis to the part end
    screw_r: Value | None = None       # radius of the screw circle (mid outer wall)
    wall_t_outer: Value | None = None  # outer wall (Ø2.2 countersunk clearance hole)
    wall_t_inner: Value | None = None  # coupler wall around the insert (= insert hole depth)
    fit_length: Value | None = None    # sliding fit length (separation joint)
    rods: str = "none"                 # "carbon" | "alu" | "none": what crosses the joint besides the shell
    notes: str = ""


def _joint(name, x, upper, lower, screw_x, hole, depth, contact, rods="none", notes="", n=8):
    d = {"ins26": 2.6, "ins31": 3.1}[hole]
    return Joint(
        name=name, x=mm(x, _LP), upper=upper, lower=lower, hole=hole,
        contact_area=mm2(contact, _LP + " (contact faces)"), n_screws=n,
        screw_x=mm(screw_x, _LP), hole_d=mm(d, _LP), insert_depth=mm(depth, _LP),
        edge_dist=mm(3.75, _LP + " (screw_axial = joint_len/2)"), screw_r=mm(29.0, _LP + " (mid outer wall)"),
        wall_t_outer=mm(2.0, _P), wall_t_inner=mm(depth, _LP + " (wall around the insert = hole depth)"),
        rods=rods, notes=notes,
    )


JOINTS = [
    _joint("J1", 127.5, "nose_cone", "upper_closure", 123.75, "ins26", 3.85, 595 + 364,
           notes="nose holes Ø2.1 (v1)"),
    _joint("J2", 132.5, "upper_closure", "fuselage (upper e-bay halves)", 136.25, "ins26", 3.85, 2 * 151.5,
           rods="alu", notes="4 screws per half-shell; bars bear 2 x 11.6 mm² at x137.5"),
    _joint("J3", 237.5, "fuselage (upper e-bay halves)", "mid_closure", 233.75, "ins26", 4.0, 2 * 151.5,
           rods="alu"),
    _joint("J4", 242.5, "mid_closure", "fuselage (lower e-bay halves)", 246.25, "ins26", 4.0, 2 * 151.5,
           rods="alu"),
    _joint("J5", 347.5, "fuselage (lower e-bay halves)", "lower_closure_v2", 343.75, "ins26", 4.96, 2 * 151.5,
           rods="alu", notes="bars bear 2 x 10.0 mm² at x343"),
    Joint(name="J6", x=mm(352.5, _LP), upper="lower_closure_v2", lower="parachute_fuselage_seat_v2", hole="fit",
          contact_area=mm2(364, _LP + " (seat end face)"), n_screws=0,
          fit_length=mm(25, "Lorenzo (answer A) + CAD x352.5-377.5"),
          notes="separation joint: sliding fit only, tension held by friction"),
    _joint("J7", 595.0, "parachute_fuselage_seat_v2", "low_chute_ret", 591.25, "ins31", 6.95, 364 + 141,
           rods="carbon"),
    _joint("J8", 600.0, "low_chute_ret", "mid_fuselage", 603.75, "ins31", 4.95, 364 + 163, rods="carbon"),
    _joint("J9", 705.0, "mid_fuselage", "upper_retainer", 701.25, "ins31", 2.9, 257 + 209, rods="carbon",
           notes="upper fins bear on upper_retainer (4 x 31.8 mm² at x697.5)"),
    _joint("J10", 710.0, "upper_retainer", "lower_fuselage_v1", 713.75, "ins31", 2.9, 364 + 102, rods="carbon",
           notes="thrust face; in tension during the boost (parts below hang from it)"),
    _joint("J11", 823.0, "lower_fuselage_v1", "rear_transition", 819.25, "ins26", 2.0, 340 + 208, rods="carbon",
           notes="insert ≈3 mm long in a 2.0 mm hole (answer E): only ≈2 mm engaged; in tension during boost"),
]

# --------------------------------------------------------------------------------------------------
# Masses
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class MassItem:
    name: str
    x_start: Value
    length: Value
    mass: Value
    x_com: Value | None = None


def _cad_mass_items():
    rows = json.loads((DATA / "cad_links.json").read_text())
    src = "weighed (docs/inventory/masses.md) via assembly link Mass_g; extent from CAD"
    return [
        MassItem(r["name"], mm(r["x_min"], src), mm(r["x_max"] - r["x_min"], src), g(r["mass_g"], src),
                 x_com=mm(r["x_com"], "CAD centre of mass (uniform density)"))
        for r in rows
    ]


_ORK = "lyskamm.ork (weighed mass component); position mapped onto the CAD stack"
MASS_ITEMS = _cad_mass_items() + [
    MassItem("parachute", mm(377.5, _ORK + ": below the closure shoulder", "assumed"), mm(80, _ORK), g(43, _ORK)),
    MassItem("piston", mm(547.5, _ORK + ": bottom of the parachute bay", "assumed"), mm(40, _ORK), g(28, _ORK)),
]


# --------------------------------------------------------------------------------------------------
# Flight configurations (stage 0, docs/analysis/flight_loads.md)
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Config:
    name: str
    motor: str
    motor_mass: Value        # at lift-off
    prop_mass: Value
    motor_x_start: Value     # forward end of the motor case
    motor_len: Value
    peak_thrust: Value
    extra: Value             # planned extra mass in the lower e-bay
    ballast: Value           # nose ballast
    a_max: Value             # peak axial acceleration (kinematic, OpenRocket "total acceleration")
    v_max: Value
    q_max: Value
    mach_max: Value
    alt_q_max: Value         # altitude of max q (≈ burnout)
    drag_max: Value
    v_rail: Value            # rail-exit speed (2 m rail)
    stability_cal: Value


_FL = "docs/analysis/flight_loads.md (Sim.java, 2026-11-20)"
_EXTRA = "planned extra (electronics, deployment), lumped in the lower e-bay — Lorenzo"
_MOTOR_X = "CAD: motor case bears on upper_retainer bulkhead at x710 (Lorenzo, answer F)"


def _cfg(name, motor, m_mot, m_prop, length, thrust, ballast, a_g, v, q, mach, alt, drag, vr, stab, eng,
         motor_conf="datasheet", motor_x_note=""):
    sim = lambda val, unit: Value(val, unit, _FL, "simulation")  # noqa: E731
    return Config(
        name=name, motor=motor, motor_mass=g(m_mot, eng, motor_conf), prop_mass=g(m_prop, eng, motor_conf),
        motor_x_start=mm(710, _MOTOR_X + motor_x_note), motor_len=mm(length, eng, motor_conf),
        peak_thrust=N(thrust, eng, motor_conf),
        extra=g(200, _EXTRA, "assumed"), ballast=g(ballast, _FL + ": ballast for ≥ 1 cal", "assumed"),
        a_max=sim(a_g * 9.80665, "m/s2"), v_max=sim(v, "m/s"), q_max=sim(q, "Pa"), mach_max=sim(mach, "-"),
        alt_q_max=sim(alt, "m"), drag_max=sim(drag, "N"), v_rail=sim(vr, "m/s"), stability_cal=sim(stab, "cal"),
    )


_G154 = "scripts/motor_data/EXP_G154.eng (projected; 134 g propellant = Lorenzo's upper bound)"
_F35 = "scripts/motor_data/TSP_F35.eng"
CONFIGS = {
    # design case: G154 with 50 g and 100 g nose ballast (both ≥ 1 cal); the worst value per check is used
    "g154_b50": _cfg("g154_b50", "G154", 291, 134, 155, 206.3, 50, 18.9, 132.5, 10683, 0.390, 64.2, 13.9, 22.2,
                     1.03, _G154, motor_conf="assumed"),
    "g154_b100": _cfg("g154_b100", "G154", 291, 134, 155, 206.3, 100, 18.0, 126.4, 9731, 0.372, 60.9, 12.6, 22.8,
                      1.37, _G154, motor_conf="assumed"),
    # reference: the first-flight motor
    "f35": _cfg("f35", "F35", 118, 90, 95, 55.0, 0, 5.3, 56.1, 1915, 0.166, 68.3, 2.4, 13.2, 1.26, _F35,
                motor_x_note="; with the F35 adapter (project M) the real position depends on the adapter"),
}
DESIGN_CONFIGS = ("g154_b50", "g154_b100")
GUST = Value(9.0, "m/s", "design.md: horizontal gust / crosswind for LC2 and LC3 (Claude's call, Lorenzo can change)",
              "assumed")
GUST_OVERSHOOT = num(2.0, "assumption: a sharp-edged gust makes α overshoot while the rocket weathercocks "
                           "(≈ 2 × the static gust angle, upper bound); applied to LC2 only")
SAFETY_FACTOR = num(1.5, "decision, Lorenzo 2026-11-20: 1.5 on loads (design case G154)", "assumed")
FLUTTER_SPEED_FACTOR = num(1.5, "design.md: flutter speed ≥ 1.5 × max speed (usual criterion)", "assumed")


def motor_mass(config: str, burnout: bool = False) -> Value:
    """Motor mass at lift-off, or the empty case at burnout (propellant burnt)."""
    c = CONFIGS[config]
    if not burnout:
        return c.motor_mass
    return Value(c.motor_mass.v - c.prop_mass.v, "kg", "derived: motor_mass − prop_mass (burnout)", "derived")


def mass_items(config: str, burnout: bool = False) -> list[MassItem]:
    """Fixed items + the configuration's motor (lift-off or burnout mass), extra mass and nose ballast."""
    c = CONFIGS[config]
    items = list(MASS_ITEMS)
    items.append(MassItem("motor " + c.motor, c.motor_x_start, c.motor_len, motor_mass(config, burnout)))
    if c.extra.v > 0:
        items.append(MassItem("extra (e-bay)", mm(270, _EXTRA + "; 50 mm block mid lower e-bay", "assumed"),
                              mm(50, _EXTRA, "assumed"), c.extra))
    if c.ballast.v > 0:
        items.append(MassItem("nose ballast", mm(87.5, "Sim.java: bottom of the nose cone, 30 mm", "assumed"),
                              mm(30, "Sim.java", "assumed"), c.ballast))
    return items


def total_mass(config: str, burnout: bool = False) -> float:
    return sum(m.mass.v for m in mass_items(config, burnout))
