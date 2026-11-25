"""Carbon rods, printed shell sections, thin walls, thrust bulkhead, e-bay bars.

Bending is checked twice, each time with one load path carrying ALL the moment (upper bound for each):
  shell only:  σ = M c / I_shell ± P / A_shell     (c = 30 mm; tension side = layer adhesion, Z allowable)
  rods only:   σ = M c_r / I_rods                  (c_r = r_rod + 2.5 mm)
The real split is by stiffness (H3), reported for information:  share_rods = E_cf I_rods / (E_cf I_rods + E_asa I_shell).
Printed section properties come from the CAD (lyskamm_s/data/sections.json, solid) × the wall efficiency of a 2 mm
printed wall (effective_thickness / t).
"""
from __future__ import annotations

import json
import math

import numpy as np

from . import inputs as I
from . import joints as Jt
from . import loads as Ld
from .joints import Check

_SEC = json.loads((I.DATA / "sections.json").read_text())
SX = np.array([r["x"] for r in _SEC]) / 1000.0
S_A = np.array([r["printed_A"] for r in _SEC]) * 1e-6
S_I = np.array([min(r["printed_Ix"], r["printed_Iy"]) for r in _SEC]) * 1e-12
R_I = np.array([min(r["rods_Ix"], r["rods_Iy"]) for r in _SEC]) * 1e-12
R_A = np.array([r["rods_A"] for r in _SEC]) * 1e-6
PARTS = [r["parts"] for r in _SEC]

ASA, CF, AL = I.MATERIALS["asa_cf"], I.MATERIALS["carbon_tube"], I.MATERIALS["aluminium"]
K = I.KNOCKDOWN["k_print"].v
WALL_EFF = I.effective_thickness(0.002, I.PRINT["walls_asa"].v, I.PRINT["line_w"].v, I.PRINT["infill"].v) / 0.002
E_SHELL = ASA.E_z.v * K
C_SHELL = I.GEOMETRY.body_od.v / 2
C_ROD = I.GEOMETRY.rod_r.v + I.GEOMETRY.rod_od.v / 2
EBAY_ZONES = ((0.1405, 0.2300), (0.2505, 0.3375))          # bare e-bay half-shells (between the closures)
FIN_SHELL_ZONES = ((0.6075, 0.6975), (0.7175, 0.8030))     # 1 mm outer shell (mid_fuselage, lower_fuselage_v1)
CARBON_ZONE = (0.3845, 0.8325)                             # carbon rods x383.5-833.5 (inside the closed end holes)


def tube_I(od: float, idd: float) -> float:
    return math.pi * (od ** 4 - idd ** 4) / 64


def _idx(x: float) -> int:
    return int(np.argmin(np.abs(SX - x)))


def bending_share(x: float) -> tuple[float, float]:
    """(shell, rods) fractions of the bending moment at x, by stiffness EI."""
    i = _idx(x)
    es = E_SHELL * S_I[i] * WALL_EFF
    er = CF.E_xy.v * R_I[i]
    return es / (es + er), er / (es + er)


def plate_ring_moment(W: float, a: float, r0: float, nu: float) -> float:
    """Max bending moment per unit width (N·m/m = N) of a simply supported circular plate (radius a) under a total
    ring load W at radius r0 (Roark, constant inside r0)."""
    return W / (4 * math.pi) * ((1 + nu) * math.log(a / r0) + (1 - nu) / 2 * (1 - r0 ** 2 / a ** 2))


def annular_plate_ring_moment(W: float, a: float, b: float, r0: float, nu: float) -> float:
    """Max |M_r|, |M_t| per unit width (N·m/m = N) of an annular plate: outer edge r = a simply supported, inner edge
    r = b free, total ring load W at r0 (b < r0 < a). Axisymmetric plate theory, slope θ = dw/dr (D = 1, moments
    do not depend on D): inside r0 θ = A r + B/r; outside θ = −c(r/2 ln r − r/4) + K₁ r/2 + K₂/r, c = W/2π;
    M_r = −(θ′ + ν θ/r), M_t = −(θ/r + ν θ′). Conditions: M_r(b) = 0, θ and θ′ continuous at r0, M_r(a) = 0.
    b = 0 gives the solid plate (= plate_ring_moment). A vanishing hole is NOT the solid plate: the hoop moment at
    a free hole edge stays higher (hole stress concentration)."""
    c = W / (2 * math.pi)

    def basis(r, inner):   # θ and θ′ as (coefficient row for [A, B, K1, K2], constant term)
        if inner:
            return np.array([r, 1 / r, 0, 0]), 0.0, np.array([1, -1 / r ** 2, 0, 0]), 0.0
        th0 = -c * (r / 2 * math.log(r) - r / 4)
        dth0 = -c * (0.5 * math.log(r) + 0.25)
        return np.array([0, 0, r / 2, 1 / r]), th0, np.array([0, 0, 0.5, -1 / r ** 2]), dth0

    def mr_row(r, inner):
        t, t0, d, d0 = basis(r, inner)
        return -(d + nu * t / r), -(d0 + nu * t0 / r)

    rows, rhs = [], []
    if b > 0:                                                  # free inner edge: M_r(b) = 0
        row, k = mr_row(b, True)
    else:                                                      # solid plate: no 1/r term at the centre
        row, k = np.array([0, 1, 0, 0]), 0.0
    rows.append(row), rhs.append(-k)
    row, k = mr_row(a, False)                                  # simply supported rim: M_r(a) = 0
    rows.append(row), rhs.append(-k)
    ti, ti0, di, di0 = basis(r0, True)
    to, to0, do, do0 = basis(r0, False)
    rows += [ti - to, di - do]                                 # θ, θ′ continuous at r0
    rhs += [to0 - ti0, do0 - di0]
    coef = np.linalg.solve(np.array(rows, float), np.array(rhs, float))
    best = 0.0
    for r in np.linspace(max(b, 1e-3 * a), a, 4001):
        t, t0, d, d0 = basis(r, r < r0)
        th, dth = t @ coef + t0, d @ coef + d0
        best = max(best, abs(dth + nu * th / r), abs(th / r + nu * dth))
    return float(best)


def sandwich_I(t: float, t_top: float, t_bot: float, infill: float) -> float:
    """Second moment per unit width (m⁴/m) of a printed plate: solid skins + core at `infill` (stiffness-weighted),
    about the mid-plane (skins assumed symmetric enough; the core contributes infill × its own I)."""
    core = t - t_top - t_bot
    if core <= 0:
        return t ** 3 / 12

    def layer(z0, z1, w=1.0):  # ∫ z² dz from z0 to z1 (mid-plane at 0), weight w
        return w * (z1 ** 3 - z0 ** 3) / 3

    h = t / 2
    return layer(h - t_top, h) + layer(-h, -h + t_bot) + layer(-h + t_bot, h - t_top, infill)


def ebay_section(mode: str) -> dict[str, float]:
    """Bending section of the e-bay half-shells in the direction where the bars do nothing.
    composite: the two halves act as one tube (I = ring); independent: each half bends about its own centroid."""
    R, r = I.GEOMETRY.body_od.v / 2, I.GEOMETRY.body_od.v / 2 - I.GEOMETRY.body_wall.v
    A_half = math.pi * (R * R - r * r) / 2
    I_ring = math.pi * (R ** 4 - r ** 4) / 4
    if mode == "composite":
        return {"I": I_ring * WALL_EFF, "c": R, "Z": I_ring * WALL_EFF / R}
    ybar = 4 * (R ** 3 - r ** 3) / (3 * math.pi * (R * R - r * r))
    I_own = I_ring / 2 - A_half * ybar ** 2
    I_ind = 2 * I_own * WALL_EFF
    c = max(ybar, R - ybar)
    return {"I": I_ind, "c": c, "Z": I_ind / c}


def _sigma_cr(t: float) -> float:
    R = I.GEOMETRY.body_od.v / 2
    return 0.6 * E_SHELL * t / R * I.BUCKLING_KNOCKDOWN.v


def _in(x, zones):
    return any(a <= x <= b for a, b in zones)


def _worst_dist(lc_name):
    """Distributions for every design config (the checks take the worst)."""
    return {cfg: Ld.distribution(Ld.load_case(lc_name, cfg)) for cfg in I.DESIGN_CONFIGS}


def section_checks(lc_name: str) -> list[Check]:
    out = []
    best = {}
    for cfg, d in _worst_dist(lc_name).items():
        P = np.interp(SX, d["x"], d["P"])
        M = np.abs(np.interp(SX, d["x"], d["M"]))
        for i, x in enumerate(SX):
            if S_A[i] <= 0:
                continue
            A, Ish = S_A[i] * WALL_EFF, S_I[i] * WALL_EFF
            st = M[i] * C_SHELL / Ish - P[i] / A               # tension side
            sc = M[i] * C_SHELL / Ish + P[i] / A               # compression side
            t_wall = I.FIN_SECTION_SHELL_T.v if _in(x, FIN_SHELL_ZONES) else I.GEOMETRY.body_wall.v
            for key, load, allow in (("shell tension (layer adhesion)", st, Jt.asa_z()),
                                     ("shell compression / local buckling", sc, min(_sigma_cr(t_wall), Jt.bear_z()))):
                ms = allow / (Jt.SF * load) - 1 if load > 0 else float("inf")
                if key not in best or ms < best[key][0]:
                    best[key] = (ms, load, allow, x, cfg, t_wall)
            if R_I[i] > 0 and CARBON_ZONE[0] <= x <= CARBON_ZONE[1]:
                sr = M[i] * C_ROD / R_I[i]
                ms = CF.sigma_t_xy.v / (Jt.SF * sr) - 1 if sr > 0 else float("inf")
                if "rods" not in best or ms < best["rods"][0]:
                    best["rods"] = (ms, sr, CF.sigma_t_xy.v, x, cfg, 0)
    for key, (ms, load, allow, x, cfg, t) in best.items():
        mode = "carbon rods carry all bending" if key == "rods" else key
        det = f"worst at x = {x * 1e3:.0f} mm ({cfg})" + (f", wall {t * 1e3:.1f} mm" if t else "")
        out.append(Check("airframe section", mode, lc_name, load, allow, unit="Pa", hyp=("H3",),
                         formula=r"\sigma = \frac{M c}{I} \pm \frac{P}{A}", detail=det))
    return out


def ebay_checks(lc_name: str) -> list[Check]:
    out = []
    Mmax, where = 0.0, ""
    for cfg, d in _worst_dist(lc_name).items():
        for a, b in EBAY_ZONES:
            sel = (d["x"] >= a) & (d["x"] <= b)
            m = float(np.max(np.abs(d["M"][sel])))
            if m > Mmax:
                Mmax, where = m, f"{cfg}, x {a * 1e3:.0f}-{b * 1e3:.0f} mm"
    for mode in ("composite", "independent"):
        s = ebay_section(mode)
        out.append(Check("e-bay half-shells", f"bending, halves {mode} (bars on the neutral axis)", lc_name,
                         Mmax / s["Z"], Jt.asa_z(), unit="Pa", hyp=("H4", "H8"),
                         formula=r"\sigma = M c / I", detail=f"M = {Mmax:.2f} N·m ({where}), I = {s['I'] * 1e12:.0f} mm⁴"))
    A_bar = math.pi / 4 * (I.GEOMETRY.rod_od.v ** 2 - I.GEOMETRY.rod_id.v ** 2)
    F_bar = Mmax / (2 * I.GEOMETRY.rod_r.v)
    pre = I.BAR_PRELOAD.v
    out.append(Check("e-bay aluminium bars", "tension: preload + bending (bars carry all bending in their plane)",
                     lc_name, (pre + F_bar) / A_bar, AL.sigma_t_xy.v, unit="Pa", hyp=("H4", "H8"),
                     formula=r"\sigma = (F_0 + M/(2 r)) / A_{bar}",
                     detail=f"F0 = {pre:.0f} N (assumed), M/(2r) = {F_bar:.1f} N", fixed=pre / A_bar))
    return out


def head_limited_preload() -> float:
    """Preload the M3 head (on its Ø7 washer) can hold on the printed closure without crushing it."""
    return I.M3_HEAD_BEARING_AREA.v * Jt.bear_z()


def preload_checks() -> list[Check]:
    pre = I.BAR_PRELOAD.v
    shell_contact = 2 * 151.5e-6
    return [
        Check("e-bay half-shells", "compression from the 2 bar preloads", "assembly", 2 * pre / shell_contact,
              min(_sigma_cr(I.GEOMETRY.body_wall.v), Jt.bear_z()), unit="Pa", hyp=("H8",),
              formula=r"\sigma = 2 F_0 / A_{contact}", detail=f"F0 = {pre:.0f} N per bar (assumed); SF 1 (assembly)",
              sf=1.0),
        Check("e-bay M3 screw heads", "head + washer bearing on the printed closure (limits the preload)", "assembly", pre,
              head_limited_preload(), hyp=("H8",), formula=r"F_0 \le A_{head} \sigma_{bear}",
              detail=f"A_head = {I.M3_HEAD_BEARING_AREA.v * 1e6:.1f} mm² (Ø7 washer; without: {I.M3_HEAD_BEARING_AREA_NO_WASHER.v * Jt.bear_z():.0f} N); SF 1 (assembly)", sf=1.0),
    ]


def bulkhead_checks() -> list[Check]:
    W = max(Ld.thrust_on_airframe(Ld.load_case("LC1", c)) for c in I.DESIGN_CONFIGS)
    g = I.GEOMETRY
    a, r0, t = g.bulkhead_support_r.v, (g.motor_case_od.v + g.motor_case_id.v) / 4, g.bulkhead_t.v
    b = I.BULKHEAD_HOLE_R.v
    m = annular_plate_ring_moment(W, a, b, r0, ASA.nu.v)
    Ip = sandwich_I(t, I.BULKHEAD_SKINS["top"].v, I.BULKHEAD_SKINS["bottom"].v, I.PRINT["infill"].v)
    sigma = m * (t / 2) / Ip
    t_shear = I.BULKHEAD_SKINS["top"].v + I.BULKHEAD_SKINS["bottom"].v + (t - 1.2e-3) * I.PRINT["infill"].v
    tau = W / (2 * math.pi * r0 * t_shear)
    det = f"W = {W:.0f} N on the motor-case ring r0 = {r0 * 1e3:.1f} mm, support a = {a * 1e3:.0f} mm, t = 5 mm"
    return [
        Check("upper_retainer bulkhead", "plate bending (motor thrust)", "LC1", sigma, Jt.allow(ASA.sigma_t_xy),
              unit="Pa", hyp=("H2", "H9"), formula=r"M = \max(|M_r|, |M_t|)\ \text{(annular plate, ring load)},"
              r"\ \sigma = \frac{M t/2}{I_{sandwich}}",
              detail=det + f", hole r = {b * 1e3:.1f} mm (annular plate, max at the hole edge), "
                           f"I = {Ip * 1e9:.2f} mm⁴/mm (skins 0.6+0.6 mm in tension/compression → σ_t, 15 % core)"),
        Check("upper_retainer bulkhead", "punching shear at the motor-case ring", "LC1", tau, Jt.tau_z(), unit="Pa",
              hyp=("H9",), formula=r"\tau = W / (2\pi r_0 t_{eff})", detail=det),
    ]


def motor_tube_checks() -> list[Check]:
    worst, F = "", 0.0
    for cfg, d in _worst_dist("LC2").items():
        c = I.CONFIGS[cfg]
        x0, x1 = c.motor_x_start.v, c.motor_x_start.v + c.motor_len.v
        a_lat = max(abs(d["a_y"] + d["theta_dd"] * (x - d["x_cg"])) for x in (x0, x1))
        m_mot = I.motor_mass(cfg, burnout=True).v          # LC2 is at burnout
        if m_mot * a_lat > F:
            F, worst = m_mot * a_lat, cfg
    D, L = I.GEOMETRY.motor_case_od.v, I.CONFIGS["g154_b50"].motor_len.v
    return [Check("motor tube 0.9 mm", "lateral motor inertia (bearing on the tube)", "LC2", F / (D * L),
                  Jt.bear_xy(), unit="Pa", formula=r"p = m_{motor} a_{lat} / (D L)",
                  detail=f"F = {F:.1f} N ({worst})")]


def all_checks(cases=("LC1", "LC2", "LC3")) -> list[Check]:
    out = []
    for lc in cases:
        out += section_checks(lc) + ebay_checks(lc)
    return out + preload_checks() + bulkhead_checks() + motor_tube_checks()
