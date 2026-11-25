"""Fins: flutter speed and root bending.

Flutter (Martin, NACA TN 4197, 1958):  (V_f/a)² = G / [ 39.3 A³/((t/c)³(A+2)) · (λ+1)/2 · p/p0 ]  (psi, p0 14.696)
    → V_f = a · sqrt( G / [ 1.337 · AR³ · P · (λ + 1) / ((AR + 2) (t/c)³) ] )       (1.337 = 39.3 / 14.696 / 2)
The form printed in Apogee "Peak of Flight" 291 has an extra 2 in the denominator (applies the ½ twice, V_f √2 too
high; corrected in Peak of Flight 615) — review C7.1. a = speed of sound, G = shear modulus, P = air pressure (G and P
in the same unit), AR = span² / area (one fin), λ = tip/root chord, t/c = max thickness / root chord.
The formula is for a flat plate; the fins are NACA 00xx: torsion constant J = j_ratio × the flat plate's (C7.2), and
V_f ∝ √(G J) → × √j_ratio. Criterion: V_f ≥ 1.5 · V_max; the margin is also given on q: (V_f / (1.5 V_max))² − 1.

Root bending: the fin set's normal force (Barrowman CNα with body interference) at angle α, half of it on each of
the two fins perpendicular to the flow plane (conservative), acting at the span-wise centre of area
    y = s/3 · (c_r + 2 c_t)/(c_r + c_t);   M_root = F y;   σ = M (t/2) / I,   I ≈ 0.036 c t³ (airfoil).
Fins are printed standing up (span = Z): root bending pulls the layers apart → PETG-CF Z bending strength.
The tab in the body socket carries M as a contact couple over its depth h: p = 6M/(c h²) + F/(c h) on ASA-CF.
"""
from __future__ import annotations

import math

from . import aero
from . import inputs as I
from . import joints as Jt
from . import loads as Ld
from .joints import Check

PSI = 6894.757


def flutter_speed(G_pa: float, t: float, cr: float, ct: float, span: float, alt_m: float,
                  j_ratio: float = 1.0) -> float:
    rho, T, a = aero.isa(alt_m)
    P = rho * 287.05 * T
    S = (cr + ct) / 2 * span
    AR = span ** 2 / S
    lam = ct / cr
    denom = 1.337 * AR ** 3 * (P / PSI) * (lam + 1) / ((AR + 2) * (t / cr) ** 3)
    return a * math.sqrt(j_ratio * (G_pa / PSI) / denom)


def fin_checks() -> list[Check]:
    petg = I.MATERIALS["petg_cf"]
    G = petg.G.v
    G_xy = petg.E_xy.v / (2 * (1 + petg.nu.v))
    t = I.FIN_T.v
    out = []
    for name, f in aero.FINS.items():
        cr, ct, s = f["cr"], f["ct"], f["span"]
        # flutter: worst config = the one with the highest max speed
        cfg = max(I.DESIGN_CONFIGS, key=lambda c: I.CONFIGS[c].v_max.v)
        c = I.CONFIGS[cfg]
        jr = I.FIN_J_RATIO.v
        vf = flutter_speed(G, t, cr, ct, s, c.alt_q_max.v, jr)
        vf_xy = flutter_speed(G_xy, t, cr, ct, s, c.alt_q_max.v, jr)
        ms_q = (vf / (I.FLUTTER_SPEED_FACTOR.v * c.v_max.v)) ** 2 - 1
        out.append(Check(name, "flutter speed vs max speed", "LC2", c.v_max.v, vf, unit="m/s", sf=I.FLUTTER_SPEED_FACTOR.v,
                         hyp=("H6",), formula=r"V_f = a\sqrt{\frac{j\,G}{1.337 AR^3 P (\lambda+1) / ((AR+2)(t/c)^3)}}",
                         detail=f"G = {G / 1e6:.0f} MPa, NACA 00xx J = {jr:.3f} × flat plate → V_f = {vf:.0f} m/s "
                                f"(with G_xy = {G_xy / 1e6:.0f} MPa: {vf_xy:.0f} m/s); V_max = {c.v_max.v:.0f} m/s "
                                f"({cfg}), alt {c.alt_q_max.v:.0f} m; MS on q = {ms_q:+.2f}"))
        # root bending and socket, LC2 and LC3
        cna_set = aero.fin_cna(cr, ct, f["sweep"], s, f["n"])
        y = s / 3 * (cr + 2 * ct) / (cr + ct)
        I_root = I.AIRFOIL_I_COEF.v * cr * t ** 3
        h, c_tab = I.FIN_ROOT[name]["tab_depth"].v, I.FIN_ROOT[name]["tab_chord"].v
        for lc_name in ("LC2", "LC3"):
            F, worst = 0.0, ""
            for cfg in I.DESIGN_CONFIGS:
                lc = Ld.load_case(lc_name, cfg)
                Ff = lc.q * aero.REF_AREA * cna_set / 2 * lc.alpha
                if Ff > F:
                    F, worst = Ff, cfg
            M = F * y
            det = f"F = {F:.1f} N per fin at y = {y * 1e3:.1f} mm → M = {M:.3f} N·m ({worst})"
            out.append(Check(name, "root bending (across layers)", lc_name, M * (t / 2) / I_root,
                             Jt.allow(petg.sigma_b_z), unit="Pa", hyp=("H6",),
                             formula=r"\sigma = \frac{F y\, t/2}{0.036\, c_r t^3}", detail=det))
            out.append(Check(name, "socket contact pressure (ASA-CF)", lc_name,
                             Jt.fit_pressure(M, F, c_tab, h), Jt.bear_xy(), unit="Pa", hyp=("H6",),
                             formula=r"p = \frac{6M}{c h^2} + \frac{F}{c h}",
                             detail=det + f", tab {c_tab * 1e3:.0f} × {h * 1e3:.0f} mm"))
    return out
