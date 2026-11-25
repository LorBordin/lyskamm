import pytest

from lyskamm_s import aero
from lyskamm_s import fins as F

UP = dict(t=0.003, cr=0.090, ct=0.040, span=0.050, alt_m=65.0)


def test_flutter_scales_with_sqrt_G():
    assert F.flutter_speed(G_pa=4 * 400e6, **UP) == pytest.approx(2 * F.flutter_speed(G_pa=400e6, **UP), rel=1e-9)


def test_flutter_thicker_faster():
    thick = dict(UP, t=0.004)
    assert F.flutter_speed(G_pa=400e6, **thick) > F.flutter_speed(G_pa=400e6, **UP)


def test_isa_speed_of_sound():
    assert aero.isa(0.0)[2] == pytest.approx(340.3, abs=0.5)


def test_flutter_hand_value():
    # upper fins, G = 388 MPa, 65 m: flat plate ≈ 228 m/s (v1 report had 323, √2 too high — review C7.1);
    # NACA 00xx airfoil, J = 0.472 × flat plate (C7.2) → ≈ 157 m/s
    assert F.flutter_speed(G_pa=388.4e6, **UP) == pytest.approx(228, rel=0.02)
    assert F.flutter_speed(G_pa=388.4e6, j_ratio=0.472, **UP) == pytest.approx(157, rel=0.02)


def test_flutter_matches_tn4197():
    """Martin, NACA TN 4197 (1958): (V/a)² = G / [39.3 A³/((t/c)³(A+2)) · (λ+1)/2 · p/p0], G in psi, p0 14.696 psi."""
    import math
    G = 388.4e6
    t, cr, ct, s, alt = UP["t"], UP["cr"], UP["ct"], UP["span"], UP["alt_m"]
    rho, T, a = aero.isa(alt)
    p = rho * 287.05 * T
    A = s ** 2 / ((cr + ct) / 2 * s)
    lam = ct / cr
    x = 39.3 * A ** 3 / ((t / cr) ** 3 * (A + 2)) * (lam + 1) / 2 * (p / 6894.757) / 14.696
    v_martin = a * math.sqrt((G / 6894.757) / x)
    assert F.flutter_speed(G_pa=G, **UP) == pytest.approx(v_martin, rel=1e-3)


def test_flutter_margin_on_q():
    c = next(c for c in F.fin_checks() if c.item == "upper_fins" and "flutter" in c.mode)
    assert "on q" in c.detail


def test_fin_checks_have_flutter_and_root():
    modes = {c.mode for c in F.fin_checks()}
    assert any("flutter" in m for m in modes) and any("root bending" in m for m in modes)
