import math

import pytest

from lyskamm_s import rods as R


def test_rod_I():
    # one Ø5/3 tube: π(5⁴ − 3⁴)/64 = 26.70 mm⁴
    assert R.tube_I(0.005, 0.003) * 1e12 == pytest.approx(26.70, abs=0.01)


def test_shares_sum_to_one():
    for x in (0.45, 0.65, 0.72, 0.80):
        s, r = R.bending_share(x)
        assert s + r == pytest.approx(1.0) and 0 <= r <= 1


def test_rods_carry_most_in_fin_section():
    # lowest printed I in the aft (lower_fuselage x≈720) and E_carbon / E_asa ≈ 60: rods dominate
    assert R.bending_share(0.722)[1] > 0.8


def test_plate_ring_load():
    # simply supported circular plate, ring load W at r0: M = W/(4π)[(1+ν)ln(a/r0) + (1−ν)/2 (1 − r0²/a²)]
    m = R.plate_ring_moment(W=100.0, a=0.025, r0=0.0165, nu=0.35)
    assert m == pytest.approx(100 / (4 * math.pi) * (1.35 * math.log(25 / 16.5) + 0.325 * (1 - (16.5 / 25) ** 2)))
    assert m == pytest.approx(5.924, abs=0.005)


def test_sandwich_solid_limit():
    # skins covering the whole thickness = solid plate t³/12
    assert R.sandwich_I(t=0.005, t_top=0.0025, t_bot=0.0025, infill=0.15) == pytest.approx(0.005 ** 3 / 12, rel=1e-9)
    assert R.sandwich_I(t=0.005, t_top=0.0006, t_bot=0.0006, infill=0.15) < 0.005 ** 3 / 12


def test_independent_halves_weaker():
    assert R.ebay_section("independent")["Z"] < R.ebay_section("composite")["Z"]


def test_all_checks_positive():
    cs = R.all_checks()
    assert cs and all(c.allowable > 0 and c.load >= 0 for c in cs)


def test_annular_plate_solid_limit():
    m_solid = R.plate_ring_moment(W=176.0, a=0.025, r0=0.0165, nu=0.35)
    assert R.annular_plate_ring_moment(W=176.0, a=0.025, b=0.0, r0=0.0165, nu=0.35) == pytest.approx(m_solid, rel=1e-3)


def test_annular_plate_value():
    # upper_retainer bulkhead: Ø15 hole (review C6.6), hoop moment at the hole edge
    assert R.annular_plate_ring_moment(W=176.0, a=0.025, b=0.0075, r0=0.0165, nu=0.35) == pytest.approx(22.9, rel=0.01)


def test_bulkhead_uses_tension_allowable():
    from lyskamm_s import joints as J
    c = next(c for c in R.bulkhead_checks() if "plate bending" in c.mode)
    assert c.allowable == pytest.approx(J.allow(R.ASA.sigma_t_xy))
    assert c.ms == pytest.approx(1.56, abs=0.03)  # 0.70 with Bambu ASA-CF


def test_preload_limits():
    """Contacts that limit the e-bay bar-screw preload (review C6.7): bar end on the closure floor, washer side."""
    lim = R.preload_limits()
    # Fiberon ASA-CF08 (Bambu ASA-CF: 211 / 397 / 610 N)
    assert lim["bar_end_floor"] == pytest.approx(233, rel=0.02)
    assert lim["lower_closure_head"] == pytest.approx(438, rel=0.02)
    assert lim["upper_closure_head"] == pytest.approx(671, rel=0.02)


def test_ebay_bar_line_checks():
    modes = {(c.item, c.mode) for c in R.all_checks()}
    items = {i for i, _ in modes}
    assert {"e-bay threaded rods (M3 stainless)", "e-bay hex standoff"} <= items
    assert any("Euler" in m for i, m in modes if i == "e-bay aluminium bars")
    assert any("bar end" in m for i, m in modes if i == "e-bay closure floor")
    assert all("upper bound" in m for i, m in modes if i == "e-bay half-shells" and "preload" in m)


def test_solid_walls():
    """Lorenzo 2026-11-25 (review C9.7): fuselage walls solid; mid/lower fuselage solid only ≈ 20 mm at the ends."""
    assert R.wall_eff(0.45) == 1.0 and R.wall_eff(0.20) == 1.0      # parachute seat, e-bay half-shell
    assert R.wall_eff(0.61) == 1.0 and R.wall_eff(0.65) < 1.0       # mid_fuselage end / middle
    assert R.wall_eff(0.72) == 1.0 and R.wall_eff(0.76) < 1.0       # lower_fuselage end / middle


def test_unbonded_share_small():
    s = R.bending_share(0.45, bonded=False)[1]
    assert 0.01 < s < 0.06
    assert R.bending_share(0.45)[1] > 0.6


def test_bar_flight_force():
    """In-plane bending force per e-bay bar in flight, LC2 (final review, Important 2): M/(2r) ≈ 37 N."""
    assert R.bar_flight_force() == pytest.approx(37.3, rel=0.02)
