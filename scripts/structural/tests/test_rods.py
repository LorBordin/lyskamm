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
