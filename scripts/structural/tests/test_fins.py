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
    # hand calculation (report): upper fins, G = 388 MPa, 65 m → ≈ 323 m/s
    assert F.flutter_speed(G_pa=388.4e6, **UP) == pytest.approx(323, rel=0.02)


def test_fin_checks_have_flutter_and_root():
    modes = {c.mode for c in F.fin_checks()}
    assert any("flutter" in m for m in modes) and any("root bending" in m for m in modes)
