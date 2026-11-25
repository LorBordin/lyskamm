import math

import pytest

from lyskamm_s import inputs as I
from lyskamm_s import recovery as Rc


def test_opening_30ms():
    # F = ½ ρ v² Cd S Ck, S = π/4 (1² − 0.065²) = 0.7821 m² → 621 N
    assert Rc.opening_force(30.0) == pytest.approx(610, abs=15)
    S = math.pi / 4 * (1 - 0.065 ** 2)
    assert Rc.opening_force(30.0) == pytest.approx(0.5 * 1.225 * 900 * 0.8 * S * 1.8)


def test_force_scales_with_v_squared():
    assert Rc.opening_force(20.0) / Rc.opening_force(10.0) == pytest.approx(4.0)


def test_halves_mass_balance():
    # upper + lower = everything flying minus propellant, parachute and piston (they go with the canopy)
    for cfg in I.CONFIGS:
        up, low = Rc.halves(cfg)
        m_up, m_low = sum(m for _, _, m in up), sum(m for _, _, m in low)
        c = I.CONFIGS[cfg]
        expect = I.total_mass(cfg) - c.prop_mass.v - 0.043 - 0.028
        assert m_up + m_low == pytest.approx(expect, rel=1e-9)
        assert 0.2 < m_up < 0.7 and 0.3 < m_low < 0.8


def test_joint_tension_bounded_by_force():
    F = Rc.opening_force(30.0)
    for cfg in I.DESIGN_CONFIGS:
        for name, (Pc, Pt) in Rc.joint_axial(cfg, F).items():
            assert 0 <= Pt <= F + 1e-9 and 0 <= Pc <= F + 1e-9


def test_speed_limit_at_zero_margin():
    c = Rc.Check("x", "m", "LC5", load=100.0, allowable=150.0)   # MS = 0 at SF 1.5
    assert Rc.speed_limit(c, 30.0) == pytest.approx(30.0)


def test_recovery_checks():
    cs = Rc.recovery_checks()
    modes = {c.mode for c in cs}
    assert any("pull-out" in m for m in modes) and any("nut" in m for m in modes)
    assert any(c.item.startswith("J9") for c in cs) and not any(c.item.startswith("J6") for c in cs)
    assert all(c.load > 0 and c.allowable > 0 for c in cs)


def test_speed_limits_per_item():
    rows = Rc.speed_limits()
    items = [r[0] for r in rows]
    assert len(items) == len(set(items)) and any(i.startswith("J8") for i in items)
    assert [r[1] for r in rows] == sorted(r[1] for r in rows) and all(r[1] > 0 for r in rows)
    # the limit does not depend on the reference speed (load ∝ v²)
    assert Rc.speed_limits(20.0)[0][1] == pytest.approx(rows[0][1])


def test_mass_ratio():
    # R_m = ρ (C_D S)^1.5 / m (Knacke): ≈ 0.67 for the Ø1 m canopy and 0.9 kg (review C8.2)
    assert Rc.mass_ratio(0.9) == pytest.approx(0.67, abs=0.02)
    assert Rc.opening_force(6.0) == pytest.approx(24.8, rel=0.02)
