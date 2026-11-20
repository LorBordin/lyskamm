import math

import pytest

from lyskamm_s import aero as A

# OpenRocket 24.12 Barrowman calculator, Mach 0.1, AoA 1° (scripts/openrocket/Aero.java on lyskamm.ork)
OR_CNA = {"nose": 2.0348, "upper_fins": 6.5962, "lower_fins": 6.1238, "boattail": -1.0957}
OR_CP_ORK_FRAME = 0.5928          # m from the tip, .ork frame
CAD_MINUS_ORK = 0.008             # CAD stack ≈ 8 mm longer aft of the nose (868 vs 860 mm)


def test_q():
    assert A.dynamic_pressure(1.2, 133.0) == pytest.approx(10613.4, abs=1)


def test_boattail_negative():
    c = {name: cna for name, _, cna in A.components_cna()}
    assert c["boattail"] < 0


@pytest.mark.parametrize("name", list(OR_CNA))
def test_component_cna_matches_openrocket(name):
    c = {n: cna for n, _, cna in A.components_cna()}
    assert c[name] == pytest.approx(OR_CNA[name], rel=0.03)


def test_cp_matches_openrocket():
    assert A.cp_location() == pytest.approx(OR_CP_ORK_FRAME + CAD_MINUS_ORK, abs=0.015)


def test_body_lift_quadratic():
    small = sum(n for _, n in A.body_lift_cn(math.radians(4)))
    big = sum(n for _, n in A.body_lift_cn(math.radians(22)))
    assert big / small == pytest.approx((math.sin(math.radians(22)) / math.sin(math.radians(4))) ** 2, rel=1e-6)


def test_normal_forces_total():
    q, alpha = 10000.0, math.radians(4)
    forces = A.normal_forces(q, alpha)
    lin = sum(c for _, _, c in A.components_cna()) * alpha
    body = sum(n for _, n in A.body_lift_cn(alpha))
    assert sum(f for _, f in forces) == pytest.approx(q * A.REF_AREA * (lin + body), rel=1e-9)


def test_isa():
    rho, T, a = A.isa(0.0)
    assert rho == pytest.approx(1.225, abs=1e-3) and a == pytest.approx(340.3, abs=0.5)
