import pytest

from lyskamm_s import inputs as I
from lyskamm_s import joints as Jt


def test_ms_definition():
    c = Jt.Check(item="x", mode="m", lc="LC1", load=100.0, allowable=300.0)
    assert c.ms == pytest.approx(1.0)          # 300 / (1.5 × 100) − 1


def test_bolt_circle():
    assert Jt.screw_force_bending(M=1.0, n=8, r=0.026) == pytest.approx(9.615, abs=0.01)


def test_tearout():
    assert Jt.tearout(e=0.00375, d=0.0022, t=0.002, tau=20e6) == pytest.approx(212.0, abs=0.5)


def test_v1_hole_weaker():
    by = {j.name: j for j in I.JOINTS}
    j26, j31 = by["J5"], by["J8"]   # both ≈5 mm deep holes
    assert Jt.insert_allowables(j31)["insert bearing"] < Jt.insert_allowables(j26)["insert bearing"]


def test_every_joint_checked():
    checks = Jt.all_joint_checks()
    names = {c.item.split()[0] for c in checks}
    assert names == {j.name for j in I.JOINTS}
    assert all(c.allowable > 0 and c.load >= 0 for c in checks)


def test_fit_moment_pressure():
    # rigid pin in a bore, triangular pressure: p_max = 6 M / (D L²)
    assert Jt.fit_pressure(M=1.0, V=0.0, D=0.056, L=0.025) == pytest.approx(6 / (0.056 * 0.025 ** 2))
