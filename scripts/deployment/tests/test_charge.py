import math
import pytest
from lyskamm_d.charge import black_powder_mass, pressure_from_mass

IN3 = 0.0254 ** 3        # m^3
PSI = 6894.757           # Pa


def test_bp_mass_scales_with_volume_and_pressure():
    m = black_powder_mass(1e-4, 1e5)
    assert black_powder_mass(2e-4, 1e5) == pytest.approx(2 * m)
    assert black_powder_mass(1e-4, 2e5) == pytest.approx(2 * m)


def test_bp_mass_reference():
    # Amateur-rocketry rule (R = 22.16 ft·lbf/(lbm·°R), T = 3307 °R): 15 psi in 1 in^3 -> 1.706e-5 lbm = 7.74 mg,
    # i.e. the "0.006 · D^2 · L grams" rule of thumb for a cylinder (inches).
    assert black_powder_mass(IN3, 15 * PSI) * 1e6 == pytest.approx(7.74, rel=0.01)
    d, l = 2.2, 8.0
    v = math.pi / 4 * d * d * l * IN3
    assert black_powder_mass(v, 15 * PSI) * 1e3 == pytest.approx(0.00608 * d * d * l, rel=0.01)


def test_pressure_is_inverse_of_mass():
    assert pressure_from_mass(black_powder_mass(3e-4, 1.2e5), 3e-4) == pytest.approx(1.2e5)
