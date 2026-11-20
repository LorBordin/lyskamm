import dataclasses

import pytest

from lyskamm_s import inputs as I

CONFIDENCE = {"measured", "CAD", "datasheet", "literature", "assumed", "test", "simulation", "derived"}


def _all_values():
    """Every Value reachable from the public input tables."""
    vals = []
    for j in I.JOINTS:
        vals += [getattr(j, f.name) for f in dataclasses.fields(j) if isinstance(getattr(j, f.name), I.Value)]
    vals += list(I.PRINT.values()) + list(I.KNOCKDOWN.values()) + list(I.INSERT_PULLOUT.values())
    vals += [v for d in I.FIN_ROOT.values() for v in d.values()] + [I.FIN_T, I.AIRFOIL_I_COEF]
    vals += [I.BAR_PRELOAD, I.M3_HEAD_BEARING_AREA, I.BUCKLING_KNOCKDOWN, I.FIN_SECTION_SHELL_T,
             I.MOTOR_TUBE_T, *I.BULKHEAD_SKINS.values(), I.SEPARATION_FRICTION, I.SAFETY_FACTOR, I.FLUTTER_SPEED_FACTOR, I.GUST, I.GUST_OVERSHOOT]
    for m in I.MASS_ITEMS:
        vals += [m.x_start, m.length, m.mass]
    for mat in I.MATERIALS.values():
        vals += [getattr(mat, f.name) for f in dataclasses.fields(mat) if isinstance(getattr(mat, f.name), I.Value)]
    for c in I.CONFIGS.values():
        vals += [getattr(c, f.name) for f in dataclasses.fields(c) if isinstance(getattr(c, f.name), I.Value)]
    vals += [v for v in vars(I.GEOMETRY).values() if isinstance(v, I.Value)]
    return vals


def test_units_sane():
    for j in I.JOINTS:
        fields = ("x", "fit_length") if j.hole == "fit" else (
            "x", "edge_dist", "screw_r", "wall_t_outer", "wall_t_inner", "insert_depth", "hole_d")
        for f in fields:
            v = getattr(j, f).v
            assert 0.0005 <= v <= 1.0, (j.name, f, v)
        assert 0 <= j.contact_area.v < 0.01, j.name  # m², < 100 cm²
    for m in I.MASS_ITEMS:
        assert 0 < m.mass.v < 2.0, m.name  # kg
        assert -0.001 <= m.x_start.v <= 1.0 and 0 < m.length.v <= 0.5, m.name
    for mat in I.MATERIALS.values():
        assert 1e8 < mat.E_xy.v < 3e11, mat.name  # Pa
        assert 1e6 < mat.sigma_t_xy.v < 3e9, mat.name


def test_total_mass():
    # stage-0 lift-off mass for G154, +200 g extra, 50 g nose ballast (docs/analysis/flight_loads.md)
    assert I.total_mass("g154_b50") == pytest.approx(1.117, abs=0.01)
    assert I.total_mass("f35") == pytest.approx(0.894, abs=0.01)


def test_every_value_has_source():
    for v in _all_values():
        assert v.source.strip(), v
        assert v.confidence in CONFIDENCE, v


def test_v1_holes():
    by = {j.name: j for j in I.JOINTS}
    for name in ("J7", "J8", "J9", "J10"):  # low_chute_ret and upper_retainer: Ø3.1 v1 insert holes
        assert by[name].hole == "ins31", name
    assert by["J11"].hole == "ins26"
    assert by["J6"].hole == "fit"  # separation joint: sliding fit, no screws


def test_effective_wall():
    # 2 mm wall, 2 perimeters per side of 0.42 mm, 15 % infill: 1.68 mm solid + 0.32 * 0.15
    t = I.effective_thickness(0.002, n_walls=2, line_w=0.00042, infill=0.15)
    assert t == pytest.approx(0.00168 + 0.00032 * 0.15, rel=1e-9)
    assert I.effective_thickness(0.0008, n_walls=2, line_w=0.00042, infill=0.15) == pytest.approx(0.0008)
