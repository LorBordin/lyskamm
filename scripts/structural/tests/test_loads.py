import numpy as np
import pytest

from lyskamm_s import inputs as I
from lyskamm_s import loads as Ld


@pytest.mark.parametrize("cfg", I.DESIGN_CONFIGS)
@pytest.mark.parametrize("lc_name", ["LC2", "LC3"])
def test_shear_moment_close(cfg, lc_name):
    lc = Ld.load_case(lc_name, cfg)
    d = Ld.distribution(lc)
    n_tot = sum(abs(f) for _, f in Ld.lateral_forces(lc))
    L = d["x"][-1]
    assert abs(d["V"][-1]) < 1e-3 * n_tot
    assert abs(d["M"][-1]) < 1e-3 * n_tot * L
    assert np.max(np.abs(d["M"])) > 0.01  # something is actually loaded (N·m)


@pytest.mark.parametrize("cfg", I.DESIGN_CONFIGS)
def test_axial_thrust_jump(cfg):
    lc = Ld.load_case("LC1", cfg)
    d = Ld.distribution(lc)
    xb = I.CONFIGS[cfg].motor_x_start.v
    i = int(np.searchsorted(d["x"], xb))
    jump = d["P"][i - 2] - d["P"][i + 2]          # compression just ahead minus just behind the thrust face
    # airframe parts within ±2 mm add their own inertia; tolerance 1 %
    assert jump == pytest.approx(Ld.thrust_on_airframe(lc), rel=0.01)


@pytest.mark.parametrize("lc_name", ["LC1", "LC2", "LC3"])
def test_axial_zero_at_ends(lc_name):
    d = Ld.distribution(Ld.load_case(lc_name, "g154_b50"))
    scale = np.max(np.abs(d["P"]))
    assert abs(d["P"][0]) < 1e-3 * scale and abs(d["P"][-1]) < 1e-3 * scale


def test_boost_aft_joints_in_tension():
    jl = Ld.joint_loads(Ld.load_case("LC1", "g154_b50"))
    assert jl["J10"].P < 0 and jl["J11"].P < 0      # negative = tension
    assert jl["J9"].P > 0                            # ahead of the thrust face: compression


def test_worst_over_configs():
    w = Ld.design_joint_loads()
    for lc_name in ("LC1", "LC2", "LC3"):
        per_cfg = {c: Ld.joint_loads(Ld.load_case(lc_name, c)) for c in I.DESIGN_CONFIGS}
        for j in I.JOINTS:
            jl = w[(lc_name, j.name)]
            assert jl.M == pytest.approx(max(abs(per_cfg[c][j.name].M) for c in per_cfg))
            assert jl.P_comp == pytest.approx(max(max(per_cfg[c][j.name].P, 0) for c in per_cfg))
            assert jl.P_tens == pytest.approx(max(max(-per_cfg[c][j.name].P, 0) for c in per_cfg))


def test_lc2_burnout_mass():
    """LC2 is at burnout: motor case without propellant (review C4.8)."""
    import numpy as np
    assert I.total_mass("g154_b50", burnout=True) == pytest.approx(I.total_mass("g154_b50") - 0.134)
    lc2 = Ld.load_case("LC2", "g154_b50")
    assert lc2.burnout and not Ld.load_case("LC1", "g154_b50").burnout
    assert abs(Ld.joint_loads(lc2)["J5"].M) == pytest.approx(1.65, rel=0.03)
    d = Ld.distribution(lc2)
    fin = (d["x"] > 0.60) & (d["x"] < 0.70)
    assert float(np.min(d["M"][fin])) == pytest.approx(-1.28, rel=0.03)
    assert abs(Ld.joint_loads(Ld.load_case("LC2", "g154_b100"))["J5"].M) == pytest.approx(1.44, rel=0.03)


def test_coast_halves_explain_j6_tension():
    """J6 tension in the coast = D_front − (m_front/m)·D_tot (review C5.5)."""
    h = Ld.coast_halves("g154_b100")
    p = h["front"]["D"] - h["front"]["m"] / (h["front"]["m"] + h["aft"]["m"]) * (h["front"]["D"] + h["aft"]["D"])
    j6 = Ld.joint_loads(Ld.load_case("LC2", "g154_b100"))["J6"].P
    assert -j6 == pytest.approx(-p, rel=0.05) and p < 0          # tension (P compression +)
    assert h["aft"]["a"] > h["front"]["a"]                         # the aft half decelerates more
