import subprocess
import sys
from pathlib import Path

import pytest

from lyskamm_s import envelope as E

MOTORS = Path(__file__).resolve().parents[2] / "motor_data"


def test_sorted_by_ms():
    cs = E.all_checks()
    ms = [c.ms for c in cs]
    assert ms == sorted(ms) and len(cs) > 100


def test_load_factor_zero_ms():
    k = E.max_load_factor()
    # flutter (corrected formula + NACA airfoil, review C7.1/C7.2) is below the 1.5 criterion for the G154: k_v < 1;
    # deferred to the real motor tests (Lorenzo 2026-11-25). The other drivers keep the G154 inside.
    f = E.factors()
    assert f["v"][0] < 1.0 and f["a"][0] > 1.0 and f["q"][0] > 1.0
    m = min(E.scaled_ms(c, k) for c in E.all_checks() if E.driver(c))
    assert m == pytest.approx(0.0, abs=0.01)


def test_drivers():
    by = {E.driver(c) for c in E.all_checks()}
    assert {"a", "q", "v", None} <= by


def test_scale_curve(tmp_path):
    out = tmp_path / "x.eng"
    subprocess.run([sys.executable, str(MOTORS / "scale_curve.py"), str(MOTORS / "EXP_G154.eng"), str(out),
                    "--impulse", "200", "--average", "120", "--name", "X200"], check=True)
    t, f, hdr = E.read_eng(out)
    imp = sum((t[i + 1] - t[i]) * (f[i + 1] + f[i]) / 2 for i in range(len(t) - 1))
    assert imp == pytest.approx(200, rel=1e-3)
    assert imp / t[-1] == pytest.approx(120, rel=1e-3)
    assert hdr[0] == "X200" and float(hdr[4]) == pytest.approx(0.134 * 200 / 154, rel=1e-3)
