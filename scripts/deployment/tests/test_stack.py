import pytest
from lyskamm_d.stack import stack_positions, check_bay

# bay faces from lyskamm_asm (x from nose tip, mm): upper_closure aft 140.0, mid_closure 230.0 / 250.0,
# lower_closure_v2 fore 337.5
UPPER = (140.0, 230.0)
LOWER = (250.0, 337.5)


def test_stack_positions_accumulate():
    items = [("standoff", 40.0), ("disc", 2.5), ("standoff", 45.0)]
    assert stack_positions(250.0, items) == [(250.0, 290.0, "standoff"), (290.0, 292.5, "disc"),
                                             (292.5, 337.5, "standoff")]


def test_lower_bay_column_closes():
    # sub-layout 2 revised (2026-11-26): disc next to lower_closure_v2 (x 325-327.5)
    items = [("standoff", 40.0), ("standoff", 35.0), ("disc", 2.5), ("standoff", 10.0)]
    assert check_bay(LOWER, items) == pytest.approx(0.0, abs=0.2)


def test_upper_bay_column_closes():
    assert check_bay(UPPER, [("standoff", 45.0), ("standoff", 45.0)]) == pytest.approx(0.0, abs=0.2)


def test_standoff_lengths_must_be_multiples_of_5():
    with pytest.raises(ValueError):
        check_bay(UPPER, [("standoff", 42.0), ("standoff", 48.0)])
