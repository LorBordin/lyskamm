"""E-bay rod stack: standoffs, discs and closures along an M3 rod (x from the nose tip, mm).

Each bay is a continuous compression column between two closure faces: standoffs (aluminium hex, M3 F-F, threaded
through, lengths in multiples of 5 mm) and printed discs clamped between them. check_bay() returns the gap left
(positive = column too short) so a layout can be checked against the closure faces of the assembly.
"""

STANDOFF_STEP = 5.0


def stack_positions(x0: float, items: list[tuple[str, float]]) -> list[tuple[float, float, str]]:
    """(x_start, x_end, kind) of every item, stacked from x0 towards the tail."""
    out, x = [], x0
    for kind, length in items:
        out.append((x, x + length, kind))
        x += length
    return out


def check_bay(faces: tuple[float, float], items: list[tuple[str, float]]) -> float:
    """Gap (mm) between the end of the column and the aft closure face; raises on non-standard standoffs."""
    for kind, length in items:
        if kind == "standoff" and abs(length / STANDOFF_STEP - round(length / STANDOFF_STEP)) > 1e-9:
            raise ValueError(f"standoff length {length} is not a multiple of {STANDOFF_STEP} mm")
    return faces[1] - stack_positions(faces[0], items)[-1][1]
