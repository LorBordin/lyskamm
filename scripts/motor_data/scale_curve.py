"""Scale a RASP .eng thrust curve to a given total impulse and average thrust.

    python scale_curve.py in.eng out.eng --impulse 200 --average 120 [--name X200]

Thrust is multiplied by f_F = F_avg / F_avg0 and time by f_t = (I / I0) / f_F (same curve shape).
Average thrust = I / burn time (last point of the curve). Propellant mass scales with the impulse (same Isp);
the case mass (total − propellant of the input) is kept. Diameter, length and delays are copied unchanged.
"""
import argparse


def read(path):
    hdr, pts, comments = None, [], []
    for line in open(path):
        s = line.strip()
        if not s or s.startswith(";"):
            comments.append(line.rstrip("\n"))
            continue
        if hdr is None:
            hdr = s.split()
        else:
            t, f = map(float, s.split()[:2])
            pts.append((t, f))
    return hdr, pts, comments


def impulse(pts):
    p = [(0.0, 0.0)] + pts if pts[0][0] > 0 else pts
    return sum((p[i + 1][0] - p[i][0]) * (p[i + 1][1] + p[i][1]) / 2 for i in range(len(p) - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"), ap.add_argument("dst")
    ap.add_argument("--impulse", type=float, required=True)
    ap.add_argument("--average", type=float, required=True)
    ap.add_argument("--name")
    a = ap.parse_args()
    hdr, pts, _ = read(a.src)
    I0 = impulse(pts)
    F0 = I0 / pts[-1][0]
    fF = a.average / F0
    ft = (a.impulse / I0) / fF
    prop0, tot0 = float(hdr[4]), float(hdr[5])
    prop = prop0 * a.impulse / I0
    name = a.name or f"S{a.impulse:.0f}-{a.average:.0f}"
    with open(a.dst, "w") as f:
        f.write(f"; scaled from {a.src}: thrust x{fF:.4f}, time x{ft:.4f} -> {a.impulse:.1f} Ns, "
                f"{a.average:.1f} N average (scale_curve.py)\n")
        f.write(f"{name} {hdr[1]} {hdr[2]} {hdr[3]} {prop:.4f} {tot0 - prop0 + prop:.4f} {hdr[6]}\n")
        for t, F in pts:
            f.write(f"{t * ft:.4f} {F * fF:.3f}\n")


if __name__ == "__main__":
    main()
