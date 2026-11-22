"""Figures for the FEM check (S pass 1, Task 10).

    cd scripts/structural && uv run python fem/figures.py <res dir> ../../docs/projects/S_structural/fem/figures

1. fem_wall_<J>.pdf/.png — outer wall around the worst screw hole, unrolled (arc length × x), at mid-wall radius:
   σ_zz (across layers) and τ_z, cases A (straight hole carries the screw) and B (+ countersink), at LC5 30 m/s.
2. fem_refinement.pdf/.png — governing values vs element size at the hole (h 0.4 / 0.2 / 0.1).
"""
import glob
import json
import math
import os
import sys

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.tri as mtri  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import summarize as Sm  # noqa: E402

ROW = {"J5": 343.75, "J8": 603.75}
R_MID, BAND = 28.6, 0.2          # mm: mid-radius of the straight hole part (r 28.0–28.8 loaded), band half-width


def read_inp_nodes(fn):
    X, m = {}, False
    with open(fn) as fh:
        for line in fh:
            if line.startswith("*NODE,"):
                m = True
                continue
            if line.startswith("*"):
                if m:
                    break
                continue
            if m:
                p = line.split(",")
                X[int(p[0])] = (float(p[1]), float(p[2]), float(p[3]))
    return X


def read_stress(fn):
    S, cur = {}, None
    with open(fn) as fh:
        for line in fh:
            if line.startswith(" -4"):
                cur = line.split()[1]
            elif line.startswith(" -1") and cur == "STRESS":
                S[int(line[3:13])] = [float(line[13 + 12 * i:25 + 12 * i]) for i in range(6)]
            elif line.startswith(" -3"):
                cur = None
    return S


def wall_field(res, tag, deg, row):
    X = read_inp_nodes(f"{res}/{tag}/job.inp")
    S = read_stress(f"{res}/{tag}/job.frd")
    ids = np.array(sorted(S))
    P = np.array([X[i] for i in ids])
    Sv = np.array([S[i] for i in ids])
    r = np.hypot(P[:, 0], P[:, 1])
    th = np.arctan2(P[:, 1], P[:, 0])
    a = math.radians(deg)
    dth = (th - a + np.pi) % (2 * np.pi) - np.pi
    s = R_MID * dth
    x = -P[:, 2]
    m = (abs(r - R_MID) < BAND) & (abs(s) < 5) & (abs(x - row) < 5)
    ct, st = np.cos(th[m]), np.sin(th[m])
    sxx, syy, szz, sxy, syz, szx = Sv[m].T
    tau = np.hypot(szx * ct + syz * st, -szx * st + syz * ct)
    return s[m], x[m], szz, tau


def plot_wall(res, out, j, F5):
    fig, axs = plt.subplots(2, 2, figsize=(9, 7.5), constrained_layout=True)
    for col, var in enumerate("AB"):
        case = f"{j}_outer_{var}"
        fn = sorted(glob.glob(f"{res}/{case}_h0.1_at*.json"))
        if not fn:
            continue
        d = json.load(open(fn[0]))
        tag = os.path.basename(fn[0])[:-5]
        s, x, szz, tau = wall_field(res, tag, d["refined_hole_deg"], ROW[j])
        tri = mtri.Triangulation(s, x)
        c = tri.triangles
        cs, cx = s[c].mean(axis=1), x[c].mean(axis=1)
        tri.set_mask(np.hypot(cs, cx - ROW[j]) < 1.1)            # the Ø2.2 hole
        for row, (f, name, key) in enumerate(((szz, "σ_zz (across layers)", "szz_max"),
                                              (tau, "τ_z (shear across layers)", "tau_z_max"))):
            ax = axs[row, col]
            allow = Sm.ALLOW[key][1]
            v = f * F5
            lim = max(allow / Sm.SF, np.percentile(np.abs(v), 99.5))
            if key == "szz_max":
                im = ax.tricontourf(tri, v, levels=np.linspace(-lim, lim, 25), cmap="RdBu_r", extend="both")
            else:
                im = ax.tricontourf(tri, v, levels=np.linspace(0, lim, 25), cmap="viridis", extend="max")
            ax.tricontour(tri, v, levels=[allow / Sm.SF], colors="k", linewidths=1.2)
            ax.add_patch(plt.Circle((0, ROW[j]), 1.1, fill=False, color="0.3"))
            ax.set_aspect("equal")
            ax.set_xlim(-5, 5)
            ax.set_ylim(ROW[j] - 5, ROW[j] + 5)
            ax.invert_yaxis()
            ax.set_title(f"{var}: {name}", fontsize=10)
            ax.set_xlabel("arc length at r = 28.6 (mm)")
            ax.set_ylabel("x from nose tip (mm)")
            cb = fig.colorbar(im, ax=ax, shrink=0.85)
            cb.set_label(f"MPa at LC5 ({F5:.0f} N/screw); black: allowable/1.5", fontsize=8)
    lab = {"J5": "J5 lower e-bay half-shell", "J8": "J8 mid_fuselage"}[j]
    fig.suptitle(f"{lab}: outer wall at the worst M2 hole (h 0.1 mm). Part end is toward "
                 f"{'larger' if j == 'J5' else 'smaller'} x.", fontsize=11)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}/fem_wall_{j}.{ext}", dpi=130)
    plt.close(fig)


def plot_refinement(rows, out):
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.6), constrained_layout=True)
    for ax, (key, (mode, _)) in zip(axs, Sm.ALLOW.items()):
        k = key if key == "s3_min" else key + "_avg"
        for case in Sm.LABEL:
            by_h = rows.get(case, {})
            hs = sorted(by_h)
            if len(hs) < 3:
                continue
            ax.plot(hs, [abs(by_h[h][k]) for h in hs], "o-", label=case)
        ax.set_xscale("log")
        ax.set_xticks([0.1, 0.2, 0.4], ["0.1", "0.2", "0.4"])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.invert_xaxis()
        ax.set_xlabel("element size at the hole h (mm)")
        ax.set_title(mode, fontsize=9)
        ax.set_ylabel("MPa per N of screw force")
        ax.set_ylim(bottom=0)
    axs[0].legend(fontsize=7)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}/fem_refinement.{ext}", dpi=130)
    plt.close(fig)


def main(res, out):
    os.makedirs(out, exist_ok=True)
    F = Sm.screw_forces()
    rows = {}
    for fn in glob.glob(os.path.join(res, "*_h*.json")):
        d = json.load(open(fn))
        rows.setdefault(d["case"], {})[d["h_fine"]] = d
    for j in ("J5", "J8"):
        plot_wall(res, out, j, F[(j, "LC5")])
    plot_refinement(rows, out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
