"""Margins from the FEM results of run_fem.py (Task 10).

    cd scripts/structural && uv run python fem/summarize.py <res dir>  [> ../../docs/projects/S_structural/fem/results.md]

FEM is linear: stress per 1 N of screw force × the screw force of the load case (LC5 at 30 m/s, LC2) from
lyskamm_s. MS = allowable / (1.5 × stress) − 1 with the printed-material allowables of lyskamm_s.joints.
Governing values are averaged over a 0.4 mm sphere (one line width); raw nodal peaks are shown for reference.
"""
import glob
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lyskamm_s import joints as Jt, recovery as R  # noqa: E402

SF = Jt.SF
ALLOW = {  # MPa
    "szz_max": ("axial tension σ_zz (across layers)", Jt.asa_z() / 1e6),
    "stt_max": ("hoop tension σ_θθ (layer plane)", Jt.asa_xy() / 1e6),
    "tau_z_max": ("shear across layers τ_z", Jt.tau_z() / 1e6),
    "s3_min": ("compression −σ_3 (bearing)", Jt.bear_z() / 1e6),
}
LABEL = {
    "J5_outer_A": "J5 half-shell wall, straight hole only (A)",
    "J5_outer_B": "J5 half-shell wall, straight + countersink (B)",
    "J8_outer_A": "J8 mid_fuselage wall, straight hole only (A)",
    "J8_outer_B": "J8 mid_fuselage wall, straight + countersink (B)",
    "J5_insert": "J5 lower_closure_v2 insert boss (Ø2.6)",
    "J8_insert": "J8 low_chute_ret insert boss (Ø3.1)",
}


def screw_forces():
    out = {}
    for c in Jt.worst_per_mode(Jt.all_joint_checks()) + R.recovery_checks():
        j = c.item.split()[0]
        if j in ("J5", "J8") and c.mode == "outer wall bearing":
            out[(j, c.lc)] = c.load
    return out


def main(res_dir):
    F = screw_forces()
    rows = {}
    for fn in sorted(glob.glob(os.path.join(res_dir, "*_h*.json"))):
        d = json.load(open(fn))
        rows.setdefault(d["case"], {})[d["h_fine"]] = d
    print("| Case | h (mm) | tets | Mode | per N raw / avg (MPa) | LC5 avg (MPa) | allow (MPa) | MS LC5 | "
          "MS LC2 | v_lim (m/s) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for case in LABEL:
        if case not in rows:
            continue
        j = case[:2]
        f5, f2 = F[(j, "LC5")], F[(j, "LC2")]
        for h in sorted(rows[case], reverse=True):
            d = rows[case][h]
            for key, (mode, a) in ALLOW.items():
                if key == "s3_min":
                    raw, avg = abs(d["s3_min"]), abs(d["s3_min"])
                else:
                    raw, avg = d[key], d[key + "_avg"]
                ms5 = a / (SF * f5 * avg) - 1
                ms2 = a / (SF * f2 * avg) - 1
                vl = 30 * math.sqrt(a / (SF * f5 * avg))
                print(f"| {LABEL[case]} | {h} | {d['n_tets']} | {mode} | {raw:.3f} / {avg:.3f} | {f5 * avg:.1f} | "
                      f"{a:.1f} | {ms5:+.2f} | {ms2:+.2f} | {vl:.1f} |")
    # mesh convergence of the governing values (σ_3: raw nodal peak, the others averaged), per N of screw force.
    # Criterion (plan Task 10): change < 10 % on the last refinement (h 0.2 → 0.1).
    print("\nMesh refinement (MPa per N; criterion: |0.2 → 0.1| < 10 %):\n")
    print("| Case | Mode | h 0.4 | h 0.2 | h 0.1 | 0.4 → 0.2 | 0.2 → 0.1 | |")
    print("|---|---|---|---|---|---|---|---|")
    for case in LABEL:
        by_h = rows.get(case, {})
        hs = sorted(by_h, reverse=True)
        if len(hs) < 3:
            continue
        for key, (mode, _) in ALLOW.items():
            k = key if key == "s3_min" else key + "_avg"
            v = [abs(by_h[h][k]) for h in hs]
            c1, c2 = (v[1] - v[0]) / v[0], (v[2] - v[1]) / v[1]
            ok = "ok" if abs(c2) < 0.10 else "**> 10 %**"
            print(f"| {case} | {mode} | {v[0]:.3f} | {v[1]:.3f} | {v[2]:.3f} | {c1 * 100:+.1f} % | {c2 * 100:+.1f} % | "
                  f"{ok} |")


if __name__ == "__main__":
    main(sys.argv[1])
