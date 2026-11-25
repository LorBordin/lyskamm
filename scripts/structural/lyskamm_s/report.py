"""Report generator (S pass 1, Task 11): every table and figure of the PDF, computed from the analysis modules.

    cd scripts/structural && uv run python -m lyskamm_s.report
    cd docs/projects/S_structural/report && xelatex structural_pass1.tex && xelatex structural_pass1.tex

Writes docs/projects/S_structural/report/generated/*.tex (tables, and numbers.tex: \\newcommand macros for every
number quoted in the hand-written text) and figures/*.pdf. The text (structural_pass1.tex) is written by hand and
only \\input's these files, so a change of an input value changes the PDF everywhere after a re-run.
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import aero, envelope as E, fins, joints as Jt, loads as Ld, recovery as R, rods  # noqa: E402
from . import inputs as I  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / "docs/projects/S_structural/report"
GEN = ROOT / "generated"
FIG = ROOT / "figures"
FEM_DIR = REPO / "docs/projects/S_structural/fem"
G0 = 9.80665
SF = Jt.SF

# colours (dataviz reference palette): categorical slots 1-2, status colours for margins
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
FAIL, TIGHT, OK = "#d03b3b", "#fab219", "#0ca30c"
INK, MUTED, GRID = "#222222", "#6b6b6b", "#dddddd"
CFG_STYLE = {"g154_b50": dict(color=C1, ls="-", label="G154, 50 g ballast"),
             "g154_b100": dict(color=C2, ls="--", label="G154, 100 g ballast")}
LC_TEXT = {"LC1": "LC1 boost", "LC2": "LC2 max q + gust", "LC3": "LC3 rail exit", "LC5": "LC5 recovery",
           "assembly": "assembly"}

# --------------------------------------------------------------------------------------------- LaTeX helpers
_UNI = {
    "σ": r"\ensuremath{\sigma}", "τ": r"\ensuremath{\tau}", "θ": r"\ensuremath{\theta}", "α": r"\ensuremath{\alpha}",
    "λ": r"\ensuremath{\lambda}", "ν": r"\ensuremath{\nu}", "ρ": r"\ensuremath{\rho}", "μ": r"\ensuremath{\mu}",
    "π": r"\ensuremath{\pi}", "Δ": r"\ensuremath{\Delta}", "Σ": r"\ensuremath{\Sigma}", "ε": r"\ensuremath{\varepsilon}",
    "²": r"\textsuperscript{2}", "³": r"\textsuperscript{3}", "⁴": r"\textsuperscript{4}",
    "→": r"\ensuremath{\rightarrow}", "≈": r"\ensuremath{\approx}", "≤": r"\ensuremath{\le}", "≥": r"\ensuremath{\ge}",
    "⟂": r"\ensuremath{\perp}", "√": r"\ensuremath{\surd}", "−": r"\ensuremath{-}", "×": r"\ensuremath{\times}",
    "±": r"\ensuremath{\pm}", "·": r"\ensuremath{\cdot}", "θ̈": r"\ensuremath{\ddot\theta}", "–": "--", "—": "---",
}


def tex(s: str) -> str:
    """Escape plain text for LaTeX (special characters, Greek and symbols the text font may lack)."""
    out = []
    for ch in str(s):
        if ch == "\\":
            out.append(r"\textbackslash{}")
        elif ch in "&%$#_{}":
            out.append("\\" + ch)
        elif ch == "~":
            out.append(r"\textasciitilde{}")
        elif ch == "^":
            out.append(r"\textasciicircum{}")
        else:
            out.append(_UNI.get(ch, ch))
    return "".join(out)


def ms_cell(ms: float) -> str:
    """Margin of safety, coloured: red < 0 (fails), amber 0-0.25 (tight)."""
    if math.isinf(ms):
        return r"$\infty$"
    if -0.005 < ms < 0:            # rounds to 0.00: show it as tight, never as a red "−0.00" (review C8.5)
        ms = 0.0
    s = f"{ms:+.2f}".replace("-", "$-$")
    if ms < 0:
        return r"\textcolor{fail}{\textbf{" + s + "}}"
    if ms < 0.25:
        return r"\textcolor{tight}{\textbf{" + s + "}}"
    if ms > 99:
        return "$>$99"
    return s


def num(x: float, d: int = 1) -> str:
    s = f"{x:.{d}f}"
    return s.replace("-", "$-$") if s.startswith("-") else s


def qty(v: float, unit: str) -> str:
    """A load or allowable in report units."""
    if unit == "N":
        return f"{v:.1f} N" if v < 1000 else f"{v:.0f} N"
    if unit == "Pa":
        if v < 1e5:
            return f"{v / 1e3:.1f} kPa"
        return f"{v / 1e6:.2f} MPa" if v < 1e7 else f"{v / 1e6:.0f} MPa"
    if unit == "m/s":
        return f"{v:.0f} m/s"
    return f"{v:.3g} {unit}"


def table(name: str, cols: str, head: list[str], rows: list[list[str]], caption: str = "", label: str = "",
          long: bool = False, size: str = r"\small", group_head: str = "") -> None:
    """Write generated/<name>.tex: a booktabs table (xltabular when long, so it can break across pages)."""
    cols = cols.replace("p{", r">{\raggedright\arraybackslash}p{")
    rows = [[c.replace("/", r"/\allowbreak{}").replace(r"\_", r"\_\allowbreak{}") if "$" not in c and "{" not in c[:1] else c for c in r] for r in rows]
    h = (group_head + "\n" if group_head else "") + " & ".join(head) + r" \\"
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    if long:
        s = (f"{{{size}\n\\begin{{xltabular}}{{\\linewidth}}{{{cols}}}\n"
             + (f"\\caption{{{caption}}}\\label{{{label}}}\\\\\n" if caption else "")
             + f"\\toprule\n{h}\n\\midrule\n\\endfirsthead\n\\toprule\n{h}\n\\midrule\n\\endhead\n"
             f"\\bottomrule\n\\endlastfoot\n{body}\n\\end{{xltabular}}}}\n")
    else:
        s = ("\\begin{table}[H]\\centering\n" + size + "\n"
             + (f"\\caption{{{caption}}}\\label{{{label}}}\n" if caption else "")
             + f"\\begin{{tabularx}}{{\\linewidth}}{{{cols}}}\n\\toprule\n{h}\n\\midrule\n{body}\n"
             "\\bottomrule\n\\end{tabularx}\n\\end{table}\n")
    (GEN / f"{name}.tex").write_text(s)


class Numbers:
    """\\newcommand macros for the numbers quoted in the text (letters-only names)."""

    def __init__(self):
        self.d: dict[str, str] = {}

    def __setitem__(self, k: str, v: str):
        assert k.isalpha(), k
        self.d[k] = v

    def write(self):
        (GEN / "numbers.tex").write_text(
            "% generated by lyskamm_s/report.py — do not edit\n"
            + "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(self.d.items())) + "\n")


NUM = Numbers()


# --------------------------------------------------------------------------------------------- inputs
def _show(v: I.Value) -> str:
    u, x = v.unit, v.v
    tol = v.tol
    if u == "m":
        s, t = f"{x * 1e3:.4g} mm", f"{tol * 1e3:.3g}"
    elif u == "m2":
        s, t = f"{x * 1e6:.4g} mm²", ""
    elif u == "kg":
        s, t = f"{x * 1e3:.4g} g", ""
    elif u == "Pa":
        s, t = (f"{x / 1e6:.4g} MPa", f"{tol / 1e6:.3g}") if x >= 1e5 else (f"{x / 1e3:.4g} kPa", "")
    elif u == "m/s2":
        s, t = f"{x / G0:.3g} g ({x:.4g} m/s²)", ""
    else:
        s, t = f"{x:.4g} {u if u != '-' else ''}".strip(), f"{tol:.3g}"
    if tol:
        s += f" ± {t}"
    return tex(s)


def _rows(prefix: str, ns: dict) -> list[list[str]]:
    out = []
    for k, v in ns.items():
        if isinstance(v, I.Value):
            out.append([tex(f"{prefix}{k}"), _show(v), tex(v.source + (f" ({v.note})" if v.note else "")), tex(v.confidence)])
    return out


def inputs_tables():
    rows = _rows("", vars(I.GEOMETRY)) + _rows("print ", I.PRINT) + _rows("knock-down ", I.KNOCKDOWN)
    for k in ("BAR_PRELOAD", "BAR_PRELOAD_FIRM", "LOWER_CLOSURE_WALLS", "EBAY_SHELL_CONTACT", "M3_HEAD_BEARING_AREA_NO_WASHER", "M3_HEAD_BEARING_AREA", "BUCKLING_KNOCKDOWN",
              "FIN_SECTION_SHELL_T", "MOTOR_TUBE_T", "SEPARATION_FRICTION", "FIN_T", "AIRFOIL_I_COEF", "M3_NUT_AF",
              "M3_CLEAR_D", "LOW_CHUTE_RET_PLATE_T", "PLATE_SKINS", "AFT_RETAINER_SCREWS", "GUST", "GUST_OVERSHOOT",
              "SAFETY_FACTOR", "FLUTTER_SPEED_FACTOR", "FIN_J_RATIO", "BULKHEAD_HOLE_R", "FEM_AVG_R"):
        rows += _rows("", {k.lower(): getattr(I, k)})
    rows += _rows("threaded rod ", I.THREADED_ROD) + _rows("standoff ", I.STANDOFF) + _rows("walls ", I.WALL_ZONES)
    rows += _rows("washer ", I.WASHERS) + _rows("bulkhead skin ", I.BULKHEAD_SKINS)
    rows += _rows("insert pull-out ", I.INSERT_PULLOUT) + _rows("recovery ", I.RECOVERY)
    for fin, d in I.FIN_ROOT.items():
        rows += _rows(f"{fin} ", d)
    table("inputs_general", r"p{0.22\linewidth}p{0.17\linewidth}X p{0.09\linewidth}",
          ["Input", "Value", "Source / note", "Confidence"], rows, long=True, size=r"\footnotesize",
          caption="General inputs (geometry, print settings, knock-downs, recovery).", label="tab:inputs-general")
    rows = []
    for key, m in I.MATERIALS.items():
        for f in ("E_xy", "E_z", "sigma_t_xy", "sigma_t_z", "sigma_b_xy", "sigma_b_z", "nu", "density", "G"):
            v = getattr(m, f)
            if v is not None:
                rows += _rows(f"{m.name}: ", {f: v})
    table("inputs_materials", r"p{0.25\linewidth}p{0.16\linewidth}X p{0.09\linewidth}",
          ["Material property", "Value", "Source / note", "Confidence"], rows, long=True, size=r"\footnotesize",
          caption="Material inputs (data-sheet mean ± scatter).", label="tab:inputs-materials")
    rows = []
    for c in I.CONFIGS.values():
        rows += _rows(f"{c.name} ", {k: getattr(c, k) for k in c.__dataclass_fields__ if isinstance(getattr(c, k), I.Value)})
    table("inputs_configs", r"p{0.25\linewidth}p{0.2\linewidth}X p{0.09\linewidth}",
          ["Configuration input", "Value", "Source", "Confidence"], rows, long=True, size=r"\footnotesize",
          caption="Flight configurations (stage-0 OpenRocket runs).", label="tab:inputs-configs")
    rows = [[tex(m.name), f"{m.x_start.v * 1e3 + 0.0:.1f}", f"{(m.x_start.v + m.length.v) * 1e3:.1f}",
             f"{m.mass.v * 1e3:.1f}", tex(m.mass.confidence)] for m in I.MASS_ITEMS]
    table("inputs_masses", r"X r r r l", ["Mass item", "from x (mm)", "to x (mm)", "mass (g)", "confidence"], rows,
          long=True, size=r"\footnotesize", caption="Mass items (weighed parts, spread uniformly over their length).",
          label="tab:inputs-masses")


# --------------------------------------------------------------------------------------------- rocket, stations
def stations_table():
    rows = []
    for j in I.JOINTS:
        rods_txt = {"carbon": "carbon rods", "alu": "alu bars", "none": "--"}[j.rods]
        hole = "sliding fit 25 mm" if j.hole == "fit" else f"Ø{j.hole_d.v * 1e3:.1f} / {j.insert_depth.v * 1e3:.2f}"
        rows.append([j.name, f"{j.x.v * 1e3:.1f}", tex(f"{j.upper} ↔ {j.lower}"),
                     "--" if j.screw_x is None else f"{j.screw_x.v * 1e3:.2f}", tex(hole),
                     f"{j.contact_area.v * 1e6:.0f}", rods_txt])
    table("stations", r"l r X r l r l", ["Joint", "x (mm)", "Upper part ↔ lower part".replace("↔", r"$\leftrightarrow$"),
                                          "screws x", "insert hole Ø / depth", "contact (mm²)".replace("²", r"\textsuperscript{2}"),
                                          "crossing"], rows, size=r"\footnotesize",
          caption="Joints from nose to tail (CAD survey, load\\_path.md). 8 radial M2 screws per joint, edge distance "
                  "3.75 mm, outer wall 2 mm with a 1.2 mm countersink.", label="tab:stations")


def _outer_radius(x: float) -> float:
    """Outer profile (mm): power-series nose (OpenRocket: length 120, shape 0.4), Ø60 body, Ø60 → Ø40 boat-tail."""
    if x <= 120:
        return 30 * (max(x, 0) / 120) ** 0.4
    x0, L, r1, r2 = aero.BT_X0 * 1e3, aero.BT_L * 1e3, aero.BT_D1 * 500, aero.BT_D2 * 500
    if x <= x0:
        return 30.0
    return r1 + (r2 - r1) * min((x - x0) / L, 1.0)


def fig_rocket():
    """Side view with the real outer profile, every part named, joints, rods/bars, CG/CP, thrust (review F2.1-F2.3)."""
    links = json.loads((I.DATA / "cad_links.json").read_text())
    fig, ax = plt.subplots(figsize=(10, 3.9), constrained_layout=True)
    xs = np.linspace(0, 868, 600)
    rs = np.array([_outer_radius(x) for x in xs])
    ax.fill_between(xs, -rs, rs, color="#e9eef5", lw=0)
    ax.plot(xs, rs, color=INK, lw=0.9)
    ax.plot(xs, -rs, color=INK, lw=0.9)
    ax.plot([868, 868], [-20, 20], color=INK, lw=0.9)
    body = [r for r in links if not r["name"].startswith(("carbon", "alu", "upper_fin", "lower_fin", "ebay_upper_b",
                                                          "ebay_lower_logo"))]
    names = {"ebay_upper_a": "e-bay upper", "ebay_lower_a": "e-bay lower", "parachute_seat": "parachute seat",
             "lower_closure": "lower_closure", "upper_closure": "upper_closure", "mid_closure": "mid_closure",
             "low_chute_ret": "low_chute_ret", "upper_retainer": "upper_retainer", "rear_transition": "rear transition",
             "lower_fuselage": "lower fuselage", "mid_fuselage": "mid fuselage", "nose_cone": "nose cone"}
    short = 0
    for r in sorted(body, key=lambda r: r["x_min"]):
        name = names.get(r["name"], r["name"])
        xm = (r["x_min"] + r["x_max"]) / 2
        if r["x_max"] - r["x_min"] > 60 and r["name"] != "rear_transition":
            ax.text(xm, 8, name, ha="center", va="center", fontsize=8, color=INK)
        else:                              # short parts: label below the body with a leader line
            y = -40 - 9 * (short % 2)
            short += 1
            ax.plot([xm, xm], [-31, y + 3], color=MUTED, lw=0.5)
            ax.text(xm, y, name, ha="center", va="top", fontsize=6.8, color=INK)
    for xa, xb, col, lab in ((383.5, 833.5, C1, "4 carbon rods"), (137.5, 237.5, C2, "alu bars"),
                             (243.0, 343.0, C2, None)):
        ax.plot([xa, xb], [-18, -18], color=col, lw=2.2, solid_capstyle="butt")
        if lab:
            ax.text(480 if xa > 380 else (xa + xb) / 2, -15, lab, ha="center", va="bottom", fontsize=7.5, color=col)
    for f, (x0, x1, cr, ct, sw) in {"upper": (607.1, 702.5, 90, 40, 50), "lower": (758.0, 821.5, 60, 30, 20)}.items():
        ax.add_patch(plt.Polygon([(x0, 30), (x0 + sw, 80), (x0 + sw + ct, 80), (x0 + cr, 30)], fc="#d9d9d9",
                                 ec=INK, lw=0.8))
    for j in I.JOINTS:
        x = j.x.v * 1e3
        r = _outer_radius(x)
        hot = j.name in ("J5", "J8")
        ax.plot([x, x], [-r, r], color=FAIL if hot else MUTED, lw=0.8, ls=":")
        dx = {"J1": -7, "J2": 7, "J4": 7, "J3": -7, "J5": -7, "J6": 7, "J7": -7, "J8": 7, "J9": -7, "J10": 7}.get(j.name, 0)
        ax.text(x + dx, 33, j.name, ha="center", fontsize=7.5, color=FAIL if hot else INK)
    d = Ld.distribution(Ld.load_case("LC2", "g154_b50"))
    xcg, xcp = d["x_cg"] * 1e3, aero.cp_location() * 1e3
    for xx, lab, mfc in ((xcg, "CG", INK), (xcp, "CP", "white")):
        ax.plot([xx], [-72], marker="o", ms=8, color=INK, mfc=mfc)
        ax.text(xx, -79, f"{lab} {xx:.0f}", ha="center", va="top", fontsize=8)
    ax.plot([710, 710], [-30, -62], color=FAIL, lw=0.8, ls=":")
    ax.annotate("", xy=(711, -62), xytext=(765, -62), arrowprops=dict(arrowstyle="-|>", color=FAIL, lw=1.6))
    ax.text(740, -66, "thrust on the bulkhead (x 710)", fontsize=7, ha="center", va="top", color=FAIL)
    ax.set_xlim(-10, 880)
    ax.set_ylim(-92, 90)
    ax.set_aspect("equal")
    ax.set_yticks([])
    ax.set_xlabel("x from the nose tip (mm)")
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    fig.savefig(FIG / "rocket.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------------------------- aero, load cases
def aero_tables():
    comps = aero.components_cna()
    rows = [[tex(n.replace("_", " ")), f"{x * 1e3:.1f}", num(k, 3)] for n, x, k in comps]
    rows.append([r"\textbf{whole rocket}", f"\\textbf{{{aero.cp_location() * 1e3:.1f}}}",
                 f"\\textbf{{{sum(k for *_, k in comps):.3f}}}"])
    table("aero", "X r r", ["Component", "CP x (mm)", r"$C_{N\alpha}$ (1/rad)"], rows,
          caption="Barrowman normal-force slopes (reference area of the Ø60 body) and centre of pressure.",
          label="tab:aero")
    NUM["CPx"] = f"{aero.cp_location() * 1e3:.0f}"
    NUM["CNatot"] = f"{sum(k for *_, k in comps):.1f}"
    for n, x, k in comps:
        NUM["CNa" + {"nose": "Nose", "upper_fins": "Upper", "lower_fins": "Lower", "boattail": "Boat"}[n]] = num(k, 2)


def loadcase_tables():
    rows = []
    for lcn in ("LC1", "LC2", "LC3"):
        for cfg in I.DESIGN_CONFIGS:
            lc = Ld.load_case(lcn, cfg)
            d = Ld.distribution(lc)
            lc1 = lcn == "LC1"        # v_max only sets the drag, q = 0 only means α = 0 (review C3.1)
            rows.append([LC_TEXT[lcn], CFG_STYLE[cfg]["label"], num(lc.a / G0, 1), "--" if lc1 else num(lc.v, 1),
                         "--" if lc1 else num(lc.q / 1e3, 2),
                         num(math.degrees(lc.alpha), 1), num(d["N"], 1), f"{d['x_cg'] * 1e3:.0f}",
                         num(Ld.thrust_on_airframe(lc), 0)])
            tag = lcn[-1] + ("A" if cfg == "g154_b50" else "B")
            NUM["acc" + _w(tag)] = num(lc.a / G0, 1)
            NUM["alpha" + _w(tag)] = num(math.degrees(lc.alpha), 1)
            NUM["q" + _w(tag)] = num(lc.q / 1e3, 2)
            NUM["N" + _w(tag)] = num(d["N"], 1)
            NUM["xcg" + _w(tag)] = f"{d['x_cg'] * 1e3:.0f}"
            NUM["Fb" + _w(tag)] = num(Ld.thrust_on_airframe(lc), 0)
            NUM["Pmax" + _w(tag)] = num(float(d["P"].max()), 0)
            NUM["Mmax" + _w(tag)] = num(float(np.abs(d["M"]).max()), 2)
            if lcn == "LC2":            # the two lobes of M (review C4.3): + in the lower e-bay, − at the upper-fin root
                ip, im = int(np.argmax(d["M"])), int(np.argmin(d["M"]))
                NUM["Mpos" + _w(tag)] = num(float(d["M"][ip]), 2)
                NUM["Mposx" + _w(tag)] = f"{d['x'][ip] * 1e3:.0f}"
                NUM["Mneg" + _w(tag)] = num(float(d["M"][im]), 2)
                NUM["Mnegx" + _w(tag)] = f"{d['x'][im] * 1e3:.0f}"
    table("loadcases", "l l r r r r r r r",
          ["Load case", "Configuration", r"$a$ (g)", r"$v$ (m/s)", r"$q$ (kPa)", r"$\alpha$ (°)", r"$N$ (N)",
           r"$x_{CG}$", r"$F_b$ (N)"], rows, size=r"\footnotesize",
          caption=r"Load cases as computed (unfactored). $a$ = axial acceleration (forward +; negative = coasting "
                  r"deceleration), $N$ = total aerodynamic normal force, $F_b$ = force of the motor on the "
                  r"upper\_retainer bulkhead. LC1: peak acceleration at low speed, $\alpha$ = 0; the drag is taken "
                  r"at $q_{max}$ (conservative).", label="tab:loadcases")
    w = Ld.design_joint_loads()
    rows = []
    for j in I.JOINTS:
        r = [j.name]
        for lcn in ("LC1", "LC2", "LC3"):
            v = w[(lcn, j.name)]
            r += [num(v.P_comp - v.P_tens if v.P_comp >= v.P_tens else -v.P_tens, 1), num(v.V, 1), num(v.M, 3)]
        rows.append(r)
    table("joint_loads", "l rrr rrr rrr",
          ["Joint"] + [r"$P$ (N)", r"$V$ (N)", r"$M$ (N\,m)"] * 3, rows, size=r"\footnotesize",
          group_head=r" & \multicolumn{3}{c}{LC1 boost} & \multicolumn{3}{c}{LC2 max q} & "
                     r"\multicolumn{3}{c}{LC3 rail exit} \\ \cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
          caption=r"Loads at each joint (read at the screw row), worst of the two configurations, unfactored. "
                  r"$P$: axial force, compression positive, negative = tension; $V$: shear; $M$: bending moment "
                  r"(magnitude; sign in Figure~\ref{fig:loads-lc2}).",
          label="tab:joint-loads")
    NUM["MfiveLCtwo"] = num(w[("LC2", "J5")].M, 2)
    NUM["PtfiveLCtwo"] = num(w[("LC2", "J5")].P_tens, 1)


def _w(tag: str) -> str:
    """'1A' → 'OneA' (macro names are letters only)."""
    return {"1": "One", "2": "Two", "3": "Three", "5": "Five"}[tag[0]] + tag[1:]


def fig_loads():
    for lcn in ("LC1", "LC2", "LC3"):
        npan = 1 if lcn == "LC1" else 3          # LC1: α = 0 → V = M = 0 (review C4.4)
        fig, axs = plt.subplots(npan, 1, figsize=(8, 2.6 if npan == 1 else 5.6), sharex=True, constrained_layout=True)
        axs = np.atleast_1d(axs)
        for cfg in I.DESIGN_CONFIGS:
            d = Ld.distribution(Ld.load_case(lcn, cfg))
            x = d["x"] * 1e3
            st = CFG_STYLE[cfg]
            axs[0].plot(x, d["P"], color=st["color"], ls=st["ls"], lw=1.6, label=st["label"])
            if npan == 3:
                axs[1].plot(x, d["V"], color=st["color"], ls=st["ls"], lw=1.6)
                axs[2].plot(x, d["M"], color=st["color"], ls=st["ls"], lw=1.6)
        for ax, lab in zip(axs, (r"axial force $P$ (N)" + "\ncompression +", r"shear $V$ (N)",
                                 r"bending moment $M$ (N m)")):
            ax.set_ylabel(lab)
            ax.axhline(0, color=MUTED, lw=0.6)
            ax.grid(True, color=GRID, lw=0.5)
            for j in I.JOINTS:
                ax.axvline(j.x.v * 1e3, color=MUTED, lw=0.5, ls=":")
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        ylim = axs[0].get_ylim()
        for j in I.JOINTS:
            axs[0].text(j.x.v * 1e3, ylim[1], j.name, fontsize=6.5, ha="center", va="bottom", color=MUTED)
        axs[0].legend(loc="upper left", frameon=False, fontsize=8)
        axs[-1].set_xlabel("x from the nose tip (mm)")
        axs[-1].set_xlim(0, 870)
        fig.suptitle(f"{LC_TEXT[lcn]}: loads along the rocket (unfactored)", fontsize=10)
        fig.savefig(FIG / f"loads_{lcn}.pdf")
        plt.close(fig)


def fig_lc2_forces():
    lc = Ld.load_case("LC2", "g154_b50")
    d = Ld.distribution(lc)
    mu = Ld._mu(I.mass_items(lc.config, lc.burnout))
    xc = 0.5 * (Ld.X[:-1] + Ld.X[1:])
    inertia = -mu * (d["a_y"] + d["theta_dd"] * (xc - d["x_cg"]))      # N per 1 mm cell
    fig, axs = plt.subplots(2, 1, figsize=(8, 4.6), sharex=True, constrained_layout=True,
                            gridspec_kw=dict(height_ratios=[1.3, 1]))
    ax = axs[0]
    fs = []
    for (n, x, k) in aero.components_cna():
        f = lc.q * aero.REF_AREA * k * lc.alpha
        fs.append(f)
        ax.annotate("", xy=(x * 1e3, f), xytext=(x * 1e3, 0), arrowprops=dict(arrowstyle="-|>", color=C1, lw=1.8))
        ax.text(x * 1e3 + (8 if n != "boattail" else -8), f * 0.55, f"{n.replace('_', ' ')}\n{f:+.1f} N", fontsize=7.5,
                color=INK, va="center", ha="left" if n != "boattail" else "right")
    bl = aero.body_lift_cn(lc.alpha, dx=0.01)
    blf = [lc.q * aero.REF_AREA * c for _, c in bl]
    ax.bar([x * 1e3 for x, _ in bl], blf, width=8, color=C3, alpha=0.8, label=f"body lift, spread along the body ({sum(blf):.1f} N in total, ≈ {sum(blf) / 87:.2f} N per 10 mm)")
    ax.plot([], [], color=C1, lw=1.8, label="Barrowman normal forces")
    ax.set_ylim(min(fs) * 1.6, max(fs) * 1.25)
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_ylabel("aerodynamic force (N)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.set_title(f"LC2, G154 50 g: q = {lc.q / 1e3:.1f} kPa, α = {math.degrees(lc.alpha):.1f}°; "
                 f"total normal force {d['N']:.1f} N", fontsize=9)
    ax = axs[1]
    ax.fill_between(xc * 1e3, inertia * 10, color=C2, alpha=0.6, lw=0)
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_ylabel("inertia force\n(N per 10 mm)")
    ax.set_xlabel("x from the nose tip (mm)")
    ax.set_xlim(0, 870)
    ax.text(10, ax.get_ylim()[0] * 0.85, "the rocket's mass resists the sideways push and the rotation it causes",
            fontsize=7.5, color=MUTED)
    for a_ in axs:
        a_.grid(True, color=GRID, lw=0.5)
        for s_ in ("top", "right"):
            a_.spines[s_].set_visible(False)
    fig.savefig(FIG / "lc2_forces.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------------------------- joints
_JMODES = ["contact bearing (compression)", "M2 screw shear", "outer wall bearing", "outer wall tear-out",
           "insert bearing", "insert tear-out", "coupler fit pressure (shear + bending)"]
_JHEAD = ["contact bearing", "M2 screw shear", "outer wall bearing", "outer wall tear-out", "insert bearing",
          "insert tear-out", "coupler fit"]


def joint_tables():
    flight = Jt.worst_per_mode(Jt.all_joint_checks())
    by = {(c.item.split()[0], c.mode): c for c in flight}
    rows = []
    for j in I.JOINTS:
        if j.hole == "fit":
            continue
        r = [j.name]
        for m in _JMODES:
            c = by.get((j.name, m))
            r.append("--" if c is None else ms_cell(c.ms) + r"\,{\tiny " + c.lc[-1] + "}")
        rows.append(r)
    table("joints_ms", "l" + "r" * 7, ["Joint"] + [r"\rotatebox{70}{" + h + "}" for h in _JHEAD], rows,
          size=r"\footnotesize",
          caption=r"Joints J1--J11 (except J6): smallest margin of safety per failure mode over LC1--LC3 "
                  r"(small digit: load case). Red: fails (MS $<$ 0); amber: tight (0--0.25).", label="tab:joints-ms")
    j6 = [c for c in flight if c.item.startswith("J6")]
    rows = [[tex(c.mode), c.lc, qty(c.load, c.unit), qty(c.allowable, c.unit), ms_cell(c.ms)] for c in j6]
    table("j6", "X l r r r", ["J6 separation joint: mode", "LC", "load", "allowable", "MS"], rows,
          caption="Separation joint J6 (sliding fit only, H5).", label="tab:j6")
    # numbers for the worked example (J5, LC2)
    j5 = next(j for j in I.JOINTS if j.name == "J5")
    w = Ld.design_joint_loads()[("LC2", "J5")]
    F = w.P_tens / 8 + Jt.screw_force_bending(w.M, 8, j5.screw_r.v)
    NUM["FfiveLCtwo"] = num(F, 1)
    oa = Jt.outer_allowables(j5)
    NUM["AllowBearOuter"] = num(oa["outer wall bearing"], 1)
    NUM["AllowTearOuter"] = num(oa["outer wall tear-out"], 1)
    NUM["MSfiveBear"] = num(oa["outer wall bearing"] / (SF * F) - 1, 2)
    ia = Jt.insert_allowables(j5)
    NUM["AllowInsBear"] = num(ia["insert bearing"], 0)
    NUM["AllowInsTear"] = num(ia["insert tear-out"], 0)
    NUM["AllowScrew"] = num(Jt.screw_shear_allowable(), 0)
    # worked example: the five screw modes of J5 in LC2 (review C5.4)
    modes = {"M2 screw shear": Jt.screw_shear_allowable(), **oa, **ia}
    rows = [[tex(m), num(F, 1) + " N", num(a, 1) + " N", ms_cell(a / (SF * F) - 1)] for m, a in modes.items()]
    table("j5_example", "X r r r", ["J5, LC2: mode", "screw force", "allowable", "MS"], rows,
          caption=f"Worked example: the most loaded screw of J5 in LC2 against every failure mode "
                  f"(MS = allowable / ({SF:g} × force) − 1).", label="tab:j5-example")
    # why J6 is in tension in the coast (review C5.5)
    h = Ld.coast_halves("g154_b100")
    rows = [[n, num(h[k]["m"] * 1e3, 0) + " g", num(h[k]["D"], 2) + " N", num(h[k]["a"], 1) + r" m/s\textsuperscript{2}"]
            for n, k in ((r"ahead of J6 (nose … lower\_closure)", "front"), ("behind J6 (parachute seat … tail)", "aft"))]
    table("j6_halves", "X r r r", [r"LC2, g154\_b100, burnout", "mass", "drag", "D/m + g"], rows,
          caption="Each half of the rocket in the coast at max q, as if it flew alone: the aft half has more drag per "
                  "unit mass, decelerates more and pulls away from the front half — J6 is in tension.",
          label="tab:j6-halves")
    m = h["front"]["m"] + h["aft"]["m"]
    NUM["JsixTension"] = num(-(h["front"]["D"] - h["front"]["m"] / m * (h["front"]["D"] + h["aft"]["D"])), 2)


def allowables_table():
    asa = I.MATERIALS["asa_cf"]
    kd = {k: v.v for k, v in I.KNOCKDOWN.items()}
    rows = [
        [r"tension across layers $\sigma_{z}$", f"{asa.sigma_t_z.v / 1e6:.0f} ± {asa.sigma_t_z.tol / 1e6:.0f}",
         r"$(\bar\sigma - 2s)\,k_p$", num(Jt.asa_z() / 1e6, 1)],
        [r"tension in the layer plane $\sigma_{xy}$", f"{asa.sigma_t_xy.v / 1e6:.0f} ± {asa.sigma_t_xy.tol / 1e6:.0f}",
         r"$(\bar\sigma - 2s)\,k_p$", num(Jt.asa_xy() / 1e6, 1)],
        [r"shear across layers $\tau_z$", "--", rf"${kd['shear_ratio']:.2f}\,\sigma_z$", num(Jt.tau_z() / 1e6, 1)],
        [r"bearing, axial $\sigma_{br,z}$", "--", rf"${kd['bearing_ratio']:.1f}\,\sigma_z$", num(Jt.bear_z() / 1e6, 1)],
        [r"bearing, radial $\sigma_{br,xy}$", "--", rf"${kd['bearing_ratio']:.1f}\,\sigma_{{xy}}$",
         num(Jt.bear_xy() / 1e6, 1)],
        [r"bending in the layer plane (bulkhead) $\sigma_{b,xy}$", f"{asa.sigma_b_xy.v / 1e6:.0f} ± {asa.sigma_b_xy.tol / 1e6:.0f}",
         r"$(\bar\sigma - 2s)\,k_p$", num(Jt.allow(asa.sigma_b_xy) / 1e6, 1)],
    ]
    table("allowables", "X r l r", ["ASA-CF allowable", "data sheet (MPa)", "rule", "allowable (MPa)"], rows,
          caption=r"Design allowables of the printed ASA-CF ($k_p$ = " + f"{kd['k_print']:g}" +
                  r", $s$ = data-sheet scatter). ±".replace("±", r"$\pm$") + " is the data-sheet scatter.",
          label="tab:allowables")
    NUM["AsaZ"] = num(Jt.asa_z() / 1e6, 1)
    NUM["AsaXY"] = num(Jt.asa_xy() / 1e6, 1)
    NUM["TauZ"] = num(Jt.tau_z() / 1e6, 1)
    NUM["BearZ"] = num(Jt.bear_z() / 1e6, 1)
    NUM["BearXY"] = num(Jt.bear_xy() / 1e6, 1)
    NUM["kprint"] = f"{kd['k_print']:g}"


# --------------------------------------------------------------------------------------------- walls, fins
def _check_rows(checks):
    return [[tex(c.item), tex(c.mode), c.lc, qty(c.load, c.unit), qty(c.allowable, c.unit), ms_cell(c.ms)]
            for c in checks]


def walls_tables():
    cs = Jt.worst_per_mode(rods.all_checks())
    table("walls", r"p{0.2\linewidth} X l r r r", ["Item", "Mode", "LC", "load", "allowable", "MS"],
          _check_rows(cs), size=r"\footnotesize",
          caption="Airframe sections, carbon rods, e-bay, thrust bulkhead and motor tube (worst load case per mode).",
          label="tab:walls")
    lim = rods.preload_limits()
    NUM["PreFloor"] = f"{lim['bar_end_floor']:.0f}"
    NUM["PreLowHead"] = f"{lim['lower_closure_head']:.0f}"
    NUM["PreUpHead"] = f"{lim['upper_closure_head']:.0f}"
    NUM["Preload"] = f"{I.BAR_PRELOAD.v:.0f}"
    NUM["BarFlight"] = f"{rods.bar_flight_force() * SF:.0f}"
    NUM["PreloadFirm"] = f"{I.BAR_PRELOAD_FIRM.v:.0f}"
    for c in cs:
        if c.item == "e-bay closure floor":
            NUM["MSfloor"] = num(c.ms, 2)
        if c.item == "e-bay aluminium bars" and c.mode.startswith("tension"):
            NUM["MSbars"] = num(c.ms, 2)
        if c.mode.startswith("plate bending"):
            NUM["MSbulk"] = num(c.ms, 1)
    NUM["WallEff"] = num(rods.WALL_EFF_2W, 2)
    NUM["RodShareMin"] = f"{min(rods.bending_share(x)[1] for x in rods.SX if rods.CARBON_ZONE[0] <= x <= rods.CARBON_ZONE[1]) * 100:.0f}"
    NUM["RodShareUnbMin"] = f"{min(rods.bending_share(x, False)[1] for x in rods.SX if rods.CARBON_ZONE[0] <= x <= rods.CARBON_ZONE[1]) * 100:.0f}"
    NUM["RodShareUnbMax"] = f"{max(rods.bending_share(x, False)[1] for x in rods.SX if rods.CARBON_ZONE[0] <= x <= rods.CARBON_ZONE[1]) * 100:.0f}"
    NUM["RodShareFin"] = f"{rods.bending_share(0.720)[1] * 100:.0f}"
    NUM["RodShareBay"] = f"{rods.bending_share(0.500)[1] * 100:.0f}"


def fig_bending_share():
    xs = np.arange(0.385, 0.833, 0.002)
    sh = [rods.bending_share(x)[1] * 100 for x in xs]
    su = [rods.bending_share(x, bonded=False)[1] * 100 for x in xs]
    fig, ax = plt.subplots(figsize=(8, 2.6), constrained_layout=True)
    ax.fill_between(xs * 1e3, su, sh, color=C1, alpha=0.15, lw=0, label="real share lies in between")
    ax.plot(xs * 1e3, sh, color=C1, lw=1.8, label="rods fully bonded to the shell (upper bound)")
    ax.plot(xs * 1e3, su, color=C1, lw=1.2, ls="--", label="rods free to slide (lower bound)")
    ax.legend(frameon=False, fontsize=7, loc="center left")
    ax.set_ylim(0, 100)
    ax.set_xlim(370, 850)
    ax.set_ylabel("rods' share of\nbending (%)")
    ax.set_xlabel("x from the nose tip (mm)")
    ax.grid(True, color=GRID, lw=0.5)
    for j in I.JOINTS[6:]:
        ax.axvline(j.x.v * 1e3, color=MUTED, lw=0.5, ls=":")
        dx = {"J7": -6, "J8": 6, "J9": -7, "J10": 7}.get(j.name, 0)       # pairs 5 mm apart (review C6.3)
        ax.text(j.x.v * 1e3 + dx, 101, j.name, fontsize=6.5, ha="center", va="bottom", color=MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.savefig(FIG / "bending_share.pdf")
    plt.close(fig)


def fins_table():
    cs = fins.fin_checks()
    table("fins", r"p{0.14\linewidth} X l r r r", ["Fin set", "Mode", "LC", "load", "allowable / limit", "MS"],
          _check_rows([c for c in cs if c.lc != "LC3"]), size=r"\footnotesize",
          caption=r"Fins: flutter (load = max speed, limit = flutter speed, factor 1.5 on speed; NACA 00xx torsion "
                  r"factor) and root bending, LC2. LC3 (rail exit) loads are more than 10 times smaller.",
          label="tab:fins")
    for c in cs:
        if c.mode.startswith("flutter"):
            k = "Upper" if c.item.startswith("upper") else "Lower"
            NUM["Vf" + k] = f"{c.allowable:.0f}"
            NUM["MSflut" + k] = num(c.ms, 2)
    petg = I.MATERIALS["petg_cf"]
    NUM["Gfin"] = f"{petg.G.v / 1e6:.0f}"
    NUM["Gxy"] = f"{petg.E_xy.v / (2 * (1 + petg.nu.v)) / 1e6:.0f}"
    NUM["Vmax"] = f"{I.CONFIGS['g154_b50'].v_max.v:.0f}"
    # G needed for MS = 0 on the upper fins: V_f ∝ √G
    up = next(c for c in cs if c.item == "upper_fins" and c.mode.startswith("flutter"))
    NUM["Gneeded"] = f"{petg.G.v * (I.FLUTTER_SPEED_FACTOR.v * up.load / up.allowable) ** 2 / 1e6:.0f}"
    NUM["VflutLim"] = f"{up.allowable / I.FLUTTER_SPEED_FACTOR.v:.0f}"
    NUM["MSflutUpperQ"] = num((up.allowable / (I.FLUTTER_SPEED_FACTOR.v * up.load)) ** 2 - 1, 2)
    NUM["VfF"] = f"{I.CONFIGS['f35'].v_max.v:.0f}"
    NUM["MSflutFthirtyfive"] = num(up.allowable / (I.FLUTTER_SPEED_FACTOR.v * I.CONFIGS['f35'].v_max.v) - 1, 2)
    NUM["Jratio"] = num(I.FIN_J_RATIO.v, 3)


# --------------------------------------------------------------------------------------------- recovery
def recovery_tables():
    v = I.RECOVERY["v_open"].v
    F = R.opening_force(v)
    NUM["Fopen"] = f"{F:.0f}"
    NUM["Vopen"] = f"{v:.0f}"
    cs = R.recovery_checks(v)
    anchors = [c for c in cs if not c.item.startswith("J")]
    table("recovery_anchors", r"p{0.25\linewidth} X r r r", ["Item", "Mode", "load", "allowable", "MS"],
          [r[:2] + r[3:] for r in _check_rows(anchors)], size=r"\footnotesize",
          caption=f"Recovery (LC5, {v:.0f} m/s): shock-cord anchors, e-bay bars, aft motor retainer.",
          label="tab:recovery-anchors")
    # joint axial forces and the weakest mode per joint
    worst: dict[str, tuple[float, float]] = {}
    for cfg in I.DESIGN_CONFIGS:
        for name, (Pc, Pt) in R.joint_axial(cfg, F).items():
            a, b = worst.get(name, (0.0, 0.0))
            worst[name] = (max(a, Pc), max(b, Pt))
    jc = Jt.worst_per_mode([c for c in cs if c.item.startswith("J")])
    rows = []
    for j in I.JOINTS:
        if j.name not in worst:
            continue
        mine = [c for c in jc if c.item.split()[0] == j.name]
        if not mine:
            continue
        c = min(mine, key=lambda c: c.ms)
        Pc, Pt = worst[j.name]
        Fs = Pt / j.n_screws
        rows.append([j.name, num(Pt, 0) if Pt else "--", num(Pc, 0) if Pc else "--",
                     num(Fs, 1) if Pt else "--", tex(c.mode), ms_cell(c.ms), f"{R.speed_limit(c, v):.1f}"])
    table("recovery_joints", "l r r r X r r",
          ["Joint", "tension (N)", "compr. (N)", "per screw (N)", "weakest mode", "MS", r"$v_{lim}$ (m/s)"], rows,
          size=r"\footnotesize",
          caption=f"Recovery (LC5, {v:.0f} m/s, {F:.0f} N on one anchor): axial force in each joint and its weakest "
                  r"mode. $v_{lim}$ = opening speed at which the margin reaches 0.", label="tab:recovery-joints")
    lim = R.speed_limits(v)
    NUM["VlimMin"] = f"{lim[0][1]:.1f}"
    NUM["VlimMinItem"] = tex(lim[0][0].split()[0])


def fig_vlim():
    v = I.RECOVERY["v_open"].v
    lim = [r for r in R.speed_limits(v) if r[1] < 60]
    fig, ax = plt.subplots(figsize=(8, 4.6), constrained_layout=True)
    ys = np.arange(len(lim))[::-1]
    ax.axvspan(0, 6, color=OK, alpha=0.15, lw=0, label="nominal opening (apogee, 1–6 m/s)")
    for y, (item, vl, mode) in zip(ys, lim):
        col = FAIL if vl < v else OK
        ax.barh(y, vl, height=0.62, color=col)
        ax.text(vl + 0.6, y, f"{vl:.1f}", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(ys, [f"{i} — {m}" for i, _, m in lim], fontsize=7.5)
    ax.axvline(v, color=INK, lw=1.2)
    ax.text(v + 0.4, ys[0] + 0.7, f"fault case {v:.0f} m/s", fontsize=7.5, color=INK)
    for vv, lab in ((10, "1 s late"), (19, "2 s late")):
        ax.axvline(vv, color=MUTED, lw=0.8, ls="--")
        ax.text(vv + 0.4, -0.65, lab, fontsize=7, color=MUTED)
    ax.set_xlabel("largest parachute opening speed with MS ≥ 0 (m/s)")
    ax.set_xlim(0, 62)
    ax.set_ylim(-0.8, len(lim) + 0.4)
    from matplotlib.patches import Patch
    h = ax.get_legend_handles_labels()[0] + [Patch(color=FAIL, label=f"below the {v:.0f} m/s fault case"),
                                             Patch(color=OK, label=f"holds {v:.0f} m/s")]
    fig.legend(handles=h, frameon=False, fontsize=7.5, loc="outside lower center", ncol=3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.savefig(FIG / "recovery_vlim.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------------------------- margins, envelope
def rec_fail_count(checks) -> int:
    """Recovery checks that fail at the LC5 fault speed and print red (ms_cell shows −0.005 < MS < 0 as 0.00)."""
    return sum(1 for c in checks if c.lc == "LC5" and c.ms <= -0.005)


def sweep_verdict(over: list[str]) -> str:
    """Structure column of the sweep: a/q limits, and flutter shown separately (deferred, C7.2)."""
    no_flut = [k for k in over if k != "v"]
    if "v" not in over:
        return "OK" if not no_flut else r"\textcolor{fail}{over " + ", ".join(no_flut) + "}"
    base = "a, q OK" if not no_flut else r"\textcolor{fail}{over " + ", ".join(no_flut) + "}"
    return base + r" \textcolor{tight}{+ flutter}"


def _driver(c):
    return {"a": "a", "q": "q", "v": "v"}.get(E.driver(c), "--")


def margin_tables():
    allc = Jt.worst_per_mode(E.all_checks())
    NUM["Nchecks"] = str(len(allc))
    NUM["Nfail"] = str(sum(c.ms < 0 for c in allc))
    NUM["NfailRec"] = str(rec_fail_count(allc))
    na = Jt.worst_per_mode([c for c in E.all_checks() if c.lc != "LC5"])   # recovery ranked by v_lim (C10.5)
    rows = [[ms_cell(c.ms), tex(c.item), tex(c.mode), c.lc, _driver(c), qty(c.load, c.unit),
             qty(c.allowable, c.unit)] for c in na[:25]]
    table("margins", r"r p{0.22\linewidth} X l c r r",
          ["MS", "Item", "Mode", "LC", "driver", "load", "allowable"], rows, size=r"\footnotesize", long=True,
          caption=r"The 25 lowest margins of the flight and assembly checks (" + str(len(na)) + r" of "
                  + str(len(allc)) + r"; worst load case per item and mode; recovery: Table~\ref{tab:margins-rec}). "
                  r"Load unfactored; MS = allowable / (1.5 $\times$ load) $-$ 1 (1.0 for assembly). Driver: what "
                  r"scales the load with a bigger motor (a = acceleration, q = dynamic pressure, v = speed).",
          label="tab:margins")
    v = I.RECOVERY["v_open"].v
    rows = [[f"{vl:.1f}", tex(item), tex(mode), f"{R.opening_force(vl):.0f}"] for item, vl, mode in R.speed_limits(v)[:12]]
    table("margins_rec", r"r p{0.3\linewidth} X r", [r"$v_{lim}$ (m/s)", "Item", "Weakest mode", r"$F$ (N)"], rows,
          size=r"\footnotesize", caption=r"Recovery: the 12 lowest parachute opening speeds at which an item reaches "
          r"MS = 0 (force $F$ on one anchor at that speed; nominal opening at apogee: 1--6 m/s, "
          + f"{R.opening_force(6.0):.0f}" + r" N).", label="tab:margins-rec")
    fl = Jt.worst_per_mode([c for c in E.all_checks() if c.lc in ("LC1", "LC2", "LC3")])
    rows = [[ms_cell(c.ms), tex(c.item), tex(c.mode), c.lc, _driver(c), qty(c.load, c.unit),
             qty(c.allowable, c.unit)] for c in fl[:15]]
    table("margins_flight", r"r p{0.22\linewidth} X l c r r",
          ["MS", "Item", "Mode", "LC", "driver", "load", "allowable"], rows, size=r"\footnotesize", long=True,
          caption="The 15 lowest margins under flight loads only (LC1--LC3, flutter).", label="tab:margins-flight")
    NUM["MSflightMin"] = num(fl[0].ms, 2)
    NUM["MSflightMinItem"] = tex(fl[0].item)
    j5 = next(c for c in fl if c.item.startswith("J5") and c.mode == "outer wall bearing")
    NUM["MSfiveLCtwo"] = num(j5.ms, 2)
    rec = [c for c in allc if c.lc == "LC5"]
    NUM["MSrecMin"] = num(rec[0].ms, 2)


def fig_margins():
    allc = Jt.worst_per_mode([c for c in E.all_checks() if c.lc != "LC5"])[:20]
    fig, ax = plt.subplots(figsize=(9, 5.4), constrained_layout=True)
    ys = np.arange(len(allc))[::-1]
    for y, c in zip(ys, allc):
        col = FAIL if c.ms < 0 else TIGHT if c.ms < 0.25 else OK
        ax.barh(y, c.ms, height=0.62, color=col)
        if c.ms < 3.0:
            ax.text(max(c.ms, 0) + 0.03, y, f"{c.ms:+.2f}  {c.lc}", va="center", ha="left", fontsize=7, color=INK)
        else:
            ax.text(3.55, y, f"{c.ms:+.2f}  {c.lc}", va="center", ha="right", fontsize=7, color="white")
    lab = [f"{c.item.split('/')[0]} — {c.mode}" for c in allc]
    ax.set_yticks(ys, [t if len(t) < 62 else t[:59] + "…" for t in lab], fontsize=6.8)
    ax.axvline(0, color=INK, lw=1)
    ax.set_xlabel("margin of safety MS  (< 0: fails with the 1.5 factor)")
    ax.set_xlim(min(-0.5, min(c.ms for c in allc) - 0.1), 3.6)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=col, label=lab) for col, lab in
                        ((FAIL, "fails (MS < 0)"), (TIGHT, "tight (0–0.25)"), (OK, "OK"))],
               frameon=False, fontsize=7.5, loc="outside lower center", ncol=3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.savefig(FIG / "margins.pdf")
    plt.close(fig)


def envelope_tables():
    f = E.factors()
    env = E.envelope()
    cfg = [I.CONFIGS[c] for c in I.DESIGN_CONFIGS]
    a, q, v = (max(c.a_max.v for c in cfg), max(c.q_max.v for c in cfg), max(c.v_max.v for c in cfg))
    rows = [
        ["a (boost, rail exit)", num(f["a"][0], 2), tex(f"{f['a'][1].item}, {f['a'][1].mode} ({f['a'][1].lc})"),
         f"{a / G0:.1f} g", f"{env['a_max'] / G0:.0f} g, ≈ {env['peak_thrust']:.0f} N".replace("≈", r"$\approx$")],
        ["q (max q + gust)", num(f["q"][0], 2), tex(f"{f['q'][1].item}, {f['q'][1].mode} ({f['q'][1].lc})"),
         f"{q / 1e3:.1f} kPa", f"{env['q_max'] / 1e3:.1f} kPa"],
        ["v (flutter)", num(f["v"][0], 2) + f" on q ({math.sqrt(f['v'][0]):.2f} on v)",
         tex(f"{f['v'][1].item}, {f['v'][1].mode}"), f"{v:.0f} m/s", f"{env['v_max']:.0f} m/s"],
    ]
    table("envelope", r"l l X r r", ["Driver", r"$k$", "set by", "G154 value", "largest allowed"], rows,
          size=r"\footnotesize", caption=r"Motor envelope: the largest factor $k$ on each motor-driven load with all "
                                         r"margins $\ge 0$.", label="tab:envelope")
    NUM["ka"] = num(f["a"][0], 1)
    NUM["kq"] = num(f["q"][0], 2)
    NUM["kv"] = num(f["v"][0], 2)
    NUM["qlim"] = num(env["q_max"] / 1e3, 1)
    NUM["vlimflut"] = f"{env['v_max']:.0f}"
    NUM["thrustlim"] = f"{env['peak_thrust']:.0f}"
    NUM["qdesign"] = num(q / 1e3, 1)
    sweep = json.loads((I.DATA / "envelope_sweep.json").read_text())
    rows = []
    for r in sweep:
        verdict = sweep_verdict(E.verdict(r, env))   # recomputed against the current limits
        stab = num(r["stab"], 2) if r["stab"] >= 1.0 else r"\textcolor{tight}{" + num(r["stab"], 2) + "}"
        rows.append([f"{r['impulse']:.0f}", f"{r['average']:.0f}", num(r["a_max"] / G0, 1), num(r["q_max"] / 1e3, 1),
                     f"{r['v_max']:.0f}", num(r["mach"], 2), stab, f"{r['apogee']:.0f}", verdict])
    table("sweep", "r r r r r r r r l",
          ["impulse (Ns)", "average (N)", r"$a_{max}$ (g)", r"$q_{max}$ (kPa)", r"$v_{max}$", "Mach",
           "stab. (cal)", "apogee (m)", "structure"], rows, long=True, size=r"\scriptsize",
          caption=r"Scaled G154 curves flown in OpenRocket (Sim.java; +200 g, 50 g ballast, 2 m rail). Structure: "
                  r"acceleration and dynamic-pressure limits (red if exceeded); + flutter: $v_{max}$ above the flutter "
                  r"limit $V_f/1.5$ with the assumed $G$ (deferred to the motor tests). Amber stability: below 1 "
                  r"caliber.", label="tab:sweep")


def fig_envelope():
    sweep = json.loads((I.DATA / "envelope_sweep.json").read_text())
    env = E.envelope()
    qlim = env["q_max"] / 1e3
    avgs = sorted({r["average"] for r in sweep})
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.3), constrained_layout=True)
    cols = ["#9ec5f4", "#5598e7", C1, "#1c5cab", "#0d366b"]          # one-hue ramp: average thrust (ordered)
    for col, avg in zip(cols, avgs):
        rs = sorted((r for r in sweep if r["average"] == avg), key=lambda r: r["impulse"])
        axs[0].plot([r["impulse"] for r in rs], [r["q_max"] / 1e3 for r in rs], "o-", color=col, ms=4, lw=1.4,
                    label=f"{avg:.0f} N")
        axs[1].plot([r["impulse"] for r in rs], [r["v_max"] for r in rs], "o-", color=col, ms=4, lw=1.4)
        axs[2].plot([r["impulse"] for r in rs], [r["stab"] for r in rs], "o-", color=col, ms=4, lw=1.4)
    axs[0].axhline(qlim, color=FAIL, lw=1.4)
    axs[0].text(298, qlim - 1.5, f"structural limit q = {qlim:.1f} kPa", color=FAIL, fontsize=7.5, ha="right")
    axs[0].set_ylabel("max dynamic pressure q (kPa)")
    axs[1].axhline(env["v_max"], color=TIGHT, lw=1.4)
    axs[1].text(152, env["v_max"] + 2, f"flutter limit V_f/1.5 = {env['v_max']:.0f} m/s (assumed G)", color=INK,
                fontsize=7.5)
    axs[1].set_ylabel("max speed (m/s)")
    axs[2].axhline(1.0, color=TIGHT, lw=1.4)
    axs[2].text(152, 1.02, "1 caliber", color=INK, fontsize=7.5)
    axs[2].set_ylabel("stability at rail exit (cal)")
    axs[0].legend(title="average thrust", frameon=False, fontsize=7, title_fontsize=7.5)
    for ax in axs:
        ax.set_xlabel("total impulse (Ns)")
        ax.grid(True, color=GRID, lw=0.5)
        ax.axvline(154, color=MUTED, lw=0.8, ls="--")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0].text(156, axs[0].get_ylim()[0] + 0.5, "G154", fontsize=7, color=MUTED)
    fig.savefig(FIG / "envelope.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------------------------- FEM
_FEM_LABEL = {
    "J5_outer_A": "J5 half-shell wall, A", "J5_outer_B": "J5 half-shell wall, B",
    "J8_outer_A": "J8 mid\\_fuselage wall, A", "J8_outer_B": "J8 mid\\_fuselage wall, B",
    "J5_insert": "J5 lower\\_closure insert boss", "J8_insert": "J8 low\\_chute\\_ret insert boss",
}


def _fem_forces():
    out = {}
    for c in Jt.worst_per_mode(Jt.all_joint_checks()) + R.recovery_checks():
        j = c.item.split()[0]
        if j in ("J5", "J8") and c.mode == "outer wall bearing":
            out[(j, c.lc)] = c.load
    return out


def fem_tables():
    data = {}
    for fn in sorted((FEM_DIR / "data").glob("*_h0.1_*.json")):
        d = json.loads(fn.read_text())
        data[d["case"]] = d
    if not data:
        return
    allow = {"szz": Jt.asa_z(), "tau": Jt.tau_z(), "s3": Jt.bear_z()}
    F = _fem_forces()
    rows = []
    for case, lab in _FEM_LABEL.items():
        d = data[case]
        j = case[:2]
        # bearing: averaged like the others where the run has it (inserts, v2), else the raw peak (review C9.2)
        st = {"szz": d["szz_max_avg"], "tau": d["tau_z_max_avg"], "s3": abs(d.get("s3_min_avg", d["s3_min"]))}
        ms5 = {k: allow[k] / (SF * F[(j, "LC5")] * st[k] * 1e6) - 1 for k in st}
        ms2 = {k: allow[k] / (SF * F[(j, "LC2")] * st[k] * 1e6) - 1 for k in st}
        k5 = min(ms5, key=ms5.get)
        name = {"szz": "tension across layers", "tau": "shear across layers", "s3": "bearing"}[k5]
        vl = 30 * math.sqrt(1 + ms5[k5])
        rows.append([lab, num(st["szz"], 3), num(st["tau"], 3), num(st["s3"], 3), name, ms_cell(ms5[k5]),
                     ms_cell(min(ms2.values())), f"{vl:.1f}"])
        if case == "J5_outer_A":
            NUM["FEMmsTwo"] = num(min(ms2.values()), 2)
            NUM["FEMvlim"] = f"{vl:.1f}"
        if case == "J5_outer_B":
            NUM["FEMmsTwoB"] = num(min(ms2.values()), 2)
            NUM["FEMvlimB"] = f"{vl:.1f}"
    table("fem", r"p{0.24\linewidth} r r r X r r r",
          ["Case (h 0.1 mm)", r"$\sigma_{zz}$", r"$\tau_z$", r"$-\sigma_3$", "worst mode", "MS LC5", "MS LC2",
           r"$v_{lim}$"], rows, size=r"\footnotesize",
          caption=r"FEM results: stresses in MPa per newton of screw force (governing values averaged over a "
                  r"0.4 mm sphere; $-\sigma_3$: raw peak for the walls, averaged for the insert bosses), margins "
                  r"with the screw forces of LC5 (30 m/s) and LC2.",
          label="tab:fem")
    g = I.GEOMETRY
    h_bear = 1 / (g.m2_d.v * g.outer_bearing_t.v) / 1e6
    t_to = g.outer_bearing_t.v + 0.5 * g.countersink_depth.v
    h_tear = 1 / (2 * (0.00375 - g.m2_clear_d.v / 2) * t_to) / 1e6
    D, L = g.insert_od.v, g.insert_len.v
    h_ib = 1 / (D * L) / 1e6
    h_it = 1 / (2 * (0.00375 - D / 2) * L) / 1e6

    def r(c, k):
        return data[c][k] if k != "s3" else abs(data[c]["s3_min"])

    rows = [
        ["outer wall bearing", r"$F/(d\,t_b)$", num(h_bear, 3), f"{r('J5_outer_A', 's3'):.3f} / {r('J8_outer_A', 's3'):.3f}",
         f"{r('J5_outer_B', 's3'):.3f} / {r('J8_outer_B', 's3'):.3f}"],
        ["outer wall tear-out shear", r"$F/(2(e-d/2)t)$", num(h_tear, 3),
         f"{r('J5_outer_A', 'tau_z_max_avg'):.3f} / {r('J8_outer_A', 'tau_z_max_avg'):.3f}",
         f"{r('J5_outer_B', 'tau_z_max_avg'):.3f} / {r('J8_outer_B', 'tau_z_max_avg'):.3f}"],
        ["net tension across layers", "(none)", "--",
         f"{r('J5_outer_A', 'szz_max_avg'):.3f} / {r('J8_outer_A', 'szz_max_avg'):.3f}",
         f"{r('J5_outer_B', 'szz_max_avg'):.3f} / {r('J8_outer_B', 'szz_max_avg'):.3f}"],
        ["insert bearing", r"$F/(D\,L)$", num(h_ib, 3), f"{r('J5_insert', 's3'):.3f} / {r('J8_insert', 's3'):.3f}", "--"],
        ["insert tear-out shear", r"$F/(2(e-D/2)L)$", num(h_it, 3),
         f"{r('J5_insert', 'tau_z_max_avg'):.3f} / {r('J8_insert', 'tau_z_max_avg'):.3f}", "--"],
    ]
    table("fem_compare", "X l r r r", ["Mode", "hand formula", "hand", "FEM A (J5 / J8)", "FEM B (J5 / J8)"], rows,
          size=r"\footnotesize", caption="Hand formulas against FEM, stress in MPa per newton of screw force. "
                                         "Insert rows: the FEM columns are the J5 / J8 insert bosses.",
          label="tab:fem-compare")
    NUM["FEMbearA"] = f"{r('J5_outer_A', 's3') / h_bear:.2f}"
    NUM["FEMbearAeight"] = f"{r('J8_outer_A', 's3') / h_bear:.2f}"
    NUM["FEMtearA"] = f"{r('J5_outer_A', 'tau_z_max_avg') / h_tear:.1f}"
    NUM["handBear"] = num(h_bear, 3)
    NUM["handTear"] = num(h_tear, 3)
    for name in ("fem_wall_J5.pdf", "fem_wall_J8.pdf", "fem_refinement.pdf"):
        src = FEM_DIR / "figures" / name
        if src.exists():
            shutil.copy(src, FIG / name)


# --------------------------------------------------------------------------------------------- main
def main():
    GEN.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK,
                         "ytick.color": INK, "pdf.fonttype": 42})
    NUM["SF"] = f"{SF:g}"
    NUM["massA"] = f"{I.total_mass('g154_b50') * 1e3:.0f}"
    NUM["massB"] = f"{I.total_mass('g154_b100') * 1e3:.0f}"
    NUM["massF"] = f"{I.total_mass('f35') * 1e3:.0f}"
    NUM["Fnominal"] = num(R.opening_force(6.0), 0)
    NUM["Rm"] = num(R.mass_ratio(I.total_mass("g154_b50", burnout=True)), 2)
    NUM["RmF"] = num(R.mass_ratio(I.total_mass("f35", burnout=True)), 2)
    inputs_tables()
    stations_table()
    aero_tables()
    loadcase_tables()
    allowables_table()
    joint_tables()
    walls_tables()
    fins_table()
    recovery_tables()
    margin_tables()
    envelope_tables()
    fem_tables()
    NUM.write()
    fig_rocket()
    fig_loads()
    fig_lc2_forces()
    fig_bending_share()
    fig_vlim()
    fig_margins()
    fig_envelope()


if __name__ == "__main__":
    main()
