"""FEM check of the tightest joints (S pass 1, Task 10). Runs in freecadcmd, on COPIES only.

    W=<scratch>/fem                           # $W/out/<link>.brep from cad/export.py (assembly frame, committed CAD)
    W=$W FEM_CASES="J5_outer_A ..." FEM_H=0.4 ~/Applications/FreeCAD.AppImage freecadcmd run_fem.py
    W=$W FEM_CASES="J5_outer_A" FEM_H=0.2 FEM_HOLE=<deg> ...      # refine only the hole at <deg> (worst of h 0.4)

Each case cuts the real part around one screw row, meshes it (gmsh, 2nd-order tets, refined at the holes), applies
the screw force of every hole as a cosine bearing pressure on the half of the hole facing the load, fixes a face far
from the holes, solves with CalculiX (linear elastic, isotropic, E_z) and writes $W/res/<case>.json with the peak
stresses near one hole, raw and averaged over a sphere of radius R_AVG (one extrusion line width).

Memory (2026-11-22: a 1.05 M-node SPOOLES solve needed > 22 GB and the kernel OOM-killed ccx): before solving, the
memory of ccx is estimated from the node count (measured on this machine, J5_outer_A: SPOOLES 3.9 / 3.1 / 9.0 GB
at 190 k / 149 k / 294 k nodes, ≈ N^1.6; J8_insert (thicker solid, more fill-in) 12.8 GiB at 322 k; ITERATIVE
CHOLESKY 1.5 GB at 190 k, ≈ linear, ≤ 5 GiB at 590 k); SPOOLES is used if it fits the budget, else the iterative solver (stresses within 0.6 %
of SPOOLES on the 190 k model); if neither fits, the case stops before writing the input. ccx runs in a systemd
scope with MemoryMax = budget and no swap, so an overrun kills only ccx. Budget: FEM_MEM_GB, default 60 % of
MemAvailable, at most 18 GiB (all memory figures in GiB). FEM_SOLVER=spooles|iterative forces a solver (still capped).

Frame: assembly frame, rocket axis -Z, x = -z = mm from the nose tip. Loads are for F = 1 N per screw (linear:
scale by the screw force of the load case).
"""
import json, math, os, subprocess, sys

import FreeCAD as App
import Part
import numpy as np
import ObjectsFem
from femmesh.gmshtools import GmshTools

W = os.environ["W"]
OUT = os.path.join(W, "res")
os.makedirs(OUT, exist_ok=True)
# Bambu ASA-CF E_z (data sheet; Fiberon ASA-CF08 E_z is 1904). Results are not re-run: the model is linear,
# isotropic, single-material and load-driven, so stresses per newton do not depend on E (only on ν).
E_MPA, NU = 2290.0, 0.35          # ν typical (inputs.py)
R_AVG = 0.4                       # mm, averaging sphere (one 0.4 mm line width)
H_MAX = 1.2                       # mm, coarse element size away from the holes
N_REF = 294e3                     # nodes of the largest benchmark (J5_outer_A, h 0.1 at one hole)
GB_SPOOLES, GB_ITER = 11.5, 2.3   # GiB at N_REF, 8 threads: SPOOLES from J8_insert (12.8 GiB @322 k, worst seen),
                                  # iterative scaled from 1.46 GiB @190 k
EXP_SPOOLES = 1.6                 # fill-in exponent fitted on 149 k / 190 k / 294 k nodes


def mem_available_gb():
    with open("/proc/meminfo") as fh:
        for line in fh:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2**20
    return 8.0


MEM_GB = float(os.environ.get("FEM_MEM_GB", min(18.0, 0.6 * mem_available_gb())))


def est_gb(solver, n_nodes):
    """Estimated max RSS of ccx (GB), +20 % margin."""
    x = n_nodes / N_REF
    return 1.2 * (GB_SPOOLES * x ** EXP_SPOOLES if solver == "spooles" else GB_ITER * x)


def pick_solver(n_nodes):
    forced = os.environ.get("FEM_SOLVER")
    for s in ([forced] if forced else ["spooles", "iterative"]):
        if est_gb(s, n_nodes) <= MEM_GB:
            return s
    raise MemoryError(f"{n_nodes} nodes: estimated ccx memory spooles {est_gb('spooles', n_nodes):.1f} GB, iterative "
                      f"{est_gb('iterative', n_nodes):.1f} GB > budget {MEM_GB:.1f} GB — coarsen the mesh")

# Cases. x0..x1: kept axial range. hole: (diameter, r_min, r_max of the loaded part of the hole, x of the row).
# load: +1 = toward larger x (aft), -1 = toward smaller x. fix: which face is clamped.
CASES = {
    # J5: lower e-bay half-shell (outer part), screw pushes the shell aft toward its end x347.5 (LC5 upper half)
    "J5_outer_A": dict(link="ebay_lower_a", x0=307.5, x1=347.5, row=343.75, d=2.2, rload=(28.0, 28.8), csk=False,
                       load=+1, fix=("plane", 307.5)),
    "J5_outer_B": dict(link="ebay_lower_a", x0=307.5, x1=347.5, row=343.75, d=2.2, rload=(28.0, 28.8), csk=True,
                       load=+1, fix=("plane", 307.5)),
    # J8: mid_fuselage (outer part), screw pushes it forward toward its end x600 (LC5 lower half)
    "J8_outer_A": dict(link="mid_fuselage", x0=600.0, x1=630.0, row=603.75, d=2.2, rload=(28.0, 28.8), csk=False,
                       load=-1, fix=("plane", 630.0)),
    "J8_outer_B": dict(link="mid_fuselage", x0=600.0, x1=630.0, row=603.75, d=2.2, rload=(28.0, 28.8), csk=True,
                       load=-1, fix=("plane", 630.0)),
    # J5 inner: lower_closure_v2, insert (outer 2.5 mm of the Ø2.6 hole, review C2.2/C9.3) pushed forward; held at
    # the M3 eye insert
    "J5_insert": dict(link="lower_closure", x0=337.5, x1=377.5, row=343.75, d=2.6, rload=(25.4, 27.9), csk=False,
                      load=-1, fix=("axialhole", 3.9)),
    # J8 inner: low_chute_ret, insert (outer 2.5 mm of the Ø3.1 hole, review C2.2/C9.3) pushed aft toward x607.5;
    # held at the aft face next to the central hole (nut side, see report: central hole question)
    "J8_insert": dict(link="low_chute_ret", x0=587.5, x1=607.5, row=603.75, d=3.1, rload=(25.4, 27.9), csk=False,
                      load=+1, fix=("annulus", 607.5, 10.6, 14.0)),
}


def rr(v):
    return math.hypot(v.x, v.y)


def cut_shape(c):
    sh = Part.Shape()
    sh.read(f"{W}/out/{c['link']}.brep")
    if c["x0"] > -sh.BoundBox.ZMax + 1e-6 or c["x1"] < -sh.BoundBox.ZMin - 1e-6:
        sh = sh.common(Part.makeCylinder(40, c["x1"] - c["x0"], App.Vector(0, 0, -c["x1"])))
    return sh.removeSplitter() if hasattr(sh, "removeSplitter") else sh


def hole_angles(sh, c):
    """Azimuths (deg) of the radial hole cylinders of diameter d at the screw row."""
    out = []
    for f in sh.Faces:
        s = f.Surface
        if isinstance(s, Part.Cylinder) and abs(s.Axis.z) < 1e-3 and abs(2 * s.Radius - c["d"]) < 0.02:
            b = f.BoundBox
            if abs(-(b.ZMin + b.ZMax) / 2 - c["row"]) < 1.0:
                cx = (b.XMin + b.XMax) / 2
                cy = (b.YMin + b.YMax) / 2
                out.append((math.degrees(math.atan2(cy, cx)) % 360, f))
    return out


def loaded_faces(sh, c):
    """Faces that receive the bearing load: hole cylinders (+ countersink faces for csk=True)."""
    holes = hole_angles(sh, c)
    faces = [f for _, f in holes]
    if c["csk"]:
        for f in sh.Faces:
            if isinstance(f.Surface, (Part.Cylinder, Part.Plane)):
                continue
            b = f.BoundBox
            rs = [rr(v.Point) for v in f.Vertexes]
            if abs(-(b.ZMin + b.ZMax) / 2 - c["row"]) < 1.0 and min(rs) > 28.7 and max(rs) < 30.1:
                faces.append(f)
    return holes, faces


def fixed_faces(sh, c):
    kind = c["fix"][0]
    out = []
    for f in sh.Faces:
        s = f.Surface
        b = f.BoundBox
        if kind == "plane" and isinstance(s, Part.Plane) and abs(s.Axis.z) > 0.99 and abs(-b.ZMax - c["fix"][1]) < 1e-3:
            out.append(f)
        elif kind == "axialhole" and isinstance(s, Part.Cylinder) and abs(s.Axis.z) > 0.99 \
                and abs(2 * s.Radius - c["fix"][1]) < 0.02 and math.hypot(s.Center.x, s.Center.y) < 0.1:
            out.append(f)
        elif kind == "annulus" and isinstance(s, Part.Plane) and abs(s.Axis.z) > 0.99 \
                and abs(-b.ZMax - c["fix"][1]) < 1e-3:
            out.append(f)
    if not out:
        raise RuntimeError(f"no fixed face for {c['fix']}")
    return out


def mesh(sh, faces_fine, h_fine, name):
    doc = App.newDocument(name)
    feat = doc.addObject("Part::Feature", "cut")
    feat.Shape = sh
    m = ObjectsFem.makeMeshGmsh(doc, "mesh")
    m.Shape = feat
    m.ElementOrder = "2nd"
    m.CharacteristicLengthMax = H_MAX
    m.CharacteristicLengthMin = h_fine
    m.SecondOrderLinear = False
    reg = ObjectsFem.makeMeshRegion(doc, m, h_fine, "fine")
    idx = {f.hashCode(): i for i, f in enumerate(feat.Shape.Faces)}
    names = []
    for f in faces_fine:
        for i, g in enumerate(feat.Shape.Faces):
            if g.isSame(f) or (abs(g.Area - f.Area) < 1e-6 and g.CenterOfMass.distanceToPoint(f.CenterOfMass) < 1e-6):
                names.append(f"Face{i + 1}")
                break
    reg.References = [(feat, tuple(sorted(set(names))))]
    doc.recompute()
    err = GmshTools(m).create_mesh()
    if err:
        print("gmsh:", err)
    fm = m.FemMesh
    App.closeDocument(name)
    return fm


def orient(t, nodes):
    """Positive-volume C3D10 node order: if corners 1-2-3-4 are left-handed, swap corners 2 and 3 (and the mids)."""
    t = list(t)
    p = [nodes[n] for n in t[:4]]
    if np.dot(np.cross(p[1] - p[0], p[2] - p[0]), p[3] - p[0]) < 0:
        t = [t[0], t[2], t[1], t[3], t[6], t[5], t[4], t[7], t[9], t[8]]
    return t


def _tet10_dN():
    """dN/d(xi,eta,zeta) of C3D10 (abaqus order) at the 4 Gauss points and the 4 corners: (8, 10, 3)."""
    a, b = 0.5854101966249685, 0.1381966011250105
    pts = [(b, b, b), (a, b, b), (b, a, b), (b, b, a), (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    dL = np.array([[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    mids = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]
    out = []
    for xi, et, ze in pts:
        L = [1 - xi - et - ze, xi, et, ze]
        d = [(4 * L[i] - 1) * dL[i] for i in range(4)] + [4 * (L[i] * dL[j] + L[j] * dL[i]) for i, j in mids]
        out.append(d)
    return np.array(out)


DN10 = _tet10_dN()
MIDS = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]


def straighten_bad(tets, nodes):
    """gmsh puts 2nd-order mid nodes on the curved CAD surfaces; in thin regions this inverts a few tets (ccx:
    'nonpositive jacobian'). Move the mid nodes of those tets to the straight edge midpoints (chord error ≈ h²/8r,
    0.02 mm at h 0.4 on a Ø2.2 hole). Returns the number of tets fixed."""
    T = np.array(tets)
    fixed = set()
    for _ in range(5):
        X = np.array([[nodes[n] for n in t] for t in T])           # (ne, 10, 3)
        J = np.einsum("pna,enb->epba", DN10, X)                     # (ne, 8, 3, 3)
        bad = np.where((np.linalg.det(J) <= 0).any(axis=1))[0]
        if len(bad) == 0:
            return len(fixed)
        for e in bad:
            t = T[e]
            for k, (i, j) in enumerate(MIDS):
                nodes[t[4 + k]] = 0.5 * (nodes[t[i]] + nodes[t[j]])
            fixed.add(int(e))
    raise RuntimeError(f"{len(bad)} tets still inverted after straightening (corner inversion?)")


def tet_surface(tets):
    """Boundary 6-node triangles of a C3D10 mesh (node order as ccx/abaqus: 4 corners then 6 mid-edges)."""
    # faces of a tet10: corners + mid nodes (abaqus C3D10: mids 5:(1,2) 6:(2,3) 7:(3,1) 8:(1,4) 9:(2,4) 10:(3,4))
    F = [((0, 1, 2), (4, 5, 6)), ((0, 1, 3), (4, 8, 7)), ((1, 2, 3), (5, 9, 8)), ((2, 0, 3), (6, 7, 9))]
    seen = {}
    for t in tets:
        for cn, mn in F:
            key = tuple(sorted(t[i] for i in cn))
            tri = tuple(t[i] for i in cn) + tuple(t[i] for i in mn)
            seen[key] = None if key in seen else tri
    return [v for v in seen.values() if v is not None]


def near_deg(f, deg, tol=10.0):
    b = f.BoundBox
    a = math.degrees(math.atan2((b.YMin + b.YMax) / 2, (b.XMin + b.XMax) / 2)) % 360
    return abs((a - deg + 180) % 360 - 180) < tol


def run(case, h_fine, hole_deg=None):
    c = CASES[case]
    sh = cut_shape(c)
    holes, lfaces = loaded_faces(sh, c)
    ffaces = fixed_faces(sh, c)
    # refine at every radial hole of the row (+ countersinks) and the loaded faces
    fine = list({f.hashCode(): f for f in lfaces + [f for _, f in hole_angles(sh, c)]}.values())
    if c["csk"] is False:          # also refine the countersink faces of outer parts (same mesh for A and B)
        cc = dict(c, csk=True)
        fine = list({f.hashCode(): f for f in fine + loaded_faces(sh, cc)[1]}.values())
    if hole_deg is not None:       # refine (and evaluate) only the hole at hole_deg; the others stay at H_MAX
        fine = [f for f in fine if near_deg(f, hole_deg)]
        if not fine:
            raise RuntimeError(f"no hole near {hole_deg}°")
    fm = mesh(sh, fine, h_fine, case.replace("-", "_"))
    nodes = {n: np.array([v.x, v.y, v.z]) for n, v in fm.Nodes.items()}
    tets = [orient(fm.getElementNodes(e), nodes) for e in fm.Volumes]
    n_straight = straighten_bad(tets, nodes)
    solver = pick_solver(len(nodes))
    print(case, "nodes", len(nodes), "tets", len(tets), "holes", len(holes), "straightened", n_straight, f"solver {solver} "
          f"(est {est_gb(solver, len(nodes)):.1f} GB, budget {MEM_GB:.1f} GB)", flush=True)

    # node sets on loaded / fixed faces
    def nodes_on(faces):
        s = set()
        for f in faces:
            s |= set(fm.getNodesByFace(f))
        return s
    n_load = nodes_on(lfaces)
    n_fix = nodes_on(ffaces)
    if c["fix"][0] == "annulus":
        n_fix = {n for n in n_fix if c["fix"][2] <= math.hypot(*nodes[n][:2]) <= c["fix"][3]}
    tris = [t for t in tet_surface(tets) if all(n in n_load for n in t)]

    # cosine bearing pressure per hole: traction on each triangle = p0·max(0, n·e)·(n), n = into the material
    e = np.array([0.0, 0.0, -float(c["load"])])        # +x (aft) = -z
    loads = {}
    hole_ax = []
    for ang, _ in holes:
        a = math.radians(ang)
        hole_ax.append((np.array([math.cos(a), math.sin(a), 0.0]), np.array([0, 0, -c["row"]])))
    per_hole = [dict() for _ in holes]
    for t in tris:
        P = np.array([nodes[n] for n in t[:3]])
        cen = P.mean(axis=0)
        # which hole: nearest hole axis
        dists = []
        for u, z in hole_ax:
            q = cen - np.array([0, 0, z[2]])
            dists.append(np.linalg.norm(q - np.dot(q, u) * u))
        k = int(np.argmin(dists))
        u = hole_ax[k][0]
        q = cen - np.array([0, 0, -c["row"]])
        nrm = q - np.dot(q, u) * u                     # from the hole axis outward = into the material (cylinder)
        if c["csk"] and math.hypot(cen[0], cen[1]) > c["rload"][1] + 1e-3:
            pass                                       # countersink: same lateral direction, load applied along e
        nrm = nrm / np.linalg.norm(nrm)
        w = np.dot(nrm, e)
        if w <= 0:
            continue
        r_c = math.hypot(cen[0], cen[1])
        if r_c < c["rload"][0] - 1e-3:
            continue
        if not c["csk"] and r_c > c["rload"][1] + 1e-3:
            continue
        A = 0.5 * np.linalg.norm(np.cross(P[1] - P[0], P[2] - P[0]))
        f = w * A                                      # ∝ p0 cos θ dA; direction: bearing (along e) — frictionless
        # consistent nodal loads of a 6-node triangle under uniform traction: corners 0, mid-sides 1/3
        for n in t[3:]:
            per_hole[k][n] = per_hole[k].get(n, 0.0) + f / 3
    # normalise: each hole gets exactly 1 N along e
    for k, d in enumerate(per_hole):
        s = sum(d.values())
        if s <= 0:
            raise RuntimeError(f"hole {k} got no load")
        for n, v in d.items():
            loads[n] = loads.get(n, 0.0) + v / s

    # --- CalculiX input
    tag = f"{case}_h{h_fine}" + ("" if hole_deg is None else f"_at{hole_deg:g}")
    jobdir = os.path.join(OUT, tag)
    os.makedirs(jobdir, exist_ok=True)
    inp = os.path.join(jobdir, "job.inp")
    with open(inp, "w") as fh:
        fh.write("*NODE, NSET=NALL\n")
        for n, p in nodes.items():
            fh.write(f"{n},{p[0]:.6f},{p[1]:.6f},{p[2]:.6f}\n")
        fh.write("*ELEMENT, TYPE=C3D10, ELSET=EALL\n")
        for i, t in enumerate(tets, 1):
            fh.write(f"{i}," + ",".join(str(n) for n in t) + "\n")
        fh.write("*NSET, NSET=NFIX\n")
        fh.write("\n".join(str(n) for n in sorted(n_fix)) + "\n")
        fh.write(f"*MATERIAL, NAME=ASA\n*ELASTIC\n{E_MPA},{NU}\n*SOLID SECTION, ELSET=EALL, MATERIAL=ASA\n")
        fh.write("*STEP\n*STATIC" + (", SOLVER=ITERATIVE CHOLESKY" if solver == "iterative" else "")
                 + "\n*BOUNDARY\nNFIX,1,3,0.0\n*CLOAD\n")
        for n, v in loads.items():
            fh.write(f"{n},3,{v * e[2]:.9e}\n")
        fh.write("*NODE FILE\nU\n*EL FILE\nS\n*NODE PRINT, NSET=NFIX, TOTALS=ONLY\nRF\n*END STEP\n")
    ccx = os.path.join(os.path.dirname(sys.executable), "ccx")
    nt = str(min(8, os.cpu_count() or 4))         # GB_* were measured with 8 threads
    env = dict(os.environ, OMP_NUM_THREADS=nt, CCX_NPROC_EQUATION_SOLVER=nt)
    cap = ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={int(MEM_GB * 1024)}M",
           "-p", "MemorySwapMax=0"]
    r = subprocess.run(cap + [ccx, "job"], cwd=jobdir, capture_output=True, text=True, env=env)
    if r.returncode in (137, -9):
        raise MemoryError(f"ccx killed at the {MEM_GB:.1f} GB cap ({len(nodes)} nodes, {solver}): "
                          f"raise GB_* in run_fem.py or coarsen the mesh")
    if "Job finished" not in r.stdout:
        print(r.stdout[-2000:], r.stderr[-1000:])
        raise RuntimeError("ccx failed")
    U, S = read_frd(os.path.join(jobdir, "job.frd"))
    rf = read_rf(os.path.join(jobdir, "job.dat"))
    ev_holes = holes if hole_deg is None else [(a, f) for a, f in holes if near_deg(f, hole_deg)]
    res = evaluate(c, nodes, S, U, ev_holes, rf, len(holes))
    res.update(case=case, h_fine=h_fine, refined_hole_deg=hole_deg, n_nodes=len(nodes), n_tets=len(tets),
               n_holes=len(holes), n_straightened=n_straight, solver=solver, E_MPa=E_MPA, nu=NU, R_avg=R_AVG)
    with open(os.path.join(OUT, f"{tag}.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


def read_frd(fn):
    U, S, cur = {}, {}, None
    with open(fn) as fh:
        for line in fh:
            if line.startswith(" -4"):
                cur = line.split()[1]
            elif line.startswith(" -1") and cur in ("DISP", "STRESS"):
                n = int(line[3:13])
                vals = [float(line[13 + 12 * i:25 + 12 * i]) for i in range((len(line.rstrip()) - 13) // 12)]
                (U if cur == "DISP" else S)[n] = vals
            elif line.startswith(" -3"):
                cur = None
    return U, S


def read_rf(fn):
    with open(fn) as fh:
        lines = fh.read().splitlines()
    for i, l in enumerate(lines):
        if "total force" in l:
            return [float(v) for v in lines[i + 2].split()]
    return None


def principal(s):
    sxx, syy, szz, sxy, syz, szx = s
    T = np.array([[sxx, sxy, szx], [sxy, syy, syz], [szx, syz, szz]])
    return np.linalg.eigvalsh(T), T


def evaluate(c, nodes, S, U, holes, rf, nh):
    """Peak stresses within 4 mm of the loaded hole nearest 0° azimuth... (all holes see the same load: take each,
    report the worst). σ_zz = axial (across layers), σ_θθ = hoop (in the layer plane)."""
    ids = np.array(sorted(S))
    P = np.array([nodes[i] for i in ids])
    Sv = np.array([S[i] for i in ids])
    out = {"reaction_N": rf, "u_max_mm": float(max(np.linalg.norm(v) for v in U.values()))}
    worst = None
    for ang, _ in holes:
        a = math.radians(ang)
        hc = np.array([28.5 * math.cos(a), 28.5 * math.sin(a), -c["row"]])
        if c["d"] > 2.3:
            hc = np.array([26.4 * math.cos(a), 26.4 * math.sin(a), -c["row"]])
        near = np.linalg.norm(P - hc, axis=1) < 4.0
        if not near.any():
            continue
        th = np.arctan2(P[:, 1], P[:, 0])
        # cylindrical components
        ct, st = np.cos(th), np.sin(th)
        sxx, syy, szz, sxy, syz, szx = Sv.T
        s_tt = sxx * st * st + syy * ct * ct - 2 * sxy * st * ct
        s_rz = szx * ct + syz * st
        s_tz = -szx * st + syz * ct
        tau_z = np.hypot(s_rz, s_tz)                    # shear on planes ⟂ z (across layers)
        p1 = np.array([np.linalg.eigvalsh(np.array([[a_, d_, f_], [d_, b_, e_], [f_, e_, c_]]))
                       for a_, b_, c_, d_, e_, f_ in Sv[near]])
        vm = np.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3 * (sxy ** 2 + syz ** 2 + szx ** 2))
        idx = np.where(near)[0]

        def avg(field, i_pk):
            m = np.linalg.norm(P - P[i_pk], axis=1) < R_AVG
            return float(field[m].mean())

        res = {}
        for name, f in (("szz_max", szz), ("stt_max", s_tt), ("tau_z_max", tau_z), ("vm_max", vm)):
            i = idx[np.argmax(f[idx])]
            res[name] = float(f[i])
            res[name + "_avg"] = avg(f, i)
            res[name + "_at"] = [round(float(math.hypot(*P[i][:2])), 2), round(float(-P[i][2]), 2)]
        i3 = idx[np.argmin(p1[:, 0])]
        res["s3_min"] = float(p1[np.argmin(p1[:, 0]), 0])
        res["s3_min_avg"] = float(np.mean([np.linalg.eigvalsh(np.array([[a_, d_, f_], [d_, b_, e_], [f_, e_, c_]]))[0]
                                           for a_, b_, c_, d_, e_, f_ in Sv[np.linalg.norm(P - P[i3], axis=1) < R_AVG]]))
        i1 = np.argmax(p1[:, 2])
        res["s1_max"] = float(p1[i1, 2])
        res["s1_max_avg"] = float(np.mean([np.linalg.eigvalsh(np.array([[a_, d_, f_], [d_, b_, e_], [f_, e_, c_]]))[2]
                                           for a_, b_, c_, d_, e_, f_ in Sv[np.linalg.norm(P - P[idx[i1]], axis=1) < R_AVG]]))
        res["s1_max_at"] = [round(float(math.hypot(*P[idx[i1]][:2])), 2), round(float(-P[idx[i1]][2]), 2)]
        res["hole_deg"] = ang
        if worst is None or res["s1_max_avg"] > worst["s1_max_avg"]:
            worst = res
    out.update(worst)
    return out


if __name__ in ("__main__", "run_fem") and not getattr(App, "_lys_fem_ran", False):
    App._lys_fem_ran = True
    # freecadcmd does not pass script arguments reliably: FEM_CASES="J5_outer_A J8_insert", FEM_H=0.15
    h = float(os.environ.get("FEM_H", "0.4"))
    hd = os.environ.get("FEM_HOLE")
    for case in (os.environ.get("FEM_CASES", "").split() or list(CASES)):
        run(case, h, None if hd is None else float(hd))
