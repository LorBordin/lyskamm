# FEM check of the tightest joints (S pass 1, Task 10)

2026-11-22. Scripts: `scripts/structural/fem/` (`run_fem.py` freecadcmd + gmsh + CalculiX, `summarize.py`,
`figures.py`). Full tables: [results.md](results.md); raw results (stress per N): `data/*.json`; figures: `figures/`.

## What was modelled

The parts with the lowest margins in Task 9 are the **outer walls at J5 and J8** (screw bearing on the Ø2.2 hole:
MS −0.69 / −0.62 at LC5, +0.85 / +1.55 at LC2), plus the insert bosses on the inner side of the same joints. Six
cases:

| Case | Part (committed CAD, assembly frame) | Load | Fixed |
|---|---|---|---|
| J5_outer_A / B | lower e-bay half-shell (`ebay_lower_a`), x 307.5–347.5, 4 holes | each M2 hole pushed aft (toward the part end) | face x 307.5 |
| J8_outer_A / B | `mid_fuselage`, x 600–630, 8 holes | each hole pushed forward (toward the part end) | face x 630 |
| J5_insert | `lower_closure_v2`, Ø2.6 insert holes, x 337.5–377.5 | outer 3 mm of the hole (insert) pushed forward | M3 eye-insert bore |
| J8_insert | `low_chute_ret`, Ø3.1 insert holes, x 587.5–607.5 | outer 3 mm of the hole pushed aft | aft face annulus at the central hole |

- **A**: the screw bears only on the straight part of the hole (as the hand check). **B**: it also bears on the
  countersink cone (the countersunk head pulls on the cone). The real joint lies between A and B: A is the bound.
- Load: cosine bearing pressure on the loaded half of each hole, 1 N per hole (linear: scaled by the screw force
  of the load case: J5 LC5 73.2 N, LC2 12.2 N; J8 LC5 59.1 N, LC2 8.8 N). Same direction used for LC2 (the
  most loaded screw under bending).
- Material: isotropic linear elastic with the **Z (weakest) properties** of ASA-CF, E 2290 MPa (Bambu), ν 0.35.
  **2026-12-03:** material now Fiberon ASA-CF08 (E_z 1904 MPa). Not re-run: linear, single-material, load-driven →
  stresses per newton do not depend on E; the report (v2.1) recomputes the margins with the new allowables
  (σ_z 19.4, τ_z 11.2, bearing 23.2 MPa). The allowables listed next are the Bambu ones. Stresses
  are split into the printed-part directions (parts printed standing): σ_zz and τ_z across the layers, σ_θθ in the
  layer plane, and compared with the same allowables as the hand checks (σ_z 17.6, τ_z 10.2, bearing 21.1,
  σ_xy 22.4 MPa).
- Mesh: gmsh, 2nd-order tets; h 0.4 mm on all holes of the row to find the worst hole, then h 0.2 and 0.1 on that
  hole only (≈ 0.15–0.2 mm mean edge length at the hole at h 0.1). Governing values are averaged over a 0.4 mm
  sphere (one extrusion line width); the bearing value −σ_3 is the raw nodal peak (conservative).

## Results (h 0.1)

| Case | σ_zz | τ_z | −σ_3 | Worst mode | MS LC5 (30 m/s) | MS LC2 | v_lim (m/s) |
|---|---|---|---|---|---|---|---|
| J5 wall A | 0.467 | 0.307 | 0.705 | bearing | **−0.73** | **+0.64** | 15.7 |
| J5 wall B | 0.330 | 0.145 | 0.270 | axial tension | −0.52 | +1.91 | 20.9 |
| J8 wall A | 0.513 | 0.325 | 0.787 | bearing | −0.70 | +1.03 | 16.5 |
| J8 wall B | 0.347 | 0.149 | 0.279 | axial tension | −0.43 | +2.84 | 22.7 |
| J5 insert boss | 0.129 | 0.081 | 0.161 | shear across layers | +0.15 | +5.90 | 32.2 |
| J8 insert boss | 0.161 | 0.094 | 0.139 | shear across layers | +0.22 | +7.21 | 33.2 |

Stresses in MPa per N of screw force. Figures: `figures/fem_wall_J5.png`, `fem_wall_J8.png` (unrolled wall around
the worst hole at LC5; black line = allowable / 1.5), `fem_refinement.png`.

## Comparison with the hand checks (per N of screw force)

| Mode | Hand formula | Hand | FEM A (J5 / J8) | FEM B (J5 / J8) |
|---|---|---|---|---|
| Outer wall bearing | F / (d · t_b), t_b 0.8 | 0.625 | 0.705 / 0.787 (×1.13 / ×1.26) | 0.270 / 0.279 |
| Outer wall tear-out shear | F / (2 (e − d/2) t), t 1.4 | 0.135 | 0.307 / 0.325 (×2.3 / ×2.4) | 0.145 / 0.149 (×1.1) |
| Net tension across the layers beside the hole | — (no hand check) | — | 0.467 / 0.513 | 0.330 / 0.347 |
| Insert bearing | F / (D · L), D 3.2, L 3 | 0.104 | 0.161 / 0.139 | — |
| Insert tear-out shear | F / (2 (e − D/2) L) | 0.078 | 0.081 / 0.094 | — |

- **Bearing** (the governing hand mode): FEM is 13–26 % above the hand value in case A (the cosine pressure peaks
  above its mean) and far below it in case B. The hand check is about right for A and conservative for B.
- **Tear-out shear across the layers**: in case A the FEM shear at the hole flank is 2.3× the hand value (the
  formula spreads the load evenly over two shear planes of length e − d/2; the FEM concentrates it at the hole
  edge). In case B the formula matches the FEM (×1.1).
- **Net-section tension across the layers** (σ_zz at the sides of the hole, where the wall between the holes
  carries the axial load across the layers) is not checked by hand. Its margins are close to the bearing margins:
  A −0.66 / −0.61 at LC5, +1.06 / +1.59 at LC2.
- **Insert bosses**: FEM shear ≈ hand tear-out (J5 ×1.05; J8 ×1.21 against the un-knocked-down formula). The hand
  check of J8 applies a 0.6 knockdown for the oversize Ø3.1 hole (insert seating, not a stress concentration), so
  it stays the more conservative (hand MS −0.11 at LC5 vs FEM +0.22). Insert bearing: the FEM peak −σ_3 is 1.3–1.55×
  the hand F/(D·L) (raw nodal peak at the edge of the loaded patch; J5 FEM MS +0.19 at LC5 vs hand +0.85), still
  positive and above the insert shear margin.

**Consequences.** The FEM confirms the Task 8/9 picture: the outer walls at J5/J8 fail at 30 m/s opening speed in
every variant; in flight (LC2) all margins stay positive. With the straight-hole bound (A):

- lowest flight margin **+0.64** (J5 bearing, FEM) instead of **+0.85** (hand) → the q-limit of the motor envelope
  would drop from k_q 1.85 (19.7 kPa) to ≈ 1.64 (≈ 17.5 kPa), if the FEM value were adopted;
- lowest opening-speed limit **15.7 m/s** (J5) instead of 16.6 m/s.

The hand checks have **not** been changed (`lyskamm_s/joints.py`): whether to adopt the FEM factors for the
outer-wall modes (×1.13–1.26 on bearing, ×2.3 on tear-out shear, and a new net-tension check), or to take case B as
the realistic one, is an open question for Lorenzo (it changes `envelope.md`). The insert checks stay as they are
(conservative).

## Mesh refinement

Criterion (plan): change < 10 % on the last refinement (h 0.2 → 0.1). All governing modes pass (largest: J5 wall A
τ_z +4.8 %, J8 wall A −σ_3 +3.6 %). The hoop stress σ_θθ does not (J5 A +13.6 %, J8 A +17.2 %, J8 insert −17.3 %:
the peak sits at the edge of the loaded patch or at a free edge and moves between meshes); it never governs (lowest
LC2 MS +5.9; LC5 MS ≥ +0.15, with the other modes already negative there).

## Numerical notes

- **Memory.** CalculiX in FreeCAD 1.1.3 has only SPOOLES (direct) and its iterative solvers (no PARDISO/PaStiX). A
  first attempt refined all holes to h 0.15 (1.05 M nodes) and SPOOLES needed > 22 GB (OOM-killed). `run_fem.py` now
  refines only the evaluated hole, estimates the solver memory from the node count (measured: SPOOLES ≈ N^1.6, up to
  12.8 GiB at 322 k nodes; iterative ≈ linear, 1.5 GiB at 190 k), falls back to `ITERATIVE CHOLESKY` when SPOOLES
  does not fit (stresses within 0.6 % of SPOOLES), and runs ccx in a systemd scope with a hard memory cap.
- **Curved 2nd-order elements.** gmsh places the mid-side nodes on the curved surfaces; in thin regions this inverted
  a few tets (ccx "nonpositive jacobian"). The script straightens the mid nodes of those tets (1–18 per mesh of
  80–410 k; chord error ≈ 0.02 mm).
- Reactions equal the applied load in every case (4 N or 8 N per unit screw force).
- Not modelled: contact (the screw is replaced by a pressure distribution), screw preload, the insert itself (its
  load goes straight into the hole wall), anisotropy (Z properties everywhere: conservative in the layer plane).
