# Project S pass 1 — Structural analysis (flight loads) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** a Python analysis + PDF report that gives a margin of safety for every joint/part of Lyskamm under the
G154 ×1.5 design case, names the weakest link, and derives the strongest motor the airframe allows.

**Architecture:** one readable input module (geometry, masses, materials — each value with its source) feeds small
topic modules (aero, loads, joints, rods, fins, recovery, envelope). `report.py` runs everything and writes LaTeX
tables + matplotlib figures into the report folder; the hand-written LaTeX text around them is compiled with
XeLaTeX. FEM (CalculiX via FreeCAD) only on the 2–3 tightest parts, on copies.

**Tech Stack:** Python 3 + `uv` (numpy, matplotlib, pytest), XeLaTeX, OpenRocket 24.12 (`Sim.java`), FreeCAD 1.1.3
FEM (CalculiX, gmsh) headless on copies.

**Spec:** `docs/projects/S_structural/design.md` (approved 2026-11-20). Loads: `docs/analysis/flight_loads.md`.

## Global Constraints
- **No `.FCStd` is modified or saved.** Geometry is read via `Document.xml`, read-only MCP calls, or copies in the
  scratchpad. FEM objects are never saved into part files.
- Design case: G154 (`scripts/motor_data/EXP_G154.eng`, 154 Ns, 206 N peak, 291 g), +200 g extra, nose ballast
  50 and 100 g (both checked, worst value used); **safety factor 1.5 on loads**; flutter criterion
  **V_flutter ≥ 1.5 × V_max**.
- **MS = allowable / (1.5 × load) − 1**, reported for every failure mode; MS < 0 = fails, 0–0.25 = tight.
- Internal units SI (m, kg, N, Pa, s); report shows mm, g, N, MPa. Every input carries `source=` and
  `confidence=` ("measured" | "CAD" | "datasheet" | "literature" | "assumed" | "test").
- Report: English; **chapter 1 defines every quantity** (symbol, unit, physical meaning), **q = ½ρv² first**; every
  formula explained where first used; every hypothesis numbered (H1, H2 …) and referenced where it is used.
- Lorenzo's working rule: CAD and engineering assumptions are confirmed **with** Lorenzo — Task 1 ends with his
  answers before any load is computed on that geometry.
- Commits: one per task, English messages, attribution trailer.

## Review Focus
1. **Unit slips (mm vs m, g vs kg, MPa vs Pa)** — a 1000× error looks plausible in a table. → Task 2: test that
   every `inputs` length is in metres within a sane range (0.0005–1.0 m) and masses in kg (< 2 kg).
2. **Load sign / direction at the boat-tail and the thrust ring** — boat-tail CNα is negative; thrust enters at one
   station only. → Task 3 tests (transition CNα < 0; axial force jumps by exactly the thrust at the thrust station).
3. **Free-body balance** — shear and moment must close to zero at both ends of the rocket for every load case,
   else a joint load is wrong. → Task 4 tests.
4. **The worst configuration is not the heaviest** — axial g is highest when light, bending when ballast is low;
   the envelope must take the max per joint over configurations. → Task 4 test over both ballast cases.
5. **Ø3.1 v1 insert holes** — the weaker joints (`low_chute_ret`, `upper_retainer`) must not inherit Ø2.6 values.
   → Task 5 test that those joints get the Ø3.1 allowable.

---

### Task 0: Project scaffold
**Files:** Create `scripts/structural/pyproject.toml`, `scripts/structural/lyskamm_s/__init__.py`,
`scripts/structural/tests/test_smoke.py`, `scripts/structural/README.md`.
- [ ] **Step 1:** `pyproject.toml` (name `lyskamm-structural`, python ≥ 3.11, deps numpy, matplotlib; dev pytest).
  README: how to run (`cd scripts/structural && uv run pytest`, `uv run python -m lyskamm_s.report`).
- [ ] **Step 2:** `test_smoke.py::test_import` imports `lyskamm_s`. Run `uv run pytest` → PASS.
- [ ] **Step 3:** Commit `S: scaffold structural analysis package`.

### Task 1: Geometry and load-path survey (with Lorenzo)
**Files:** Create `docs/projects/S_structural/load_path.md`; scratch scripts in the scratchpad only.
**Produces:** the table of stations used by every later task.
- [ ] **Step 1:** From the assembly (`assemblies/lyskamm_asm.FCStd`, read-only / copy) and part `Document.xml`s,
  list every joint from nose to tail: station x (mm from tip), the two parts, coupler type (shoulder into tube),
  shoulder/end-face contact area, wall thickness at the screw holes on both sides, screw edge distance to the
  part end, hole type (Ø2.2 clearance / Ø2.6 or Ø3.1 insert), insert length, whether the 4 carbon rods pass
  through it.
- [ ] **Step 2:** Trace the thrust path (which face the motor pushes on, which part carries it into the airframe),
  the fin attachment (upper T-foot in `mid_fuselage` socket, lower fins), the rod ends (closed holes), the e-bay
  (aluminium bars vs shell) and the shock-cord anchor.
- [ ] **Step 3:** Write `load_path.md`: the station table, a sketch (ASCII) of the stack, and the **list of load-path
  hypotheses H1…Hn** (e.g. "compression passes through shoulder contact, not screws").
- [ ] **Step 4:** Review with Lorenzo; record his corrections. **Stop until he confirms.**
- [ ] **Step 5:** Commit `S: load-path survey and hypotheses (confirmed by Lorenzo)`.

### Task 2: Inputs module (geometry, masses, materials)
**Files:** Create `scripts/structural/lyskamm_s/inputs.py`, `tests/test_inputs.py`.
**Produces:** `Value(v: float, unit: str, source: str, confidence: str)`; `STATIONS: list[Joint]`;
`Joint(name, x, parts, contact_area, wall_t_outer, wall_t_inner, edge_dist, hole: "clear22"|"ins26"|"ins31",
n_screws=8, screw_r, rods_through: bool)`; `MASS_ITEMS: list[MassItem(name, x_start, length, mass)]`;
`MATERIALS: dict[str, Material(E, G, sigma_t_xy, sigma_t_z, tau, bearing, density)]` for `asa_cf`, `petg_cf`,
`carbon_tube`, `aluminium`, `m2_screw`; `CONFIGS: dict[str, Config]` (`g154_b50`, `g154_b100`, `f35`).
- [ ] **Step 1: Failing tests** — `test_units_sane` (all lengths 0.0005–1.0 m, masses 0–2 kg);
  `test_total_mass` (sum of `MASS_ITEMS` + motor + extra + ballast for `g154_b50` = 1.117 kg ± 0.01 — the
  stage-0 lift-off mass); `test_every_value_has_source`; `test_v1_holes` (joints at `low_chute_ret` and
  `upper_retainer` have `hole == "ins31"`).
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement from Task 1 + `masses.md` + `.ork` (positions/lengths) + Bambu
  datasheets (ASA-CF, PETG-CF; Z strength knock-down stated as an assumption). **Step 4:** Run → PASS.
- [ ] **Step 5:** Commit `S: inputs (geometry, masses, materials with sources)`.

### Task 3: Aerodynamics (Barrowman normal force)
**Files:** Create `lyskamm_s/aero.py`, `tests/test_aero.py`.
**Produces:** `components_cna() -> list[(name, x_cp_m, cna)]`; `cp_location() -> float`;
`normal_forces(q: float, alpha_rad: float) -> list[(x_m, N)]`; `dynamic_pressure(rho, v) -> float`.
Barrowman per component: nose CNα = 2; transition CNα = 2[(d₂/d_ref)² − (d₁/d_ref)²]; fin set (4 fins)
CNα = [1 + R/(s+R)] · 4(s/d)² / (1 + √(1 + (2l/(c_r+c_t))²)), l = mid-chord line length; fins from `lyskamm.ork`
(design values, not the enlarged CAD).
- [ ] **Step 1: Failing tests** — `test_q` (`dynamic_pressure(1.2, 133) == 10613.4 ± 1`); `test_boattail_negative`;
  `test_cp_matches_openrocket` (CP within ±15 mm of OpenRocket's static Barrowman CP 592.8 mm (.ork frame, Mach 0.1,
  1°, `scripts/openrocket/Aero.java`) + 8 mm CAD/.ork offset; the 579 mm of the flight run is a different, in-flight
  value); per-component CNα within 3 % of OpenRocket; body lift (sin²α) added for large α (LC3).
- [ ] **Steps 2–4:** run FAIL → implement → PASS. **Step 5:** Commit `S: Barrowman aerodynamics`.

### Task 4: Load cases LC1–LC3 — axial force, shear, bending along the rocket
**Files:** Create `lyskamm_s/loads.py`, `tests/test_loads.py`.
**Consumes:** `inputs`, `aero`. **Produces:** `LoadCase(name, config, a_axial, q, alpha, thrust, drag)`;
`DESIGN_CASES: list[LoadCase]` (LC1 boost: a from each config's stage-0 run — `g154_b50` 18.9 g, `g154_b100` 18.0 g — thrust 206 N;
LC2 max q 10.7 kPa, v 133 m/s, gust 9 m/s → α = atan(9/133); LC3 rail exit v 22 m/s, α = atan(9/22));
`distribution(lc) -> dict[str, np.ndarray]` with keys `x, P, V, M` (axial compression, shear, bending) on a 1 mm grid;
`joint_loads(lc) -> dict[joint_name, (P, V, M)]`.
Method: rigid-body balance. Axial: P(x) = m_above(x)·(a + g) + drag_above(x) (inertia uses a + g, H stated); the
thrust enters at the thrust station. Lateral: total normal force N = Σ Nᵢ; lateral acceleration a_y = N/m;
angular acceleration θ̈ = N(x_cp − x_cg)/I; V(x) = Σ_{xᵢ<x} Nᵢ − ∫₀ˣ μ(ξ)[a_y + θ̈(ξ − x_cg)]dξ; M(x) = ∫₀ˣ V dξ.
- [ ] **Step 1: Failing tests** — `test_shear_moment_close` (|V(L)| < 1e-3·N, |M(L)| < 1e-3·N·L for LC2, LC3);
  `test_axial_thrust_jump` (P jumps by thrust at the thrust station, LC1); `test_axial_zero_at_nose`;
  `test_worst_over_configs` (`design_joint_loads()` returns per joint the max over `g154_b50` and `g154_b100`).
- [ ] **Steps 2–4:** FAIL → implement → PASS. **Step 5:** Commit `S: load distributions LC1-LC3`.

### Task 5: Joints — failure modes and margins
**Files:** Create `lyskamm_s/joints.py`, `tests/test_joints.py`.
**Consumes:** `joint_loads`, `inputs`. **Produces:** `joint_checks(joint, P, V, M, tension) -> list[Check]`;
`Check(item, mode, load_N, allowable_N, ms, hypothesis_ids, formula_tex)`.
Modes (formulas go into `formula_tex` for the report):
- shoulder bearing: σ = P/A_contact;
- screw force from bending (bolt circle): F_max = 2M/(n·r) + T/n, T = joint tension (LC5 or net tension);
- screw shear: τ = F/(π d²/4) vs M2 class allowable;
- wall bearing: σ = F/(d·t) (each side);
- tear-out to the part end: F_to = 2·(e − d/2)·t·τ_allow;
- insert pull-out/push-through: literature value per insert, Ø2.6 vs Ø3.1 (assumed reduction, flagged for test T2);
- transverse shear V: carried by the sliding-fit contact (hypothesis), checked as bearing on the coupler.
- [ ] **Step 1: Failing tests** — `test_ms_definition` (allowable 300, load 100 → ms = 1.0);
  `test_bolt_circle` (M = 1 N·m, n = 8, r = 0.026 m → F_max = 9.615 N ± 0.01); `test_tearout` (e = 3.75 mm,
  d = 2.2 mm, t = 2 mm, τ = 20 MPa → 212 N ± 0.5); `test_v1_hole_weaker` (ins31 allowable < ins26).
- [ ] **Steps 2–4:** FAIL → implement → PASS. **Step 5:** Commit `S: joint failure modes`.

### Task 6: Carbon rods and thin walls
**Files:** Create `lyskamm_s/rods.py`, `tests/test_rods.py`.
**Produces:** `bending_share(x) -> (frac_shell, frac_rods)` by EI of the printed shell section (walls only, H) vs
4 rods at r = 23.4279 mm (parallel-axis); `rod_checks(lc) -> list[Check]` (rod stress, closed-end hole bearing);
`wall_checks(lc) -> list[Check]` (1 mm fin-section shell and 0.9 mm motor tube: compression + local buckling,
σ_cr = 0.6·E·t/R·knock-down 0.3 stated).
- [ ] **Step 1: Failing tests** — `test_rod_I` (single Ø5/3 tube I = π(5⁴−3⁴)/64 mm⁴ = 26.70 mm⁴);
  `test_shares_sum_to_one`. **Steps 2–4:** FAIL → implement → PASS. **Step 5:** Commit `S: rods and walls`.

### Task 7: Fins — flutter and root bending
**Files:** Create `lyskamm_s/fins.py`, `tests/test_fins.py`.
**Produces:** `flutter_speed(G_pa, t, cr, ct, span, alt_m) -> float` (NACA TN 4197 / Martin, form
V_f = a·√(G / [1.337·AR³·P·(λ+1) / (2(AR+2)(t/c)³)]) with G and P in psi, a from ISA at alt);
`fin_checks(lc) -> list[Check]` (flutter: allowable = V_f, load = V_max, MS = V_f/(1.5·V_max) − 1; root bending
of each fin set from its Barrowman normal force at α of LC2/LC3, at the T-foot / socket section).
- [ ] **Step 1: Failing tests** — `test_flutter_scales_with_sqrt_G` (G×4 → V_f×2); `test_flutter_thicker_faster`;
  `test_isa_speed_of_sound` (alt 0 → 340.3 m/s ± 0.5). **Steps 2–4:** FAIL → implement → PASS.
- [ ] **Step 5:** Commit `S: fin flutter and root bending`.

### Task 8: Recovery (LC5) and landing note (LC6)
**Files:** Create `lyskamm_s/recovery.py`, `tests/test_recovery.py`.
**Produces:** `opening_force(v, ck=1.8, cd=0.8, d=1.0, d_spill=0.065, rho=1.225) -> float`;
`recovery_checks(v=30.0) -> list[Check]` (shock-cord anchor path: screw eye, retainer, joint tension through
screws). LC6 = text only in the report.
- [ ] **Step 1: Failing test** — `test_opening_30ms` (≈ 610 N ± 15). **Steps 2–4.** **Step 5:** Commit.

### Task 9: Margin table and motor envelope
**Files:** Create `lyskamm_s/envelope.py`, `tests/test_envelope.py`; Create
`scripts/motor_data/scale_curve.py` (writes a thrust curve scaled in thrust and time to a given impulse/average).
**Produces:** `all_checks() -> list[Check]` sorted by MS; `max_load_factor() -> float` k such that min MS = 0 when
all motor-driven loads (thrust, a, q) scale by k; `envelope()` → max peak thrust, max a, max q, then the largest
total impulse/average thrust whose `Sim.java` run (curve from `scale_curve.py`, +200 g, ballast 50 g) stays within
them.
- [ ] **Step 1: Failing tests** — `test_sorted_by_ms`; `test_load_factor_zero_ms` (re-evaluating with factor k gives
  min MS within ±0.01 of 0). **Steps 2–4.** **Step 5:** run `Sim.java` with the envelope curve; record results.
- [ ] **Step 6:** Commit `S: margin table and motor envelope`.

### Task 10: FEM on the tightest parts
**Files:** Create `scripts/structural/fem/run_fem.py` (freecadcmd, on copies), results summary in
`docs/projects/S_structural/fem/`.
- [ ] **Step 1:** Pick the 2–3 parts with the smallest MS from Task 9; show Lorenzo the choice.
- [ ] **Step 2:** For each: copy the part to the scratchpad, mesh (gmsh, 2nd order tets), isotropic linear-elastic
  with the **Z (weakest) properties**, loads/constraints from Task 4–5 at the screw holes; solve with CalculiX.
- [ ] **Step 3:** Compare peak stress to the hand calculation; mesh-refinement check (peak changes < 10 % on one
  refinement). Write figures + a short summary; adjust the Check's allowable only if FEM shows a concentration
  the formula missed (stated in the report).
- [ ] **Step 4:** Commit `S: FEM check of <parts>`.

### Task 11: Report (PDF)
**Files:** Create `lyskamm_s/report.py` (writes `docs/projects/S_structural/report/generated/*.tex` and
`figures/*.pdf`), `docs/projects/S_structural/report/structural_pass1.tex` (hand-written text),
output `docs/projects/S_structural/report/structural_pass1.pdf`.
Chapters: 1 Quantities and symbols (q first; a in g; α; CNα; CP/CG, caliber; P, V, M; σ, τ; safety factor vs MS;
flutter speed; E, G; Isp/impulse/average thrust) · 2 The rocket and its load path (Task 1, hypotheses H1…) ·
3 Design case and load cases (from `flight_loads.md`) · 4 Aerodynamic and inertial loads (figures P/V/M vs x) ·
5 Joints · 6 Rods and walls · 7 Fins · 8 Recovery and landing · 9 FEM · 10 Margin table and motor envelope ·
11 Tests proposed (T1–T4: procedure, what it changes) · 12 Open points (motor-tube heat, LC5 from D, etc.) ·
Appendix: all inputs with source and confidence.
- [ ] **Step 1: Failing test** `tests/test_report.py::test_generated_tables_exist` (after `report.main()`,
  `generated/margins.tex` and `figures/loads_LC2.pdf` exist). **Steps 2–4.**
- [ ] **Step 5:** `cd docs/projects/S_structural/report && xelatex structural_pass1.tex && xelatex structural_pass1.tex`
  → PDF with no undefined references (`grep -c "undefined" structural_pass1.log` = 0).
- [ ] **Step 6:** Commit `S: pass-1 report (PDF)`.

### Task 12: Review with Lorenzo, tests, close
- [x] **Step 1:** Walk Lorenzo through the PDF; collect corrections; re-run and re-compile. *(Walk-through done
  2026-11-25; applied, re-run and re-compiled in Task 13 → report v2.)*
- [ ] **Step 2:** Agree which tests (T1–T4) he runs; when results arrive, set `confidence="test"` values in
  `inputs.py`, re-run, regenerate the PDF.
- [ ] **Step 3:** Update `PLAN.md` (Status, Session log, stage-1 S status) and this plan; commit.

### Task 13: Apply the review, re-run, report v2

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans (or subagent-driven-development). Steps
> use checkbox (`- [ ]`) syntax. Work in `scripts/structural` (`uv run pytest`, `uv run python -m lyskamm_s.report`).

**Goal:** apply every item of `report/review_notes.md` (C2.x … CA.5), re-run the analysis and publish the report v2.
**Spec:** `docs/projects/S_structural/report/review_notes.md` (each item has its ID; tick `[x]` there when applied).
**Architecture:** inputs first (13.1), then one model fix per sub-task with its own test and a "before → after"
line in the commit message (13.2–13.8), then the full re-run and the envelope (13.9), figures/tables (13.10), text
(13.11), close (13.12). Text is written only after the numbers are final.

**Global constraints**
- No CAD file is modified (reading CAD/STEP is fine). Every new or changed input in `inputs.py` carries source,
  date and confidence (`test_every_value_has_source`).
- Numbers in the `.tex` come only from `generated/numbers.tex` macros or generated tables — never typed by hand.
- Safety factor 1.5 on flight and recovery loads, 1.0 on assembly loads; flutter 1.5 on speed (MS also on q, S2).
- English text; repo naming conventions (`docs/proposal/conventions.md`); one commit per sub-task, prefix `S:`.
- The report keeps its file name `structural_pass1.tex`; the title page says "v2" + date and a new appendix B
  "Changes from v1" lists the review IDs (git keeps v1).
- If a re-run number differs by more than ≈ 10 % from the estimate quoted below, stop and tell Lorenzo.

**Review focus** (not covered by a single sub-task's tests; check at 13.9/13.12)
1. Hand-typed numbers left in the `.tex` that no longer match: `grep -nE '[0-9]+\.[0-9]+ ?(N|MPa|m/s|kPa)'
   structural_pass1.tex` must return only definitions/constants, not results.
2. The F35 configuration goes through every changed code path (burnout mass 118 − 90 = 28 g; flutter with
   v_max 56 m/s) — `test_f35_runs_everywhere` in 13.9.
3. Recovery checks keep the load direction of C6.7/C8.3 (closure pulled aft → washer side, bar-end unloads).
4. Old tests that pinned wrong values (`test_flutter_hand_value` 323, `test_plate_ring_load` only for solid) are
   updated to the new values, not deleted.
5. Envelope/sweep: a curve is "OK" only if a, q **and** v (flutter) are within limits.

- [x] **13.1 Inputs** (`lyskamm_s/inputs.py`, `tests/test_inputs.py`) — C2.2, C5.1, C6.10, C6.12, C9.7, CA.1–CA.5.
  - Test `test_review_inputs`: `GEOMETRY.insert_len.v == 0.0025`; PETG-CF `sigma_t_xy 35e6, sigma_t_z 29e6,
    sigma_b_xy 70e6, sigma_b_z 48e6` (E unchanged 2460/1340 MPa); aluminium `sigma_t_xy.v == 110e6`;
    G154 `motor_mass.conf == "assumed"`; `SAFETY_FACTOR.conf == "assumed"`.
  - Material sources: TDS title + version + URL (C5.1) + specimen conditions (ASA-CF annealed/dried 80 °C 12 h;
    PETG-CF 65 °C 8 h; 100 % infill). Aluminium: "Ø5 tube, M3 threaded ends, alloy not stated (AliExpress,
    anodized, RoHS) → 110 MPa lower bound". New inputs: `THREADED_ROD` (M3 A2 stainless, 25 mm, 12.5 mm in the
    bar), `STANDOFF` (aluminium hex M3, 5 mm), `FIN_J_RATIO = 0.472` (CAD, `upper_fin.FCStd`, NACA 00xx),
    `BULKHEAD_HOLE_R = 7.5 mm` (CAD `upper_retainer.step`), `EBAY_SHELL_CONTACT = 151.5 mm²` (moved from
    `rods.py`), wall build per zone (C9.7), `FEM_AVG_R = 0.4 mm`.
  - `BAR_PRELOAD`: **decision to confirm with Lorenzo before 13.5**: design preload = assembly rule **150 N**
    ("snug", ≈ 0.09 N·m) instead of 500 N; 500 N kept only as the "firmly tightened" sensitivity.
  - Run `uv run pytest` → all pass except tests pinned to old values (fixed in their sub-task). Commit
    `S: review inputs (inserts 2.5 mm, PETG-CF V3.0, sources, confidence)`.
- [x] **13.2 Burnout motor mass in LC2** (`inputs.py`, `loads.py`, `tests/test_loads.py`) — C4.8, C6.11.
  - Interface: `I.mass_items(config, burnout: bool = False)`, `I.total_mass(config, burnout=False)`;
    `LoadCase` gets `burnout: bool` (True for LC2 only); `Ld.distribution` uses it.
  - Test `test_lc2_burnout_mass`: g154_b50 LC2 → J5 |M| ≈ 1.65 N·m (rel 0.03), min M at fin root ≈ −1.28
    (rel 0.03); g154_b100 J5 ≈ 1.44; LC1/LC3 unchanged.
  - Commit with J5 M, J6 tension (0.95 → ≈ 1.54 N) before → after.
- [x] **13.3 Flutter** (`fins.py`, `tests/test_fins.py`) — C7.1, C7.2.
  - `flutter_speed(G_pa, t, cr, ct, span, alt_m, j_ratio: float = 1.0) -> float`: denominator
    `1.337·AR³·P·(λ+1)/((AR+2)(t/c)³)` (no extra 2); V_f × √j_ratio; `fin_checks` passes `I.FIN_J_RATIO.v` and
    reports MS on speed and on q (`(V_f/(1.5 v))² − 1`).
  - Tests: `test_flutter_matches_tn4197` — same inputs through Martin's form
    `(V/a)² = G_psi / (39.3·A³/((t/c)³(A+2)) · (λ+1)/2 · p/14.696)` agree to 1e-3; `test_flutter_hand_value`
    → flat ≈ 228 m/s (rel 0.02), with `j_ratio=0.472` ≈ 157 m/s (rel 0.02).
  - Commit: V_f upper 323 → ≈ 157, lower 355 → ≈ 172; MS on speed and q.
- [x] **13.4 Thrust bulkhead** (`rods.py`, `tests/test_rods.py`) — C6.5, C6.6.
  - `annular_plate_ring_moment(W, a, b, r0, nu) -> float`: max |M_r|, |M_t| (N·m/m) of an annular plate, outer
    edge simply supported, inner edge free, ring load at r0 (axisymmetric solution: θ = A r + B/r inside r0,
    θ = −(c/D)(r/2 ln r − r/4) + K₁r/2 + K₂/r outside, c = W/2π; M_r(b) = 0, θ and θ′ continuous at r0,
    M_r(a) = 0).
  - Tests: `test_annular_plate_solid_limit` (b = 1e-6 → `plate_ring_moment` rel 1e-3);
    `test_annular_plate_value` (W 176, a 25, b 7.5, r0 16.5 mm, ν 0.35 → ≈ 22.9 N, rel 0.01).
  - `bulkhead_checks` uses it and the allowable σ_t,xy (skins in tension). Commit: MS 7.29 → ≈ 0.70.
- [x] **13.5 E-bay** (`rods.py`, `recovery.py`, `tests/test_rods.py`) — C2.1, C6.7–C6.10, C8.3.
  - Model per C6.7: bars bottomed in the closures, shells slightly compressed (S ≤ F). Checks (assembly, SF 1):
    closure floor under the bar end (ring Ø3.5–5, 10.0 mm² × σ_br,z ≈ 211 N); head + Ø7 washer per closure
    (`upper_closure` solid 28.9 mm² ≈ 610 N, `lower_closure` 3-wall annulus Ø3.5–6.0, 18.8 mm² ≈ 397 N);
    half-shell compression and bar tension labelled "upper bound (S ≤ F)". Flight: bars ±M/(2r) and Euler buckling
    (π²EI/L², 100 mm pinned ≈ 1.8 kN); threaded rod tension on A_s 5.03 mm² vs 450 MPa; thread stripping in the
    bar (12.5 mm) and in the standoff (2.5 mm per side), τ = 0.58 × 110 MPa on 0.5·π·d·L_e.
  - Interface: `preload_limits() -> dict[str, float]` (N, per contact); `recovery.py` bar path uses
    `preload_limits()["lower_closure_head"]`.
  - Tests: `test_preload_limits` (≈ 211 / 397 / 610 N, rel 0.02); `test_all_checks_positive` keeps loads ≥ 0.
  - Commit: e-bay rows before → after; recovery bar path MS 0.39 → ≈ −0.09 (v_lim ≈ 29 m/s).
- [x] **13.6 Walls and rods** (`rods.py`, `tests/test_rods.py`) — C6.1, C6.2, C6.9, C9.7.
  - `wall_eff(x: float) -> float` from the zones of 13.1 (1.0 solid; 2-wall zones via `effective_thickness`);
    `bending_share(x, bonded: bool = True)`; unbonded uses each rod's own I (4 × π(5⁴−3⁴)/64 mm⁴).
  - Tests: `test_unbonded_share_small` (0.01 < share(0.45, bonded=False) < 0.06); `test_solid_walls`
    (`wall_eff(0.45) == 1.0`). Commit: shell stresses −14 %, rod share range.
- [x] **13.7 Recovery and joints text-side numbers** (`recovery.py`, `joints.py`) — C8.1, C8.2, C8.6, C5.4.
  - Export `opening_force(6.0)` (nominal ≈ 25 N), `mass_ratio(m) -> float` (R_m = ρ(C_D S)^1.5/m ≈ 0.67 at 0.9 kg),
    the J5 worked example table (5 modes) and the J6 halves table (masses, drags, decelerations, C5.5).
  - Test `test_mass_ratio` (0.67 ± 0.02). Commit.
- [x] **13.8 FEM inserts at 2.5 mm** (`fem/run_fem.py`, `fem/summarize.py`) — C9.3.
  - Insert cases: loaded band r 25.4–27.9 (was 24.9–27.9). Re-run `J5_insert`, `J8_insert` at h 0.1 (memory
    guard in the script). Expected J5 insert boss LC5 MS 0.15 → ≈ −0.04. Average −σ₃ like the others and keep
    the raw peak as an extra column (C9.2). Commit with before → after.
- [x] **13.9 Full re-run and envelope** (`envelope.py`, `report.py`, `tests/test_envelope.py`) — C10.1, C10.2.
  - Sweep: a curve is OK only if a, q and v_max ≤ V_f/1.5 hold; add the v column.
  - Tests: `test_drivers` includes the flutter limit; `test_f35_runs_everywhere` (every check function runs for
    `f35`, all flight MS > 0).
  - Run `uv run python -m lyskamm_s.report`; compare with the estimates: k_a ≈ 1.70, k_q ≈ 1.57, v ≈ 0.79
    (flutter binding), J5 LC2 MS ≈ 0.57. Write the before → after margin list to the commit message.
- [x] **13.10 Figures and tables** (`report.py`) — F2.1–F2.4, C3.1, C4.1–C4.4, C6.3, C6.11, C7.6, C8.4, C8.5,
  C10.2, C10.5, S1.
  - Fig. 2.1 real profile + short parts named, thrust arrow at x 710; LC1 V/M panels dropped; Fig. 4.2 fits the
    page; Table 4.2 LC header; Table 3.1 LC1 "—" for v and q; Fig. 6.1 labels + bonded/unbonded band; fins table
    without LC3 rows; Fig. 8.1 legend outside + nominal-opening band; `ms_cell` never prints a red "−0.00";
    margin tables split flight / recovery (v_lim); envelope figure with a v_max panel; motor-tube row in kPa.
  - Test `test_ms_cell_near_zero` (`ms_cell(-0.002)` has no "fail" colour and no "−0.00"). Compile and look at
    every figure. Commit.
- [x] **13.11 Text** (`report/structural_pass1.tex`) — all remaining `[ ]` items of `review_notes.md`, chapter by
  chapter: Summary (S1, S2), ch. 1 (C1.1–C1.3), ch. 2 (C2.1–C2.6, H3/H8/H18/H19/H22 rewritten), ch. 3 (C3.2),
  ch. 4 (C4.3, C4.5–C4.9), ch. 5 (C5.1–C5.5), ch. 6 (C6.1–C6.12), ch. 7 (C7.1–C7.7), ch. 8 (C8.1–C8.7),
  ch. 9 (C9.1–C9.6, "how to read a FEM" box), ch. 10 (C10.1–C10.6), ch. 11 (C11.1–C11.8, T4 formula, new T5),
  ch. 12 (C12.1), appendix A (CA.1–CA.5), new appendix B "Changes from v1". Tick each ID `[x]` in
  `review_notes.md` as it is written. Commit per 2–3 chapters.
- [x] **13.12 Close.** `xelatex` twice → no undefined references (`grep -c undefined structural_pass1.log` = 0), no
  overfull boxes > 10 pt in tables; Review-focus checks 1 and 5; `review_notes.md` has no `[ ]` left (or each
  remaining one is marked `[-]` with a reason). List for Lorenzo the pages/sections that changed. Update
  `PLAN.md` Status + Session log and this plan. Commit `S: pass-1 report v2 (PDF)`.

## Status
- 2026-11-20: design approved, plan written. **Task 0 done** (scaffold). **Task 1 done**: `load_path.md` (station
  table J1–J11, hypotheses H1–H10, Lorenzo's answers A–G). **Task 2 done**: `lyskamm_s/inputs.py` + `data/` (masses check: 575.5 g fixed,
  1116.5 g G154+b50 = stage-0 lift-off). **Task 3 done** (aero: Barrowman + body lift; matches OpenRocket). **Task 4 done** (P/V/M along the rocket, LC1-LC3; joint loads read at the screw row; OpenRocket drag
  breakdown; LC2 gust α × 2 overshoot). **Task 5 done** (joint failure modes; weakest: outer-wall bearing at the e-bay joints, MS 0.85,
  conservative). **Task 6 done** (rods, shells, e-bay, bulkhead, motor tube; finding: M3 bar-screw head bearing
  limits the preload to ≈300 N without a washer). **Task 7 done** (flutter: upper fins V_f 323 m/s, MS 0.62 → needs G ≥ ≈150 MPa; root bending MS ≥ 3).
  **Task 8 done** (recovery LC5 at 30 m/s → 621 N on each anchor: negative margins on the e-bay/J8 joint screws
  (outer-wall bearing), the lower eye nut (no washer) and the upper eye insert; the structure holds opening speeds up
  to ≈ 17–22 m/s, i.e. deployment within ≈ 2 s of apogee. Sim.java got a chute-delay sweep.)
- 2026-11-21: Lorenzo: keep 30 m/s for LC5 and report the max opening speed per joint; **washers under every
  piece** (baseline now: Ø9 under the eye nut, Ø7 under the bar-screw heads; some parts will need a redesign).
  **Task 9 done** (`envelope.md`): flight loads — lowest MS 0.62 (flutter), 0.85 (J5 bearing, LC2); motor
  envelope k_a 5.9, k_q 1.85, k_v 2.6 → q ≤ 19.7 kPa binds: **≈ 205–220 Ns** at 100–300 N average still pass;
  stability (< 1 cal above ≈ 175 Ns with 50 g ballast) limits before the structure. Recovery: items below 30 m/s
  listed with their v_lim (lowest 16.6 m/s, J5). Next: Task 10 (FEM on the tightest parts).
- 2026-11-22: **Task 10 done** (`fem/summary.md`, `results.md`, figures). FEM (gmsh + CalculiX, Z properties) of the
  J5/J8 outer walls (screw on the straight hole = A, + countersink = B) and the J5/J8 insert bosses; refinement
  h 0.4/0.2/0.1, governing modes < 10 %. Confirms Task 8/9: outer walls negative at LC5 in every variant, all LC2
  margins positive. Case A: bearing ×1.13–1.26 and tear-out shear ×2.3 over the hand formulas, plus a net-tension
  mode across the layers not in the hand checks → lowest LC2 MS +0.64 (hand +0.85; k_q 1.85 → ≈ 1.64), v_lim 15.7
  m/s (hand 16.6). Inserts: hand checks conservative. Hand checks **not changed** — open question for Lorenzo:
  adopt the FEM factors (A) or take B as realistic? Run_fem got a memory guard (first run OOM at 1.05 M nodes) and a
  fix for inverted curved tets. Next: Lorenzo's answer, then Task 11 (PDF report).
- 2026-11-22: **Task 11 done**: `report/structural_pass1.pdf` (41 pages: summary, 12 chapters, inputs appendix).
  `lyskamm_s/report.py` writes every table (`report/generated/*.tex`, incl. `numbers.tex` macros for every number in
  the text) and figure (`report/figures/`); the text `structural_pass1.tex` is hand-written. Hypotheses H1–H10 (load
  path) + H11–H23 (modelling) listed in ch. 2. FEM case-A factors shown, not adopted (open point 1). Next: Task 12 —
  Lorenzo reads the PDF; corrections; tests T1–T4.
- 2026-11-24: **Task 12 step 1 in progress** — review with Lorenzo: Summary, ch. 1–3 done; resume at ch. 4. All
  corrections collected in `report/review_notes.md` (apply at the end of the review). New inputs: e-bay threaded
  rods M3 inox 25 mm + 5 mm alu standoff (add checks), insert length 2.5 mm for existing parts, H3 holds, H19 very
  conservative (→ question 8).
- 2026-11-24 (session 2): Task 12 step 1 — ch. 4–5 reviewed (C4.1–C4.9, C5.1–C5.5 in `report/review_notes.md`);
  model fixes queued: burnout motor mass in LC2, PETG-CF TDS V3.0 strengths. Resume at ch. 6.
- 2026-11-25 (session 3): Task 12 step 1 — **review completed** (ch. 6–12 + appendix: C6–C12, CA in
  `report/review_notes.md`, all approved). Key model fixes found: flutter formula √2 + NACA airfoil (V_f ≈ 157 m/s,
  G154 flutter deferred to the motor tests), bulkhead annular plate (MS ≈ 0.70, a-limit ≈ 32 g), e-bay bars bottomed
  in the closures (preload ≲ 200 N, assembly rule), solid fuselage walls. Next: apply the notes, re-run, re-compile.
- 2026-11-25: **Task 13 done** (branch `s-report-v2`): review applied, re-run, report v2 compiled; final review fixes
  committed. Deferred minors (ledger): hard-coded preload-area strings in `rods.preload_checks`, duplicated burnout
  mass in `recovery.py`, unused `WALL_ZONES["body_perimeters"]`, FEM wall cases still with the raw −σ₃ peak.
  Next: Lorenzo re-reads v2, merge; Task 12 step 2 (tests).

