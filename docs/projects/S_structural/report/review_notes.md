# Review of `structural_pass1.pdf` with Lorenzo (Task 12, step 1)

Started 2026-11-24. Changes are **collected here during the review and applied only at the end**
(text in `structural_pass1.tex`, numbers/tables in `scripts/structural/lyskamm_s/`, then re-run + re-compile).

Status legend: `[ ]` to apply · `[x]` applied · `[?]` to verify before deciding · `[-]` dropped

**Progress:** session 1 (2026-11-24) reviewed Summary, ch. 1, ch. 2, ch. 3; ch. 4 presented but not discussed.
**Resume at ch. 4**: ask Lorenzo about C4.1–C4.4, then continue with ch. 5 (Joints). Nothing applied yet.

## Summary
- [ ] **S1** "Peak thrust and acceleration are far from any limit (≈ 1208 N)": say what 1208 N is (allowable peak
  thrust = 206 N × k_a?). Verify the number's definition in `report.py`/`envelope` before rewording.
- [ ] **S2** Flutter MS is on *speed*, the other MS on *load*: "lowest flight margin = flutter 0.62" mixes metrics.
  State it explicitly (flutter MS 0.62 on speed ≈ 1.62² − 1 ≈ 1.6 on q) and say that on q the binding item is J5
  (k_q 1.85, ch. 10). Apply the same clarification wherever flutter is called "the lowest flight margin"
  (summary, ch. 7 box, ch. 11 T4).
- [-] 132 vs 133 m/s (v_max for flutter vs q at burnout): < 1 %, Lorenzo: leave it.

## Ch. 1 — Quantities and symbols
- [ ] **C1.1** Use **g** everywhere, not g₀: §1.2 defines "g₀ = 9.81 m/s²" and writes m(a + g₀); ch. 4 §4.2
  formulas use (a + g₀) too. Replace with g (define once: g = 9.81 m/s²). Grep the whole `.tex` + generated tables
  + figure labels for `g_0` / `g0`.
- [ ] **C1.2** §1.3: explain where α = arctan(w/v) comes from: the gust w is **perpendicular** to the rocket axis,
  the axis is still along the flight path, so the relative wind has components v (along the axis) and w (across)
  → tan α = w/v. Short mention of the assumptions (axis not yet turned, gust perpendicular and sudden; |v_rel| =
  √(v²+w²) ≈ v). Optional small velocity-triangle sketch. Note that at rail exit the rail keeps the axis vertical,
  so the assumption is nearly exact there.
- [ ] **C1.3** §1.4: expand C_Nα (briefly): C_N is dimensionless (N = q A_ref C_N; q·A_ref ≈ 30 N at LC2 as a feel
  for the scale); linear in α for small α → C_Nα = slope, per radian (α in rad); all components use the same
  A_ref so their C_Nα add (total ≈ 13.6) and the CP is the C_Nα-weighted mean of their x_i (link to §1.5);
  slender-body origin: C_Nα = 2 ΔA/A_ref → nose = 2 whatever its shape, cylinder = 0 (only body lift ∝ sin²α at
  large α), boat-tail negative (area decreases: 2[(40/60)² − 1] = −1.11, moves CP forward); fins from Barrowman
  (§4.1), the largest contributions.
- Rest of ch. 1 (§1.5–1.11): OK per Lorenzo.

## Ch. 2 — The rocket and its load path
- [ ] **F2.1** Fig. 2.1: the thrust arrow is drawn at x ≈ 785; the `upper_retainer` bulkhead is at **x 710**
  (J9/J10). Move it; keep the label inside the plot.
- [ ] **F2.2** Fig. 2.1: labels "lower fuselage" and "rear trans." overlap.
- [ ] **F2.3** Fig. 2.1: draw the real outer profile (nose ogive, Ø60 → Ø40 boat-tail) instead of rectangles; name
  the short parts (`upper_closure`, `mid_closure`, `low_chute_ret`, `upper_retainer`).
- [ ] **F2.4** Layout: Table 2.1 floats to the next page and leaves half of p. 7 empty.
- [ ] **C2.1** E-bay bars at `mid_closure` (Lorenzo 2026-11-24): the bars of the two bays are screwed onto **two
  40 mm threaded rods** joined by a **hex standoff (≈ 5 mm)** inside `mid_closure` → the bar line is continuous
  and `mid_closure` carries no bar load. To do:
  - describe this in §2.1/§2.2 and H4/H8;
  - joint checks J2–J5 give the whole M to the 8 M2 screws (bars ignored): state that this is exact for
    bending perpendicular to the bar plane (bars on the neutral axis, I ≈ 50 mm⁴) and conservative in the bar
    plane; in the perpendicular plane the shell moment goes J3 screws → `mid_closure` → J4 screws (to confirm
    with Lorenzo);
  - add checks of the threaded rods (tension: preload + bar-plane bending; M3 stress area ≈ 5 mm² vs bar 12.6 mm²)
    and the standoff. Data needed: thread size, material, standoff length/material (see answers below).
  - **Answers (Lorenzo 2026-11-24):** threaded rods **stainless steel, 25 mm long** (not 40); hex standoffs
    **aluminium, 5 mm long**; each threaded rod is screwed **≈ 12.5 mm into the aluminium bar**. Lorenzo agrees
    with the bending-plane reasoning (shell moment through `mid_closure` in the plane ⟂ to the bars).
  - Checks to add: rod tension (stress area), thread stripping in the aluminium bar (12.5 mm engagement), standoff.
    Thread size: **M3** (confirmed: bar-end screws and threaded rods).
- [ ] **C2.3** §2.2 "Bending" item (priority): rewrite the e-bay part per C2.1 — bars continuous through
  `mid_closure` (threaded rods + standoff) carry the bending in their plane; in the ⟂ plane the half-shells carry
  it, through the J3 screws → `mid_closure` → J4 screws.
- [ ] **C2.4** §2.2 "Thrust" item: one line on the F35 — it sits in the adapter (project M), so its thrust reaches
  the bulkhead through the adapter; loads ≈ 3.6× smaller (acceleration); project M must make the adapter bear on
  the bulkhead. The report's numbers are for the G154 (Ø35 case directly on the bulkhead).
- §2.2 otherwise OK (Lorenzo: clear; J10/J11 in tension confirmed).
- [ ] **C2.5** H3 "tight carbon rods, no slack": keep it, but justify it. CAD holes are Ø5.15–5.25 on a Ø5 rod, yet
  the **printed** holes are tight: the rods needed light sanding (rod ends and the printed channels) plus dry
  lubricant, and still need some force to slide in (Lorenzo 2026-11-24) → no radial slack in practice. Write
  this in H3 (and/or §6.1), so the reader does not infer slack from the CAD diameters.
- [ ] **C2.6** H19 (screw bears on the 0.8 mm straight hole only): Lorenzo 2026-11-24 — **very conservative**; the
  countersink was designed tight on purpose, and by eye the screw head bears well on the cone. Record this as
  Lorenzo's observation in H19 and use it as input to **open point 1** (FEM case A vs B → B looks realistic for a
  seated, tightened screw). Decision on which bound to adopt: when we review ch. 9 / ch. 12.
- Other hypotheses (H1, H5–H7, H9–H18, H20–H23): OK per Lorenzo.
- [ ] **C2.2** Inserts: always the same insert (M2, Ø3.2 OD) but **length 2.5, 3 or 4 mm depending on the part**
  (Lorenzo 2026-11-24). Model uses 3.0 mm everywhere (capped by hole depth). Set the length per joint in
  `inputs.py` (`_joint`), fix "3 mm long" in §5.2. Ø3.1 holes: same insert, less knurl engagement → weaker hold
  (factor 0.6 stays until T2).
  - **Decision (Lorenzo 2026-11-24):** the length per existing part is unknown (not recorded at build time) →
    **assume the shortest, 2.5 mm, in every existing part** (conservative); still capped by the hole depth.
  - For redesigned parts: choose the insert length per part by need and **record it** (CAD/design doc). Add this
    to `PLAN.md` backlog (S / redesigns) and to the S design notes.

## Ch. 3 — Design case and load cases
- [ ] **C3.1** Table 3.1, LC1 rows: v = 132.5 and q = 0.00 are misleading (peak acceleration is at t ≈ 0.6 s, at a
  much lower speed; v is v_max used only for the drag, q = 0 only means "no normal force"). Show "—" for v and q
  in LC1 and add a table note: "drag taken at q_max (conservative)". Change in `report.py` (loadcases table).
- [ ] **C3.2** (minor, low priority) H2 wording: the G10 aft retainer does **not** hold the motor during the
  aerodynamic deceleration (in the coast the motor pushes forward on the bulkhead, F_b ≈ 4 N in LC2); it is
  loaded when the airframe is pulled forward relative to the motor (parachute opening, ejection, tail-first
  landing). No explanation of the 4 N needed in the text (Lorenzo: already clear).
- Rest of ch. 3: OK.

## Ch. 4 — Aerodynamic and inertial loads
*Presented to Lorenzo on 2026-11-24, not yet discussed. Items below are my proposals, `[?]` until he confirms.*
- [?] **C4.1** Table 4.2 (`joint_loads.tex`): missing group header — three P/V/M column groups with no
  "LC1 / LC2 / LC3" label above them. Add a `\cmidrule` header row in `report.py`. (Clear bug.)
- [?] **C4.2** Fig. 4.2: the caption overlaps the page number "15" (float too tall for the page). Shrink the figure
  or split LC1/LC2 onto separate floats. (Clear bug.)
- [?] **C4.3** Fig. 4.2 caption + ch. 4 "In short": mention both bending lobes — +1.6 N·m in the lower e-bay
  (x ≈ 300) **and ≈ −1.6 N·m at the upper-fin root (x ≈ 650, J8/J9 zone)**; the second explains why J8 is the
  second-weakest joint.
- [?] **C4.4** (optional) LC1 plot: the V and M panels are identically zero (α = 0); drop them and say
  "V = M = 0 (α = 0)" in the caption.
- (g₀ in the §4.2 formulas: already covered by C1.1.)
- Possible addition for readability (from the discussion): a one-line "feel for the size" in §4.2 or §5.2 —
  M = 1.4 N·m at J5 → 2M/(n r) ≈ 12 N on the worst screw, ×1.5 = 18 N vs 34 N wall bearing allowable → MS 0.85.

## Ch. 5 — Joints

## Ch. 6 — Rods, walls, e-bay, bulkhead

## Ch. 7 — Fins

## Ch. 8 — Recovery and landing

## Ch. 9 — FEM

## Ch. 10 — Margins and motor envelope

## Ch. 11 — Tests

## Ch. 12 — Open points

## Appendix A — Inputs

## General / cross-cutting
