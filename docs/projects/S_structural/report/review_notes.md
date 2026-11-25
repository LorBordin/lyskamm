# Review of `structural_pass1.pdf` with Lorenzo (Task 12, step 1)

Started 2026-11-24. Changes are **collected here during the review and applied only at the end**
(text in `structural_pass1.tex`, numbers/tables in `scripts/structural/lyskamm_s/`, then re-run + re-compile).

Status legend: `[ ]` to apply · `[x]` applied · `[?]` to verify before deciding · `[-]` dropped

**Applied 2026-11-25 (Task 13, branch s-report-v2):** every `[ ]` item below is now `[x]`; exceptions noted inline
(C5.4 sketch deferred). Numbers checked against the re-run (plan.md Task 13 ledger).
**Progress:** session 1 (2026-11-24) reviewed Summary, ch. 1, ch. 2, ch. 3. Session 2 (2026-11-24) reviewed
ch. 4 (C4.1–C4.9 confirmed) and ch. 5 (C5.1–C5.5). Nothing applied yet.
Session 3 (2026-11-25) reviewed ch. 6–12 + appendix → **review complete**; next: apply everything, re-run,
re-compile.
Pending items from session 2 closed on 2026-11-25 (TDS URLs recorded in C5.1; C5.3 "no FEM, state the bound"
approved).
**Model changes found so far (re-run before the report is rebuilt):** C4.8 burnout motor mass in LC2 (J5 M +18 %,
J6 tension 0.95 → 1.54 N); C5.1 PETG-CF V3.0 strengths (fin root bending MS 4.9/3.2 → 3.2/2.0); C2.2 insert
length 2.5 mm; C2.1 new e-bay threaded-rod/standoff checks.

## Summary
- [x] **S1** "Peak thrust and acceleration are far from any limit (≈ 1208 N)": say what 1208 N is (allowable peak
  thrust = 206 N × k_a?). Verify the number's definition in `report.py`/`envelope` before rewording.
- [x] **S2** Flutter MS is on *speed*, the other MS on *load*: "lowest flight margin = flutter 0.62" mixes metrics.
  State it explicitly (flutter MS 0.62 on speed ≈ 1.62² − 1 ≈ 1.6 on q) and say that on q the binding item is J5
  (k_q 1.85, ch. 10). Apply the same clarification wherever flutter is called "the lowest flight margin"
  (summary, ch. 7 box, ch. 11 T4).
- [-] 132 vs 133 m/s (v_max for flutter vs q at burnout): < 1 %, Lorenzo: leave it.

## Ch. 1 — Quantities and symbols
- [x] **C1.1** Use **g** everywhere, not g₀: §1.2 defines "g₀ = 9.81 m/s²" and writes m(a + g₀); ch. 4 §4.2
  formulas use (a + g₀) too. Replace with g (define once: g = 9.81 m/s²). Grep the whole `.tex` + generated tables
  + figure labels for `g_0` / `g0`.
- [x] **C1.2** §1.3: explain where α = arctan(w/v) comes from: the gust w is **perpendicular** to the rocket axis,
  the axis is still along the flight path, so the relative wind has components v (along the axis) and w (across)
  → tan α = w/v. Short mention of the assumptions (axis not yet turned, gust perpendicular and sudden; |v_rel| =
  √(v²+w²) ≈ v). Optional small velocity-triangle sketch. Note that at rail exit the rail keeps the axis vertical,
  so the assumption is nearly exact there.
- [x] **C1.3** §1.4: expand C_Nα (briefly): C_N is dimensionless (N = q A_ref C_N; q·A_ref ≈ 30 N at LC2 as a feel
  for the scale); linear in α for small α → C_Nα = slope, per radian (α in rad); all components use the same
  A_ref so their C_Nα add (total ≈ 13.6) and the CP is the C_Nα-weighted mean of their x_i (link to §1.5);
  slender-body origin: C_Nα = 2 ΔA/A_ref → nose = 2 whatever its shape, cylinder = 0 (only body lift ∝ sin²α at
  large α), boat-tail negative (area decreases: 2[(40/60)² − 1] = −1.11, moves CP forward); fins from Barrowman
  (§4.1), the largest contributions.
- Rest of ch. 1 (§1.5–1.11): OK per Lorenzo.

## Ch. 2 — The rocket and its load path
- [x] **F2.1** Fig. 2.1: the thrust arrow is drawn at x ≈ 785; the `upper_retainer` bulkhead is at **x 710**
  (J9/J10). Move it; keep the label inside the plot.
- [x] **F2.2** Fig. 2.1: labels "lower fuselage" and "rear trans." overlap.
- [x] **F2.3** Fig. 2.1: draw the real outer profile (nose ogive, Ø60 → Ø40 boat-tail) instead of rectangles; name
  the short parts (`upper_closure`, `mid_closure`, `low_chute_ret`, `upper_retainer`).
- [x] **F2.4** Layout: Table 2.1 floats to the next page and leaves half of p. 7 empty.
- [x] **C2.1** E-bay bars at `mid_closure` (Lorenzo 2026-11-24): the bars of the two bays are screwed onto **two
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
- [x] **C2.3** §2.2 "Bending" item (priority): rewrite the e-bay part per C2.1 — bars continuous through
  `mid_closure` (threaded rods + standoff) carry the bending in their plane; in the ⟂ plane the half-shells carry
  it, through the J3 screws → `mid_closure` → J4 screws.
- [x] **C2.4** §2.2 "Thrust" item: one line on the F35 — it sits in the adapter (project M), so its thrust reaches
  the bulkhead through the adapter; loads ≈ 3.6× smaller (acceleration); project M must make the adapter bear on
  the bulkhead. The report's numbers are for the G154 (Ø35 case directly on the bulkhead).
- §2.2 otherwise OK (Lorenzo: clear; J10/J11 in tension confirmed).
- [x] **C2.5** H3 "tight carbon rods, no slack": keep it, but justify it. CAD holes are Ø5.15–5.25 on a Ø5 rod, yet
  the **printed** holes are tight: the rods needed light sanding (rod ends and the printed channels) plus dry
  lubricant, and still need some force to slide in (Lorenzo 2026-11-24) → no radial slack in practice. Write
  this in H3 (and/or §6.1), so the reader does not infer slack from the CAD diameters.
- [x] **C2.6** H19 (screw bears on the 0.8 mm straight hole only): Lorenzo 2026-11-24 — **very conservative**; the
  countersink was designed tight on purpose, and by eye the screw head bears well on the cone. Record this as
  Lorenzo's observation in H19 and use it as input to **open point 1** (FEM case A vs B → B looks realistic for a
  seated, tightened screw). Decision on which bound to adopt: when we review ch. 9 / ch. 12.
- Other hypotheses (H1, H5–H7, H9–H18, H20–H23): OK per Lorenzo.
- [x] **C2.2** Inserts: always the same insert (M2, Ø3.2 OD) but **length 2.5, 3 or 4 mm depending on the part**
  (Lorenzo 2026-11-24). Model uses 3.0 mm everywhere (capped by hole depth). Set the length per joint in
  `inputs.py` (`_joint`), fix "3 mm long" in §5.2. Ø3.1 holes: same insert, less knurl engagement → weaker hold
  (factor 0.6 stays until T2).
  - **Decision (Lorenzo 2026-11-24):** the length per existing part is unknown (not recorded at build time) →
    **assume the shortest, 2.5 mm, in every existing part** (conservative); still capped by the hole depth.
  - For redesigned parts: choose the insert length per part by need and **record it** (CAD/design doc). Add this
    to `PLAN.md` backlog (S / redesigns) and to the S design notes.

## Ch. 3 — Design case and load cases
- [x] **C3.1** Table 3.1, LC1 rows: v = 132.5 and q = 0.00 are misleading (peak acceleration is at t ≈ 0.6 s, at a
  much lower speed; v is v_max used only for the drag, q = 0 only means "no normal force"). Show "—" for v and q
  in LC1 and add a table note: "drag taken at q_max (conservative)". Change in `report.py` (loadcases table).
- [x] **C3.2** (minor, low priority) H2 wording: the G10 aft retainer does **not** hold the motor during the
  aerodynamic deceleration (in the coast the motor pushes forward on the bulkhead, F_b ≈ 4 N in LC2); it is
  loaded when the airframe is pulled forward relative to the motor (parachute opening, ejection, tail-first
  landing). No explanation of the 4 N needed in the text (Lorenzo: already clear).
- Rest of ch. 3: OK.

## Ch. 4 — Aerodynamic and inertial loads
*Presented to Lorenzo on 2026-11-24, not yet discussed. Items below are my proposals, `[?]` until he confirms.*
- [x] **C4.1** Table 4.2 (`joint_loads.tex`): missing group header — three P/V/M column groups with no
  "LC1 / LC2 / LC3" label above them. Add a `\cmidrule` header row in `report.py`. (Confirmed by Lorenzo.)
- [x] **C4.5** Ch. 4 needs a short **introduction** (Lorenzo 2026-11-24) before §4.1:
  - why only nose, fins and boat-tail make a normal force: in slender-body theory a section makes lift only where
    its area changes (C_Nα = 2 ΔA/A_ref) → constant-Ø body = 0 at small α (only the sin²α body lift); this makes
    Fig. 4.1a readable (link to C1.3);
  - where the inertia profile comes from (Fig. 4.1b): every **weighed** part (`masses.md`, assembly `Mass_g`)
    spread uniformly over its CAD extent (x_min…x_max of the assembly link); parachute and piston from the `.ork`;
    motor, planned +200 g (50 mm block at x 270) and nose ballast (30 mm at x 87.5) added per configuration.
    Note: uniform spread ignores the CAD CoM inside each part (small effect).
  - how P, V, M are computed per load case: d'Alembert (rigid body + inertia forces), 1 mm grid, cumulative sums
    from the nose; what changes between LC1/LC2/LC3 (a, q, α, drag q) — a small table: LC1 a = a_max, α = 0,
    drag at q_max; LC2 a = −D/m − g (coasting), q = q_max, α = 2·atan(w/v); LC3 a = a_max, q at rail exit,
    α = atan(w/v_rail).
- [x] **C4.6** §4.2 formulas: recall that N_i is the normal force of component i from §4.1 (N_i = q A_ref C_Nα,i α)
  and x_i its CP; g₀ → g (C1.1); put M(x) on its own line, not beside V(x).
- [x] **C4.7** (answer to Lorenzo, add a line in §4.2 or ch. 1): V is the transverse force across the cut (one
  side slides sideways relative to the other), **not** a rotation about the rocket axis — that would be torsion
  (roll), zero here (symmetric, uncanted fins). The rotation θ̈ is pitching about the CG.
- [x] **C4.9** (from Lorenzo's question, add to the C4.5 intro): where V comes from. V ≠ 0 only if there is a
  lateral force, i.e. α ≠ 0 (gust/crosswind in this model; in reality also pitch oscillation after a gust —
  covered by the ×2 overshoot — thrust or fin misalignment, launch-rod tip-off). With α = 0 and a symmetric
  rocket V = M = 0 (LC1). Gravity on an inclined rocket gives no V: it acts on every gram in proportion, like the
  inertia (free fall). Even with α ≠ 0 the net lateral force is balanced by the inertia; V and M exist only
  because the aero forces are **concentrated** (nose, fins) while the mass is **spread** along the rocket.
  Note on C4.3: after C4.8 the e-bay lobe becomes the larger one (+1.75 vs −1.28) — rewrite C4.3 with the new numbers.
- [x] **C4.8 MODEL BUG (found 2026-11-24, fix confirmed by Lorenzo):** LC2 (max q **at burnout**) uses the motor mass **at
  lift-off** (291 g) for the mass distribution and the deceleration; at burnout the case is 291 − 134 = 157 g.
  Re-run with 157 g (quick check, `loads.distribution`):

  | config | M e-bay max | M fin-root min | J5 | J8 | J9 |
  |---|---|---|---|---|---|
  | b50, 291 g (report) | +1.55 | −1.60 | 1.40 | −0.95 | −1.10 |
  | b50, 157 g | +1.75 | −1.28 | **1.65** | −0.58 | −0.88 |
  | b100, 157 g | +1.53 | −1.28 | 1.44 | −0.62 | −0.88 |

  → J5 moment **+18 %** (lighter tail: the inertia balance shifts toward the nose); J5 hand MS 0.85 → ≈ 0.57
  (FEM case A ≈ 0.64 → ≈ 0.39); k_q 1.85 → ≈ 1.57. Aft joints get lighter. Fix: config field for the burnout
  motor mass, used in LC2 (LC1/LC3 keep the lift-off mass). Then re-run margins + envelope (recovery unaffected).
- [x] **C4.2** Fig. 4.2: the caption overlaps the page number "15" (float too tall for the page). Shrink the figure
  or split LC1/LC2 onto separate floats. (Clear bug.)
- [x] **C4.3** "In short" + Fig. 4.2 caption are **wrong about where the peak is** (checked 2026-11-24 with
  `loads.distribution`, LC2): M has two lobes — **+1.55 N·m at x ≈ 299** (lower e-bay, b50; b100 1.29) and
  **−1.60/−1.61 N·m at x ≈ 649** (upper-fin root, inside `lower_fuselage_v1` between J8 at 604 and J9 at 701, no
  joint there). The macro 1.60 is the max |M|, i.e. the fin-root lobe, not the e-bay. Rewrite: name both lobes
  with their x; say that the fin-root peak falls between joints (J9 sees −1.10, J8 −0.95). Table 4.2 shows |M| —
  add "magnitude; sign in Fig. 4.2" to the caption. Also drop "separation joint" from the caption (unclear term).
- [x] **C4.4** (optional) LC1 plot: the V and M panels are identically zero (α = 0); drop them and say
  "V = M = 0 (α = 0)" in the caption.
- (g₀ in the §4.2 formulas: already covered by C1.1.)
- Possible addition for readability (from the discussion): a one-line "feel for the size" in §4.2 or §5.2 —
  M = 1.4 N·m at J5 → 2M/(n r) ≈ 12 N on the worst screw, ×1.5 = 18 N vs 34 N wall bearing allowable → MS 0.85.

## Ch. 5 — Joints
- [x] **C5.1** Data-sheet sources (Lorenzo 2026-11-24): every data-sheet value must cite the **exact document**
  (title, version, date) **and where it was downloaded** (URL + access date), and a copy should live in the repo
  (`docs/references/`). Status 2026-11-24: `inputs.py` cites "Bambu ASA-CF Technical Data Sheet V1.0" and
  "Bambu PETG-CF Technical Data Sheet V2.0" but **no URL and no local copy**; the values could not be re-checked
  (third-party copy at lesimprimantes3d.fr → HTTP 403). Only bending XY 72 MPa is confirmed by the official product
  page (bambulab.com/en-us/filament/asa-cf). **Action:** Lorenzo downloads the official TDS (ASA-CF, PETG-CF) from
  the Bambu product pages → I re-check every value (σ_z 30±4 and σ_xy 34±3 in particular: Z ≈ XY is unusual for a
  CF-filled filament), the specimen conditions (annealing, infill, orientation) and whether ± is defined; then add
  the citation to Table 5.1, Appendix A and `inputs.py`. Same for the other sources (ISO 3506-1, EN 755-2, NASA SP-8007).
  - **Checked 2026-11-24** against the TDS Lorenzo downloaded into `docs/references/`:
    - ASA-CF TDS **V1.0** (`Bambus_ASA-CF_Technical_Data_Sheet.pdf`, PDF modified 2025-11-14): every value in
      `inputs.py` matches (E 4200±270 / 2290±260, σ_t 34±3 / 30±4, σ_b 72±5 / 33±3, ρ 1.02). Z ≈ XY in tension is
      really what Bambu publishes. Specimens: 100 % infill, **annealed + dried 80 °C 12 h**. The specimen table
      says nozzle 220 °C / bed 35 °C, the footnote 275 / 90 → TDS inconsistency, mention it. The **± is not
      defined** (std dev, range?), no specimen count, no print orientation of the XY bars.
    - PETG-CF: the downloaded file is **V3.0** (PDF 2023-08-29); `inputs.py` cites "V2.0" with **different
      strengths**: σ_t XY 59±4 → **35±5**, Z 38±3 → **29±4**, σ_b XY 83±4 → **70±5**, Z 62±3 → **48±4**; moduli
      equal (2460/1340). Origin of the V2.0 numbers unknown (not verifiable) → **use V3.0**. Effect (quick check):
      fin root bending MS upper 4.92 → **3.23**, lower 3.17 → **1.98**; flutter unchanged (uses E_z/G only).
    - **URLs (Lorenzo 2026-11-25)**, cite with access date 2026-11-24:
      ASA-CF V1.0: https://store.bblcdn.com/s7/default/44b0a48ab1d84e819647c980eb179ae9/Bambus_ASA-CF_Technical_Data_Sheet.pdf
      PETG-CF V3.0: https://store.bblcdn.com/626e4f424bf345ae965ad0ddfcaf2459.pdf
      PETG-CF V3.0 specimens: 100 % infill, nozzle 255 °C, bed 70 °C, 150 mm/s, **annealed + dried 65 °C 8 h**.
- [x] **C5.2** §5.1: explain the assumptions behind σ_allow (Lorenzo 2026-11-24). Add a small table "factor / what
  it covers / basis / confidence":
  - **−2s**: data-sheet ± taken as one standard deviation (not stated in the TDS — check, C5.1); mean − 2s ≈ the
    2.5 % lower tail of a normal distribution; sample count unknown → not a statistical A/B basis value.
  - **k_p = 0.8**: engineering judgement, **not derived from data**: no annealing + Lorenzo's settings vs the TDS
    specimens. Say what it does **not** need to cover: wall bearing/tear-out act on the solid perimeters (2 walls),
    not on the 15 % infill — so the "15 % infill" argument in §5.1 is misleading for the joint checks; it matters
    for the insert bosses and the bulkhead.
  - **τ = 0.58 σ** (von Mises): an isotropic rule applied to a layered material; interlayer shear could differ.
  - **σ_br = 1.2 σ**: assumption (plastics: bearing ≈ compressive strength ≈ 1.0–1.5 × tensile).
  - Which test replaces which factor (ch. 11).

- [x] **C5.3** H18 (Lorenzo 2026-11-24: "the 7.5 mm couplings also resist bending, not only the screws"). Correct:
  screws and coupler are **two parallel paths**. The report checks **each one as if it carried the whole M alone**
  (screws: H18 / outer wall bearing; coupler: "coupler fit" column, J5 MS 5.68 with full M + V) → bounding,
  conservative for both; say this explicitly in H18 and §5.2. Real split depends on the clearances:
  - nominal CAD: shank Ø2 in Ø2.2 hole → screws engage after a joint rotation ≈ 0.1/29 ≈ 0.2°; spigot with 0.2 mm
    diametral clearance over 7.5 mm rocks ≈ 0.2/7.5 ≈ 1.5° before two-point contact → screws carry almost all;
  - tight printed fit (like the rods, C2.5) → the coupler takes a large share (stiffer, MS 5.7 alone).
  - Second conservatism: with the end faces in contact the joint pivots on the compressed edge, not on the axis;
    for 8 screws the most loaded screw force becomes M/(6r) instead of M/(4r) (−33 %).
  **Answer (Lorenzo 2026-11-24):** couplings are a snug fit: they slide in without force, friction holds the lower
  part when lifted by the upper one, shaking separates them → clearance ≈ 0, the coupler engages from the start and
  shares the moment with the screws. **Decision:** state it in H18/§5.2 as a conservative bound (each path checked
  alone); no FEM unless the joint margin becomes decisive. (Pending Lorenzo's OK on not doing the FEM.)
  Also §5.2 worked through with Lorenzo — see C5.4.
- [x] **C5.4** (sketch of one screw deferred: described in text, ledger ruling) §5.2 clarity (Lorenzo asked for a fuller explanation, 2026-11-24). Add to the text:
  - derivation of 2M/(nr) (forces ∝ distance from the neutral axis, Σy² = n r²/2) and that the radial screws are
    loaded **in shear by an axial force**; worst orientation = bending plane through a screw (between two screws
    the force is × cos 22.5° = 0.92);
  - a small sketch of one screw: outer wall (0.8 mm straight + 1.2 countersink), insert in the inner wall, edge
    distance e = 3.75 mm to the part end, and the shear planes of each tear-out;
  - say that V goes through the coupler, not through the screws; derivation of p = 6M/(DL²) (linear pressure
    along L, rigid spigot, zero clearance — true per C5.3);
  - define t = 0.8 + 0.6 in the outer tear-out (straight part + half the 1.2 mm countersink);
  - the worked example extended to all 5 screw modes for J5 (table), not only wall bearing;
  - insert length → 2.5 mm (C2.2): insert bearing 203 → 169 N, tear-out 132 → 110 N at J5.
- [x] **C5.5** §5.3 J6 — explain the numbers (Lorenzo 2026-11-24):
  - tension in the coast: P_J6 = D_front − (m_front/m)·D_tot. It is **not** "less inertia because of the fins":
    each half would decelerate by its own drag/mass + g; the aft half has 72 % of the drag (fins, boat-tail, base)
    on 61–67 % of the mass → it decelerates more (b100, lift-off mass: 12.2 vs 8.6 m/s² + g) and the front pulls
    away → tension. Give the numbers in a short table (masses, drags, decelerations of each half).
  - with C4.8 (burnout motor mass) the tension grows: b50 0.67 → 1.29 N, b100 0.95 → **1.54 N** → MS vs 5 N
    friction 2.54 → ≈ 1.2.
  - burnout is a sudden step (thrust → 0): the joint load is applied suddenly → dynamic factor up to ≈ 2 — mention
    (MS ≈ 0.1 with ×2), all the more reason to measure the friction.
  - friction 5 N is an assumption → **simple test**: hold the rocket by the front half (aft half without motor,
    ≈ 456 g ≈ 4.5 N) and see if the aft half stays on; then hang weights.
    **Lorenzo 2026-11-24: yes, J6 too holds the aft half when lifted** (shaking separates it) → friction ≥ ≈ 4.5 N
    measured qualitatively; say so in §5.3 and keep the weight test (to get the real value) in ch. 11.
  - contact bearing 7688 N = 364 mm² (Ø60/56 ring end face) × σ_br,z 21.1 MPa: a local crushing limit, large
    because compression is never what sizes this airframe; the real compression limit is shell buckling (ch. 6).
  - bending: p = 6M/(DL²) + V/(DL) with D = 56, **L = 25 mm** (the J6 fit is 25 mm long, not 7.5) → 0.24 MPa;
    allowable σ_br,xy = 1.2 × (34 − 2·3) × 0.8 = 26.9 MPa (XY: radial pressure acts in the layer plane).
- [x] **Q (Lorenzo): annealing at home?** Answered in chat 2026-11-24; consider an annealed vs as-printed coupon pair
  in the tests (ch. 11) if the material tests are done anyway.

## Ch. 6 — Rods, walls, e-bay, bulkhead
*Presented 2026-11-25. Lorenzo approved C6.1–C6.12 (status `[ ]`); answers and follow-ups below each item.*
- [x] **C6.1** Rod share 83–89 % (§6.1, Fig. 6.1) assumes **full bond**: `rods_Ix` = 13 904 mm⁴ includes the
  parallel-axis term A·r², i.e. the rods stretch/shorten with the shell (plane sections). The rods only sit in tight
  holes: axial force reaches them only by friction along the channel (and by end bearing in compression, if the
  rods touch the closed ends — real rods are cut slightly shorter). Unbonded (each rod bends about its own axis):
  share **1–6 %** (computed 2026-11-25). So 83–89 % is an **upper bound**; the real share lies between. Safety is
  unaffected (H20: shell alone MS > 20; ch. 5 gives the whole M to the screws). Rewrite §6.1/H3: "by stiffness, if
  fully bonded (upper bound); unbonded ≈ 1–6 %"; Fig. 6.1 caption the same.
- [x] **C6.2** Text "83–89 %" vs Fig. 6.1: the curve dips to **≈ 63 %** at J7/J8 and ≈ 74 % at J9/J10 (thicker
  section at the couplings). Give the range or say "83–89 % away from the joints".
- [x] **C6.3** Fig. 6.1: labels "J7 J8" and "J9 J10" overlap (print one label per pair, or stagger).
- [x] **C6.4** The rods' real purpose (CLAUDE.md: relieve the joints) is not assessed: across J7–J11 they act as
  dowels (carry V and part of M through the coupling). Ch. 5 ignores this (conservative). One sentence in §6.1 +
  open point (quantify only with FEM/test, needs the bond/friction).
- [x] **C6.5** Bulkhead plate bending: allowable is the **flexural** strength σ_b,xy (49.6 MPa), but in the sandwich
  model the 0.6 mm skins work in pure tension/compression → use **σ_t,xy = 22.4 MPa**: MS 7.29 → **≈ 2.7**. Still
  fine; fix in `rods.bulkhead_checks`.
- [x] **C6.6** Bulkhead geometry: Roark formula is for a **solid** plate; check that the `upper_retainer` bulkhead has
  no central hole (Lorenzo / CAD) and how the G154 forward closure bears (rim ring r0 16.5 vs full face — ring is
  conservative for a simply supported plate).
  - **Checked 2026-11-25 (CAD, `upper_retainer.step`):** the bulkhead (local z 0–5) is an **annular plate**, hole
    **Ø15** (r 7.5) to the rim; rings r 25–28 above/below (spigots); the 4 rod holes Ø5.15 at r 23.43 cross it.
    Annular plate (outer simply supported a = 25, inner edge free, ring load W = 176 N at r0 16.5), solved with an
    axisymmetric-plate script (validated: solid case = Roark 10.43 N): **max moment 22.9 N·m/m** (hoop moment at the
    hole edge) vs 10.4 for the solid plate (×2.2) → σ_skin 3.99 → **8.77 MPa**; MS vs σ_t,xy 22.4 (C6.5) **0.70**
    (vs σ_b 49.6: 2.77). Conservative items not counted: rim partly clamped by the rings, 2 solid perimeters at the
    hole edge where the hoop moment peaks. Fix `rods.bulkhead_checks` (annular formula, Roark case 1a or the
    script), H9 text, §6.3. Rod holes near the support: mention, not modelled.
- [x] **C6.7** M3 head/washer bearing 610 N uses σ_br,z = 21.1 MPa (solid material). Under the washer the closure is
  2 perimeters around the Ø3.5 hole + top layers + **15 % infill** (same remark as C5.2: k_p does not cover
  infill) → the real crushing limit may be well below 610 N. Ask Lorenzo what is under the heads (solid boss? top
  layers? modifier in the `.3mf`?). Also: ASA creeps under sustained pressure → preload relaxes over time.
  - **Lorenzo 2026-11-25:** `upper_closure` is practically all solid (layers, no infill) → 610 N holds there.
    `lower_closure`: 3 top layers, then a solid zone of reduced thickness following the walls of the Ø3.5 hole
    (`.3mf`: 3 walls, 10 % gyroid). CAD: Ø7 counterbore to local z 3, Ø3.5 hole z 3–9.5 (floor 6.5 mm), Ø5.25 bar
    pocket z 9.5–15.
  - Estimate (2026-11-25): solid annulus under the washer = 3 walls × 0.42 → Ø3.5–6.0, 18.8 mm² × 21.1 =
    **≈ 400 N** (outer Ø6–7 ring on skin + 10 % infill ignored) → MS at 500 N ≈ **−0.2** for `lower_closure`.
  - **New:** if the bar end **bottoms in its pocket**, its end ring (Ø3.5–5, 10 mm²) presses the floor from the
    other side: limit ≈ **210 N**, and the preload then squeezes only the floor (bar = spacer, shells not clamped).
    **Question to Lorenzo:** when the e-bay is tightened, do the bar ends touch the pocket floors, or are the
    half-shells clamped with the bars free in their pockets? (Also: with C2.1 the bar line length is set by how far
    the threaded rods are screwed in.)
  - **Answer (Lorenzo 2026-11-25): the bar ends touch the pocket floors.** Consequences (to apply):
    - **Correction (Lorenzo 2026-11-25):** the half-shells **are** slightly compressed: the closures force them a
      little when screwed together. So both contacts close: the screw force F splits at each closure floor into
      **S** (half-shell compression, set by how much longer the shells are than the gap the bars fix — small,
      unknown) and **F − S** (bar end on the floor). The bar carries tension **S** along its length (+ bending).
      H8 → rewrite: "the bars are bottomed spacers/ties; the shells are slightly compressed by the fit (S ≤ F)".
    - Keep "half-shells compressed by the preload" as an **upper bound** (S ≤ F = 500 N, MS 5.40); state it so.
    - Bars: tension S + M/(2r) with S ≤ F → the current check (MS 1.28) is an upper bound too; say so.
      In flight ±M/(2r) ≈ 28 N per bar; Euler buckling of a bar (100 mm, pinned) ≈ 1.8 kN.
    - **New critical item: closure floor under the bar end** (ring Ø3.5–5, 10 mm², solid perimeters), loaded by
      F − S ≤ F (bound: F): crushing limit ≈ 10 × 21.1 ≈ **210 N** vs assumed 500 N preload → **MS ≈ −0.58** (assembly, SF 1). Washer side: `lower_closure`
      ≈ 400 N (MS −0.2), `upper_closure` 610 N. The allowable is conservative (21.1 MPa = 1.2 σ_t,z × factors, not a
      measured compressive strength) and the 500 N preload is a guess → report it as "preload must stay below ≈ 200 N",
      not as a failure. Action: inspect the floors under the bar ends at the next disassembly (indentation ring?).
    - **Minimum preload** needed is small: just keep the bars seated; flight load per bar ≈ 28 N × 1.5 ≈ 45 N (plus
      the recovery load if it goes through the bars — ch. 8). → Assembly rule: tighten **snug** (bar seated, then
      a small turn), max ≈ 200 N ≈ 0.12 N·m (T ≈ 0.2 d F) — i.e. two fingers on a short hex key, not "firmly".
    - Redesign options for project D (no change now): metal spacer/washer under the bar end (needs a wider pocket
      floor), more walls around the Ø3.5 hole, or let the bar bear on a larger printed shoulder.
    - Rewrite §6.2 and the ch. 6 "In short"; C6.8 merges into this; C6.9 stays (shell compression check kept as a
      bound: open-cylinder remark + move the 151.5 mm² literal to `inputs.py`).
- [x] **C6.8** Turn the MS 0.22 into an **assembly rule**: compute the **minimum** preload needed to keep the stack
  closed (bar-plane bending M/(2r) ≈ 28 N × 1.5, axial loads in LC1/LC2, and the recovery load if it passes
  through the bars — check in ch. 8) vs the **maximum** the head can take → "tighten snug, not hard"; re-tighten
  before flight (checklist, project F).
- [x] **C6.9** Half-shell compression (preload) uses σ_cr of a **closed** cylinder; the half-shells are open
  (free longitudinal edges). At 3.3 MPa it does not matter (half-shell Euler column P_cr ≈ 32 kN vs 1 kN), but say
  so. Also the 151.5 mm² contact area is a literal in `rods.preload_checks` → move to `inputs.py` with source.
  Bending of the half-shells (1.13 MPa) adds to the preload compression (3.3) — state the combined value.
- [x] **C6.10** E-bay bars: with C2.1 the bar line is bar–threaded rod–standoff–threaded rod–bar; the M3 stainless
  rod (A_s 5.03 mm²) is the weakest section (500 N → 99 MPa + bending) → the checks of C2.1 go into Table 6.1.
  **Question:** how is the M3 thread made in a Ø5/**3** tube? An M3 thread needs a Ø2.5 tap hole; in a Ø3 bore the
  engagement is almost nil → key input for the stripping check.
  - **Lorenzo 2026-11-25:** the bars are bought **already threaded M3** at the ends ("Ø3 inner" was loose wording:
    the bore is made for an M3 screw). Model: tube Ø5 with an internal M3 thread; tension section at the thread
    = π/4(5² − 3²) ≈ 12.6 mm² (major Ø, conservative); stripping check with the real engagement. Fix the "Ø5/3"
    description in `inputs.py`/report (and CLAUDE.md "Ø5/3 × 100 mm") → "Ø5, threaded M3 inside".
- [x] **C6.11** Motor tube row shows "0.00 MPa" (real 4 kPa, F = 21.7 N): looks like a bug. Print in kPa or drop the
  row and say it in the text. Uses the lift-off motor mass in LC2 → C4.8 applies here too.
- [x] **C6.12** Aluminium alloy unknown (145 MPa "assumed", EN 755-2): which alloy/temper are the bars? (6060-T6
  ≈ 150, 6061-T6 ≈ 240, 6063-T5 ≈ 110 MPa). Add to the C5.1 source list.
  - **Lorenzo 2026-11-25:** alloy unknown — AliExpress, "anodized aluminium, RoHS". → Treat as unknown: use a lower
    bound **110 MPa** (6063-T5 class, the weakest common tube alloy; verify the EN 755-2 figure when citing), source
    "AliExpress listing, alloy not stated", confidence *assumed*. No conclusion depends on it (bar stresses
    2–3 MPa in flight, C6.7); it matters only for the thread-stripping check (C2.1).
- LC2 numbers in Table 6.1 (shell tension, e-bay bending, bars) change with C4.8 — regenerated by the re-run.

## Ch. 7 — Fins
*Presented to Lorenzo 2026-11-25 (ch. 7: answered and decided by Lorenzo the same day; applied in Task 13).*
- [x] **C7.1 MODEL BUG — flutter formula off by √2.** `fins.flutter_speed` uses the Peak of Flight 291 form
  `1.337·AR³·P·(λ+1) / (2(AR+2)(t/c)³)`. Martin's TN 4197 form is
  (V_f/a)² = G / [39.3 A³/((t/c)³(A+2)) · (λ+1)/2 · p/p0], 39.3 in psi, p0 = 14.696 psi →
  39.3/14.696/2 = **1.337 already contains the ½ of (λ+1)/2**; the extra "2" in the denominator applies it twice →
  V_f too high by **√2**. Checked algebraically 2026-11-25; same finding in Bennett, Apogee *Peak of Flight* 615
  (Dec 2023) and RocketPy issue #1200 (2026-09, open). Correct form: G / [1.337 AR³ P (λ+1) / ((AR+2)(t/c)³)].
  Effect: V_f upper 323 → **228 m/s** (MS 0.62 → **0.15**), lower 355 → **251** (0.79 → **0.27**); G needed
  146 → **293 MPa** (vs 388 assumed). To do: fix the code + §7.1 formula; cite TN 4197 (Martin 1958) as primary,
  PoF 291 (Howard 2011) and the PoF 615 correction; get a copy of TN 4197 for `docs/references/`.
  (Bennett's PoF 615 also proposes ε = planform centroid instead of 0.25 — mention as a sensitivity, not adopted.)
- [x] **C7.2 Airfoil vs flat plate in the flutter formula.** TN 4197 uses a flat plate of thickness t (torsional
  stiffness ∝ c t³). The fins are an airfoil (`.ork` cross-section "airfoil", t 3 mm = max thickness); the report
  itself uses I ≈ 0.036 c t³ (= 0.43 × rectangle) for root bending. Thin-section torsion J = ⅓∫t³dx has the same
  0.43 ratio → V_f × √0.43 = × 0.66: with C7.1 upper **≈ 150 m/s**, lower ≈ 165 → V_f/V_max ≈ 1.14 / 1.25 for the
  G154 (MS −0.24 / −0.17 vs the 1.5 criterion); G needed ≈ 680 MPa. Depends on the real profile → **question to
  Lorenzo**: fin section (NACA 00xx? flat with rounded/bevelled edges?), measured max thickness.
  For the F35 (v_max 56 m/s) and G115 (93 m/s) the margin is large even in the worst case (150 ≥ 1.5 × 93 = 140).
  For the G154: 1.5 criterion met only if v_max ≲ 100 m/s (worst case) → candidate input for the grain design
  (PLAN goal: redesign the grain rather than the airframe).
  - **Checked 2026-11-25 in FreeCAD (`upper_fin.FCStd`, Rocket WB Fin, read only):** RootCrossSection = airfoil,
    root 95 / tip 41 mm, span 50, sweep 50, thickness 3 mm root and tip; max thickness at **30 % chord**, area =
    0.684 c t → **NACA 00xx** (t/c 3.2 % root ≈ NACA 0003, 7.3 % tip ≈ 0007). Measured on sections at z 0.05–49:
    **∫t³dx / (c t³) = 0.472** at every station → V_f × √0.472 = **× 0.687**. With C7.1: upper **≈ 157 m/s**,
    lower ≈ 172 (same profile assumed) → MS vs 1.5 × 132: **−0.21 / −0.13**; G needed ≈ **620 MPa** (vs 388).
    Lorenzo: printed max thickness **3 mm** (= CAD). Thin edges eaten by the slicer: negligible for ∫t³.
    F35 / G115 fine (157 ≥ 1.5 × 93 = 140). G154: 1.5 criterion needs v_max ≲ 105 m/s.
  - **Option (no airframe change):** print the fins **flat** (layers in the fin plane): torsion then shears inside
    the layers → in-plane G (E_xy-based 891 MPa) → V_f ≈ 157 × √(891/388) ≈ 238 m/s, MS ≈ +0.2; root bending would
    also use XY strengths. Cost: 0.2 mm stair-stepping on a 3 mm airfoil. To discuss with Lorenzo; T4 would then
    test flat-printed fins.
  - **Decision (Lorenzo 2026-11-25):** no action on the fins now. F35 is well inside the margins; the G154 data
    are an upper bound Lorenzo does not expect to reach (design already oversized). Keep the note: tight flutter
    margin for the G154 → **re-evaluate after the real motor tests** (measured thrust curve → real v_max), then
    decide flat-printed fins (technical issues to solve) or a speed limit. Report: state the corrected V_f, the
    v_max ≲ 105 m/s limit and this deferral (ch. 7, ch. 10 envelope, ch. 12 open points); add to PLAN backlog (S).
- [x] **C7.3 Test T4 should measure the real fin, not a coupon:** torsion of a printed fin clamped at the root
  (known torque, measure the tip twist) → effective GJ, which includes the airfoil, the layer shear modulus and the
  print quality in one number; then V_f from G_eff = GJ/J_flat. Makes C7.2 and the G assumption one test.
- [x] **C7.4 Root fixity:** TN 4197 assumes a clamped root. The fins sit in sockets (upper: T-foot in the
  `mid_fuselage` socket); any play at the root lowers V_f. Say it in H22; question: how snug is the fin in its
  socket?
  - **Lorenzo 2026-11-25:** the fins lock into the socket, **zero play** → clamped root is a fair assumption; say so
    in H22.
- [x] **C7.5 Root bending allowable** σ_b,z: with PETG-CF V3.0 (C5.1) 48 → MS 3.2 / 2.0. Flexural Z is the right
  property here (TDS Z bars bent across layers = the fin root case). Note the stress concentration at the
  fin–tab/foot junction (sharp corner on a layer interface?) — ask Lorenzo whether there is a fillet.
  - **Checked in FreeCAD 2026-11-25:** at the root (z = 0, body surface) the airfoil meets the through-the-wall tab
    (90 × 12 × 3 mm, **rectangular**, full 3 mm) with no fillet: flush at 30 % chord (t = 3), elsewhere a small
    step (airfoil thinner than the tab). The step is where the airfoil is thin, i.e. near the neutral axis of root
    bending → small stress concentration; one sentence in §7.2. T-foot flanges (z −12…−10, ±3 mm): 0.5 mm fillets
    only on the outer edges; the re-entrant corner tab–flange (y ±1.5, z −10) is sharp — matters only for fin
    pull-out (landing), not for flight bending. No change proposed (anti-goal), note for a future fin redesign.
- [x] **C7.6 Table 7.1 / text:** drop the LC3 rows (≥ 10× smaller, say so in a note) and keep one socket row per
  fin set; "In short" and the flutter MS change with C7.1/C7.2 (and S2: margin on speed vs on q).
- [x] **C7.7** §7.1: state that t = 3 mm is the `.ork`/CAD max thickness and that the CAD fins are enlarged
  to compensate the slicing loss → the printed fin thickness should be measured (input for C7.2).

## Ch. 8 — Recovery and landing
*Presented 2026-11-25; C8.1–C8.7 approved by Lorenzo. Explanations given in chat (worth adding to §8.1/§8.2): infinite vs finite mass and R_m; J5 derivation (621 N × 94 % / 8 = 73 N vs 33.8 N); why J5 > J8 (joint load = F × fraction of the half's mass beyond it; the lower anchor sits mid-half, 24 % is pushed via J7).*
- [x] **C8.1** "In short" reads as "the recovery fails". Reframe: 30 m/s is a **fault case** (opening ≈ 3 s late);
  at a nominal opening (apogee speed 1–6 m/s) F ≈ **25 N** and every item has a huge margin; the binding item (J5,
  v_lim 16.6 m/s, F ≈ 190 N) gives the **requirement for project D**: the canopy must open below ≈ 16 m/s, i.e.
  within ≈ 1.5 s of apogee (Fig. 8.1 / flight_loads table). Also say what happens above: the weakest joint
  (J5, outer-wall bearing) tears, not the cord.
- [x] **C8.2** C_k = 1.8 (infinite mass) is very conservative here: mass ratio R_m = ρ (C_D S)^1.5 / m ≈ **0.67**
  (m ≈ 0.9 kg) → between infinite- and finite-mass regimes, where Knacke's opening factor is lower; the elastic
  shock cord lowers the peak further. Keep 1.8 as the bound, add one sentence with R_m; a refined C_k (or a
  measured force, e.g. a drop/tow test with a spring scale) would raise every v_lim by √(1.8/C_k). Project D.
- [x] **C8.3** "e-bay bars as tension path" uses the 610 N head-bearing limit (Ø7 washer, solid). Per C6.7 the
  `lower_closure` floor under the washer holds ≈ **400 N** (3 walls solid annulus) → T(J5)/2 = 293 N × 1.5 vs 400:
  MS 0.39 → **≈ −0.09**, v_lim 35 → **≈ 29 m/s**. Still above J5 (16.6), so the conclusions do not change.
  (Direction checked: with the closure pulled aft, the floor presses on the washer side, the bar-end contact
  unloads.)
- [x] **C8.4** Fig. 8.1: the legend sits on top of the "eye screws" bar and the "≈ 1 s late" label → move the
  legend outside the bars (lower right, below the axis, or upper left free area). Also show the nominal-opening
  zone (0–6 m/s) shaded.
- [x] **C8.5** Table 8.2: J2 shows "−0.00" in red (MS −0.002) → print 3 decimals near zero or round to "0.00" with
  the tight colour; avoid a red "−0.00".
- [x] **C8.6** J2–J5 in tension are checked as if the M2 screws carried everything; the bars (bottomed spacers/ties,
  C6.7) are a stiffer parallel path → screws see much less. State it as a bound (same logic as C5.3).
- [x] **C8.7** Landing: add the energy for scale (½ · 0.9 kg · 5.5² ≈ 14 J) and that fins / rear transition are
  replaceable parts by design — no sizing. OK as is otherwise.
- Checked: `low_chute_ret` is ASA-CF (the `.3mf` says PLA; `masses.md` already records Lorenzo's ✅ ASA-CF).

## Ch. 9 — FEM
*Presented 2026-11-25 with a didactic walk-through (Lorenzo has no FEM background). C9.1–C9.5 approved by Lorenzo.*
- [x] **C9.1 Open point 1 (case A vs B):** with C2.6 (countersink tight, head seats well on the cone) adopt **B as
  the best estimate** and A as the lower bound; hand checks stay as they are (between the two). J5: v_lim A 15.7 /
  hand 16.6 / B 20.9 m/s. LC2 with C4.8 (J5 M +18 %): MS A 0.64 → ≈ 0.39, B 1.91 → ≈ 1.47. Decide with Lorenzo
  (also ch. 12).
- [x] **C9.2** Table 9.1 mixes averaged values (σ_zz, τ_z, 0.4 mm sphere) with the **raw** peak of −σ₃ (bearing).
  Either average −σ₃ too, or say why raw (contact-pressure peak on the hole surface) and give both.
- [x] **C9.3** Insert cases load the outer **3 mm** of the hole; with C2.2 (2.5 mm inserts) re-run with 2.5 mm
  (or scale ≈ × 1.2): J5 insert boss LC5 MS 0.15 → ≈ −0.04, v_lim 32 → ≈ 29 m/s. Not binding (wall 16–21 m/s).
- [x] **C9.4** Add a short "how to read a FEM" box for non-specialists: mesh, boundary conditions, load as a cosine
  pressure, linear → results per newton, what σ_zz / τ_z / σ₃ are in this frame, why a 0.4 mm average (critical-
  distance idea: a judgement, not a measured length; give the raw/averaged ratio), what convergence means.
  Assumption to state: isotropic with E_z; in a load-driven problem stresses depend little on E, so ignoring the
  printed orthotropy changes the stress pattern only mildly.
- [x] **C9.5** Explain the new mode "tension across the layers beside the hole" physically: the classic stress
  concentration at the flanks of a loaded hole (net-section tension, K_t ≈ 2–3); the hand checks have no such mode
  because the net section of the whole ring is large, but the local peak acts across the layers (weakest
  direction). Fig. 9.1 caption: say the black line encloses the zone where MS < 0 at 30 m/s.
- [x] **C9.6** (from Lorenzo's question) State in §9.1 why a **solid** model is valid here: **Lorenzo checked in the
  slicer 2026-11-25: the fuselage walls (parachute seat and e-bay half-shells) are fully solid, 5 perimeters, no
  infill**; the 1 mm fin-section
  shell is fully solid, and the slicer adds perimeters around every hole → the loaded zones are solid material. Less
  exact for the insert bosses (thicker, some infill inside), but the loaded zone next to the hole is perimeters.
  Parts with infill could still be modelled: homogenized core (reduced E), skins + core regions, or the explicit
  gyroid (costly) — not needed for pass 1.
- [x] **C9.7 Model input:** `rods.WALL_EFF` = 0.864 comes from `effective_thickness(2 mm, walls_asa = 2, 15 %)`;
  the real walls are **5 perimeters, solid** → efficiency **1.0** for the 2 mm body walls (parachute seat, e-bay
  half-shells). Effect: shell section A and I +16 % → shell stresses −14 % (old values were conservative), rod
  share by stiffness slightly lower (C6.1). Record the source in `inputs.py` ("Lorenzo 2026-11-25, slicer: 5
  perimeters"). Check the other body parts (`mid_fuselage`, `lower_fuselage_v1`, closures) the same way.
  - **Lorenzo 2026-11-25:** `mid_fuselage` and `lower_fuselage_v1`: the ends (≈ 20 mm, around the screw holes) are
    solid, 5 perimeters; the central zone has **2 walls** (+ infill/gap as sliced). → wall efficiency per x-zone:
    1.0 within ≈ 20 mm of each end, current value (0.864 for 2 mm; check the 1 mm fin-section shell) in the middle.
    The FEM cases (J8 in `mid_fuselage`, near the end) stay valid (solid). Closures: still to check.

## Ch. 10 — Margins and motor envelope
*Presented 2026-11-25; C10.1–C10.6 approved by Lorenzo. Numbers below are quick estimates from the corrections found so
far — the re-run will give the final ones.*
- [x] **C10.1 The envelope changes a lot** with C4.8, C6.5/C6.6 and C7.1/C7.2 (current k → estimate):
  | driver | report | estimate | set by |
  |---|---|---|---|
  | a | 5.86 (111 g) | **≈ 1.70 (≈ 32 g)** | `upper_retainer` bulkhead, annular plate, σ_t skins (C6.5/C6.6) |
  | q | 1.85 (19.7 kPa) | **≈ 1.57 (≈ 16.8 kPa)** | J5 outer wall bearing, burnout motor mass (C4.8) |
  | v (flutter) | 1.62 on v (215 m/s) | **≈ 0.79 on v (≈ 105 m/s), 0.63 on q** | upper fins, corrected formula + airfoil (C7.1/C7.2) |
  → with the current G assumption **flutter governs** and the G154 nominal (132 m/s) is already outside; per
  Lorenzo's decision (C7.2) this is reported as such and deferred to the real motor tests. Without flutter: q limit
  ≈ 200 Ns at 154 N avg (sweep row 200/154: 16.5 kPa OK, 200/200: 17.5 over); a limit cuts the 300 N-average rows
  (38 g) and borderline 250 N (31.5 g).
- [x] **C10.2** Sweep table/Fig. 10.2: add a v_max-vs-flutter check (column "structure" now tests q only, maybe a)
  and a third panel or a line for v_max vs V_f/1.5. Stability column stays.
- [x] **C10.3** "In short": rewrite — flutter (on the assumed G) and then q bound the envelope; stability is no longer
  "the first limit". State the F35/G115 margins explicitly (well inside every limit), since the first flight is F35.
- [x] **C10.4** S1 (1208 N): it is a_lim × m_liftoff (111 g × 1.117 kg × 9.81) — an "equivalent thrust", not an
  allowable thrust; with C10.1 it becomes ≈ 32 g. Express the a-limit as peak thrust on the bulkhead
  (W_lim ≈ 1.70 × 176 N ≈ 300 N net of motor inertia) or as peak acceleration, with the definition.
- [x] **C10.5** Table 10.1 / Fig. 10.1: all negative margins are LC5 at the 30 m/s placeholder (C8.1) → split:
  flight table (as Table 10.2) + recovery ranked by v_lim (link to Fig. 8.1) instead of MS at an arbitrary 30 m/s.
  Fig. 10.1: the legend overlaps the bars, and the "−0.69 LC5" labels overlap the bar ends; move the legend out.
- [x] **C10.6** Table 10.2 will change: e-bay bars row (C6.7: upper bound), J5 LC2 (C4.8), flutter (C7.1), fin root
  bending (C5.1 V3.0) → regenerate; flutter row should show its MS on speed **and** on q (S2).

## Ch. 11 — Tests
*Presented 2026-11-25; C11.1–C11.8 approved by Lorenzo.*
- [x] **C11.1 Priorities** (add an order, tied to the first flight): the F35 flight margins are large, so what
  matters for **every** flight is the recovery chain → 1) M3 eye-insert pull-out (`lower_closure_v2`, 500 N
  assumed, MS −0.46 at 30 m/s) and T1; 2) closure-floor crushing under the bar end (new T5, C6.7) → assembly rule;
  3) T2, T3; 4) T4 (matters only for the G154, after the real motor tests, C7.2).
- [x] **C11.2 T1 load range:** 8 screws × real strength (≈ 1.5–2 × the 34 N allowable) → failure ≈ 400–900 N
  (40–90 kg): beyond a luggage scale. Proposal: coupon with **only 2 of the 8 holes** screwed (same geometry,
  load per screw = F/2 → ≈ 100–200 N), or a lever. Use 2.5 mm inserts (C2.2). Compare the failure mode with FEM
  A/B (C9.1).
- [x] **C11.3 T4 formula is wrong for our fin:** J ≈ c t³/3 is a flat plate; the fin is NACA 00xx (∫t³ = 0.472
  c t³, C7.2) and tapered (95 → 41 mm). Better (C7.3): measure the fin's **effective torsional stiffness** and
  convert to an "equivalent flat-plate G" to plug straight into the flutter formula:
  φ = T ∫₀ˢ dz / (G_eq c(z) t³/3) → G_eq = 3 T ∫dz/c(z) / (t³ φ), with c(z) linear root→tip
  (∫dz/c = s · ln(c_r/c_t)/(c_r − c_t)). This includes airfoil, layer shear and print quality. If flat-printed fins
  are considered, test one of each orientation.
- [x] **C11.4 New T5 — closure floor under the bar end:** a printed coupon (same `.3mf` as `lower_closure`, floor
  6.5 mm, Ø3.5 hole) loaded by a Ø5/3 tube end with weights in steps (210 N ≈ 21 kg is the estimated limit);
  look for the indentation ring. Cheaper alternative: inspect the real floors at the next disassembly (C6.7).
- [x] **C11.5** T2: "2 mm strip, same walls and infill" → per C9.6 the walls are **5 perimeters, solid**: print the
  strip that way (and one with the 2-wall middle zone of `mid_fuselage`, C9.7, if useful).
- [x] **C11.6** T3: add PETG-CF Z-bending bars (fin root bending uses σ_b,z of PETG-CF) and optionally an annealed vs
  as-printed ASA-CF pair (question from session 2).
- [x] **C11.7** J6 friction: Lorenzo already verified qualitatively that J6 holds the aft half (≈ 4.5 N, C5.5) —
  say so; the weight test gives the real value.
- [x] **C11.8** Not a structural test but now a key input: the **measured thrust curve** of the real motor (v_max,
  a_max → flutter and envelope, C7.2/C10.1). Mention as the input that closes ch. 10.

## Ch. 12 — Open points
*Presented 2026-11-25: proposed rewrite of the list (`[?]` until Lorenzo confirms).*
- [x] **C12.1** (approved 2026-11-25) Rewrite the list with today's decisions:
  1. **FEM outer wall (old 1) → decided** (C9.1): B best estimate, A lower bound, hand checks in between; T1 confirms.
  2. **Design opening speed (old 2)** → project D. Requirement: open below ≈ 16 m/s (≈ 1.5 s after apogee); a
     refined C_k (R_m ≈ 0.67, elastic cord, C8.2) would raise every limit by √(1.8/C_k).
  3. **Flutter for the G154 (new, C7.1/C7.2)**: with the corrected formula and the airfoil, V_f ≈ 157 m/s →
     v_max ≲ 105 m/s for the 1.5 criterion. Deferred to the real motor tests (Lorenzo 2026-11-25); options:
     flat-printed fins (in-plane G) or a speed limit on the grain. F35/G115 unaffected.
  4. **Thrust bulkhead (new, C6.6)**: annular plate (Ø15 hole), MS ≈ 0.70 → sets the acceleration limit ≈ 32 g.
  5. **E-bay assembly rule (new, C6.7/C6.8)**: preload ≲ 200 N (bar-end ring on the closure floor), snug + re-tighten
     before flight → project F checklist; redesign options (metal spacer, more walls) → project D. T5 / inspection.
  6. **Washers (old 3)**: unchanged.
  7. **Heat of the motor case (old 4)**: unchanged; with the F35 the adapter (project M) sits between case and tube.
  8. **Ejection pressure (old 5)**: pass 2, unchanged.
  9. **Assumed values (old 6)** updated: M3 eye insert pull-out 500 N, Ø3.1 factor 0.6, k_p 0.8, insert length
     2.5 mm everywhere (C2.2), aluminium alloy of the bars (C6.12), J6 friction (≥ 4.5 N verified qualitatively),
     bar preload now only an upper limit (C6.7); data-sheet citations with URL (C5.1).
  10. **Stability with a bigger motor (old 7)**: unchanged (now second to flutter, C10.3).
  11. **Carbon rods (new, C6.1/C6.4)**: real share between unbonded (1–6 %) and bonded (63–89 %); their dowel effect
      at J7–J11 is not counted. FEM/test only if a joint margin becomes decisive.
  12. **Wall build per zone (new, C9.7)**: closures still to check in the slicer.
  13. **Coupler vs screws split (C5.3)**: bound only, no FEM (approved by Lorenzo 2026-11-25).

## Appendix A — Inputs
*Checked by me 2026-11-25 (Lorenzo: "check it on your own unless you have questions"). No questions for Lorenzo.*
- [x] **CA.1** Apply the input changes decided in the review (each with source/date): `insert_len` 3 → **2.5 mm**
  (C2.2); `walls_asa` → body walls **5 perimeters solid** (parachute seat, e-bay half-shells; `mid_fuselage` /
  `lower_fuselage_v1` solid ≈ 20 mm at the ends, 2 walls in the middle — C9.7); PETG-CF **V3.0** values +
  specimen conditions (C5.1); TDS citations with URL; aluminium "Ø5, threaded M3, alloy unknown, 110 MPa"
  (C6.10/C6.12); bulkhead "annular, Ø15 hole" (C6.6); M3 head-bearing allowable per closure (upper solid / lower
  3-wall annulus ≈ 400 N, C6.7) + bar-end ring 10 mm² (≈ 210 N); burnout motor mass for LC2 (C4.8); `bar_preload`
  wording → "upper limit, real preload unknown (assembly rule ≲ 200 N)"; the 151.5 mm² half-shell contact area
  from `rods.py` into `inputs.py` (C6.9).
- [x] **CA.2** Confidence labels: G154 `motor_mass`, `prop_mass`, `motor_len`, `peak_thrust` are marked
  *datasheet* but come from Lorenzo's **projected** `.eng` → *assumed* (projected); after the real motor tests →
  *measured*. Same for `safety_factor` marked *measured* (it is a decision → *assumed* / "decision").
- [x] **CA.3** F35 `motor_x_start` 710 mm assumes the case bears directly on the bulkhead; with the adapter
  (project M) it depends on the adapter design — note it.
- [x] **CA.4** Masses table: "nose_cone from −0.0" → 0.0 (cosmetic); parachute/piston positions are *assumed* (from
  the `.ork`), masses measured — split the confidence or note it.
- [x] **CA.5** Missing rows to add as the model grows: threaded rods + standoff (C2.1/C6.10: stainless M3 × 25 mm,
  aluminium hex standoff 5 mm, 12.5 mm in the bar), fin profile NACA 00xx with ∫t³ = 0.472 c t³ (C7.2), mass
  ratio R_m (C8.2), FEM averaging radius 0.4 mm (C9.4).
- Rest checked, OK (geometry from CAD/parameters, print settings, recovery inputs, configs F35/G154 from
  `flight_loads.md`, weighed masses vs `masses.md`).

## General / cross-cutting
