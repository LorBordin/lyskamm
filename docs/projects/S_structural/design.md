# Project S — Structural analysis, pass 1 (flight loads) — design

Date: 2026-11-20. Status: **approved by Lorenzo (2026-11-20)**. Inputs: `docs/analysis/flight_loads.md` (stage 0).

## Intent and why
Lyskamm is a stack of 3D-printed parts held together by short couplings (7.5 mm), radial M2 screws ≈ 3.7 mm from
the part ends, and 4 carbon rods. It flies the F35 first, but Lorenzo wants to fly his own G motor later. This pass
answers: **can the current airframe take the G154 with a 1.5× safety factor? If not, where does it give way, and
what is the strongest motor it can take?**
- **If the margins are tight:** Lorenzo changes the **motor** (a grain with less thrust and impulse), not the
  airframe.
- **If the airframe is far out:** major revisions are Lorenzo's call. He does not expect this.

Lorenzo must be able to **follow and check every step**. The analysis is a Python script **plus a PDF report** that
states every hypothesis, formula, input value and its source, and every result.

## Goals
1. A load model of the rocket for the design case: the force, shear and bending moment at every joint, plus thrust,
   fin and recovery loads.
2. A margin of safety for every failure mode of every joint and part on the load path:
   **MS = allowable / (1.5 × load) − 1 ≥ 0**. Listed in one table, weakest first.
3. The **motor envelope**: from the weakest links, the largest peak thrust, acceleration, q and speed the airframe
   allows. This gives the strongest grain Lorenzo can design, expressed as limits on peak thrust and on total
   impulse/average thrust (checked by re-running `Sim.java` with a scaled curve).
4. A **PDF report** (LaTeX), readable on its own: hypotheses, formulas, data with sources, results, figures, open
   points. It **opens with a chapter that defines and explains every quantity used** (Lorenzo, 2026-11-20) — first
   of all the dynamic pressure q = ½ρv² (what it is, why it sets the aerodynamic loads), then acceleration in g,
   angle of attack α, normal-force coefficient CNα, CP/CG and calibers, shear force and bending moment, stress,
   safety factor vs margin of safety, flutter speed, shear modulus G, etc. — each with symbol, unit and a
   one-paragraph physical meaning, and each formula explained where it is first used.
5. **Physical tests** (approach C) where the material data is the weak point. Lorenzo runs them; the results go
   back into the script, replacing the datasheet values, and the PDF is regenerated.

## Non-goals
- Ejection pressure on bulkheads, piston and screws (pass 2, after project D sizes the charge).
- CAD changes. If a part fails, the report proposes a fix; any change follows the CAD change protocol in a later
  step.
- Deployment design, e-bay design, electronics, launch interface (projects D, L, M).
- Motor design (only the envelope it must respect).

## Anti-goals
- A black box: numbers without the reasoning behind them, or a "trust the FEM" answer.
- False precision: detailed models fed with guessed material data. Each result states how sure it is.
- Steering toward major airframe changes when a smaller motor solves the problem.

## Constraints
- Every `.FCStd` is read-only here: geometry is read from the files or from copies; FEM runs on copies in the
  scratchpad.
- Masses are weighed (`docs/inventory/masses.md`), lengths measured; the `.ork` gives the mass distribution and
  aerodynamics (CP, CNα).
- Materials: ASA-CF for all printed parts (15 % infill, 2 walls in most parts), PETG-CF for the fins; carbon rods
  Ø5/3; M2 screws in heat-set inserts; aluminium bars Ø5/3 in the e-bay.
- Tools already on the machine: Python 3 + `uv` (numpy/matplotlib installed per-project via `uv`, nothing global),
  XeLaTeX, FreeCAD 1.1.3 with CalculiX + gmsh.

## Approaches (Lorenzo picked A + C)
- **A — hand calculations in a Python script, FEM only where needed** (picked): every failure mode written as a
  formula you can follow; FEM (CalculiX) only on the 2–3 tightest parts, to check stress concentrations that the
  formulas can't see. Fast; it points straight at the weakest link and gives the motor envelope.
- B — FEM of the whole aft stack: heavy (contacts, screws, rods); anisotropic printed material and unknown
  strengths make the extra precision mostly false. Rejected.
- **C — physical tests** (added): printed coupons and short couplings, broken by Lorenzo with simple means
  (weights, luggage scale, vice). They replace the weakest assumptions, above all layer adhesion and
  insert/screw strength.

## Design case
Stage-0 G154 (`scripts/motor_data/EXP_G154.eng`: 154 Ns, 154 N average, 206 N peak, 134 g propellant, 291 g total),
flyable configuration: +200 g planned extra in the e-bay, nose ballast 50–100 g (≥ 1 cal). **Safety factor 1.5 on
loads** (Lorenzo). The worst value over the flyable configurations is used for each load case.

| Load case | Phase | What loads the structure | Design values (before ×1.5) |
|---|---|---|---|
| LC1 Boost, axial | max acceleration, t ≈ 0.6 s | thrust at the motor retainer; inertia of every part above each joint (compression) | 206 N peak thrust; 18.9 g |
| LC2 Max q + gust | burnout, t ≈ 1 s | aerodynamic normal force from angle of attack (gust) → shear + bending at every joint, balanced by inertia | v 133 m/s, q 10.7 kPa, gust 9 m/s → α ≈ 4° (builder: check also 10 m/s / 5°) |
| LC3 Rail exit + crosswind | leaving the rail, t ≈ 0.2 s | large α at low speed | v 22 m/s, wind 9 m/s → α ≈ 22°, q ≈ 0.3 kPa |
| LC4 Fin flutter + fin root | max speed | flutter speed of PETG-CF fins vs max speed; fin root bending from fin normal force at α | v 133 m/s at ≈ 65 m; (×1.5 on speed is **not** standard: a flutter margin on speed is used, see below) |
| LC5 Recovery opening | after apogee | shock cord pull through screw eye / retainer / couplings (tension in joints) | placeholder 30 m/s late deployment → ≈ 610 N; final value from project D |
| LC6 Landing | touchdown | 5.7 m/s descent, fin/tail impact | qualitative only (noted, not sized) |

Flutter: the usual criterion is **flutter speed ≥ 1.5 × max speed** (a margin on speed, not on load). NACA TN 4197
formula (Martin), as used in amateur rocketry; it needs the fin's shear modulus G, which is the most uncertain input
→ a test (T4) measures the fin's torsional stiffness directly.

## How each failure mode is checked (method A)
Load path per joint: in compression (LC1) the parts bear on each other at the coupler shoulders/end faces; the
screws carry the tension (LC5) and the shear/bending parts (LC2, LC3); the 4 carbon rods share bending in
proportion to stiffness (EI) through the aft stack. These hypotheses are stated in the report and checked with
the CAD geometry (shoulder contact areas, which parts the rods pass through, where the motor pushes).

For each joint (nose/e-bay … rear transition) and each part on the path:
- **Bearing/compression** of the shoulder or end face (contact area from CAD).
- **Screw shear** (M2, 8 per joint, bending distributes load around the ring — elastic bolt-group formula).
- **Bearing of the screw on the printed wall** and **tear-out** (edge distance ≈ 3.7 mm to the part end) — the
  failure mode Lorenzo is worried about.
- **Heat-set insert pull-out / push-through** (and the oversized Ø3.1 v1 holes as a separate, weaker case).
- **Wall bending/buckling** of thin sections (1 mm fin-section shell, 0.9 mm motor tube wall).
- **Carbon rods**: share of the bending moment, rod stress; rod-end holes (closed ends) in bearing.
- **Motor thrust path**: where the motor pushes (forward retainer / `upper_retainer`), bearing and shear there,
  and the lower motor retainer (backlog item, M2 + insert in `rear_transition`).
- **Fin root**: bending of the fin root / T-foot in its socket from the fin normal force.

FEM (CalculiX, in FreeCAD on copies): only on the parts with the smallest margins after the hand calculations, to
see the stress concentration around the screw holes near the part end. Linear-elastic, isotropic with the weakest
(layer) properties as a conservative bound; the report explains this limit.

## Material data
Starting point: manufacturer datasheets (Bambu ASA-CF until report v2; **Fiberon ASA-CF08** from v2.1, 2026-12-03;
Bambu PETG-CF), carbon tube and aluminium generic values, M2 screw
class. Printed-part knock-downs stated explicitly: Z (layer) strength, 15 % infill (load carried by walls only:
2 walls × 0.4 mm unless the `.3mf` says otherwise), heat-set insert values from literature. Each value is
tagged with its source and a confidence level in the report; test results replace them.

## Tests (approach C) — Lorenzo runs them
Printed with the same `.3mf` settings as the real parts. Simple rigs (hanging weights in steps, luggage scale, vice);
the report gives a short procedure and a results table per test.
- **T1 — Joint coupon, pull and bend:** a short coupling (two rings, 8 M2 screws, real insert holes) loaded until
  failure. Gives the real tear-out / insert pull-out load and the failure mode. Also one coupon with the
  **Ø3.1** v1 holes.
- **T2 — Single screw in a wall:** one M2 insert in a flat printed strip, edge distance 3.75 mm, pulled in shear
  until it tears out. Cheaper than T1, many repetitions.
- **T3 — Layer-adhesion strip:** strips printed standing up, broken in bending → Z strength of ASA-CF.
- **T4 — Fin torsion stiffness:** clamp a spare fin at the root, hang a weight at a lever at the tip, measure the
  twist → G for the flutter formula.
Which tests are worth doing is decided after the first hand-calculation run (only the ones that move a tight
margin).

## Deliverables and where they go
- `scripts/structural/` — the Python analysis (inputs in one readable file, one module per topic: loads, joints,
  rods, fins/flutter, recovery, motor envelope), run with `uv run` (numpy, matplotlib).
- `docs/projects/S_structural/report/` — LaTeX source generated/filled from the script (tables and figures
  produced by the script, text written by hand), compiled to **`structural_pass1.pdf`** (committed).
- `docs/projects/S_structural/plan.md` — steps and status; `PLAN.md` Status/Session log updated at the end of each
  session.
- FEM models: scripts that rebuild them from copies (no FEM objects saved into the part files).

## What is decided / left to the builder
- Decided by Lorenzo: approach A + C; design case G154, 134 g propellant (upper bound), ×1.5 on loads; if tight →
  change the motor; PDF report with all hypotheses and calculations; Lorenzo can run tests.
- My calls (Lorenzo can correct): gust 9 m/s for LC2/LC3; flutter margin 1.5× on speed; LC5 placeholder 30 m/s
  until project D; LC6 qualitative; FEM only on the tightest 2–3 parts; report in English, LaTeX; tests chosen
  after the first run.
- Left to the builder: exact formulas and references per failure mode (stated in the report), CAD measurements of
  contact areas and wall sections, report layout.
- Noted, not analysed in this pass: heat from the motor casing on the 0.9 mm ASA-CF motor tube (softening);
  flagged in the report as an open point.
