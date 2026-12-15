# Lyskamm — Roadmap (Phase 5)

**Goal:** first flight on the **TSP F35**, no deadline. The airframe is **designed and checked for the projected
EXP G154 (154 Ns, 154 N avg) with a 1.5× safety factor on loads**; if margins are tight, Lorenzo redesigns the
grain (less thrust/impulse) rather than the airframe.
**Anti-goal:** no "extraordinary changes" to the airframe — structural work changes the design only when unavoidable.

- **Session protocol:** read `CLAUDE.md`, then **Status** below, then the active project's docs in
  `docs/projects/<id>_<name>/` (`design.md`, `plan.md`). At the end: update Status + Session log here (and the
  project's plan).
- Each project gets its design doc + plan **when it starts**, written with Lorenzo. CAD changes follow the CAD change
  protocol in `CLAUDE.md`.
- Setup history (Phases 0–4, questions Q1–Q17, sessions 1–9): `docs/archive/setup_plan.md`.
  Roadmap design: `docs/superpowers/specs/2026-11-20-phase5-roadmap-design.md`.

---

## Stages

| Stage | Project | Scope | Depends on | Status | Docs |
|---|---|---|---|---|---|
| 0 | **Loads** | `Sim.java` for F35 and G115: peak acceleration, max speed, rail-exit speed; estimate of the parachute opening shock. Input to every other project. | — | **done** 2026-11-20 | `docs/analysis/flight_loads.md` |
| 1 | **S — Structural analysis, pass 1** (flight loads) | Joints (7.5 mm couplings, M2 ≈3.7 mm from the part end, rigid ASA-CF can crack), carbon-rod load path (bending stiffness), fin attachment + flutter (PETG-CF), motor thrust path. Design load: **G154 × 1.5**. | 0 | **active** — design + plan approved | `docs/projects/S_structural/` |
| 1 | **D — Deployment + e-bay** | Review of the current setup (piston, chute retainers, connector, shock cord); black-powder charge (Lorenzo's idea, to discuss); electronics choice (altimeter/pyro, battery, switch); e-bay structure; ground tests. | 0 | **active** — design + plan written 2026-11-26 | `docs/projects/D_deployment/` |
| 1 | **L — Launch system** | Rail buttons or not; design and build of the rocket side; pad + 2 m rod/rail (absorbs the old deferred launch-pad project, `launch_pad/Unnamed.FCStd` = early concept). | 0 | not started | — |
| 1 | **M — Motor adapter** (minor, anytime) | F35 adapter in the Ø35.2 tube; lower motor retainer (M2 + insert); motor retention. | — | not started | — |
| 2 | **S — pass 2** (ejection loads) | Bulkheads, piston, joint screws under the ejection pressure. | D (charge sized) | not started | — |
| 3 | **I — Integration** (minor) | Weigh everything; update `lyskamm.ork` (masses, 871 mm); final CG; simulations F35 + G115; stability margin; **mark CG and CP on the fuselage**. | S, D, L, M | not started | — |
| 4 | **F — First flight readiness** | Ground ejection test, pre-flight checklist → first F35 flight. | all | not started | — |

## Backlog items by project
Carried over from the old Phase 5 backlog (`docs/archive/setup_plan.md`); each is detailed when its project starts.

**S — Structural**
- Joint load path: 7.5 mm couplings, 8 radial M2 screws ≈3.7 mm from the part end in rigid ASA-CF can crack; the
  4 carbon rods (Ø5/3, `parachute_fuselage_seat_v2` → `rear_transition`) spread the stress (bending stiffness).
- Fin attachment strength / flutter check with PETG-CF.
- Flutter margin for the G154 (C7.2, review 2026-11-25): re-evaluate after the real motor tests (measured thrust →
  real v_max); options: fins printed flat (in-plane G, technical issues to solve) or a speed limit on the grain.
- Record the heat-set insert length (2.5 / 3 / 4 mm) of every redesigned part (C2.2).
- Oversized M2 insert holes Ø3.1 → Ø2.6 (`low_chute_ret` Pocket004–007, `upper_retainer` `sede_viti_*`) — v1 mistake;
  applied in whichever redesign touches the part.

**D — Deployment + e-bay**
- E-bay bars bottom in the closure pockets: preload limited to ≈ 200 N by the bar-end ring on the `lower_closure`
  floor (S review C6.7); redesign options: metal spacer under the bar end, more walls around the Ø3.5 hole. Assembly
  rule (snug, re-tighten before flight) → project F checklist.
- E-bay: closures, aluminium bars, access, wiring, connector `presa_elettrica`.
- Recovery: parachute Ø1 m with spill hole, deployed at apogee by the altimeter (no motor delay charge);
  ejection/deployment (`pistone`, chute retainers), shock cord attachment.
- Open-DoF sketches in the connector/deployment parts (close during the redesign): `low_chute_ret`
  SK_connector_slot 7, SK_screw_eye_cable_holes 6; `parachute_fuselage_seat_v2` SK_rod_bosses 8, SK_connector_seat 8,
  SK_connector_seat_stop 9, SK_connector_slot 7; `lower_closure_v2` SK_connector_slot 7; `sede_presa_elettrica_sup`
  SK_seat 5; `pistone` SK_body 15.
- Small internal parts missing from `lyskamm_asm`: `pistone` (launch position, old Q17), `sede_presa_elettrica_sup`,
  `presa_elettrica`, screw eyes, logo inserts — needed for fit checks and CG.

**L — Launch system**
- Rail buttons or guides on the rocket (or none).
- Launch rail/rod **2 m** (≈13 m/s rail exit with the F35 at ≈0.9 kg); pad design and build.

**M — Motor adapter**
- Motor tube Ø35.2 inner / Ø37 outer (`lower_fuselage_v1`, `rear_transition`; `upper_retainer` bore 37.2), sized for
  the G115 (Ø35); TSP F35 (Ø29) needs an adapter. Motor retention.
- Lower motor retainer: fixed with M2 + heat-set insert → `rear_transition` Pocket002 Ø3.1 becomes Ø2.6.

**I — Integration**
- Final mass/CG: weigh after e-bay, deployment, launch interface and adapter are built; planned extra ≈ 200 g.
- `lyskamm.ork`: weighed masses, measured length 871 mm, motor mount, recovery, adapter; simulations F35 + G115
  with `scripts/openrocket/Sim.java`.
- Stability: with weighed parts only ≈0.1 cal ⚠; +200 g forward gives ≈1.1–1.3 cal with the F35
  (`docs/analysis/f35_simulation.md`). G115 needs its own check (heavier motor → CG aft; Lorenzo will add nose weight
  if needed). If too far aft: nose weight, move mass forward, or larger/further-aft fins.
- Mark CG and CP on the fuselage.
- Retire `scripts/rocket_simulator.py` (Lorenzo prefers `Sim.java`).

**Housekeeping** (when convenient)
- English file/folder renames, `docs/proposal/repo_structure.md` group B (`e-bay` → `ebay`, `pistone` → `piston`, …);
  update the relative links in `lyskamm_asm.FCStd` in the same step.
- `rear_transition`: 4 external-geometry references flagged `Missing` (Sketch005, Sketch012), seen 2026-11-27 on a
  forced recompute; file unchanged since `bfcd422`. Fix when the part is redesigned (project M).
- Old Q14: MCP addon 0.1.31 vs server 0.1.32 — update the addon in FreeCAD's `Mod` folder.
- Old Q9: `execute_code_headless` can't find `freecadcmd` — workaround `~/Applications/FreeCAD.AppImage freecadcmd`
  works; optionally configure `--freecadcmd` in `.mcp.json`.
- Old Q15: `fuselage_w_logo` orientation (assembly uses flip=1) — Lorenzo to confirm by looking at the logo.
- Old Q16 remainder: upper fin T-foot vs `mid_fuselage` socket 0.04 mm (7.19 mm³/fin); lower alu rod vs
  `mid_closure` bore 0.13 mm³ — below print tolerance.
- Hand-drawn v1 points (e.g. boss corners r29.62 vs 29.59) — symmetric clean-up when a part is redesigned.

---

## Status
- **Current stage:** stage 0 done; stage 1 — project S pass 1 report v2 done (tests pending); **project D active**
  (2026-11-26): design approved, plan written (`docs/projects/D_deployment/`).
- **Next step (D):** branch `d-deployment`. **Design finished 2026-11-30** (J7 key, parachute-bay sub-assembly,
  main assembly repaired and checked). Waiting for the filament (ordered); next session: decide what to buy now
  (blocking + needed for dimensions), then measure, update the `GUESS` sizes, plan the print order.
  Read `docs/projects/D_deployment/plan.md` → "Where we stopped".
  **2026-11-30 (session 2):** priority-1 purchases chosen (`parts.md` → "Purchase notes"); priority 2–3 still to
  order. **2026-12-03:** filament arrived (Fiberon ASA-CF08); `upper_closure` + `mid_closure` printed (fit perfect;
  **2026-12-09:** inserts fitted and both weighed: 13 g each). Lower e-bay shells not reprinted (ports drilled by hand). **Next print:
  `parachute_fuselage_seat_v2`** (from the STEP, Fiberon profile); everything else waits for pins/sockets, KF350,
  switch, EasyMini/LiPo, PETG. Bought: M3 rod + nuts; still to buy: **M3 washers Ø7 × 0.5** (M4 do not fit the
  e-bay seats), standoffs 4×45, 2×40, 2×35, 2×10 (5 AF, through thread).
  **2026-12-14:** pins, brass rod, terminal block, charger and switch received; pin/socket strips measured and
  KF350 from its datasheet; **`lower_closure_v2`, `conductor_plug`, `seat_plug`, `parachute_fuselage_seat_v2` updated
  and ready to print** (`low_chute_ret` printed; wire pocket widened in CAD for the KF350 pins, printed part trimmed by hand). Checklist: `docs/projects/D_deployment/print_checklist.md`
  (untracked, Lorenzo's own). Next: print them, weigh, solder the strips on the rods; EasyMini/LiPo/switch
  measurements → `altimeter_disc`.
  **2026-12-15:** printed holes too tight (vertical FDM holes come out ≈ 0.3 smaller; +0.2 on Ø is not enough):
  `conductor_plug` holes Ø1.7 → **2.0** (reprint), `seat_plug` grooves 1.7 → **2.0**, seat rod channel Ø5.2 →
  **5.6** (new alias `rod_channel_d`), seat rod pins Ø2.9 → **2.7** (carbon bore Ø3). All ready to print.
  **Rule for new parts:** small/long printed holes ≥ +0.5 on Ø (Fiberon, `xy_hole_compensation` = 0).
  **Purchase list:** `docs/projects/D_deployment/plan.md` → "To buy — discuss next session" (pin/socket
  strips, terminal block, inserts, EasyMini + LiPo + switch first: they fix sizes still marked `GUESS`).
- **Next step:** **report v2 done** (Task 13, 2026-11-25, branch `s-report-v2`): all review items applied, model
  re-run, `docs/projects/S_structural/report/structural_pass1.pdf` v2 (50 pages, appendix B "Changes from v1").
  Lorenzo re-reads the changed parts (Summary, ch. 4–12, appendix B), then merge the branch; then tests in the order
  of ch. 11 (M3 eye-insert pull-out + T1 → T5 closure floor → T2/T3 → T4 after the motor tests).
- **Open questions:**
  1. ~~G115 design margin~~ → decided: G154 × 1.5 (session 10).
  2. ~~Deployment method~~ → decided 2026-11-26: piston + black powder at the bottom of the bay, backup charge on
     the second channel (commercial powder only, never firecrackers). Late-deployment speed: open below 16.6 m/s.
  3. ~~Electronics~~ → EasyMini (EU seller), 1S LiPo, external arming switch on the pad. Homemade altimeter = later.
  4. Rail buttons or not (L session).
  5. Other known v1 issues besides the ones listed (old Q2)?
  6. G motors need nose ballast ≈ 50–100 g on top of the planned +200 g (≥ 1 cal) — confirm in project I.
  7. Launch-site altitude limit vs G154 apogee ≈ 600–630 m.
  8. ~~S: FEM case A vs B~~ → decided 2026-11-25 (C9.1): case B (countersink bearing) = best estimate, A = lower
     bound, hand checks in between; test T1 confirms.
  9. S/D: **flutter for the G154** — corrected V_f ≈ 157 m/s → v_max ≲ 105 m/s for the 1.5 criterion. Deferred to the
     real motor tests (Lorenzo 2026-11-25); options: flat-printed fins or a speed limit on the grain. F35/G115 fine.
  10. D: parachute must open below ≈ 16 m/s (≈ 1.5 s after apogee) — weakest item J5 (C8.1). Upper anchor moved to
      the M3 rods (Y-bridle) removes J5 and the eye insert from the path; **backup (EasyMini Redundant Apogee, +2 s)
      opens at ≈ 21–28 m/s** → S pass 2 quantifies C_k + elastic cord (Lorenzo: option 1; fallback: accept damage in
      that fault case).
  11. D: ASA-CF is dissipative (Lorenzo checked, 2026-11-27) → no bare metal on it (PETG plugs, heat-shrink); PETG > 10 MΩ measured.
  12. ~~D: female eye dimensions~~ → M3 eye nut, stainless 304 (`docs/projects/D_deployment/lower_closure.md`).
  13. D: **material changed to Fiberon ASA-CF08** (2026-12-03; Bambu ASA-CF out of production). Its TDS gives
      surface resistivity **> 10¹² Ω (insulating)**, while question 11 (dissipative) was measured on Bambu ASA-CF.
      Lorenzo re-measures on a printed Fiberon part; until then the design (PETG plugs, no bare metal) is unchanged —
      it is safe either way.
  14. Fiberon ASA-CF08 print settings differ from the Bambu profile in the `.3mf` files (nozzle 260–280 °C, bed
      90–100 °C, fan off, dry 90 °C 6 h, store < 20 % RH): switch the filament profile in Bambu Studio before
      slicing; slicer mass estimates of new parts with density 1.09 (was 1.02). The `.3mf` files are not edited.
  15. S: report **v2.1** (2026-12-03) re-run with the ASA-CF08 data sheet — margins up (J5 0.56 → 0.72, bulkhead
      0.70 → 1.56, k_q 1.56 → 1.72, v_lim 16.6 → 17.5 m/s, J5 boss −0.02 → +0.08), but only because the TDS scatter
      is 10× smaller; the mean strength across the layers is **lower** (25 vs 30 MPa). Test T1 on Fiberon coupons
      decides. FEM not re-run (stresses independent of E).

## Session log
### 2026-11-20 — Session 9 (cont.): roadmap
- **Done:** Phase 4 closed (see archive). Discussed Phase 5 with Lorenzo: 3 main projects (structural analysis,
  deployment + e-bay, launch system) + minor items (motor adapter, final CG/CP marking, final stability and
  simulation). Design approved (option A: roadmap + one doc per project). Old `PLAN.md` archived to
  `docs/archive/setup_plan.md`; this roadmap created; `CLAUDE.md` session protocol updated (old 4.4).
- **Decisions (Lorenzo):** goal = first F35 flight, no deadline; airframe designed for the G115 + margin;
  deployment likely black powder (to discuss); no extraordinary changes unless unavoidable.
- **Left:** stage 0.

### 2026-11-20 — Session 10: stage 0 (loads) + project S design
- **Done:** `Sim.java` extended (load line: peak accel, max q, Mach, burnout, CG/CP; extra-mass list; nose
  ballast). New projected motor `EXP_G154.eng` (G115 curve scaled to 154 Ns / 154 N avg; 134 g propellant, 291 g).
  Ran F35, G115, G154 → `docs/analysis/flight_loads.md`. Project S design (`docs/projects/S_structural/design.md`)
  and plan (`plan.md`) written and approved.
- **Decisions (Lorenzo):** design case G154 (134 g propellant = upper bound) with **1.5× on loads**; if tight, change
  the grain, not the airframe; method A (hand calcs in Python + FEM where needed) + C (physical tests, Lorenzo);
  **PDF report** explaining every hypothesis and calculation, opening with the definition of every quantity (q first).
- **Findings:** G154 flyable config ≈ 19 g, 133 m/s, Mach 0.39, q 10.7 kPa; G motors need ≈ 50–100 g nose ballast.
- **Left:** S Task 0 → 12.

### 2026-11-22 — Session: S Task 10 (FEM)
- **Done:** FEM of the J5/J8 outer walls and insert bosses (`scripts/structural/fem/`, results in
  `docs/projects/S_structural/fem/`). The first attempt ran out of memory (SPOOLES, 1.05 M nodes, > 22 GB):
  `run_fem.py` now refines only the evaluated hole, estimates solver memory, falls back to the iterative solver and
  runs ccx under a systemd memory cap; inverted curved 2nd-order tets are straightened. Committed Lorenzo's
  transparency changes in `lower_fuselage_v1` / `mid_fuselage`.
- **Findings:** FEM confirms the joint picture (outer walls negative at 30 m/s opening, flight positive); with the
  screw on the straight hole only, flight MS 0.64 instead of 0.85 and v_lim 15.7 m/s instead of 16.6.
- **Also done:** S Task 11 — pass-1 report `docs/projects/S_structural/report/structural_pass1.pdf` (generated tables,
  figures and numbers from `lyskamm_s/report.py`; hand-written text).
- **Left:** Lorenzo's review of the PDF (Task 12), open question 8, tests T1–T4.

### 2026-11-24 — Session: S Task 12 (report review, part 1)
- **Done:** walked through the Summary and ch. 1–3 of the pass-1 PDF with Lorenzo (in Italian); ch. 4 presented.
  Every correction is logged in `docs/projects/S_structural/report/review_notes.md` (nothing applied yet, by
  Lorenzo's choice: apply all at the end).
- **New facts from Lorenzo:** e-bay bars of the two bays are joined inside `mid_closure` by **M3 stainless threaded
  rods, 25 mm**, screwed ≈ 12.5 mm into each aluminium bar, with a **5 mm aluminium hex standoff** → bar line
  continuous, `mid_closure` carries no bar load (shell bending ⟂ to the bars still goes J3 → `mid_closure` → J4).
  Heat-set inserts are always M2 / Ø3.2 OD but **2.5, 3 or 4 mm long**, not recorded per part → assume **2.5 mm** in
  every existing part; record the length in future redesigns. Carbon rods are tight in the printed holes (sanded,
  dry lubricant) → H3 "no slack" holds. Countersink cone bears well on the screw head (designed tight) → H19 very
  conservative; input to question 8 (FEM case B looks realistic).
- **Left:** review ch. 4 (resume) → ch. 12 + appendix; then apply `review_notes.md`, re-run, re-compile; tests.
- 2026-11-24 (session 2): **Task 12 step 1** — ch. 4 and ch. 5 reviewed (`report/review_notes.md` C4.1–C4.9,
  C5.1–C5.5). Findings: **LC2 used the lift-off motor mass at burnout** (C4.8, confirmed fix: J5 M 1.40 → 1.65 N·m,
  MS 0.85 → ≈ 0.57; J6 tension → 1.5 N); the "1.60 N·m in the e-bay" peak is actually at the upper-fin root
  (C4.3, to rewrite after C4.8); **PETG-CF strengths in `inputs.py` did not match the TDS** (V3.0 downloaded to
  `docs/references/`: σ lower by 15–40 %, fin root bending MS 4.9/3.2 → 3.2/2.0, flutter unchanged); ASA-CF V1.0
  values verified. Lorenzo: couplings are a snug fit (no clearance) → coupler shares the bending with the screws,
  H18 is a conservative bound; J6 friction holds the aft half (≥ ≈ 4.5 N). Annealing at home not recommended now
  (ASA amorphous, uncertain gain, risk to fits; optional coupon test). Next: ch. 6.
- 2026-11-25: **Task 12 step 1 completed** — ch. 6–12 + appendix reviewed (`report/review_notes.md` C6.1–C6.12,
  C7.1–C7.7, C8.1–C8.7, C9.1–C9.7, C10.1–C10.6, C11.1–C11.8, C12.1, CA.1–CA.5; all approved by Lorenzo).
  Findings: **flutter formula (Peak of Flight 291 form) overestimates V_f by √2** (TN 4197: 1.337 already contains
  the ½; same in PoF 615 and RocketPy #1200) and the fins are NACA 00xx (∫t³ = 0.472 c t³, checked in FreeCAD) →
  V_f 323 → ≈ 157 m/s: G154 outside the 1.5 criterion, F35/G115 fine — **deferred to the real motor tests**
  (Lorenzo). `upper_retainer` bulkhead has a Ø15 hole → annular plate, MS 7.3 → ≈ 0.70 (σ_t skins) → a-limit ≈ 32 g.
  E-bay bars **bottom in the closure pockets** (Lorenzo) and the shells are slightly compressed → preload splits;
  bar-end ring on the `lower_closure` floor limits the preload to ≈ 200 N (MS −0.58 at the assumed 500 N) →
  assembly rule. Rod bending share 83–89 % is the fully-bonded upper bound (unbonded 1–6 %). Fuselage walls are
  solid (5 perimeters; mid/lower fuselage solid only ≈ 20 mm at the ends). Recovery reframed: nominal opening
  ≈ 25 N; requirement for D: open below ≈ 16 m/s. FEM case B adopted as best estimate. TDS URLs recorded; bar
  alloy unknown (AliExpress) → 110 MPa lower bound. Next: apply the notes, re-run, re-compile.
- 2026-11-25 (cont.): **Task 13 — report v2** (branch `s-report-v2`, 13 commits). Model fixes: LC2 burnout mass
  (J5 M 1.40 → 1.65 N·m, MS 0.85 → 0.56), flutter TN 4197 form + NACA J 0.472 (V_f 323 → 157 m/s, MS −0.21 on speed;
  deferred), bulkhead annular plate (MS 7.3 → 0.70, k_a 5.9 → 1.70), e-bay bars bottomed (preload limits 211 / 398 /
  610 N, design preload 150 N, new bar-line checks), solid walls, inserts 2.5 mm (FEM insert cases re-run: J5 boss
  MS at 30 m/s +0.15 → −0.02), PETG-CF V3.0, aluminium 110 MPa. Envelope: k_q 1.56 (q ≤ 16.7 kPa), flutter governs
  (v ≤ 105 m/s). Text rewritten per `review_notes.md` (all items ticked). Final review by a fresh reviewer: 3
  important findings fixed (fail count, stale 45 N, sweep "OK"); 4 minors deferred (ledger). Tests 79 passed.


### 2026-11-26 — Session: project D design
- **Done:** reviewed the current deployment system with Lorenzo (his notes + CAD survey: piston cup on the rod bosses,
  charge on `low_chute_ret`, breadboard connector across J6, side cable channel). Design doc
  `docs/projects/D_deployment/design.md` approved; plan `docs/projects/D_deployment/plan.md` written.
- **Decisions (Lorenzo):** keep piston + bottom charge; **backup** charge on the EasyMini second channel (delay
  supported); **commercial black powder only** (firecrackers contain flash powder → never); keyed J6 + spring pins,
  2 per conductor; **brass-rod conductors** in grooves; **EasyMini** flat on printed discs (E2); aluminium bars →
  **M3 threaded rods + aluminium hex standoffs** (the bar joint in `mid_closure` could not be checked); upper eye
  anchored on the rods; arm on the pad with an external switch; glue/potting OK on the pin-holder seal; the piston's
  two eye screws are tied together (no cord load in the piston); redesign of `parachute_fuselage_seat_v2` allowed.
- **Left:** plan review, then D Task 0.

### 2026-11-26 — Session: project D, Tasks 0–4.1
- **Done:** Task 0 shopping list (`parts.md`, AliExpress-oriented, buy-now vs after-design); Task 1 wiring
  (`wiring.md`); Task 2 charge/backup/retention (`numbers.md`, `scripts/deployment`, tests 7/7); Task 3 layout
  (`layout.md`, concept renders in `figures/`); Task 4 Step 1 `upper_closure` (CAD change approved and saved).
- **Decisions (Lorenzo):** spring pins → **turned pin + socket** (no push-apart force, no shear pins), **4 pins**
  (holders with 8 positions); brass Ø1.5; standoffs 5 AF, multiples of 5 mm (4×45, 2×40, 2×35, 4×10); EasyMini +
  its LiPo; external slide switch at 270°; charge 0.20/0.25 g starting point, ground-test ladder; upper bay reserved
  for the **camera**; electronics on one disc at x 325 next to `lower_closure_v2`; **upper anchor = Y-bridle on the
  two rod-end standoffs**; hollow `lower_closure_v2` shoulder; keys at J6 and J7 (90°); **conductor cartridge** in
  the seat channel; charge cups + terminals + sockets on `low_chute_ret` (loaded on the bench with J7/J8 open);
  **e-bay sub-assembly** used as a module in the main assembly; logo half-shell is in the **upper** bay (assembly
  wrong → fix in Task 8). Lorenzo wants every new design shown as FreeCAD renders (concept doc `D_concept`, unsaved).
- **CAD:** `upper_closure` + side-loaded nut/washer slots, blind rod hole (cap 1 mm), rod blocks; vol 14 879.84 →
  16 148.11 mm³; assembly re-solves, nothing moved; old aluminium bars overlap the filled seats (25 mm³ each,
  expected until Task 8).
- **Left:** Task 4 Step 2 (`mid_closure`), Step 3 (exports + Bambu masses), Tasks 5–10.

### 2026-11-26 — Session: project D, Task 4.2–4.3, assembly repair, Task 5 attempt
- **Done:** `mid_closure` (Task 4.2): D-shaped rod blocks (R5 around the rod, Lorenzo picked it from 2 renders),
  Ø3.5 through holes, Ø7.2 × 0.6 washer recesses both faces (washer under every standoff); vol 15 252 → 16 310 mm³.
  STEP exports of both closures (4.3). **Assembly:** 12 Fixed joints re-referenced by geometry — 10 broken by the
  closure edits (incl. Task 4.1, missed then) + `rear_transition`/lower fins (older) + `Fixed_parachute_seat`
  silently on an ellipse 352.5 mm off (hidden while the chain above floated); only the 4 `Fixed_alu_rod_*` left
  (Task 8). CLAUDE.md: joint-residual check added to the CAD checks.
- **Rejected:** `lower_closure_v2` hollow shoulder (5.1, never saved): rod-end standoff/washer/eye clash with the
  bore wall; no space for the electric part. Lorenzo: keep the closure solid, female eye screws on the rod ends in
  the existing Ø7 tunnels.
- **Left:** Bambu masses (upper/mid closure); eye-screw dimensions; Task 5 restart; Tasks 6–10.

### 2026-11-27 — Session: project D, `lower_closure_v2` design
- **Done:** short design `docs/projects/D_deployment/lower_closure.md` (approved) with concept checks in FreeCAD
  (unsaved `D_concept`); D plan Tasks 5–6 rewritten. No CAD file changed.
- **Decisions (Lorenzo):** female eye on a washer on the J6 face (angle by shims), washer recesses; 4 pins; half-lap
  solder to the brass rods; ASA-CF is dissipative → conductors in separate unfilled **PETG** plugs; closure plug one
  piece (rods pushed through), seat plug open grooves; tight fit + epoxy, lip as depth stop, no screw;
  `low_chute_ret` solved separately.
- **Left:** Task 5 Step 2 onward (coupon skipped by Lorenzo: PETG > 10 MΩ already measured, fit 0.1 mm).
- 2026-11-27 (session 2): **CAD** — plug aliases in `parameters.FCStd`; `lower_closure_v2` sketches on `XY_Plane`,
  obsolete features removed, rod holes, washer recesses, plug slot + lip, J6 key slot, 0.5 chamfer (vol 96 053 →
  96 501 mm³); new `conductor_plug` (1 816 mm³, conductor-1 dimple). **Decisions (Lorenzo):** remove obsolete
  features instead of filling; order of work parts → sub-assembly → main assembly (in `CLAUDE.md`); coupon skipped;
  rod holes sealed with neutral silicone.
  Later the same day: `altimeter_disc` (switch moved to 90°) and the two lower half-shells (switch slot 8 × 3 at 90°,
  3 × Ø2 static ports at 90/210/330, x 315). Left: e-bay sub-assembly.
- 2026-11-27 (session 3): **e-bay sub-assembly** `ebay_asm` (9 printed parts + hardware stand-ins, fixed placements):
  interference 0, 32/32 shell screws on inserts; **mounted in `lyskamm_asm`** as the rigid link `ebay` (11 old links
  and joints removed; 19 joints valid, nothing moved, fresh open ok). `assembly_cg.py` descends into sub-assemblies;
  CG excludes the e-bay until the new parts are weighed. Left: Task 6 (seat).
- 2026-11-27 (session 3, cont.): **parachute seat** — lower channel block kept as gas stop, new upper block, **two
  rounded J6 key ribs at 45/135** (a rib at 90° would have blocked the piston; closure slots moved), plug guide rails
  + funnel (Lorenzo's idea), new `seat_plug` (floating socket strip: 60 mm free rod). Left: `low_chute_ret`.
- 2026-11-27 (session 3, end): **`low_chute_ret` step 1** (checked by Lorenzo): after three layouts, terminals on the
  **underside**, original recess kept, two Ø2.5 e-match holes at the 90° side, floating charges (no `charge_cup`),
  wire pocket filled with epoxy. Left: Task 7 Step 2, parachute-bay sub-assembly, main assembly repair.

### 2026-11-30 — Session: project D, design finished
- **Done:** Task 7 Step 2 — J7 key (slot 2.4 × 2.0 in `low_chute_ret` at local −X, rib 2.0 × 1.6 on the seat at 90°,
  wrong roll clashes) and retainer insert holes → `m2_insert_d` / `m2_insert_depth` (upper holes were 7 deep and
  broke into the recess); STEP exports. **Parachute-bay sub-assembly** `parachute_bay_asm` (seat, `seat_plug`,
  retainer, piston + 14 stand-ins): interference 0, J6/J7 pins on axis with 2.5 mm engagement, 8/8 J7 screws on
  inserts, piston travel clear, terminal block 2.8 mm to `mid_fuselage`. **Main assembly** repaired with the
  sub-assembly mounted: 18 joints zero residual, interference 0, fresh open unmoved.
- **Decisions (Lorenzo):** retainer upper insert depth 5 (was 7); filament ordered — printing waits for it; first
  finish the design, then decide what to buy now.
- **Left:** purchase list (blocking items), measurements, `GUESS` sizes, print order, masses/CG, Tasks 9–10.

### 2026-11-30 — Session 2: project D, purchases
- **Done:** priorities set by which print each purchase blocks; listings checked (turned pin strips, KF350-3.5,
  LiPo 502030, SS12D00G3); pin soldering to the brass rods explained (half-lap).
- **Decisions (Lorenzo):** EasyMini from LOC Precision (US, no EU stock); LiPo with protection board removed by hand
  (Altus Metrum guide, noted in D Task 9); brass in 500 mm pieces; PETG handled by Lorenzo.
- **Left:** priority 2–3 purchases; measure parts on arrival → `GUESS` sizes (switch clip ≈ 1 mm outward).

### 2026-12-01 — Session: README and renders (branch `d-deployment`)
- **Done:** rewrote `README.md` around five renders (hero, exploded view, carbon rods, recovery cutaway, e-bay) and
  two photos; render pipeline `scripts/renders/` (FreeCAD mesh export on copies → headless Blender). Design
  `docs/superpowers/specs/2026-12-01-readme-renders-design.md`. No `.FCStd` changed.
- **Decisions (Lorenzo):** product-style renders with the real colours; the Pollux story and photo are public.
- **Left:** Lorenzo reads the README; videos (separate session); re-run the renders after part changes.

### 2026-12-03 — Session: README photos (branch `d-deployment`)
- **Done:** Pollux shown by two cut-out photos (assembled, taken apart; background removed with `rembg`, BiRefNet);
  unused original photos deleted; README committed and pushed.
- **Decisions (Lorenzo):** no picture of themselves in the README (replaces the 2026-12-01 decision); likes the README.
- **Left:** videos (separate session); re-run the renders after part changes. Project D next step unchanged.

### 2026-12-03 — Session 2: new filament, first prints (branch `d-deployment`)
- **Done:** material switched to **Fiberon ASA-CF08** (Bambu ASA-CF out of production; TDS in `docs/references/`):
  structural inputs, tests (79 passed), report v2.1 regenerated, docs updated (open questions 13–15). Checked which
  parts can be printed without the ordered hardware. Checked the M4 washers Lorenzo bought: they do not fit the 8
  e-bay seats (Ø7.2 recesses/slots); fine only under the piston and `low_chute_ret` nuts. Static-port positions on
  the existing lower shells computed. Standoff list confirmed from `ebay_hardware.py`.
- **Printed:** `upper_closure`, `mid_closure` (Fiberon, fit perfect).
- **Decisions (Lorenzo):** M3 Ø7 washers bought locally, M4 dropped; lower e-bay shells reused, static ports drilled
  by hand (3 × Ø2, 72.5 mm from the fore edge, 90/210/330°), switch slot cut once the switch arrives.
- **Left:** weigh the closures with inserts → `Mass_g`; print `parachute_fuselage_seat_v2`; re-measure Fiberon
  resistivity (Q13); order standoffs; rest of project D unchanged.

### 2026-12-09 — Session: closure masses (branch `d-deployment`)
- **Done:** Lorenzo fitted the heat-set inserts and weighed the Fiberon prints: `upper_closure` (16 × M2 × **3 mm**)
  and `mid_closure` (16 × M2 × **2.5 mm**) are **13 g each** (no M3 rods/standoffs). Recorded in
  `docs/inventory/masses.md` (rows + totals; old 8 / 10.33 g were Bambu ASA-CF) and `D_deployment/plan.md`.
- **CAD (approved):** `ebay_asm.FCStd` — added `Mass_g` (property, group Lyskamm) = 13 on the `upper_closure` and
  `mid_closure` links, forced recompute (93 objects, no Invalid), saved through the GUI. No geometry change.
- **CG (`assembly_cg.py`):** weighed parts only = **302.5 g, CG 626.9 mm from the nose tip**. Not the rocket CG: e-bay
  shells, `lower_closure_v2`, hardware, parachute bay, electronics and motor still have no `Mass_g`.
- **Left:** commit after Lorenzo checks `ebay_asm` in FreeCAD; the other e-bay and parachute-bay parts need `Mass_g`
  once printed and weighed; insert lengths for the backlog (C2.2): 3 mm upper, 2.5 mm mid.

### 2026-12-14 — Session: measured strips and terminal block, print-ready D parts (branch `d-deployment`)
- **Measured (Lorenzo):** 4-pin turned strips 10 × 2.5 × 3 mm body, male pin 5 mm (trim to 3.5), tails 4 mm;
  female flat top, body 3 + tail 4, pin enters ≥ 4 mm; brass Ø1.5 OK. KF350-3.5 4-way from the datasheet
  (`figures/terminal_block.png`): 14.0 × 6.9 × 8.8, PCB pins 3.4 mm (to be cut flush and insulated).
- **CAD (approved, one commit each batch):** pin opening / strip pocket 10.4 × 2.8 → **10.2 × 2.7** in
  `lower_closure_v2` (`opening_inner_r` now `plug_r − opening_t/2`), `conductor_plug`, `parachute_fuselage_seat_v2`
  (each +2.37 mm³); `seat_plug`: socket pocket 3.0 deep, 10.6 × 3.95, pin pocket 10.2, rod grooves start at z 204.5
  (1.2 mm longer), vol +28.7 mm³. `low_chute_ret` unchanged. Hardware scripts and stand-ins updated (strips, terminal,
  `BRASS_TOP` 381.5). `check_ebay.py` / `check_parachute_bay.py`: 0 interferences, pins on-axis, engagement 2.5.
- **Not done:** main assembly not re-checked (order of work); socket/pin tails not modelled in the stand-ins.
- **Left:** print `lower_closure_v2`, `conductor_plug`, `seat_plug`, `parachute_fuselage_seat_v2`, `low_chute_ret`
  (new `.3mf`, Fiberon profile), weigh → `Mass_g`; dry fit of the brass rods; EasyMini/LiPo/switch sizes →
  `altimeter_disc`; main assembly repair/check after the prints.
### 2026-12-14 — Session 2: `low_chute_ret` printed, KF350 pins (branch `d-deployment`)
- **Done:** `low_chute_ret` printed; the KF350 PCB pins hit the wire pocket (outer pins span 11.3, pocket 10.76).
  The pins stay (wires soldered on them; the "cut flush" note was wrong, fixed in `parts.md` and the checklist).
  CAD: `SK_wire_pocket` 12.4 wide under the block only (vol 36 313 → 36 247 mm³), STEP exported. The printed part is
  trimmed by hand.
- **Decisions (Lorenzo):** no heat-shrink in the potted pocket (epoxy insulates); pierced plastic tape (pre-punched)
  between retainer and seat while potting; socket aligned by the J7 male pins (retainer mounted on the seat); seat +
  `seat_plug` assembled before the retainer. Inserts: `low_chute_ret` 16 × M2 × 4 (M2 × 6 screws, × 8 bottoms out),
  `lower_closure_v2` 8 × M2 × 2.5 (M2 × 6).
- **Assembly instructions** written in `print_checklist.md` (untracked). Check there: `lower_closure.md` says both
  "glued ≈ 20 mm at each end" and "rods free in the top 60 mm" for `seat_plug` — the checklist follows the latter.
- **Left:** fit the inserts; print the other D parts; assemblies not re-checked (order of work).

### 2026-12-15 — D: hole clearances
- **Problem (Lorenzo):** `low_chute_ret` carbon-rod holes Ø5.2 (+0.2) printed too small, filed ≈ 1 h with a threaded rod;
  `conductor_plug` brass holes Ø1.7 (+0.2, 37 mm, upright) far too small for the Ø1.5 rods, and the male strip could not
  seat (its wider pin collar did not enter the holes) → plug stood ≈ 1 mm proud of the closure. Cause: +0.2 on Ø is
  a sliding-fit rule for large diameters; vertical holes print ≈ 0.3 under size, slicer hole compensation is 0.
- **Done (approved, committed one by one):** `conductor_plug` `rod_hole_d_brass` 1.7 → 2.0 (vol 1818.41 → 1689.38);
  `seat_plug` `SK_rod_groove` 1.7 → 2.0, centres kept (7010.82 → 6487.44); `parachute_fuselage_seat_v2` channel →
  new alias `rod_channel_d` = `rod_od + 0.6` = 5.6, pins `rod_pin_d` 2.9 → 2.7 (Lorenzo keeps the pins; fillet
  intact; 140200.13 → 137396.86, CoM z 117.862 → 118.008; boss wall now 0.8). Checks: forced recompute, no Invalid,
  sketches DoF 0, no Missing external geometry, seat rebuild 3.7 s. STEPs re-exported.
- **Decisions:** 5.6 over 5.4 (204 mm channel cannot be filed; slop irrelevant for bending). Pin-strip pockets unchanged
  (the protrusion was the holes, Lorenzo checked).
- **Left:** reprint `conductor_plug`, print `seat_plug` + seat (`.3mf` with the Fiberon profile); assemblies not re-checked
  (order of work; no interface moved).
