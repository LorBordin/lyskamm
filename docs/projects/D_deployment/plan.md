# Project D — Deployment + e-bay — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** a redesigned deployment system and e-bay — piston + bottom charge with backup, keyed J6 with spring pins,
brass-rod conductors, EasyMini on printed discs, M3 rods + aluminium hex standoffs, upper anchor on the rods — modelled,
printed, bench-tested and ready for the ground ejection test.

**Architecture:** first the bought parts and the numbers (datasheets, wiring, charge mass, stack layout), approved by
Lorenzo; then one CAD task per part, each change through the CAD change protocol; then the assembly (fit,
interference, CG); then bench tests run by Lorenzo; then the inputs for S pass 2 and the ground test.

**Tech Stack:** FreeCAD 1.1.3 (PartDesign, built-in Assembly, MCP server `freecad`), Bambu Studio (masses), Python 3 +
`uv` + pytest (charge and stack calculations), OpenRocket `Sim.java` (backup delay vs opening speed).

**Spec:** `docs/projects/D_deployment/design.md` (approved 2026-11-26). S inputs:
`docs/projects/S_structural/report/structural_pass1.pdf` (ch. 8, ch. 12).

## Global Constraints
- **CAD change protocol** (CLAUDE.md) for every `.FCStd` change: say what changes → Lorenzo's OK → apply, forced
  recompute, all CLAUDE.md checks (Invalid, vol/CoM, DoF, Missing external geo, rebuild time, assembly from a fresh
  open) → Lorenzo checks in FreeCAD → one commit per change. **Never save without approval; save through the GUI.**
- Check `doc.Partial` before editing a part opened through the assembly.
- No glue on structural parts (glue/potting allowed only on the J6 pin holder seal — Lorenzo 2026-11-26).
- Fasteners: M2 + heat-set inserts (hole **Ø2.6**, depth 5; clearance **Ø2.2**, countersink 1.2); record the insert
  length (2.5 / 3 / 4 mm) of every redesigned part. Sliding fit **0.2 mm on Ø**. Joints 8 × M2 at 45°.
- Carbon-rod channel: holes at `rod_r` = 23.4279, 45°, `rod_hole_d`, closed ends, total length 449.5 mm — unchanged.
- New names: English, `snake_case`, no version suffix; feature/sketch naming per `docs/proposal/conventions.md`;
  driving constraints named; parameters bound to `parameters#Params.<alias>`; every new sketch DoF 0.
- Masses of new printed parts: Bambu Studio estimate (ASA-CF 15 %). Bought parts: datasheet or weighed.
- Bought parts available in Europe.
- Commits: English, one per task step marked "commit", attribution trailer.

## Review Focus
1. **Spring-pin force pushes J6 apart.** 8 pins × their spring force act against the J6 fit friction (≥ 4.5 N
   measured). A reasonable person expects the rocket not to come apart on the pad or in the coast. → Task 2 check:
   total pin force at working stroke ≤ 50 % of the measured J6 friction (or the key/fit gives extra retention);
   Task 9 test: hang test of the aft half with the pins installed.
2. **ASA-CF may conduct.** Carbon-filled filament between adjacent brass rods could leak current or fire an e-match.
   → Task 2: print a coupon with two brass rods at the real spacing, measure resistance (expect > 10 MΩ; below
   1 MΩ → insulating sleeve or PETG/plain ASA insert for the grooves).
3. **Roll alignment of everything at J6** — key, pins/pads, carbon-rod holes, 8 × 45° screws, side channel — must agree
   in one roll position. → Task 8: compute every pin axis vs its pad centre in the assembly (offset ≤ 0.5 mm) and run
   the interference check.
4. **Standoff stack vs printed parts.** Standoff lengths are fixed (standard sizes), printed thicknesses are not: the
   stack must place the closures so the J2–J5 screw holes still line up with the half-shells. → Task 3 test:
   stack-length calculation vs shell hole spacing within ±0.2 mm; Task 9: dry assembly, screws go in by hand.
5. **Ejection gas into the e-bay** through the pin holder or conductor passages → false barometric readings, wrong
   apogee. → Task 9: seal test (blow / low-pressure test through the bay, no leak felt / no pressure drop).

---

**Progress (2026-11-26):** Tasks 0–3 done; Task 4 done except the Bambu masses. Next: Task 5 restart (see PLAN.md
Status: solid closure, female eye screws in the Ø7 tunnels).

### Task 0: Bought parts and datasheets
**Files:** Create `docs/projects/D_deployment/parts.md`; datasheets in `docs/references/` (PDF, if licence allows,
else URL).
**Produces:** the parts list every CAD task sizes against (dimensions, ratings, sources, prices).
- [ ] **Step 1:** EasyMini: board outline + mounting holes, terminal block layout (pyro A/B, battery, switch), battery
  type (1S LiPo, connector), switch wiring, backup-delay setting, continuity report at power-up, mass.
- [ ] **Step 2:** Pogo pins: diameter, length, stroke, spring force at working stroke, current rating (≥ e-match
  all-fire current, from the e-match datasheet Lorenzo has), receptacle/press-fit Ø; 2–3 candidates with EU sources.
- [ ] **Step 3:** Brass rod Ø (2 mm rod or tube), M3 stainless threaded rod, aluminium hex standoffs M3 F-F 5.5 AF
  (available lengths), M3 nuts/washers, external switch (slide or screw switch) dimensions, LiPo dimensions, eye
  bolt/nut for the upper anchor.
- [ ] **Step 4:** Review with Lorenzo; he confirms what he buys. **Stop until he confirms.** Commit
  `D: bought parts list`.

### Task 1: Wiring diagram
**Files:** Create `docs/projects/D_deployment/wiring.md`.
**Consumes:** Task 0 (EasyMini terminals, switch, pins).
**Produces:** conductor count (3 or 4) and the conductor ↔ pin ↔ brass rod ↔ terminal map used by Tasks 2, 5, 6, 7.
- [ ] **Step 1:** Diagram (text/ASCII or SVG): battery → switch → EasyMini → pyro A (main), pyro B (backup) → e-bay
  conductors → J6 pins (2 per conductor) → seat brass rods → bottom screw terminals → e-matches. Decide shared return
  (3 rods) vs separate (4 rods) from the EasyMini pyro circuit.
- [ ] **Step 2:** Lorenzo reviews. Commit `D: wiring diagram`.

### Task 2: Charge, backup delay and pin-force numbers
**Files:** Create `scripts/deployment/pyproject.toml`, `scripts/deployment/lyskamm_d/charge.py`,
`scripts/deployment/tests/test_charge.py`, `docs/projects/D_deployment/numbers.md`.
**Consumes:** piston/bay geometry (CAD, read-only), Task 0 pin data.
**Produces:** `black_powder_mass(volume_m3: float, pressure_pa: float) -> float` (kg), the charge masses (main,
backup), the ejection pressure and force on the piston and on `lower_closure_v2` for S pass 2, the backup delay,
the total pin force.
- [ ] **Step 1:** Failing tests: `test_bp_mass_scales_with_volume_and_pressure` (doubling either doubles the mass);
  `test_bp_mass_reference` (the reference rule of the chosen method, with its source in the docstring, reproduces a
  published example within 1 %).
- [ ] **Step 2:** `uv run pytest` → FAIL. Implement (ideal gas from black-powder combustion products, the usual
  amateur-rocketry method; constants with sources). `uv run pytest` → PASS.
- [ ] **Step 3:** Numbers in `numbers.md`: gas volume below the piston and of the whole bay (CAD), target pressure
  (shear of the J6 friction + piston friction + margin; document the choice), main and backup mass, peak force on
  piston and closures.
- [ ] **Step 4:** Backup delay: `Sim.java` chute-delay sweep, F35 and G115 → largest delay with opening speed
  ≤ 16.6 m/s, keep ≥ 0.5 s below it. Record value.
- [ ] **Step 5:** Pin force check (Review Focus 1): total force at working stroke vs 4.5 N friction. Coupon test
  for ASA-CF conductivity (Review Focus 2) — Lorenzo prints and measures; result in `numbers.md`.
- [ ] **Step 6:** Lorenzo reviews. Commit `D: charge, backup delay, pin force`.

### Task 3: Layout of the new e-bay and J6 (no CAD saved)
**Files:** Create `docs/projects/D_deployment/layout.md` (+ figures from scratchpad copies);
`scripts/deployment/lyskamm_d/stack.py`, `scripts/deployment/tests/test_stack.py`.
**Consumes:** Tasks 0–2.
**Produces:** for every part, the new features with dimensions and positions: rod holes Ø, standoff seats, nut/washer
seats, disc stations (x from the nose tip), key position and size, pin positions, pad positions, brass-rod grooves in
the side channel, anchor bridge, switch hole, static ports.
- [ ] **Step 1:** `stack_positions(parts: list[tuple[str, float]], standoffs: list[float]) -> list[float]` and a
  failing test `test_stack_matches_shell_holes` (closure faces land at the current J2–J5 stations ±0.2 mm with the
  chosen standoff lengths — Review Focus 4). Implement → PASS.
- [ ] **Step 2:** Side channel: 3/4 brass rods + grooves fit in the 214 mm² channel with ≥ 1.2 mm print between rods
  and to the bay; piston notch still clears (or piston change noted for Task 6).
- [ ] **Step 3:** J6: key on the 25 mm fit at a roll angle clear of the carbon rods (45°), the bars/rods (0°/180°) and
  the screws; pin and pad circle; anchor bridge between the two M3 rods with the eye nut; space kept for a fallback
  charge cup on the closure face.
- [ ] **Step 4:** Discs: EasyMini, LiPo, switch/terminals (interface kept for a future homemade altimeter); switch reachable through one hole in a half-shell; 3–4
  static ports Ø ≈ 1.5 in the altimeter's bay.
- [ ] **Step 5:** Review with Lorenzo, one sub-layout at a time. **Stop until he approves.** Commit
  `D: e-bay and J6 layout`.

### Task 4: `upper_closure` and `mid_closure` for rods + standoffs
**Files:** Modify `components/e-bay/upper_closure.FCStd`, `components/e-bay/mid_closure.FCStd` (+ `.step`, `.3mf`).
**Consumes:** Task 3 dimensions.
- [x] **Step 1:** `upper_closure`: bar pocket → M3 rod hole + nut/washer seat (Task 3). Protocol + checks. Commit.
  *Done 2026-11-26:* side-loaded nut + washer slots (open to the centre), blind Ø3.5 rod hole with 1 mm cap, 10 mm
  rod blocks; vol 14 879.84 → 16 148.11 mm³; old bar-seat features left in the tree (filled by the block).
- [x] **Step 2:** `mid_closure`: threaded-rod/bar seats → M3 through holes + standoff bearing faces. Protocol + checks.
  Commit.
  *Done 2026-11-26:* D-shaped rod blocks (R5 around the rod, straight sides to r 27.4, full 20 mm), Ø3.5 through holes
  (`m3_clear_d`, `rod_r` bound), M3 washer recesses Ø7.2 × 0.6 on both faces (washer under every standoff: bearing
  ≈ 29 mm² vs 12 mm² bare; stack length kept). Vol 15 251.99 → 16 310.38 mm³; old bar seats left in the tree (filled).
  ⚠ **Assembly joints:** placements unchanged and the solve succeeds, but the `Fixed_*` joints referencing edges of
  the changed parts are now broken (toponaming): `upper_closure` (Step 1: Fixed_upper_closure, Fixed_ebay_upper_a/b,
  Fixed_alu_rod_upper_1/2) and `mid_closure` (Fixed_mid_closure, Fixed_ebay_lower_a, Fixed_ebay_lower_logo,
  Fixed_alu_rod_lower_1/2). Already broken before Step 1: Fixed_rear_transition, Fixed_lower_fin_1–4.
  **Repaired 2026-11-26** (12 joints re-referenced by geometry, incl. `Fixed_parachute_seat` silently on an ellipse
  352.5 mm off); only the 4 `Fixed_alu_rod_*` joints left broken (removed in Task 8).
- [ ] **Step 3:** Export `.step`, Bambu Studio mass → `docs/inventory/masses.md` (new-part estimate). Commit.
  *STEP exports done 2026-11-26; Bambu masses pending (Lorenzo).*

### Task 5: `lower_closure_v2` (rods, anchor, J6 pins, key, seal)
**Files:** Modify `components/e-bay/lower_closure_v2.FCStd` (+ exports). New part for the pin holder if Task 3 chose
one: `components/e-bay/pin_holder.FCStd`.
**Consumes:** Tasks 1, 3.
- [ ] **Step 1:** Rod holes + nut/washer seats (replaces bar pockets; removes the bar-end bearing, S C6.7). Protocol.
  Commit.
  *2026-11-26 (Lorenzo):* closure stays **solid** (hollow shoulder rejected: rod-end hardware clashes with the bore,
  `figures/lc_rod_end_clash.png`). Rods through, washer on the Ø7 tunnel floor (z 3), **female eye screw** on each
  rod end, eye out of the J6 end (= Y-bridle anchor, replaces Step 2's bridge). Fore face: fill bar seat + washer
  recess (proposed). Connector slot kept as space for the electric part. Needs the eye-screw dimensions.
- [ ] **Step 2:** Upper anchor bridge between the rods; remove the eye-screw insert hole. Protocol. Commit.
- [ ] **Step 3:** Pin holder seat (+ pin holder part), conductor passages, glue/potting pocket for the seal; remove
  the `presa_elettrica` slot. Protocol. Commit.
- [ ] **Step 4:** Key on the shoulder; fallback cup space kept. Close the open-DoF sketches (SK_connector_slot 7 goes
  with the slot). Protocol. Commit.
- [ ] **Step 5:** Exports + mass. Commit.

### Task 6: `parachute_fuselage_seat_v2` (key, brass grooves, contact face)
**Files:** Modify `components/parachute_fuselage_seat/parachute_fuselage_seat_v2.FCStd` (+ exports); retire
`sede_presa_elettrica_sup.FCStd` if its function moves into the seat (delete, per `file_status.md` rule). Piston
`pistone.FCStd` only if Task 3 found a clash.
**Consumes:** Tasks 1, 3.
- [ ] **Step 1:** Key slot matching Task 5 Step 4. Protocol. Commit.
- [ ] **Step 2:** Brass-rod grooves along the side channel; top contact face with pads under the J6 pins; bottom ends
  at the `low_chute_ret` face. Rod channel unchanged (check holes, closed ends, length). Protocol. Commit.
- [ ] **Step 3:** Remove the old connector seats; close open-DoF sketches (SK_rod_bosses 8, SK_connector_seat 8,
  SK_connector_seat_stop 9, SK_connector_slot 7). Protocol. Commit.
- [ ] **Step 4:** Piston fit check (and change if needed, closing `pistone` SK_body 15). Exports + mass. Commit.

### Task 7: `low_chute_ret` (charge cups, terminals, inserts)
**Files:** Modify `components/lower_chute_retainer/low_chute_ret.FCStd` (+ exports); new charge-cup part if Task 3
chose a separate one.
**Consumes:** Tasks 1–3.
- [ ] **Step 1:** Two charge cups (main, backup) bolted to the face (no glue); e-match lead passages. Protocol. Commit.
- [ ] **Step 2:** Screw terminals at the brass-rod lower ends; remove the 18–22 AWG connector seat; close
  SK_connector_slot 7, SK_screw_eye_cable_holes 6. Protocol. Commit.
- [ ] **Step 3:** Insert holes Ø3.1 → Ø2.6 (Pocket004–007, backlog); eye-nut Ø9 washer seat. Protocol. Commit.
- [ ] **Step 4:** Exports + mass. Commit.

### Task 8: Discs, half-shell holes and the assembly
**Files:** Create `components/e-bay/altimeter_disc.FCStd`, `battery_disc.FCStd`, `switch_disc.FCStd`; modify the
half-shell that carries the switch hole and static ports (`fuselage.FCStd` or `fuselage_w_logo.FCStd`, Task 3);
modify `assemblies/lyskamm_asm.FCStd`, `scripts/asm_build.py` / `scripts/asm_stack_solver.py` as needed.
- [ ] **Step 1:** Three discs (new parts, DoF 0, named per conventions). Lorenzo approves each. Commit.
- [ ] **Step 2:** Switch hole + static ports in the half-shell. Protocol. Commit.
- [ ] **Step 3a:** **E-bay sub-assembly** `assemblies/ebay_asm.FCStd` (Lorenzo 2026-11-26): closures, half-shells,
  M3 rods, standoffs, disc, EasyMini/LiPo/switch envelopes, brass conductors, pin holder, anchor bridge. Check from a
  fresh open: fit, interference, conductor routing, switch slot and static ports, mass/CG. Lorenzo checks. Commit.
- [ ] **Step 3b:** Main assembly: replace the e-bay links (closures, shells, aluminium bars) by **one link to the
  e-bay sub-assembly** (modular); add piston (launch position, old Q17), seat contacts, charge cups, eyes. Re-solve
  from a fresh open; interference check; pin-to-socket offsets ≤ 0.5 mm (Review Focus 3). If the 1.1.3 solver bug
  appears, keep the joints inside the sub-assembly. Commit.
- [ ] **Step 4:** Mass/CG with `scripts/assembly_cg.py` (Bambu + datasheet masses); compare with the +200 g plan.
  Commit.

### Task 9: Build and bench tests (Lorenzo runs, results recorded)
**Files:** Create `docs/projects/D_deployment/tests.md`.
- [ ] **Step 1:** Dry assembly: standoff stack, J2–J5 screws by hand (Review Focus 4), J6 mates in one orientation only.
- [ ] **Step 2:** Electrical: resistance of each circuit end to end (target < 1 Ω, record), insulation between
  conductors (> 10 MΩ), EasyMini power-up continuity report with test e-matches/resistors, both channels fired into
  test lamps on the bench (backup delay checked).
- [ ] **Step 3:** Shake test of J6 (continuity watched while shaking); hang test of the aft half with pins installed
  (Review Focus 1); seal test of the e-bay (Review Focus 5); piston travel by blowing.
- [ ] **Step 4:** Weigh every new part → `docs/inventory/masses.md`. Commit `D: bench tests`.

### Task 10: Hand-over (S pass 2, ground test, docs)
**Files:** Modify `PLAN.md`, `CLAUDE.md` (e-bay: aluminium bars → M3 rods + standoffs; connector parts),
`docs/inventory/file_status.md`, `docs/proposal/parameters.md` (+ `parameters.FCStd` only via protocol, e.g.
`alu_bar_len` retired); create `docs/projects/D_deployment/ground_test.md`.
- [ ] **Step 1:** S pass 2 inputs (`numbers.md` §ejection, the new e-bay load path, upper anchor on the rods) →
  `PLAN.md` stage 2 entry.
- [ ] **Step 2:** Ground ejection test procedure (main alone, then backup alone; distances, safety, pass criteria:
  full separation, parachute out, no damage) → project F.
- [ ] **Step 3:** Update docs; delete retired files (`presa_elettrica`, `sede_presa_elettrica_sup` if retired).
  Commit `D: close project, hand-over to S pass 2 and F`.
