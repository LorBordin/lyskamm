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
- No glue on structural parts (epoxy allowed on the two conductor plugs — Lorenzo 2026-11-27).
- Fasteners: M2 + heat-set inserts (hole **Ø2.6**, depth 5; clearance **Ø2.2**, countersink 1.2); record the insert
  length (2.5 / 3 / 4 mm) of every redesigned part. Sliding fit **0.2 mm on Ø**. Joints 8 × M2 at 45°.
- Carbon-rod channel: holes at `rod_r` = 23.4279, 45°, `rod_hole_d`, closed ends, total length 449.5 mm — unchanged.
- New names: English, `snake_case`, no version suffix; feature/sketch naming per `docs/proposal/conventions.md`;
  driving constraints named; parameters bound to `parameters#Params.<alias>`; every new sketch DoF 0.
- Masses of new printed parts: Bambu Studio estimate (Fiberon ASA-CF08 profile, 1.09 g/cm³, 15 %). Bought parts: datasheet or weighed.
- Bought parts available in Europe.
- Commits: English, one per task step marked "commit", attribution trailer.

## Review Focus
1. **J6 pins miss their sockets** (printed tolerances + key play; both holders were to be glued). Expected: J6 closes
   by feel with no bent pin, 20 times. → Task 6 Step 4 (floating socket strip), Task 9 mating cycles.
2. **Rod too long past J6:** the eye bottoms and clamps nothing. Expected: 2.9–3.9 mm, eye tight on its washer.
   → Task 9 Step 1 caliper check.
3. **Epoxy in the pins/sockets or a leaking hole.** Expected: contacts mate freely; no leak into the e-bay.
   → Task 9 continuity after gluing + seal test.
4. **A half-lap joint breaks when pushed back into the plug.** Expected: each loop < 1 Ω before and after gluing.
   → Task 9 Step 2.
5. **Roll alignment** (key, plugs, carbon rods, 8 × 45° screws). → Task 8 assembly check: pin/socket offsets
   ≤ 0.5 mm, interference 0.

---

**Progress (2026-11-27):** Tasks 0–3 done; Task 4 done except the Bambu masses. Task 5/6 rewritten from
`lower_closure.md`. Next: Task 5 Step 2 (parameters). Tasks 7–9: no bare conductor touches ASA-CF; disc and switch clip
in unfilled PETG; no J6 pin-holder part other than the two plugs; `low_chute_ret` needs its own design first.

## Where we stopped (2026-11-30) — read this first
Branch `d-deployment`. Everything below is committed. **Design finished** (CAD of every D part + both
sub-assemblies + main assembly checked). Specs that win over older ones: `lower_closure.md`, `low_chute_ret.md`
(over `layout.md` sub-layouts 3–5 and the bottom half of `wiring.md`).

### State of the parts
| Part | State |
|---|---|
| `upper_closure`, `mid_closure` | **printed 2026-12-03** (Fiberon ASA-CF08, fit perfect); inserts fitted and weighed 2026-12-09: **13 g each** (`upper_closure` 16 × M2 × 3 mm, `mid_closure` 16 × M2 × 2.5 mm) → `masses.md`; `Mass_g` = 13 set in `ebay_asm` 2026-12-14 |
| `lower_closure_v2`, `conductor_plug` | done, J6 keys at 45°/135°; `conductor_plug` printed 2026-12-15, holes too small → Ø2.0, reprint |
| `altimeter_disc` | **draft**: sizes guessed (`Sizes` sheet), do not print before measuring |
| `lower_shell_switch`, `lower_shell_ports` | done in CAD; **not reprinted** (Lorenzo, 2026-12-03): the existing v1 shells are reused, static ports drilled by hand (3 × Ø2 at station 315 = 72.5 mm from the fore edge, at 90/210/330°), switch slot cut after the switch arrives |
| `parachute_fuselage_seat_v2` | done (plug seats, J6 ribs, guide rails, **J7 rib at 90°**); 2026-12-15 rod channel Ø5.6 (`rod_channel_d`), pins Ø2.7 |
| `seat_plug` | done; 2026-12-15 grooves 1.7 → 2.0 (printed holes too tight) |
| `low_chute_ret` | done (step 2: J7 slot, inserts Ø2.6 × 5) |
| `ebay_asm`, `parachute_bay_asm` (+ hardware files) | done and checked (`check_ebay.py`, `check_parachute_bay.py`) |
| `lyskamm_asm` | **repaired 2026-11-30**: both sub-assemblies mounted, 18 joints zero residual, interference 0, fresh open ok |

### Update 2026-12-14
Strips and terminal block measured (`parts.md` → "Measured 2026-12-14"); `lower_closure_v2`, `conductor_plug`, `seat_plug`,
`parachute_fuselage_seat_v2` changed (opening/pocket 10.2 × 2.7, `seat_plug` socket pocket 3.0 deep, grooves 1.2 mm longer);
`low_chute_ret` unchanged. All five are print-ready: see `print_checklist.md`. Only `altimeter_disc` still waits for the
EasyMini, LiPo and switch.

### Next, in this order
1. **Wait for the filament** (ordered by Lorenzo, 2026-11-30); meanwhile decide what to buy now (blocking items and
   parts needed only for their dimensions — see "To measure" below and `parts.md`).
2. Measure the bought parts, update the `GUESS` sizes in `ebay_hardware.py` / `parachute_bay_hardware.py` and the
   `altimeter_disc` `Sizes` sheet, re-run the checks; then print order with Lorenzo. Refresh the stale `.3mf` files.
3. Weigh the printed parts → `Mass_g` in `ebay_asm` / `parachute_bay_asm`, CG (Task 8 Step 4).
4. Task 9 (bench and ground tests), Task 10 (close-out: `CLAUDE.md` still says aluminium bars; delete `presa_elettrica`,
   `sede_presa_elettrica_sup`).

### Purchase status (2026-11-30, session 2)
Priority 1 discussed and listings checked with Lorenzo (details: `parts.md` → "Purchase notes"): pin strips,
KF350-3.5, SS12D00G3, LiPo 502030 (faster seller wanted), brass rod, EasyMini (LOC Precision), PETG (Lorenzo).
Orders not confirmed as placed. **Still to buy:** priority 2 and 3 of the table below + PH 2.0 pigtails.
Print without waiting for purchases: `upper_closure`, `mid_closure`, `lower_shell_ports`.

### To buy — table (2026-11-30)
Nothing is ticked in `parts.md` yet: confirm with Lorenzo what he already owns and what he has ordered. Priority = what
blocks printing (exact sizes for pockets/slots), then what is needed only for tests.

| Priority | Items (`parts.md` section) | Why now |
|---|---|---|
| 1 — blocks printing | turned pin header + turned socket strip (A2); 4-way 3.5 mm terminal block KF350 (A3, send the listing first); M2 heat-set inserts (length) | sizes of `seat_plug`, `conductor_plug`, `low_chute_ret` pockets (`GUESS` in the hardware scripts) |
| 1 — blocks `altimeter_disc` | EasyMini (EU seller), 1S LiPo (+ on pin 1, unprotected), SS12D00G switch (A1) | the disc and switch slot are drawn on guessed sizes |
| 2 — e-bay assembly | M3 threaded rod 304, nuts, nylocks, washers Ø7/Ø9 (A4); **standoffs M3 F-F 5 AF, through thread**: 45 × 4, 40 × 2, 35 × 2, 10 × 2 (B); shim washers 0.05/0.1 (B) | e-bay stack, rod length past J6 (Review Focus 2) |
| 2 — conductors | brass rod Ø1.5 solid (A3); silicone wire 24–26 AWG; heat-shrink | conductor plugs, wiring |
| 3 — tests / build | epoxy, neutral-cure silicone, unfilled PETG (plugs, disc), kevlar for the Y-bridle, charger + data cable if missing | Task 9 bench tests |
| 3 — ground test | black powder FFFFg (commercial only), charge containers | project F |

Open points for the discussion: Lorenzo's existing eye screws vs the modelled ones (ring Ø12.92, h 14.1); whether
the EasyMini order (EU) is long — if so, print the parts that do not depend on it first.

### Decisions that constrain later work
- **Order of work:** parts → section sub-assembly → main assembly. Main assembly not repaired after each part change.
- **Keep solids simple:** remove obsolete features, do not fill over them. Show proposals as pictures, with the real
  hardware, before changing CAD.
- **Design for hands:** use both faces of a part, solder outside the part, leave room for fingers and screwdrivers.
- **ASA-CF is dissipative:** no bare metal on it. Conductors in unfilled PETG plugs; joints heat-shrunk.
  (Measured on Bambu ASA-CF. The Fiberon ASA-CF08 TDS gives > 10¹² Ω, insulating — re-measure a printed part,
  `PLAN.md` open question 13; the design is unchanged until then.)
- **J6 keys:** two, at 45°/135°, above the rod bosses (the piston has cut-outs there). **Any rib or protrusion in the
  seat bore must be checked against the piston over its whole travel** (it fills the bore except at 270° and the
  rod bosses).
- **J7 key at 90°** → the piston can only be loaded from the top of the seat.
- **Seat side channel:** closed at the bottom block (gas stop): never open it.
- **Pins/sockets:** 4 conductors, 2.54 pitch, plug 12.4 × 4.6 at r 23.5, 270° (`parameters#Params.plug_*`,
  `pin_pitch`, `plug_fit_d` 0.1). Conductor 1 at the +X end. Pins point aft at J6 and J7, 2.5 mm engagement.
- **`seat_plug`:** top 60 mm of each rod unglued so the socket strip can float.
- **`low_chute_ret`:** recess kept; terminals underneath; e-match leads through two Ø2.5 holes at the 90° side, sealed
  with putty/silicone each flight; **no charge cups** (floating containers taped near the centre); wire pocket filled
  with epoxy after a multimeter check, retainer mounted on the seat while it cures.
- **Charges:** 0.20 g primary (EasyMini *Apogee* output), 0.25 g backup (EasyMini *Main* output).
- **Masses:** no slicer estimates; Lorenzo weighs the printed parts, then CG (`scripts/assembly_cg.py`, set `Mass_g`
  in `ebay_asm` too; the e-bay is excluded until then).

### To measure or check before printing
4-pin strip (assumed 10.16 × 2.54, body 3) and socket strip (body 4.2); 4-way screw terminal 3.5 pitch (assumed
14 × 7 × 8.7, pin positions); piston eye length (assumed 14.1 like the retainer's); EasyMini, LiPo, switch;
M2 insert length (assumed 2.5 in the closure; **used 2026-12-09: 3 mm in `upper_closure`, 2.5 mm in `mid_closure`**).

### For S pass 2
Eyes: M3 female, stainless 304, on the M3 rods. Two Ø2.5 leak holes in `low_chute_ret` (sealed per flight). Backup
opening speed 21–28 m/s (`numbers.md`). Walls 0.9 mm between the J7 socket slot and the bay.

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

### Task 5: `lower_closure_v2` and `conductor_plug`
**Spec:** `lower_closure.md` (approved 2026-11-27); it replaces the earlier Task 5 steps. Every CAD step: CAD change
protocol, one commit, Lorenzo checks before the next. Executed inline, with Lorenzo.
**Files:** Modify `parameters.FCStd`, `docs/proposal/parameters.md`, `components/e-bay/lower_closure_v2.FCStd` (+
exports). Create `components/e-bay/conductor_plug.FCStd` (+ exports).
**Produces:** `parameters#Params.plug_w` 12.4 mm, `plug_t` 4.6 mm, `plug_r` 23.5 mm, `plug_fit_d` 0.1 mm,
`pin_pitch` 2.54 mm — used by the closure, the plug and Task 6.

- [x] **Step 1: Test coupon — skipped** (Lorenzo, 2026-11-27): PETG already measured > 10 MΩ (different setup);
  1.6 mm drill for the holes; `plug_fit_d` = 0.1 mm, sand the plug if tight.
- [x] **Step 2: Parameters.** Add the five aliases (with units) and their rows in `parameters.md`. Expected: no part
  changes volume. Commit.
- [x] **Step 3: Re-attach face-attached sketches to `XY_Plane`** (old 5.0). Expected: volume and CoM unchanged
  within 1e-6 relative. Commit.
- [x] **Step 4: Rod line.** **Remove** the features of the tunnels, M3 holes and head seats, bar seats and centre
  insert hole (no fill material); Ø3.5 (`m3_clear_d`)
  holes at `rod_r`, 0°/180°; recesses Ø7.2 × 0.6 on the J6 face. Check: washer + eye solids interfere 0 mm³ with
  closure and seat at 0° and ±30°. Commit.
- [x] **Step 5: Plug slot.** Remove the connector slot, its fillet and pin holes (closes `SK_connector_slot`); slot
  (`plug_w`, `plug_t` + `plug_fit_d`) at `plug_r`, 270°, open from the fore face; 1.5 mm lip with 10.4 × 2.8 opening
  at the J6 face. Check: outer wall ≥ 1.2 mm, ≥ 0.9 mm to every M2 insert hole. Commit.
- [x] **Step 6: Key slot** 2.4 × 2.0 at 90° on the shoulder, 25 mm; keep the room for a fallback charge cup. Check:
  all sketches DoF 0; assembly re-solves from a fresh open, joints zero residual. Commit.
- [x] **Step 6b:** 0.5 lead-in chamfer on the J6 end edge and key slot mouth (approved 2026-11-27).
- [x] **Step 7: `conductor_plug`** new part: section, ≈ 38.5 mm (face of lip → fore face), 10.4 × 2.8 strip pocket
  1.5 deep, 4 holes Ø1.7 at `pin_pitch`. Check: DoF 0, 0 mm³ interference with the closure, one solid. Commit.
- [ ] **Step 8:** (STEP exports done 2026-11-27; masses pending) STEP exports, Bambu masses (closure ASA-CF, plug PETG) → `masses.md`; record insert length. Commit.

### Task 6: `parachute_fuselage_seat_v2` and `seat_plug`
**Files:** Modify `components/parachute_fuselage_seat/parachute_fuselage_seat_v2.FCStd`; create
`components/parachute_fuselage_seat/seat_plug.FCStd` (+ exports); delete `sede_presa_elettrica_sup.FCStd`. Piston
only if a clash is found.
**Consumes:** Task 5 `plug_*`, `pin_pitch`.
- [x] **Step 1 + 2 (2026-11-27, approved):** lower end block **kept** as the channel's gas stop and extended to z 7.5
  (deviation: an open channel would bypass the piston); old slot/pins and top shelf removed; top block 196.5–216.5;
  slot `plug_w`/`plug_t` + `plug_fit_d` at `plug_r`, 1.5 lip; open sketches closed; vol 133 083 → 136 837 mm³.
  At assembly the epoxy must fill the plug grooves in the bottom block. Original steps:
- [x] ~~**Step 1:** Remove the old connector seats; close the open sketches (SK_rod_bosses, SK_connector_seat,
  SK_connector_seat_stop, SK_connector_slot). Carbon channel unchanged (holes, closed ends, length). Commit.
- [x] **Step 2:** Guide rails for the plug at `plug_r`, 270°, tight over ≈ 20 mm at each end, clearance between; lip
  at the bottom. Check: the plug slides in from the top with 0 mm³ interference along its path. Commit.
- [ ] **Step 3:** J6 keys *(done 2026-11-27: the rib at 90° blocked the piston → two rounded ribs (R0.6, 0.5 entry
  chamfer) at 45°/135° above the rod bosses, closure slots moved to match; seat vol 136 837 → 136 994, closure
  96 501 → 96 381 mm³)*. Left: **J7 key**, drawn together with `low_chute_ret` (Task 7).
- [x] **Step 4** *(2026-11-27: `seat_plug.FCStd` 6 982 mm³; seat guide rails + funnel, seat vol 136 994 → 140 176 mm³;
  interference 0 along the insertion path; free rod length 60 mm, see `lower_closure.md`. Strip bodies still assumed:
  pins 10.16 × 2.54 × 3, sockets × 4.2 — measure before printing):* `seat_plug`: one piece, ≈ 209 mm, printed flat, 4 open grooves facing the shell, open strip
  pockets; sockets flush at x 378.5, pins at the bottom. **Socket pocket floats: 0.3 mm side clearance, retained by
  a small lip, glue band below it** (approved by Lorenzo 2026-11-27). Check: socket axes vs `conductor_plug` pin axes
  ≤ 0.1 mm in CAD. Commit.
- [x] **Step 5:** Piston travel check (clear, 2026-11-27); STEP exports done; masses after printing. J7 key → Task 7.

### Task 7: `low_chute_ret` and `charge_cup`
**Spec:** `low_chute_ret.md` (approved 2026-11-27); it replaces the earlier Task 7 steps.
**Files:** Modify `components/lower_chute_retainer/low_chute_ret.FCStd` (+ exports),
`components/parachute_fuselage_seat/parachute_fuselage_seat_v2.FCStd` (J7 rib). Create
`components/lower_chute_retainer/charge_cup.FCStd`.
- [x] **Step 1** *(2026-11-27, checked by Lorenzo: vol 37 170 → 36 051 mm³)*: terminals underneath,
  recess kept, eye hole, socket slot, wire pocket, terminal seat, two e-match holes at the 90° side.
- [x] **Step 2** *(2026-11-30, approved)*: J7 key slot 2.4 × 2.0 in the retainer (local −X, `joint_len`, 0.5 mouth
  chamfer) and rib 2.0 × 1.6 on the seat socket (+Y, z 0–7.5, J6 profile, 0.5 chamfer); interference 0, wrong roll
  20.8 mm³. Retainer insert holes → `m2_insert_d` / `m2_insert_depth` (upper holes were 7 deep and broke into the
  recess). Retainer vol 36 051 → 36 313, seat 140 176 → 140 198 mm³. STEP exports done.
- [x] **Step 3:** *(STEP exports 2026-11-30)* Exports; masses after printing. (`charge_cup` dropped: floating charges.)
- [x] **Step 4** *(2026-12-14, approved)*: first print — the KF350 PCB pins (kept: the socket wires are soldered on
  them; the "cut flush" note was wrong) span 11.3 mm and hit the 10.76 wire pocket. `SK_wire_pocket` stepped: **12.4**
  wide at r 12.5–17.2 (`pin_zone_w`, `pin_zone_x_end`), 10.76 beyond (insert walls unchanged). Vol 36 313 → 36 247 mm³.
  The printed part is trimmed by hand. STEP exported. Inserts: 16 × M2 × 4 mm, M2 × 6 screws.

### Task 8: Discs, half-shell holes and the assembly
**Files:** Create `components/e-bay/altimeter_disc.FCStd`, `battery_disc.FCStd`, `switch_disc.FCStd`; modify the
half-shell that carries the switch hole and static ports (`fuselage.FCStd` or `fuselage_w_logo.FCStd`, Task 3);
modify `assemblies/lyskamm_asm.FCStd`, `scripts/asm_build.py` / `scripts/asm_stack_solver.py` as needed.
- [x] **Step 1:** *(2026-11-27: one disc, `altimeter_disc`, draft with guessed sizes)* ~~Three discs~~ (new parts, DoF 0, named per conventions). Lorenzo approves each. Commit.
- [x] **Step 2:** *(2026-11-27: new parts `lower_shell_switch` (90°) and `lower_shell_ports` (270°); `fuselage`
  unchanged, used in the upper bay)* Switch hole + static ports in the half-shell. Protocol. Commit.
- [x] **Step 3a:** *(2026-11-27, approved: 49 items, fixed placements, no joints; interference 0, 32/32 shell screws on
  inserts; `scripts/deployment/ebay_hardware.py`, `ebay_asm.py`, `check_ebay.py`. At assembly: 0.1 mm shim under each
  `mid_closure` washer.)* **E-bay sub-assembly** `assemblies/ebay_asm.FCStd` (Lorenzo 2026-11-26): closures, half-shells,
  M3 rods, standoffs, disc, EasyMini/LiPo/switch envelopes, brass conductors, pin holder, anchor bridge. Check from a
  fresh open: fit, interference, conductor routing, switch slot and static ports, mass/CG. Lorenzo checks. Commit.
- [x] **Step 3b:** *(2026-11-30: `parachute_bay_asm` built and mounted as the rigid link `parachute_bay`;
  7 broken joints replaced by 6; 18 joints zero residual, interference 0, fresh open unmoved; pins at J6/J7 on axis.)* *(2026-11-27: e-bay mounted as the rigid sub-assembly link `ebay`; 19 joints valid, 0 e-bay
  interference, fresh open unmoved (`mount_ebay.py`, `check_main_asm.py`). Left, after Tasks 6–7: piston, seat
  contacts, charge cups.)* Main assembly: replace the e-bay links (closures, shells, aluminium bars) by **one link to the
  e-bay sub-assembly** (modular); add piston (launch position, old Q17), seat contacts, charge cups, eyes. Re-solve
  from a fresh open; interference check; pin-to-socket offsets ≤ 0.5 mm (Review Focus 3). If the 1.1.3 solver bug
  appears, keep the joints inside the sub-assembly. Commit.
- [ ] **Step 4:** *(Lorenzo, 2026-11-27: no slicer estimates now; wait for the printed parts and use their real weights.)*
  Mass/CG with `scripts/assembly_cg.py` (Bambu + datasheet masses); compare with the +200 g plan.
  Commit.

### Task 9: Build and bench tests (Lorenzo runs, results recorded)
**Files:** Create `docs/projects/D_deployment/tests.md`.
- [ ] **Battery prep (before any test):** remove the LiPo protection board
  (https://altusmetrum.org/Documents/FixBattery/, notes in `parts.md` → "Purchase notes"), then check polarity against
  the EasyMini `+`.
- [ ] **Step 0:** Assembly: neutral-cure silicone in both Ø3.5 rod holes of `lower_closure_v2` and under their washers
  (gas seal of the e-bay).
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
