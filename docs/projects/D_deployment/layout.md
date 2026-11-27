# Project D — layout of the new e-bay and J6 (Task 3)

Reviewed with Lorenzo one sub-layout at a time. x = mm from the nose tip (assembly `lyskamm_asm`, read-only).
**2026-11-27:** sub-layouts 3 and 4 are superseded by `lower_closure.md`, sub-layout 5 by `low_chute_ret.md`; J6 keys are now two,
at 45°/135° (not one at 90°).
Stack check: `scripts/deployment/lyskamm_d/stack.py` (`check_bay`, tests `tests/test_stack.py`).

## Current geometry (measured 2026-11-26)
| Face | x |
|---|---|
| `upper_closure` nose face (M3 counterbore Ø7.25 × 3 → x 120–123) | 120.0 |
| `upper_closure` aft face (bay side) | 140.0 |
| `mid_closure` faces (solid 20 mm, Ø7.25 bores at the bars, open at the centre) | 230.0 / 250.0 |
| `lower_closure_v2` fore face (full bulkhead, 2396 mm²) | 337.5 |
| `lower_closure_v2` bar-screw floor (Ø3.5, head in a Ø7 tunnel to the shoulder end) | 343.0–349.5 |
| `lower_closure_v2` shoulder end (J6) | 377.5 |
| Rods/bars: 2, at 0° and 180°, r = 23.43 | |

## Sub-layout 1 — rod line and stack ✔ approved (Lorenzo, 2026-11-26)
```
 x 120     140                       230    250         290      325 327.5   337.5           ≈ 350
  │ nose │ upper_closure │  standoff 45 │ standoff 45 │ mid_closure │ st. 40 │ st. 35 │disc│st.10│ lower_closure_v2 │
  nut+washer ══════════════════════════ M3 rod (one per side, 0° and 180°) ═════════════════════════════ nut+washer
            UPPER BAY: reserved for the camera            LOWER BAY: flight electronics
```
- Each bay is a **continuous column** of 5 AF standoffs between the closure faces (rod in tension, standoffs in
  compression): upper 45 + 45 = 90.0; lower 40 + 35 + disc 2.5 + 10 = 87.5 (gap 0.0, `check_bay`).
- **Upper bay: on-board camera** (later, EXP motor). **Lower bay: all flight electronics on one disc** (x 325–327.5,
  moved next to `lower_closure_v2` in the revision of sub-layout 2),
  next to J6 → short conductors; switch slot and static ports in a lower-bay half-shell.
- Upper rod end: nut + washer in the `upper_closure` nose-side counterbore, deepened 3 → ≈ 5 mm (Task 4). Lower rod
  end: in the `lower_closure_v2` shoulder, with the anchor bridge (sub-layout 3).
- Standoffs (after sub-layouts 2 rev. and 3): per rod 2 × 45, 40, 35, 10 (disc→bulkhead), 10 (rod end / anchor) →
  **4 × 45, 2 × 40, 2 × 35, 4 × 10 mm**. Rods: 300 mm stock.
- **E-bay sub-assembly** first (`assemblies/ebay_asm.FCStd`), checked alone, then used as one module in the main
  assembly (Lorenzo).

## Sub-layout 2 — electronics disc ✔ approved, revised (Lorenzo, 2026-11-26)
**Revision:** the disc moved from x 290 to **x 325–327.5** (Lorenzo: closer to `lower_closure_v2`, no long free
brass rods) → conductors ≈ 10 mm, held by the disc and the bulkhead; switch slot x ≈ 331, static ports x ≈ 315.

![concept, revised](figures/concept_ebay_v2.png)

First version (disc at x 290): ![concept, side](figures/concept_ebay_side.png) ![concept, lower bay](figures/concept_lower_bay.png)

*Concept renders (throwaway FreeCAD document `D_concept`, never saved): real closures from the assembly, simple
shapes for the new parts.*
- **Disc** Ø55 × 2.5 at x 325–327.5 (revised), 2 rod holes Ø3.4; standoffs (5 AF, reach r 26.3) clear the shell (r 28).
- **EasyMini** on the fore side, board long side across the rod line, terminal end towards 270°; 4 printed bosses
  ≈ Ø6 × 4 with **M2 heat-set inserts**, board holes 31.75 × 13.97 (M3 holes, M2 screws + washers).
- **LiPo** on the aft side in a printed cradle, **2 cable ties** through slots in the disc, wrapped in foam; JST lead
  through a disc hole.
- **2026-11-27:** disc = one part `altimeter_disc` (draft, sizes in its `Sizes` sheet); **switch moved to 90°** (it
  hit the brass rods at 270°); measure the real parts before printing.
- **Slide switch** SS12D00 in a printed clip at the rim, ~~270°~~ **90°**, lever through a ≈ 8 × 3 slot in the lower-bay
  half-shell at 270°, just under the skin (operated with a small screwdriver). The half-shells mount sideways, so the
  lever enters the slot as the shell is fitted.
- **Conductors:** 4 short wires from the terminals to 4 brass rods Ø1.5 through the disc and ≈ 10 mm straight into
  the bulkhead feedthroughs (revised).
- **Static ports:** both bays share one volume through the open `mid_closure` (≈ 430 cm³) → **3 × Ø2.0** at 90°,
  210°, 330°, x ≈ 315 (clear of the seams at 0°/180°).
- **Logo half-shell:** `fuselage_w_logo` is in the **upper** bay on the real rocket (confirmed by Lorenzo 2026-11-26); `lyskamm_asm` has it in
  the lower bay → fixed in the e-bay sub-assembly.

## Sub-layout 3 — `lower_closure_v2`: bulkhead, rod ends, anchor, J6 contacts, key ✔ approved (Lorenzo, 2026-11-26)
![concept, J6 closure](figures/concept_j6_closure.png) ![concept, J6 mated](figures/concept_j6_mated.png)
- **Front (x 337.5–352.5)** unchanged in function: solid **bulkhead** (gas seal of the e-bay), J5 coupler with its
  8 M2 inserts, ring. Rods and the 4 brass conductors pass through it; the holes are **potted**.
- **Shoulder (x 352.5–377.5) hollow:** tube Ø55.8, wall ≈ 3 mm (was solid).
- **Rod ends = upper anchor:** each rod ends in a **10 mm standoff** (acts as the nut, on a washer against the
  bulkhead); an **M3 eye screw** (reused) goes in its free end; a short **kevlar Y-bridle** joins the two eyes; the
  elastic cord is tied in its middle. The cord force goes straight into the rods (no insert, no printed part, no J5
  wall). Y-bridle and not one eye: a single eye 23 mm off-axis would bend the e-bay with ≈ 14 N·m at the 30 m/s
  load case (≈ 9 × the flight bending peak). Each rod alone holds ≈ 2.5 kN (M3 A2) vs ≈ 0.3–0.6 kN.
- **Key:** rib on the **seat bore at 90°** (2.0 × 1.6, 25 mm long), slot in the shoulder (2.4 × 2.0); the rib is in
  the seat because its 2 mm wall cannot take a slot.
- **Pins:** 1 × 8 turned pin strip (4 used, 4 spare positions) in a block inside the tube at **270°**, protruding
  ≈ 3.5 mm past the shoulder end; brass conductors from the disc soldered to the pin tails.
- **Seat side:** 1 × 8 socket strip in the top of the side channel (arc r 20.9–28, ≈ 30 mm long, at 270°), flush
  with the seat face at x 378.5 (sub-layout 4).

## Sub-layout 4 — seat: conductor cartridge, J6 key rib, J7 key ✔ approved (Lorenzo, 2026-11-26)
![concept, cartridge](figures/concept_cartridge.png)
- **Conductor cartridge:** printed strip shaped like the side channel (arc r ≈ 21.3–27.6, ≈ 30 mm wide, at 270°,
  ≈ 190 mm long), 4 grooves with the 4 brass rods Ø1.5; **socket strip** soldered at the top, **pin strip** at the
  bottom. Built and tested on the bench, **slid into the channel from the top** (the channel opens into the J6
  socket), held by one M2 screw at the top. Replaces the old connector seats (top and bottom of the channel).
- **Top (J6, x 378.5):** sockets flush with the seat face (nothing sticks up where the parachute is packed);
  **key rib at 90°** on the seat bore (x 352.5–377.5).
- **Bottom (J7):** pins protrude ≈ 3.5 mm below the channel, **inside the 7.5 mm coupling socket** of the seat
  (protected on the bench), into a socket strip in `low_chute_ret` when J7 is screwed together.
- **J7 key:** the 4 carbon rods align J7 precisely but allow 4 roll positions (90°); a small rib in the seat
  coupling socket + slot in `low_chute_ret` leaves only the one where the pins match.
- Carbon-rod channel unchanged (holes, closed top ends, length).
- Loading (Lorenzo): J7 and J8 are unscrewed, e-matches and charge cups are fitted on `low_chute_ret` on the bench,
  then everything is screwed back; only the parachute goes in from the top.

## Sub-layout 5 — `low_chute_ret`: charge cups, terminals, sockets ✔ approved (Lorenzo, 2026-11-26)
![concept, low_chute_ret](figures/concept_low_chute_ret.png)
- **Bay floor** (bottom of the Ø41.9 pocket, x 595): **2 printed charge cups** (primary at 0°, backup at 180°,
  r ≈ 11), inner Ø8 × 10, outer Ø12 × 12, each **screwed to the floor (M2 + inserts)**, closed with tape.
- **4 terminals** near 270° on the floor (brass M2 screw + washer clamping the e-match lead), each joined inside the
  part by a short brass piece to its socket.
- **Socket strip** (1 × 8) in the top shoulder at 270°, receiving the cartridge pins when J7 is closed.
- **Eye screw moved to the centre** (was at r 10.4); kevlar to the piston; nut + **Ø9 washer seat** underneath.
- The 2 e-match lead holes are removed → **floor sealed** against the ejection gas.
- **J7 key slot** at 90°; **M2 insert holes Ø3.1 → Ø2.6** (v1 mistake, backlog).
- The piston rests on the top shoulder as today; its 35 mm skirt covers cups (12 mm), terminals and eye.
