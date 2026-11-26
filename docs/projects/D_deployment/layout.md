# Project D — layout of the new e-bay and J6 (Task 3)

Reviewed with Lorenzo one sub-layout at a time. x = mm from the nose tip (assembly `lyskamm_asm`, read-only).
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
 x 120     140                       230    250         290 292.5                 337.5      ≈ 350
  │ nose │ upper_closure │  standoff 45 │ standoff 45 │ mid_closure │ st. 40 │disc│   standoff 45   │ lower_closure_v2 │
  nut+washer ══════════════════════════ M3 rod (one per side, 0° and 180°) ═════════════════════════════ nut+washer
            UPPER BAY: reserved for the camera            LOWER BAY: flight electronics
```
- Each bay is a **continuous column** of 5 AF standoffs between the closure faces (rod in tension, standoffs in
  compression): upper 45 + 45 = 90.0; lower 40 + disc 2.5 + 45 = 87.5 (gap 0.0, `check_bay`).
- **Upper bay: on-board camera** (later, EXP motor). **Lower bay: all flight electronics on one disc** (x 290–292.5),
  next to J6 → short conductors; switch slot and static ports in a lower-bay half-shell.
- Upper rod end: nut + washer in the `upper_closure` nose-side counterbore, deepened 3 → ≈ 5 mm (Task 4). Lower rod
  end: in the `lower_closure_v2` shoulder, with the anchor bridge (sub-layout 3).
- Standoffs: per rod 3 × 45 + 1 × 40 → **6 × 45 mm, 2 × 40 mm**. Rods: 300 mm stock.
- **E-bay sub-assembly** first (`assemblies/ebay_asm.FCStd`), checked alone, then used as one module in the main
  assembly (Lorenzo).

## Sub-layout 2 — electronics disc ✔ approved (Lorenzo, 2026-11-26)
![concept, side](figures/concept_ebay_side.png) ![concept, lower bay](figures/concept_lower_bay.png)

*Concept renders (throwaway FreeCAD document `D_concept`, never saved): real closures from the assembly, simple
shapes for the new parts.*
- **Disc** Ø55 × 2.5 at x 290–292.5, 2 rod holes Ø3.4; standoffs (5 AF, reach r 26.3) clear the shell (r 28).
- **EasyMini** on the fore side, board long side across the rod line, terminal end towards 270°; 4 printed bosses
  ≈ Ø6 × 4 with **M2 heat-set inserts**, board holes 31.75 × 13.97 (M3 holes, M2 screws + washers).
- **LiPo** on the aft side in a printed cradle, **2 cable ties** through slots in the disc, wrapped in foam; JST lead
  through a disc hole.
- **Slide switch** SS12D00 in a printed clip at the rim, **270°**, lever through a ≈ 8 × 3 slot in the lower-bay
  half-shell at 270°, just under the skin (operated with a small screwdriver). The half-shells mount sideways, so the
  lever enters the slot as the shell is fitted.
- **Conductors:** 4 short wires from the terminals to 4 brass rods Ø1.5 through the disc, running 45 mm aft to the
  bulkhead feedthroughs.
- **Static ports:** both bays share one volume through the open `mid_closure` (≈ 430 cm³) → **3 × Ø2.0** at 90°,
  210°, 330°, x ≈ 270 (clear of the seams at 0°/180°).
- **Logo half-shell:** Lorenzo — `fuselage_w_logo` is in the **upper** bay on the real rocket; `lyskamm_asm` has it in
  the lower bay → fixed in the e-bay sub-assembly (to confirm).

## Sub-layout 3 — `lower_closure_v2`: bulkhead, rod ends, anchor bridge, J6 contacts, key
(to do)

## Sub-layout 4 — seat: side channel grooves, socket holder, key slot
(to do)

## Sub-layout 5 — `low_chute_ret`: charge cups and terminals
(to do)
