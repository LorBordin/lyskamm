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

## Sub-layout 2 — electronics disc (proposal)
See the chat proposal of 2026-11-26; recorded here once approved.

## Sub-layout 3 — `lower_closure_v2`: bulkhead, rod ends, anchor bridge, J6 contacts, key
(to do)

## Sub-layout 4 — seat: side channel grooves, socket holder, key slot
(to do)

## Sub-layout 5 — `low_chute_ret`: charge cups and terminals
(to do)
