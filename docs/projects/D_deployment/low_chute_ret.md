# D — `low_chute_ret`: charge cups, terminals, sockets (short design)

Date: 2026-11-27. Status: **approved by Lorenzo (2026-11-27)** (wires + silicone; piston loaded from the top only). Replaces sub-layout 5 of `layout.md` where they differ.
Lines marked *(call)* were filled in by Claude and not discussed. Heights are seat coordinates: bay floor z 0,
shoulder (piston rest) z 7.5, station = 595 − z.

![floor layout](figures/ret_floor_layout.png)

## Intent
Receive the four conductors from `seat_plug`, connect the two e-matches, hold the two charges and keep the aft
anchor as strong as before. ASA-CF is dissipative → every metal contact sits in insulating plastic.

- **Non-goals:** changing the piston, J7/J8 screws or the carbon rods.
- **Anti-goals:** weakening the anchor floor; a bare conductor on ASA-CF; a gas path through the floor.

## Approaches (e-match connection)
| Option | Trade-off |
|---|---|
| **A. Bought 4-way screw terminal, 3.5 pitch — picked (Lorenzo)** | insulated, clamps thin leads; one more part to buy |
| B. Brass M2 screws + washers | no new purchase; fiddly, leads can slip |
| C. Solder the e-matches each flight | no hardware; soldering next to charges, rejected |

## Insulation without an insert (Lorenzo asked for it, 2026-11-27)
| Option | Trade-off |
|---|---|
| **Insulated parts + sleeved joints, set in neutral silicone — proposed** | no extra printed part; relies on every joint being sleeved (checked with the multimeter) |
| PETG `terminal_insert` | a whole insulating wall between metal and ASA-CF; one more part, two screws |

The terminal block and the socket strip already have plastic bodies. The only bare metal is their solder pins: each
joint gets heat-shrink, then the cavity is filled with **neutral-cure** silicone (insulates, holds the block, keeps
powder residue out; can be cut out to replace parts).

## Parts
- **`low_chute_ret`** (ASA-CF, modified).
- **`charge_cup`** (new, ASA-CF, 2 pieces) *(call: ASA-CF, it dissipates static near the powder)*.
- Bought: 4-way screw terminal 3.5 pitch (assumed 14 × 7 × 8.7 mm), 4-pin turned socket strip.

## Layout
| Feature | Position and size |
|---|---|
| Eye screw (ring OD 13) | **centre**, Ø3.5 through; nut + Ø9 washer directly on the flat bottom face (nothing of `mid_fuselage` is in the way), so the full 12.5 mm floor carries the anchor; a little neutral silicone under the head |
| Charge cups | **±13.5 mm** at 0° (primary) and 180° (backup); outer Ø12 × 12, inner Ø8 × 10; one countersunk M2 through the cup floor into an insert |
| Terminal block | at 270°, r 12–19, sunk 2 mm; top 0.8 mm below the resting piston; screws reachable from above, wire entries facing the centre |
| Socket strip | in the shoulder at 270°, r 23.5, top flush with z 7.5, on the pin axes of `seat_plug` (3.5 mm engagement); 0.3 mm clearance, held by soft silicone |
| Cavity at 270° | block pocket 2 deep, wire cavity under its pins and up to the socket slot, ≈ 6.5 deep in all (≈ 6 mm floor left, depends on the block's pins); no hole through the floor |
| J7 key | rib 2.0 × 1.6 on the seat coupling socket (z 0–7.5) at **90°**, slot 2.4 × 2.0 in the retainer |
| M2 insert holes | Ø3.1 → Ø2.6 (v1 mistake) |
| Removed | old connector slot and fillet, the two e-match holes, the off-centre eye hole; open sketches closed |

## Wiring
- Socket tails → 4 short silicone wires (flexible, so the strip can float) → terminal block pins; heat-shrink on every
  joint. Solder and check with the multimeter on the bench, then lay it in and fill with silicone.
- Socket strip set from above in its slot with the same silicone (soft → it floats; no lip). *(call)* Pull test on the
  bench: it must stay in when J7 is opened.
- Order as in `wiring.md`: conductor 1 at the +X end. Terminals 1–2 (apogee channel, primary) sit next to the cup at
  0°, 3–4 (main channel, backup) next to the cup at 180°.
- E-match leads go over the cup rim to the terminals.

## J7 key at 90° only
Two keys like J6 do not fit (the carbon rods pass at 45°/135°). The rib stops below the piston's rest position, so
loading the piston from the top is unaffected; **the piston can no longer be inserted from the bottom** of the seat.

## Charges
From `numbers.md`: 0.20 g primary, 0.25 g backup (starting point for ground tests). Cup volume 0.50 cm³; FFFFg ≈
1 g/cm³ → backup fills about half; room up to ≈ 0.4 g with the e-match head.

## To check before printing
Terminal block size and pin positions, socket strip body, eye screw height and thread length.

## Tests
1. Continuity and resistance of each channel from the terminals to the socket (< 1 Ω).
2. > 10 MΩ between conductors, and from each conductor to the ASA-CF.
3. Ground ejection ladder 0.15 → 0.20 → 0.25 g (project F); cups, terminals and floor undamaged.
