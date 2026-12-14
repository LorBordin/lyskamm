# D — `low_chute_ret`: charge cups, terminals, sockets (short design)

Date: 2026-11-27. Status: **approved by Lorenzo (2026-11-27)** (wires + silicone; piston loaded from the top only). Replaces sub-layout 5 of `layout.md` where they differ.
Lines marked *(call)* were filled in by Claude and not discussed. Heights are seat coordinates: bay floor z 0,
shoulder (piston rest) z 7.5, station = 595 − z.

## Intent
Receive the four conductors from `seat_plug`, connect the two e-matches, hold the two charges and keep the aft
anchor as strong as before. ASA-CF is dissipative → every metal contact sits in insulating plastic.

- **Non-goals:** changing the piston, J7/J8 screws or the carbon rods.
- **Anti-goals:** weakening the anchor floor; a bare conductor on ASA-CF; an unsealed gas path through the floor (the two e-match holes are sealed each flight).

## Design — terminals underneath (Lorenzo, 2026-11-27; replaces the earlier layouts)
![retainer](figures/ret_v2.png)

| Feature | Position and size |
|---|---|
| Top face | **original recess kept** (Ø41.9 × 7.5): room under the piston |
| Eye screw (ring OD 13, sticks out 14.1) | centre, Ø3.5 through; nut + Ø9 washer on the underside; a little neutral silicone under the head |
| E-match holes | 2 × Ø2.5 at **90°** side (8 from the centre, ±6), through the floor; a pinch of putty or silicone from above each flight |
| Charges | **no cups**: floating containers (glove finger / small vial, taped), short leads, held near the centre with a strip of tape so the piston skirt cannot pinch them |
| Terminal block | **underside** at 270°, r 10–17.2, seat 1.5 deep, screws facing down, wire entries toward the centre; 2.8 mm to `mid_fuselage` |
| Socket strip | in the ring at r 23.5, top 1 mm below the shoulder (2.5 mm pin engagement); slot from the top |
| Wire pocket | from the underside up to the socket slot (10.76 wide, from r 12.5; **12.4 wide at r 12.5–17.2** under the terminal block, for its PCB pins — 2026-12-14, the first print needed hand trimming); 2.5 mm skin to the bay floor; **filled with two-part epoxy after wiring** (Lorenzo) |
| J7 key | rib 2.0 × 1.6 on the seat coupling socket (z 0–7.5) at 90°, slot 2.4 × 2.0 in the retainer (step 2) |
| M2 insert holes | Ø3.1 → Ø2.6 (step 2) |
| Removed | old connector slot and fillet, old e-match holes, off-centre eye hole |

## Wiring and epoxy
1. Wires soldered on the socket tails, through the pocket, soldered on the block PCB pins (**pins kept**, not cut).
   No heat-shrink (Lorenzo, 2026-12-14): the epoxy fill insulates every joint; joints must not touch the walls.
2. **Multimeter check before the epoxy** (< 1 Ω per path, > 10 MΩ between conductors and to the ASA-CF): epoxy is
   permanent.
3. First close the gap around the socket with a small dab of silicone (so epoxy cannot run through to the seat and
   glue the joint). Then epoxy into the pocket from below **with the retainer mounted on the seat**, so the socket sets in line with the
   `seat_plug` pins; keep it out of the socket contacts, the block screws and wire entries, and the joint faces.
4. Terminal order as `wiring.md` (conductor 1 at the +X end).

## Loading (per flight)
J7 and J8 open → e-match leads down through the holes, screwed to the terminals → close J8 → seal the holes, prepare
the charges on top → close J7.

## Charges
From `numbers.md`: 0.20 g primary, 0.25 g backup (starting point). FFFFg ≈ 1 g/cm³ → containers ≥ 0.5 cm³.

## To check before printing
Terminal block size and pin positions (assumed 14 × 7 × 8.7), socket strip body.

## Tests
1. Wiring checks above.
2. Ground ejection ladder 0.15 → 0.20 → 0.25 g (project F): leak through the e-match holes acceptable, terminals
   undamaged.
