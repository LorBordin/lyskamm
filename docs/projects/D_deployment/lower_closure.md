# D — `lower_closure_v2`, conductor plug and J6 interface (short design)

Date: 2026-11-27. Status: **approved by Lorenzo (2026-11-27)**. Where it differs from `design.md` / `layout.md`
(sub-layouts 3–4), this document wins. Lines marked *(call)* were filled in by Claude and not discussed.

## Intent
Rework the lower e-bay closure so that it clamps the rods with female eyes (recovery anchor), carries the four
conductors across J6 without touching ASA-CF, and fits the parachute seat in one orientation only.

- **Non-goals:** `low_chute_ret` (own step, must not weaken the aft anchor); changing J5, the half-shells or the
  shoulder fit.
- **Anti-goals:** a bare conductor, pin or terminal touching ASA-CF (it is dissipative, checked by Lorenzo); a
  connection that cannot be checked with a multimeter before it is glued.
- **Constraints:** closure stays solid; 25 mm shoulder, 0.2 mm on Ø; two J6 keys at 45° and 135° (see below), conductors at 270°; rods at 0°/180°,
  r 23.43; rods are screwed into `upper_closure` first.

![concept](figures/lc_plug_concept.png)

*Concept only (unsaved `D_concept`); the J6 key slot is not modelled.*

## Approaches (picked by Lorenzo)
| Question | Options | Picked |
|---|---|---|
| Eye mounting | A: washer + thin nut + eye jammed on it · **B: washer + eye, angle set with shims** | B: fewer parts, less bay length |
| Pin ↔ brass rod | **half-lap solder** · short wire pigtail · small circuit board | half-lap: rigid, stays within Ø1.5 |
| Insulation | **separate plug, unfilled filament** · heat-shrink (does not fit at 2.54) · whole part non-CF (reopens S) | plug |
| Plug retention | step · lip + M2 screw · **tight fit + glue, lip as depth stop** | tight + glue: loads ≤ ≈ 44 N |

## Rod ends and eyes
- M3 female eye (`figures/lc_female_eye.png`): ring Ø12.92 / Ø7, wire 3.14, height 14.1, collar Ø7, thread **4 mm**.
  **Stainless steel 304** (Lorenzo, 2026-11-27) → input to S pass 2.
- Tunnels, M3 head seats and bar seats filled; one Ø3.5 hole per rod, straight through.
- J6 face: recess Ø7.2 × 0.6 per rod, M3 washer Ø7 × 0.5, eye on the washer. The eyes stick out ≈ 14 mm into the bay.
- Eye ring tangential, **at most ≈ 30° off** (clear up to 33°, collides with the seat bore beyond). Set with 0.05 and
  0.1 mm shim washers (0.1 mm = 72° of turn).
- Rod end **2.9–3.9 mm past the J6 face** (3–4 mm into the eye). Longer → the eye bottoms on the rod and clamps
  nothing. Check with a caliper before fitting the eyes.
- The two eyes carry the Y-bridle. The rod-end 10 mm standoffs and eye screws of `layout.md` are dropped: standoffs
  needed 4 × 45, 2 × 40, 2 × 35, **2 × 10**.
- The centre eye-insert hole is removed.
- **Seal the two rod holes** (approved 2026-11-27): a little **neutral-cure** silicone in each Ø3.5 hole and under its
  washer at assembly (not vinegar-smelling silicone: it corrodes copper). Removable; no CAD change.
- **Lead-in chamfer 0.5** on the J6 end edge and the key slot mouth (approved 2026-11-27); same on the seat ribs.

## J6 keys (changed 2026-11-27, Lorenzo)
The single rib at 90° would have **blocked the piston** (it fills the bore there). Now **two ribs on the seat**, rising
from the tops of the two rod bosses opposite the conductors (45°, 135°), where the piston has cut-outs: 2.0 wide ×
1.6 high, corners R0.6, 0.5 entry chamfer; closure slots 2.4 × 2.0 × 25 at the same angles. One orientation only.

## Conductor plug (new part, `components/e-bay/conductor_plug`)
- **PETG, unfilled** (not PETG-CF), light colour preferred.
- Section 12.4 × 4.6, centre r 23.5 at 270°, ≈ 38.5 mm long. **One piece with four holes**, printed upright
  *(call)*, 4 rods Ø1.5 at 2.54 pitch (≈ 0.8 mm between holes).
- 4-way turned **pin** strip at the J6 end. Pins protrude 3.5 past the face → 2.5 mm engagement (1 mm face gap).
- Each pin tail soldered on a ≈ 3 mm half-lap filed on the rod end. Assembly (Lorenzo): push the rods through, pull
  them out of the J6 end by a few cm, solder the strip, file any solder above Ø1.5, push back until the strip seats. Rods leave the fore face and run through the
  electronics disc (≈ 12.5 mm beyond the closure).
- In the closure: slot with **0.1 mm** clearance on each section dimension (Lorenzo; sand the plug if tight), opened from the fore face; at the J6
  face a **1.5 mm lip** with a 10.4 × 2.8 opening for the strip. ≈ 1.3 mm outer wall, ≥ 0.9 mm to the M2 inserts.
- **Two-part epoxy**, faces lightly sanded. It must seal around the plug **and inside the holes** (gas path into
  the e-bay). Permanent → solder and test completely before gluing.
- Old connector slot, its fillet and the two pin holes removed.

## Kept from the approved layout
Bulkhead front, J5 coupler and 8 M2 inserts (Ø2.6; record insert length, 2.5 mm assumed); J6 key slots 2.4 × 2.0 (45° and 135°);
room for a fallback charge cup; face-attached sketches re-attached to `XY_Plane` first (Task 5.0).

## Seat interface (input to Task 6)
- Same plug section and centre, ≈ 209 mm long, PETG, one piece printed flat with **open grooves** and open strip
  pockets, grooves facing the shell (approved): it has a strip at both ends, so the second strip could
  not be pulled out to be soldered; the soldered set is laid in from the side. **Sockets** flush with the seat top face (x 378.5),
  **pins** at the bottom into the J7 coupling socket.
- Slid in from the top onto a lip at the bottom. Tight and glued over ≈ 20 mm at each end only, clearance between.
- The existing channel is much wider than the plug → guide rails; old connector seats removed. No M2 screw and no
  separate cartridge strip (replaces sub-layout 4).

- **Floating socket strip** (approved 2026-11-27): 0.3 mm side clearance in its pocket, held by a small lip, the top
  glue band below it, so J6 centres itself on the fixed closure pins.

### Changes while building (2026-11-27, Lorenzo)
- **Guide rails** (Lorenzo's idea): two C rails along the whole channel between the end blocks, 0.3 mm per side, and a
  funnel from 0.3 to the tight fit into the lower block (z 32.5–39.5) so the pins cannot catch.
- **Float needs free rod length:** with the glue just below the strip the rods hold it rigid. The **top 60 mm of each
  rod stays unglued** (grooves 2.1 wide there); ≈ 1.7 N moves the strip 0.3 mm (beam estimate, bench test).
- Two end tabs hold the socket strip, 0.5 above the J6 floor (0.5 to the closure face).
- Gluing: rods only **below** the top 60 mm; fill the grooves completely at the bottom end (gas).
- Frame of `seat_plug.FCStd`: z 0 = lower end; in the seat translate (0, −23.5, 9).

## Same insulation rule elsewhere
Electronics disc and switch clip printed in unfilled PETG *(call)*. `low_chute_ret` terminals and sockets: own design.

## Tests
1. No test coupon (Lorenzo, 2026-11-27): PETG already measured > 10 MΩ with a multimeter (different setup);
   holes may be cleaned with a 1.6 mm drill; the fit is adjusted by sanding.
2. Plug on the bench: each conductor < 1 Ω end to end, > 10 MΩ between conductors, light pull on every pin;
   repeat after gluing.
3. Assembled: seal test of the e-bay (rod holes sealed), J6 shake test, eyes tight and within the angle.

## Left to the builder
Feature order in CAD, hole and groove details, lip fillets, which tangential end is conductor 1 (record in
`wiring.md`), rod cut length.
