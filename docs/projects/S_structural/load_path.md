# Project S — Load path (Task 1, draft)

Status: **confirmed** (2026-11-20) — Lorenzo's description, CAD survey, hypotheses H1–H10, answers A–G.

## Lorenzo's description (2026-11-20)
1. **Thrust:** the motor sits in the motor mount and pushes on the **`upper_retainer`**. A **G10 retainer** at the
   aft end keeps it from falling out backwards (not in CAD).
2. **Compression at joints:** every piece **sits on the part below**; the screws carry almost nothing in
   compression.
3. **Carbon rods:** a **tight fit** — the holes had to be smoothed to fit them. They run through
   `parachute_fuselage_seat_v2` and **end ≈ 20 mm below its top** (the closed upper end of the channel).
4. **E-bay:** the **aluminium bars** carry the load between the closures (instead of the carbon rods). The rod path
   is interrupted on purpose there: the rocket **opens in two** for the parachute.
5. **Fins:** no screws, **only the socket**; the fins also sit on the part below, which closes the socket.
6. **Shock cord:** two eye screws.
   - **Lower half:** eye screw on **`low_chute_ret`**, through a larger hole, face to face, blocked by a **nut**,
     mounted from below.
   - **Upper half:** eye screw on **`lower_closure_v2`**, screwed into a **heat-set insert** (no nut), plus some glue.
7. **Known weakness:** with 1 mm walls, tightening the screws cracked the fuselage. With 2 mm walls this never
   happened again. The fuselage walls are **not meant to carry much load**: the bars and the retainers do.

## First hypotheses (to confirm)
- **H1 — axial compression** passes part to part through the end faces/shoulders. Screws ≈ 0 in compression.
- **H2 — motor thrust** enters at the forward face of the motor case on `upper_retainer`. From there it goes up
  through the stack in compression (H1). The G10 retainer is loaded only by the motor's own inertia, at
  deceleration, ejection and landing.
- **H3 — bending, aft section** (`parachute_fuselage_seat_v2` → `rear_transition`): shared by the printed shell
  and the 4 tight carbon rods, in proportion to stiffness (EI). The rods act from zero load (no slack).
- **H4 — bending and axial load, e-bay:** carried by the 4 aluminium bars between the closures (M3 at the ends).
  The printed e-bay segments are treated as fairing (stiffness not counted, conservative for the bars).
- **H5 — the separation joint** (`lower_closure_v2` ↔ `parachute_fuselage_seat_v2`) has **neither rods nor
  bars**: a **25 mm sliding fit only**, as in standard model rockets (Lorenzo, A). The electrical connectors carry
  nothing. Compression by bearing (H1); shear and bending by **contact pressure along the 25 mm fit** (a couple at
  the two ends of the engagement); **tension only by friction** (unknown, low). Checks: contact pressure and
  edge bending of the fit under LC2/LC3, and **drag separation in the coast** (the aft section with the fins
  decelerates more than the nose + e-bay → the joint is pulled apart; the required holding force is computed).
  The rods' top end is ≈ 20 mm below the seat top, so the top 20 mm of the seat is printed shell only.
- **H6 — fins:** a fin's normal force is carried by its socket walls (bending at the root). The axial load goes
  through the "sits on the part below" contact.
- **H7 — recovery (LC5):** the opening load goes from the parachute to the two eye screws.
  - **Lower half:** nut on `low_chute_ret`, then through the aft stack in tension, via the screws and the rods'
    closed ends.
  - **Upper half:** heat-set insert in `lower_closure_v2`. **Insert pull-out is a candidate weakest link**
    (glue not counted).

## Answers (Lorenzo, 2026-11-20)
A. Separation joint: **only the sliding fit, 25 mm long**; the electrical connectors carry no load (→ H5).
B. G10 aft retainer: **2 × M2 screws**; it only has to stop the motor from falling out under gravity → checked
   for the motor's own inertia (deceleration after burnout, landing) only, low priority.
C. Eye screws: **M3**, eye wire 3 mm thick, inner eye Ø7.3 mm. Screw length in the part: **≈ 20 mm** in
   `lower_closure_v2` (heat-set insert, plus glue), **≈ 15 mm** in `low_chute_ret` (through, closed by a nut).

## Station table (CAD survey, 2026-11-20)
Source: `assemblies/lyskamm_asm.FCStd` (copy, saved placements, no solve), global shapes per link; planar contact
faces (common area of coplanar opposite faces), radial holes (cylinders ⟂ axis), cross-sections by 0.2 mm slabs every
1 mm (scripts in `scripts/structural/cad/`). x = mm from the nose tip.

Screws: 8 per joint at 45°. Outer part: Ø2.2 clearance, **countersunk 1.2 mm in the 2 mm wall → only ≈ 0.8 mm of
straight hole bears on the screw**. Inner part (coupler shoulder): insert hole; "depth" = radial length of the hole.
Edge distance = screw axis → end of the part, **3.75 mm** in every joint (both sides).

| Joint | x (mm) | Upper part ↔ lower part | Screw row x | Insert hole Ø / depth (inner part) | Axial bearing contact (mm²) | Notes |
|---|---|---|---|---|---|---|
| J1 | 127.5 | `nose_cone` ↔ `upper_closure` | 123.75 | Ø2.6 / 3.85 | 595 (x120) + 364 (x127.5) | nose holes Ø2.1 (v1) |
| J2 | 132.5 | `upper_closure` ↔ upper e-bay half-shells ×2 | 136.25 | Ø2.6 / 3.85 | 2 × 151.5 (+ bars 2 × 11.6 at x137.5) | 4 screws per half-shell |
| J3 | 237.5 | upper half-shells ↔ `mid_closure` | 233.75 | Ø2.6 / 4.0 | 2 × 151.5 | |
| J4 | 242.5 | `mid_closure` ↔ lower half-shells | 246.25 | Ø2.6 / 4.0 | 2 × 151.5 | |
| J5 | 347.5 | lower half-shells ↔ `lower_closure_v2` | 343.75 | Ø2.6 / 4.96 | 2 × 151.5 (+ bars 2 × 10.0 at x343) | |
| **J6** | 352.5 | `lower_closure_v2` ↔ `parachute_fuselage_seat_v2` | — | — | 364 (seat end face) | **separation joint: 25 mm sliding fit (x352.5–377.5), no screws** |
| J7 | 595.0 | `parachute_fuselage_seat_v2` ↔ `low_chute_ret` | 591.25 | **Ø3.1** / 6.95 | 364 (x595) + 141 (x587.5) | |
| J8 | 600.0 | `low_chute_ret` ↔ `mid_fuselage` | 603.75 | **Ø3.1** / 4.95 | 364 (x600) + 163 (x607.5) | |
| J9 | 705.0 | `mid_fuselage` ↔ `upper_retainer` | 701.25 | **Ø3.1 / 2.9** | 257 (x705) + 209 (x697.5) | upper fins bear on `upper_retainer`: 4 × 31.8 at x697.5 |
| J10 | 710.0 | `upper_retainer` ↔ `lower_fuselage_v1` | 713.75 | **Ø3.1 / 2.9** | 364 (shell) + 102 (motor-tube end) | thrust face is here |
| J11 | 823.0 | `lower_fuselage_v1` ↔ `rear_transition` | 819.25 | Ø2.6 / **2.0** | 340 (x823) + 208 (x803) | lower fins bear on `rear_transition` (x818.1) |

Other load-path elements:
- **Thrust:** `upper_retainer` has a **5 mm full bulkhead (x705–710)**. The motor tube (Ø37/35.2, part of
  `lower_fuselage_v1`) ends against it (102 mm²); the motor's forward face pushes on the bulkhead's centre, the
  bulkhead's rim bears on `mid_fuselage` (x705, x697.5). → check plate bending of the bulkhead.
- **Below the thrust face** hang `lower_fuselage_v1` + lower fins + `rear_transition` (≈ 115 g + rods' share):
  during the boost **J10 and J11 are in tension** (screws loaded), not compression.
- **Carbon rods** x383.5–833.5: top end on the closed hole in the seat (x383.5, 12.6 mm² each), bottom end in
  `rear_transition` (x≈833). Tight in every part between.
- **Aluminium bars:** **2 per bay** (upper x137.5–237.5, lower x243–343), both at 0°/180°, joined at
  `mid_closure` (threaded rod) and screwed with M3 at `upper_closure` / `lower_closure_v2`.
- **E-bay walls are half-shells** split along the plane of the bars (seams at 0°/180°, where the bars are).

Bending section (printed parts only, I about the rocket axis; ring Ø60/56 = 364 mm², I = 153 400 mm⁴):

| Zone | x | Printed A (mm²) / I (mm⁴) | Rods/bars | Comment |
|---|---|---|---|---|
| e-bay bays | 140–230, 250–337 | 364 / 153 400 (halves, if they act together) | 2 bars: I ≈ 13 900 in one plane, **≈ 50 in the other** | seam question (D) |
| separation fit | 377.5 (end of closure shoulder) | 364 / 153 400 | none (rods start at 383.5) | seat tube only |
| parachute bay | 404–556 | 558 / 207 900 | 4 carbon rods 13 900 | |
| fin section, lower fuselage | 718–727 | **353 / 123 900** (lowest in the aft) | 4 carbon rods 13 900 | rods carry most of the bending (E ratio ≈ 20–30) |
| upper fin section | 620–690 | 708–791 / 235 000–269 000 | 4 rods | |
| rear transition | 833–868 | 529–820 / 112 900–264 000 | rods end at 833.5 | lowest I near the aft end, but low moment there |

The nose cone is a solid in CAD (printed hollow, 0 % infill, 5 walls); not a critical section.

## New hypotheses from the survey
- **H8 — e-bay as a clamped stack:** the M3 screws at the bar ends clamp the half-shells between the closures. The
  shells carry compression; the bars carry tension (preload). In bending about the axis through the bars the bars
  do nothing; there the half-shells work together only through the closures at their ends (question D).
- **H9 — thrust bulkhead:** the motor load bends the 5 mm `upper_retainer` bulkhead (simply supported at its rim).
- **H10 — boost tension aft of the thrust face:** J10 and J11 carry the inertia of the parts below them through
  the screws/inserts (and the rods by friction, not counted).

## Answers, round 2 (Lorenzo, 2026-11-20)
D. The e-bay half-shells are the `fuselage` pieces (2 per bay). They are **only screwed at their ends**, with no glue
   or anything along the seam, because they open for access to the electronics. → H8: in bending about the
   bar axis, the two halves work together only through the closures at their ends. The analysis computes both
   bounds: fully together (I = 153 400 mm⁴) and independent halves (I ≈ 2 × 14 500 = 29 100 mm⁴).
   **D bis:** the aluminium bars also hold the electronics. A part could be designed to keep them in place
   (e.g. an electronics sled tying the bars). This could also stiffen the e-bay: a possible fix if it is short
   of margin (project D).
E. Inserts are **≈ 3 mm long**. In `upper_retainer` (2.9 mm hole) they are fully engaged. In `rear_transition`
   (2.0 mm hole, 2 mm wall) only ≈ 2 mm of the insert sits in the material → reduced pull-out/shear allowable there.
F. The G115 case tube (**Ø35 / 31**) bears on the `upper_retainer` bulkhead: an annulus of
   π/4·(35² − 31²) = **207 mm²** at r = 15.5–17.5 mm. → H9: a ring load at r ≈ 16.5 mm on the 5 mm bulkhead,
   supported at its rim. (If needed, a spacer can make the motor's forward closure bear on it too.)
G. The bar M3 screws are **tightened firmly** → H8 holds (the bars are preloaded in tension, the shells clamped in
   compression).

H. Print orientation (Lorenzo): tubes, rings and closures printed **standing (rocket axis vertical)**: axial and
   bending stresses act across the layers → Z strengths. **Fins printed standing up** (assumed on the root edge,
   span vertical → root bending across the layers, conservative). M2 screw / aluminium alloy / carbon type unknown:
   assumptions in `inputs.py`. Insert pull-out values assumed, to be tested.

Hypotheses H1–H10 are taken as confirmed (Lorenzo answered D–G without objections, 2026-11-20).
