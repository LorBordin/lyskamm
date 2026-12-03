# Project D — Deployment + e-bay — design

Date: 2026-11-26. Status: **approved by Lorenzo (2026-11-26)**. Inputs: S pass 1 report v2
(`docs/projects/S_structural/report/structural_pass1.pdf`, ch. 8 recovery, ch. 12 open points), Lorenzo's notes on the
current system (2026-11-26, folded in below).

## Intent and why
At apogee the altimeter fires a black-powder charge at the bottom of the parachute bay; a piston pushes the parachute
out and the rocket separates at J6 (`lower_closure_v2` ↔ `parachute_fuselage_seat_v2`). The system exists and is
printed, but it was never fired and has known problems:
- the electrical connection across J6 (breadboard pins in `presa_elettrica` / `sede_presa_elettrica_sup`) is mated
  **blind** — no guide, very hard to connect — and Lorenzo does not trust it in flight;
- the wires through the seat's side channel were hard to thread and had to be joined in the middle;
- there is **no backup** charge (Lorenzo always flew one; it was left out of this first round);
- the e-bay has no altimeter mount, and the aluminium bars are joined in `mid_closure` by an M3 threaded rod whose
  engagement in each bar **cannot be checked** (it may sit almost all in one bar);
- the S pass 1 found recovery limits: the canopy must open **below ≈ 16.6 m/s** (≈ 1.5–2 s after apogee), set by
  the J5 outer wall; the upper eye-screw insert (22 m/s) and the bar-end/closure-floor preload limit (≈ 200 N) are
  also weak.

Project D keeps the method (Lorenzo: more reliable, fewer moving parts, used before) and fixes these points, so that
the first F35 flight deploys reliably at apogee with a backup.

## Goals
1. **Deployment:** piston + black-powder charge at the bottom of the bay (as today), with **two e-matches**: main at
   apogee, backup from the second channel shortly after (delay set so that the opening stays below 16.6 m/s).
   The EasyMini's second channel can be set as a delayed backup after apogee (checked by Lorenzo, 2026-11-26) →
   **two separate charges** (main + backup); delay value chosen by the builder.
2. **Signal across J6 without hand mating:** a **keyed** J6 fit (one orientation only) and **turned (machined)
   pin + socket contacts** that close by themselves when the parts slide together and pull apart at ejection. They
   grip sideways (4-finger sockets): no force pushing J6 apart, and they add retention to the fit. Pin count per
   conductor (1 or 2) decided with the layout (Task 3).
   *Revised 2026-11-26 (Lorenzo):* spring (pogo) pins dropped — 8 pins would push J6 apart with ≈ 5–20 N against a
   fit that holds only ≈ 2.5–5 N, and shear pins were not wanted.
3. **Rigid conductors, no loose wires**, from the altimeter to the e-matches: brass rods in printed grooves, in the
   seat's side channel and in the e-bay.
4. **E-bay rebuilt around a commercial altimeter** (EasyMini) on **printed discs** stacked across the bay (E2), on
   **2 M3 threaded rods** with **aluminium hex standoffs** (M3 female) in place of the aluminium bars.
5. **Charge cups** for the two charges on `low_chute_ret`, and the e-match terminals there.
6. **Fixes from S** that fall in the redesigned parts: no bar end bottoming on a printed floor (metal washer/standoff
   bears instead), washers that fit, Ø2.6 insert holes in redesigned parts, insert length recorded, the 9 open-DoF
   sketches closed.
7. **Inputs to S pass 2:** charge mass, pressure, the new e-bay load path; then **ground ejection tests**.

## Non-goals
- A homemade altimeter (later, separate project; KiCad MCP servers then). The e-bay disc slot should leave room for it.
- Changing the deployment method (no CO₂, springs, or charge on the e-bay bulkhead — kept only as the fallback, see
  Approaches).
- Dual deployment (one parachute, at apogee).
- Airframe changes outside the parts listed below; the carbon-rod channel stays as it is (CLAUDE.md constraint).
- The aft anchor path (lower eye on `low_chute_ret`, J8–J10): unchanged here; S pass 2 re-checks it.

## Anti-goals
- A connection that has to be made by feel, or a wire that can snag the parachute.
- Anything that cannot be checked by eye or with a multimeter before flight (thread engagement, continuity).
- Firecracker powder (flash powder): never. Only commercial black powder, bought legally (Lorenzo).

## Constraints
- CLAUDE.md design constraints: no glue on structural parts, M2 + heat-set inserts, 8 × M2 joints, 0.2 mm sliding fit,
  ASA-CF 15 % (Fiberon ASA-CF08 from 2026-12-03), P1S printer, rod channel continuous and aligned (`rod_r`, 45°, closed ends, 449.5 mm).
- Lorenzo **opens the e-bay half-shells before every launch** (that is why they are half-shells).
- Redesign of `parachute_fuselage_seat_v2` is allowed (Lorenzo, 2026-11-26).
- Every CAD change follows the CAD change protocol; masses of new parts from Bambu Studio.
- Bought parts must be available in Europe (EasyMini: EU seller found by Lorenzo).

## Approaches considered (decided with Lorenzo, 2026-11-26)
**Deployment method.**
- **Piston + charge at the bottom (picked).** Pushes the parachute out of a lobed bay (Ø56 with 4 rod bosses and the
  cable channel, ≈ 42 mm clear between bosses), shields it from the hot gas, small gas volume. Cost: the signal must
  cross the separation joint — handled by goals 2–3.
- Charge on the e-bay bulkhead (`lower_closure_v2`), no wires across J6: simpler electrically, but the cord must drag
  an unprotected parachute out of the lobed bay. **Fallback** if the J6 contacts fail the shake test or the piston
  jams in ground tests — the new `lower_closure_v2` should leave room for a charge cup.

**Signal across J6.** A — keyed fit + self-closing contacts (**picked**; spring pins → turned pin + socket,
2026-11-26); B — breakaway pigtail (loose wire, snag risk);
C — breadboard pins + key (keeps untrusted contacts).

**Conductors.** a — brass rods in grooves (**picked**: hobby-shop parts, mechanics, checkable with a meter);
b — a long PCB strip with traces (cleaner, but an electronics design).

**Altimeter.** EasyMini (**picked**; 38 × 20 × 15 mm, ≈ 6.5 g, 2 pyro channels, 1S LiPo, flight log) vs
StratoLoggerCF (51 × 21 mm, too long to lie flat).

**E-bay layout.** E1 — vertical sled on the bars; **E2 — flat printed discs on the rods (picked)**; E3 — full redesign
on a new structure (reopens S).

**Bar joint in `mid_closure`.** a — one continuous 205 mm bar (not available); b — fixed-collar stud (not available);
c — marked rod (rejected); d — threaded rod through tube sleeves; **d' — M3 threaded rod with aluminium hex
standoffs (picked by Lorenzo)**: every part is clamped between two standoffs, positions visible and adjustable.

## Design

### 1. Recovery chain (unchanged, recorded)
`low_chute_ret` eye (M3, through, nut + Ø9 washer) → **kevlar** cord (through the hot zone) → piston eye → parachute
(Ø1 m, spill hole) → **elastic** cord → eye on the e-bay side. The two eye screws on the piston are **tied together**
through the piston: the cord force does not pass through the printed piston (Lorenzo) — no check needed.

### 2. Charges and bottom terminals (`low_chute_ret` or a new insert on it)
- Two charge cups (main + backup), each holding one e-match head and its powder, closed by tape or a cap; printed,
  bolted (no glue).
- The e-match leads go to **screw terminals** (M2 screw + nut clamping the lead or a ring lug onto the end of a brass
  rod) — replaces the Amazon 18–22 AWG connector; e-matches are replaced every flight without touching the rods.
- The eye-screw hole stays central; cups and terminals share the remaining face.
- **Builder:** charge mass from the usual black-powder sizing (target pressure over the piston area, gas volume below
  the piston + bay); confirm by ground tests; record the value for S pass 2.

### 3. Conductors in the seat (`parachute_fuselage_seat_v2` redesign)
- The side channel (214 mm², from the bottom terminals to the top of the seat) carries **4 brass rods Ø1.5 solid**
  (Lorenzo 2026-11-26; ≈ 13 g for 4, vs 22 g at Ø2), each pressed into its own printed groove, insulated from its neighbours by the print.
- Top ends: soldered to the J6 contact holder (sockets or pins) at the top of the seat, under the J6 shoulder of
  `lower_closure_v2`.
- Conductors: **4** — 2 per channel (main ±, backup ±): the EasyMini has a separate + and − screw per channel and its
  manual advises against joining igniter leads (checked 2026-11-26). No shared return.
- The seat stays on the carbon-rod path: holes at `rod_r`/45°, closed top ends, total channel length unchanged.

### 4. J6 joint (`lower_closure_v2` shoulder + seat top)
- **Key:** a rib/slot pair on the 25 mm sliding fit, so the two halves only mate in one roll position (contacts
  aligned). Fit friction is the J6 holding force (S: ≥ 4.5 N measured) — the key must not change it much.
- **Turned pin + socket contacts** (2.54 mm machined headers, gold plated): pins on one side, sockets on the other,
  in printed holders; one holder **floats ±0.3 mm** in its pocket so it self-centres when the key and the 25 mm fit
  bring the halves together. Pin engagement ≥ 2 mm when the shoulder is fully home. Extra retention ≈ 0.5–1 N per
  pin (adds to the fit friction; negligible for the charge).
- **Gas seal:** the e-bay must stay sealed from the ejection gas (EasyMini barometer): the pin holder and the
  conductors through the bulkhead are **glued / potted** (non-structural part — glue allowed, Lorenzo 2026-11-26).
- The new `lower_closure_v2` keeps room for a future charge cup (fallback method).

### 5. E-bay structure (closures + rods + standoffs)
- The 4 aluminium bars + `mid_closure` threaded rod are replaced by **2 M3 threaded rods** (stainless, cut from
  stock, ≈ 215 mm) at the current bar positions (0°/180°, r 23.4), running from `upper_closure` to `lower_closure_v2`
  through `mid_closure` and the discs.
- **Aluminium hex standoffs** (M3 female–female, **5 mm AF, threaded all the way through**, lengths in multiples of
  5 mm — Lorenzo 2026-11-26; exact lengths fixed at the end of the e-bay design) screwed on the rods are the spacers: each closure, `mid_closure`
  and each disc is clamped between two standoffs (or a standoff and a nut + washer at the outer ends). Stack lengths =
  sums of standard standoff lengths; part positions follow from that.
- Outer ends: **nut + metal washer** bearing on the closure (replaces today's M3 head + bar end bottoming on the
  printed floor → removes the ≈ 200 N preload limit, S C6.7). Holes Ø3.2–3.5 for the rod; standoff seats sized to
  bear on a large printed area.
- Half-shells, J2–J5 screws and the closures' couplings to the airframe: unchanged in function.
- **Upper anchor on the rods (Lorenzo OK, 2026-11-26):** the upper eye screw is tied to the M3 rods (e.g. a metal or
  printed bridge between the two rods at `lower_closure_v2`, eye nut on it) instead of the heat-set insert, so the
  cord force goes into the rods → `upper_closure` → nose, not through the insert (22 m/s limit) and the J5 outer wall
  (16.6 m/s, the weakest item). S pass 2 quantifies the new limits.

### 6. Electronics stack (printed discs, E2)
- Printed discs (Ø ≈ 54, holes for the 2 rods, notches for the conductors) on the standoffs: **EasyMini** disc,
  **1S LiPo** disc, **switch/terminals** disc; positions chosen for wiring and CG (forward is good for stability).
- Rigid conductors (brass rods, as in §3) from the EasyMini pyro terminals to the J6 pins; short and fixed, no loose
  loops.
- **Static ports:** 3–4 small holes (≈ Ø1.5, evenly around) in the e-bay shell of the altimeter's bay; the bay sealed
  from the ejection gas at `lower_closure_v2`.
- **Arming on the pad** with an **external switch** (Lorenzo, 2026-11-26): a small switch (or screw switch)
  reachable through a hole in the e-bay shell; the EasyMini stays off while the half-shells are closed and the rocket
  is handled.
- **Upper bay reserved for the on-board camera** (later, with the EXP motor; Lorenzo 2026-11-26); all flight
  electronics in the lower bay on one disc (layout: `layout.md`).
- Leave a slot for the future homemade altimeter (same disc interface).
- **E-bay sub-assembly:** once its parts are designed, the e-bay is assembled on its own in FreeCAD and checked (fit,
  interference, conductor routing, mass/CG); that sub-assembly is then used as one module in the main assembly
  (modular construction — Lorenzo 2026-11-26).

### 7. Assembly model
Add the deferred parts to `lyskamm_asm`: piston (launch position, old Q17), new contact parts, discs, rods, standoffs,
screw eyes — for fit checks, interference and CG.

## Tests (input to project F)
- Continuity of each circuit through J6 with a multimeter, and with the EasyMini's power-up report.
- **Shake test** of J6 contacts (vibration by hand/sander, continuity logged or watched).
- Piston travel: by blowing (done by Lorenzo), then **ground ejection tests** with the sized charge (main, then
  backup alone).
- Altimeter: bench test of both channels with a test lamp / resistor before connecting e-matches.
- E-matches (brand unknown, old stock): resistance of each with a multimeter; fire 2–3 from the EasyMini + LiPo on
  the bench to confirm they fire reliably with this battery.

## Left to the builder
Contact holder details and pin count per conductor, groove and contact-face details, standoff lengths and part positions, disc
shapes, charge cup shape, charge mass method, backup delay value, wiring diagram from the EasyMini manual, CAD feature
plan per part, order of CAD changes (one approved change at a time, CAD change protocol).

## Decisions on the open questions (Lorenzo, 2026-11-26)
1. Arming: on the pad, external switch.
2. Sealing of the pin holder: glue / potting OK.
3. Upper anchor tied to the M3 rods: OK.
4. Backup timing: the EasyMini second channel supports a delayed backup (checked by Lorenzo).
