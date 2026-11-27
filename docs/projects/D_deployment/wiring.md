# Project D — wiring diagram (Task 1)

Date: 2026-11-26. Status: **draft, for Lorenzo's review**. Sources: EasyMini manual v1.9.22.2 (terminals, switch,
firing modes), `parts.md`, `design.md`.

**2026-11-27 — changed since this diagram:** bottom terminals are a 4-way screw terminal block under
`low_chute_ret` (not M2 brass screws), charges are floating containers (not cups): `low_chute_ret.md`. The channel ↔
conductor map below still holds.

## Channels
| EasyMini channel | Fires | E-match | Charge cup |
|---|---|---|---|
| **Apogee** (bottom terminals 1–2) | at apogee | **P** (primary) | primary cup |
| **Main** (top terminals 1–2) | 2 s after apogee ("Redundant Apogee" mode) | **B** (backup) | backup cup |

Configuration in AltosUI: **Ignitor Firing Mode = Redundant Apogee**, **Apogee Delay = 0**. (Main Deploy Altitude
is not used in this mode.) Power-up check: **3 beeps = both e-matches connected**; anything else → do not fly.

## Diagram
```
 E-BAY (upper half)                                                        PARACHUTE SEAT (lower half)

 LiPo 1S ──JST PH──► EasyMini (on-board battery connector)
                        │
  slide switch ◄────── bottom 4  Switch in     (battery +)
  (pad arming) ──────► bottom 3  Switch out    (to the board)
                        │
                        │  bottom 1 Apogee −  ─w─┬─rod─► pin 1 ┃ socket 1 ─rod 1─► terminal 1 ─► e-match P lead
                        │  bottom 2 Apogee +  ─w─┬─rod─► pin 2 ┃ socket 2 ─rod 2─► terminal 2 ─► e-match P lead
                        │  top 1    Main −    ─w─┬─rod─► pin 3 ┃ socket 3 ─rod 3─► terminal 3 ─► e-match B lead
                        │  top 2    Main +    ─w─┴─rod─► pin 4 ┃ socket 4 ─rod 4─► terminal 4 ─► e-match B lead
                                                               ┃
                         (e-bay discs)   lower_closure_v2      J6     side channel of the seat    low_chute_ret
                                         (pins, potted)       (key)   (brass Ø1.5 in grooves)     (M2 brass screws)

 w   = short silicone wire 24–26 AWG, screwed in the EasyMini terminal, soldered to the brass rod
 rod = brass Ø1.5 in a printed groove (disc / closure / seat)
```

## Conductor map
| Conductor | EasyMini terminal | J6 position (Task 3 sets the angle) | Seat rod | Bottom terminal | E-match |
|---|---|---|---|---|---|
| 1 | Apogee − (bottom 1) | pin/socket 1 | rod 1 | T1 | P |
| 2 | Apogee + (bottom 2) | pin/socket 2 | rod 2 | T2 | P |
| 3 | Main − (top 1) | pin/socket 3 | rod 3 | T3 | B |
| 4 | Main + (top 2) | pin/socket 4 | rod 4 | T4 | B |

- **Plug orientation:** conductor 1 is at the end of `conductor_plug` marked with a Ø1 dimple on its fore face; in the
  closure that end points towards the rod at 0°. Positions 1→4 run from the dimple. The seat plug follows the same
  order.
- Conductors 1–2 and 3–4 sit next to each other (each e-match's pair together). E-matches are not polarised: what
  matters is that each pair goes to one e-match, never one lead from each.
- The holders have **8 positions**; 4 are used (one pin per conductor). A second pin per conductor goes in the free
  position next to it if the shake test (Task 9) shows interruptions.
- **Pins on `lower_closure_v2`** (pointing aft), **sockets on the seat** (flush with the top contact face). Reason:
  nothing sticks up at the top of the seat where the parachute is packed and slides out. The pins on the e-bay side
  are dead while the switch is off (handling, assembly).

## Why wires only at the EasyMini
The EasyMini screw terminals take thin wire (≈ 26–16 AWG); a Ø1.5 brass rod would not seat properly. So each terminal
gets a short (≤ 50 mm) silicone wire, soldered to a brass rod fixed in a groove of the disc stack; from there on every
conductor is rigid. The wires are tied down to the disc (no loose loops).

## Current budget (rough)
| Item | Resistance |
|---|---|
| Brass rods Ø1.5 (ρ ≈ 7 × 10⁻⁸ Ω·m), ≈ 0.25 m per conductor, 2 conductors per loop | ≈ 0.02 Ω |
| Turned pin + socket, ≈ 10–20 mΩ each, 2 per loop | ≈ 0.04 Ω |
| Wires, screw terminals, solder joints | ≈ 0.05 Ω |
| E-match | ≈ 2 Ω (typical; **to measure**) |
| LiPo internal resistance (small 1S cell, unprotected) | ≈ 0.3–0.5 Ω |

Firing current ≈ 3.7 V / (2 + 0.5 + 0.1) Ω ≈ **1.4 A**, above the typical all-fire 0.6–0.75 A and the nominal
1–1.25 A. The airframe wiring adds ≈ 0.1 Ω: negligible. Confirmed on the bench (Task 9): measure each loop end to end
(target < 1 Ω without the e-match) and fire 2–3 of the old e-matches from the EasyMini + LiPo.

## Safety notes
- The switch breaks the battery + to the board: with the switch off, nothing in the airframe is live.
- Connect the e-matches with the switch **off**, rocket on the pad; arm last; stand clear while it beeps.
- Short the e-match leads together (twist them) until they are screwed into their terminals.
