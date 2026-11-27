# Project D — charge, backup timing and J6 retention (Task 2)

Date: 2026-11-26. Status: **draft, for Lorenzo's review**. Code: `scripts/deployment/lyskamm_d/charge.py`
(tests `scripts/deployment/tests/test_charge.py`). Volumes from the current CAD (copies, headless recompute).

## 1. Method
Black powder burns to gas; the mass that fills a volume V at gauge pressure P is **m = P·V / (R·T)**, with the
combustion-gas constants used in amateur rocketry for FFFFg: R = 22.16 ft·lbf/(lbm·°R) = 119.2 J/(kg·K),
T = 3307 °R = 1837 K → R·T = 2.19 × 10⁵ J/kg. This is the "0.006 · D² · L grams for 15 psi" rule of thumb
(D, L in inches), reproduced by the tests. It ignores heat loss, leaks and unburnt powder, so real pressures are
lower: the result is a **starting point for the ground tests**, not the final value.

## 2. Volumes (current CAD; the redesign changes them by a few %)
| Volume | Value | How |
|---|---|---|
| Parachute bay, `low_chute_ret` top → `lower_closure_v2` shoulder end (seat z 7.5–217.5) | **455 cm³** | Ø56 cylinder minus the seat; includes the side channel (open to the bay); rod holes excluded |
| `low_chute_ret` top pocket (Ø41.9 × 7.5) | 11 cm³ | |
| **Gas volume used for sizing** | **≈ 466 cm³** | bay + pocket, parachute not subtracted (usual practice: gives the larger charge) |
| Volume under the piston crown, piston at the bottom (start of the burn) | **≈ 60 + 11 cm³** | cup interior + pocket (rounded down → upper-bound pressure) |
| Bay cross-section (piston face) | 1971 mm² | slice of the seat cavity |

## 3. Charge mass
| Target bay pressure | Charge | Force on the piston face | vs J6 retention (≤ ≈ 9 N) |
|---|---|---|---|
| 10 psi (69 kPa) | 0.15 g | 136 N | × 15 |
| **15 psi (103 kPa)** | **0.22 g** | **204 N** | × 23 |

J6 retention = fit friction (2.5–5 N, Lorenzo) + 4 turned pins (≤ ≈ 1 N each) ≤ ≈ 9 N. Piston friction: small
(moves freely when blown). Any charge in this range separates the rocket with a large margin; the pressure is chosen
to push the parachute out of the bay briskly, not to beat the joint.

**Proposal:**
- **Primary 0.20 g**, **backup 0.25 g** (backup ≈ +25 %, the usual practice, so it works even if the primary e-match
  failed and the bay is still closed).
- Ground tests (project F) as a ladder: 0.15 → 0.20 → 0.25 g, pass = full separation, parachute fully out, no damage.
  The flight charge = the smallest that passes, + the backup at +25 %.
- Weigh charges on a 0.01 g scale (Lorenzo: needed if not owned).

## 4. Peak pressure for S pass 2 (upper bound)
Before the piston moves, the gas fills only the small volume under the crown. If the whole charge burnt before any
motion (no losses), the pressure would be:

| Charge | Peak pressure (upper bound) | Force on piston crown | Hoop stress, seat wall (Ø56, t 2) |
|---|---|---|---|
| 0.20 g | 614 kPa (89 psi) | 1.2 kN | 8.6 MPa |
| 0.25 g | 767 kPa (111 psi) | 1.5 kN | 10.7 MPa |

The real peak is lower (the powder burns in milliseconds while the piston starts moving; heat is lost to the walls).
**S pass 2** checks the piston crown, the `low_chute_ret` floor and its joint J7/J8, and the bottom of the seat wall
against these bounds, and the e-bay side (`lower_closure_v2`, J5) against the bay pressure (15 psi → ≈ 0.25 kN on
the closure face).

## 5. Backup timing
EasyMini "Redundant Apogee": the main channel fires **2 s after the apogee channel** (fixed). The apogee detection
itself lags the true apogee (≈ 0.5 s), and ejection + inflation take a few tenths of a second → the backup opens
the parachute ≈ **2.5–3 s after the true apogee**.

`Sim.java` (+200 g, 2 m rail, plugged; G115 with 50 g nose ballast), chute delay after apogee:

| Delay | F35: speed | G115: speed |
|---|---|---|
| 0 s | 5.0 m/s | 1.4 m/s |
| 1 s | 10.9 | 9.7 |
| 2 s | 19.6 | 17.9 |
| 2.5 s | 24.1 | 21.2 |
| 3 s | 28.4 | 23.0 |

- **Primary** (≈ 0.5–1 s): **≈ 7–11 m/s** — far below the 16.6 m/s limit. ✔
- **Backup** (only when the primary failed): **≈ 21–28 m/s** — **above** the S pass 1 limits (16.6 m/s J5 →
  removed by the upper anchor on the rods; next J8 18.5, J9 21.6, J10 22.2 m/s; all with the upper-bound C_k = 1.8;
  with C_k ≈ 1 they rise by 34 % → J8 ≈ 25 m/s).
- **⚠ Open for S pass 2 / Lorenzo:** the backup case needs either (a) a real C_k (mass ratio 0.62–0.75 → ≈ 1) plus
  the elastic cord, which together may bring J8 close to 25–28 m/s, or (b) a stronger aft anchor path (J8–J10), or
  (c) accepting that a backup deployment (a fault case) may damage a joint. The EasyMini cannot fire the backup
  earlier than 2 s.

## 6. Checks for the ground and bench tests
- **Superseded 2026-11-27:** ASA-CF is dissipative (Lorenzo) → no bare conductor touches it (unfilled PETG plugs,
  `lower_closure.md`). PETG measured > 10 MΩ by Lorenzo (different setup). The coupon below is not needed.
- **ASA-CF conductivity coupon** (Review Focus 2): print a 20 × 10 × 5 mm block with two Ø1.6 grooves/holes 2.5 mm
  apart (centre to centre), press in two brass rods, measure the resistance between them with the multimeter on the
  highest range. Expect "open" / > 10 MΩ. Below 1 MΩ → the grooves need an insulating sleeve (heat-shrink) or a
  PETG/plain-ASA insert.
- J6 retention with the turned pins installed: hang test of the aft half (Task 9).

## Sources
- R and T for black powder, and the 0.006·D²·L rule: amateur-rocketry ejection-charge practice (e.g. rocketryforum
  "does my math check out for calculating BP deployment charge",
  https://www.rocketryforum.com/threads/does-my-math-check-out-for-calculating-bp-deployment-charge.139946/).
- EasyMini firing modes: https://altusmetrum.org/AltOS/doc/easymini.html (§7.5.5 Ignitor Firing Mode).
- Late-deployment speeds: `scripts/openrocket/Sim.java`, run 2026-11-26 (this table) and
  `docs/analysis/flight_loads.md` (2026-11-21).
