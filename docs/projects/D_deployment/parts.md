# Project D — shopping list (Task 0)

Status: **confirmed by Lorenzo (2026-11-26)**; he buys mainly on AliExpress. Two groups:
**buy now** (needed for tests and design regardless of the final layout) and **buy after the e-bay design**
(exact sizes come from Task 3). Quantities include spares — these parts are cheap and some get lost or damaged.

Search terms are suggestions for AliExpress; any listing with the same specs is fine.

---

## A. Buy now

### A1. Altimeter and power
| ✓ | Item | Spec — what to check in the listing | Qty | Search terms |
|---|---|---|---|---|
| ☐ | **EasyMini** (Altus Metrum) | Genuine Altus Metrum board, 38.1 × 20.3 mm. From the **EU seller** Lorenzo found (not AliExpress). | 1 | — |
| ☐ | **1S LiPo battery** | 3.7 V, **110–250 mAh**, **unprotected** (no protection board — it can cut power when a charge fires), connector **JST PH 2.0 2-pin** with **+ on pin 1** (Altus Metrum polarity; many RC packs are reversed and will destroy the board). **Best: buy the battery the EasyMini seller offers.** Otherwise ask Claude to check a listing before buying. Size ≈ 30 × 12 × 5 mm (110 mAh) to ≈ 35 × 20 × 6 mm (250 mAh). | 2 | "1S 3.7V 150mAh lipo JST PH 2.0" |
| ☐ | **1S LiPo charger** (if not owned) | USB, 1S (4.2 V), JST PH 2.0 input or adapter; ≤ 0.5 A charge current for small cells. | 1 | "1S lipo charger USB JST PH" |
| ☐ | **Micro-USB data cable** (if not owned) | Data, not charge-only — EasyMini is configured over USB with AltosUI. | 1 | — |
| ☐ | **Arming switch** | Miniature slide switch **SS12D00G** type (SPDT, ≈ 12 × 4 × 6 mm, 2.54 mm pitch). Reached on the pad through a slot in the e-bay shell. (A DIY screw switch can replace it later — two brass inserts bridged by an M3 screw; no purchase needed.) | 5 | "SS12D00G slide switch" |

### A2. J6 contacts (turned pin + socket)
| ✓ | Item | Spec | Qty | Search terms |
|---|---|---|---|---|
| ☐ | **Turned (machined) male pin header** | 2.54 mm pitch, **round machined pins, gold plated**, single row, 1 × 40. Cut to length. | 2 strips | "2.54mm round pin header gold plated machined single row 40P" |
| ☐ | **Turned (machined) female socket strip** | 2.54 mm pitch, **round hole, machined, 4-finger (beryllium copper) contacts, gold plated**, single row 1 × 40 — *not* the square "Dupont" type. | 2 strips | "2.54mm round hole female header machined single row 40P" |

### A3. Conductors and terminals
| ✓ | Item | Spec | Qty | Search terms |
|---|---|---|---|---|
| ☐ | **Brass rod Ø1.5 mm, solid**, 300 mm | Solid brass (not plated steel). | 8 | "brass rod 1.5mm 300mm" |
| ☐ | **Screw terminal block, 4-way, 3.5 mm pitch** (KF350 type) | ≈ 14 × 7 × 8.7 mm; **send Claude the listing before buying** (the pocket is sized on it). Under `low_chute_ret` (replaces the M2 brass screws, no longer needed). | 2 (+1) | "KF350 3.5mm 4 pin screw terminal" |
| ☐ | **Silicone wire 24–26 AWG** | Red + black, a few metres; short links inside the e-bay (battery → switch → EasyMini). | 1 set | "silicone wire 26AWG" |
| ☐ | **Heat-shrink tubing** | Ø1.5–3 mm assortment. | 1 set | "heat shrink tube assortment" |
| ☐ | Solder (if not owned) | 60/40 or lead-free, with flux core. | — | — |

### A4. E-bay structure (sizes independent of the layout)
| ✓ | Item | Spec | Qty | Search terms |
|---|---|---|---|---|
| ✓ | **M3 threaded rod**, stainless A2 / 304 | **300 mm** (cut to ≈ 235–260 mm, exact length after sub-layout 3). Bought 2026-12-03. | 2 (+1) | "M3 threaded rod 304 stainless 300mm" |
| ✓ | **M3 nuts**, stainless | DIN 934. Bought 2026-12-03. | 10 | "M3 nut 304" |
| ☐ | **M3 nylock nuts**, stainless | DIN 985 (outer ends). | 10 | "M3 nylon lock nut 304" |
| ☐ | **M3 washers**, stainless | DIN 125 (Ø7) **and** DIN 9021 (Ø9, large). **Must be M3 Ø7 × 0.5:** the 8 e-bay seats (upper nut slot, `mid_closure` and `lower_closure_v2` recesses) are Ø7.2 × 0.6; M4 washers (Ø9/Ø12) do not fit (checked 2026-12-03). Lorenzo buys them locally. | 10 + 10 | "M3 washer DIN125 304", "M3 DIN9021" |

### A5. Deployment consumables (not AliExpress)
| ✓ | Item | Spec | Qty |
|---|---|---|---|
| ☐ | **Black powder FFFFg (4F)** | Commercial, bought legally. **Never** from firecrackers (flash powder). Mass per charge from Task 2. | — |
| ☐ | **Two-part epoxy** | Conductor plugs and the wire pocket of `low_chute_ret` (non-structural). | 1 |
| ☐ | **Neutral-cure silicone** | Rod holes, eye head, e-match holes (not vinegar-smelling: it corrodes copper). | 1 |
| ☐ | Masking tape + small charge containers | Glove fingers or small vials ≥ 0.5 cm³ (floating charges). | 1 set |

---

## B. Buy after the e-bay design (Task 3)

| ✓ | Item | Spec | Qty |
|---|---|---|---|
| ☐ | **Aluminium hex standoffs M3, female–female, 5 mm across flats** | **Threaded all the way through** (the listing must say "through thread" / "full thread"; many F-F standoffs longer than ≈ 10 mm are tapped only at the ends and will not pass the rod). **Lengths in multiples of 5 mm.** After sub-layouts 1–3 (2026-11-26): **45 mm × 4, 40 mm × 2, 35 mm × 2, 10 mm × 2** (+ spares); final list confirmed at the end of the e-bay design. | 12 (+4) |
| ☐ | **Kevlar cord** for the Y-bridle (if not owned) | ≈ 30 cm, ≥ 100 kg rated. | 1 |
| ☐ | **M3 female eye (eye nut), stainless 304** | Ring Ø12.92 / Ø7, height 14.1, collar Ø7, thread 4 mm deep (owned by Lorenzo). On the two rod ends. | 2 | — |
| ☐ | **Shim washers M3** | 0.05 and 0.1 mm thick, outer Ø ≤ 7: set the eye angle. | 10 + 10 | "M3 shim washer 0.05 0.1" |
| ☐ | **PETG filament, unfilled** (if not owned) | Not PETG-CF; light colour preferred. Conductor plugs, disc, switch clip. | 1 | — |

Search terms: "M3 aluminum hex standoff female female 5mm through thread".

---

## Purchase notes (2026-11-30)
- **EasyMini:** no EU stock → LOC Precision (US); they cannot ship batteries.
- **LiPo (replaces the "unprotected" requirement of A1):** 502030, 3.7 V, 250 mAh, PH 2.0 (nominal 5 × 20 × 30 mm),
  2–3 pieces. A protected cell is fine **only if the protection board is removed** before use (it can cut power when
  a charge fires). Check polarity against the EasyMini `+` before plugging in. Drone cells (≈ 55–58 mm) do not fit.
- **Removing the board** (when we do the electronics, D Task 9): https://altusmetrum.org/Documents/FixBattery/ ·
  background https://gag.com/bdale/blog/posts/Batteries_and_Pyro_Circuits.html. One pole at a time, insulate at once,
  never bridge both tabs. Afterwards there is no over-discharge protection: unplug after use, keep above ≈ 3.3 V.
- **Pin strips:** turned, round, gold, 1 × 40, male (L10 variant) + female. Square-pin headers are wrong. Mating pin
  length and socket body height to be measured on arrival.
- **LiPo search:** the connector does not matter (wires are re-soldered when the board is removed; add JST PH 2.0
  pigtails, or use the EasyMini battery screw terminals). 402030 / 602030 are also fine.
- **Switch:** SS12D00**G3** (G3 = 3 mm lever). Seller drawing: 8.8 × 3.9, body 3.5 (side view 4.0), travel 2.0,
  pins 2.5 pitch, 0.3 A DC, ≤ 200 mΩ. CAD assumed radial body 4.6 + lever 3.3 → after measuring, move the switch
  clip on `altimeter_disc` ≈ 1 mm outward. It carries the firing pulse: check on the bench (Task 9).
- **Brass rod:** solid, round, Ø1.5; sold in 500 mm → 5 pieces (4 minimum). One set ≈ 4 × 210 (`seat_plug`) +
  4 × 60 (`conductor_plug`); do not cut before the dry fit.
- **PETG unfilled:** Lorenzo takes care of it.
- **Standoffs (B):** the quantities add up to 10 (not 12) + spares.
- **Terminal block:** KF350-3.5, 4 positions (not the 3.96 version), 10 pieces.

## Measured 2026-12-14
- **Turned strips, 4-pin:** body 10 × 2.5 × 3. Male: pin 5 mm on the mating side (cut to 3.5), tail 4. Female: flat top, body 3 + tail 4,
  holes ≥ 4 mm deep (a pin goes in to ≈ 0.5 mm short of the bottom); mated pair 15 mm tail to tail. Pin Ø ≈ 0.5 (estimate). Brass rod Ø1.5.
- **KF350-3.5, 4-way** (datasheet drawing `figures/terminal_block.png`, 3-way, ×4/3): 14.0 × 6.9 × 8.8, pitch 3.5, PCB pins 3.4 long
  (**keep them**: the wires from the socket are soldered to them, then potted in epoxy, no heat-shrink. Outer pins span
  11.3 mm, wider than the 10.76 wire pocket of the first `low_chute_ret` print → pocket 12.4 wide there, `low_chute_ret.md`).

## C. Already owned / reused
- E-matches (old stock, brand unknown) → **tested** before use: resistance of each with a multimeter, then 2–3
  bench firings from the EasyMini + LiPo (Task 9).
- M3 eye screws (piston ×2, `low_chute_ret`, upper anchor), kevlar cord, elastic cord, parachute Ø1 m.
- M2 screws and heat-set inserts (airframe joints).
- Multimeter.

## Key data used by the design
- **EasyMini:** board 38.1 × 20.3 mm; 4 mounting holes M3/4-40, 3.18 mm from each edge (rectangle
  31.75 × 13.97 mm); ≈ 6.5 g; terminals top 1 Main −, 2 Main +, 3 Batt +, 4 Batt −, bottom 1 Apogee −, 2 Apogee +,
  3 Switch out, 4 Switch in; battery 3.7–12 V; power-up beeps the battery voltage, then continuity (1 = apogee,
  2 = main, 3 = both, "brap" = none). Backup: "Redundant Apogee" mode — the main channel fires 2 s after apogee.
  Separate + and − screw per channel → **4 conductors** to the charges.
- **E-match (typical commercial):** ≈ 2 Ω, all-fire 0.6–0.75 A, nominal 1–1.25 A.
- **Turned pin + socket:** contact force sideways (4 fingers), ≈ 0.5–1 N to pull each pin out; no axial push.

## Sources
- EasyMini manual v1.9.22.2 https://altusmetrum.org/AltOS/doc/easymini.html ; product page
  https://altusmetrum.org/EasyMini/ ; outline https://altusmetrum.org/AltOS/doc/easymini-outline.pdf
- E-match: J-Tek sheet https://electricmatch.com/upload/JTEK_TECHNICAL_INFORMATION_SHEET_SPECIFICATIONS.PDF ;
  Cobra https://www.cobrafiringsystems.com/initiator_10ft
