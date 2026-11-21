# Flight loads — stage 0 (F35, G115, projected G154)

Date: 2026-11-20. Model: `lyskamm.ork` (weighed masses, 860 mm, deploy at apogee). Script:
`scripts/openrocket/Sim.java` (extended in this session: second output line with flight loads, list of extra masses,
nose ballast). 2 m rail, default launch conditions (no wind), plugged motor (altimeter deployment).

```
java -Djava.awt.headless=true -cp ~/OpenRocket/jar/OpenRocket-24.12.jar scripts/openrocket/Sim.java \
     lyskamm.ork scripts/motor_data/EXP_G154.eng 2.0 0 plugged 0,200,250 50
```
(Use the **system** Java (≥ 17). OpenRocket's bundled JRE has no compiler and can't run a `.java` source file.)

## Motors

| Motor | File | Total impulse | Avg / peak thrust | Burn | Mass (prop / total) |
|---|---|---|---|---|---|
| TSP F35 (Ø29) | `TSP_F35.eng` | 67.5 Ns | 31 / 55 N | 2.2 s | 90 / 118 g |
| EXP G115 (Ø35), as tested | `EXP_G115.eng` | 109.5 Ns | 114 / 153 N | 0.96 s | 127 / 284 g |
| **EXP G154 (Ø35), projected** | `EXP_G154.eng` (new) | **154 Ns** | **154 / 206 N** | 1.0 s | 134 / 291 g |

The G154 curve is the measured G115 curve shape scaled to Lorenzo's propellant simulation for a better propellant
(154 Ns, 154 N average): time ×1.044, thrust ×1.348. Propellant 134 g (Lorenzo: upper bound, probably not reached),
casing as the G115 (157 g) → 291 g. The real curve shape and masses come from the static test of the new motor.

## Results — configurations that can be flown (≥ 1 cal)

"Extra" = the planned +200 g (electronics, deployment…) lumped in the lower e-bay; "ballast" = mass in the nose cone.

| Motor | Extra / ballast (g) | Lift-off (g) | Stab. at rail exit (cal) | Rail exit (m/s) | Peak accel. | v max (m/s) | Mach | q max (kPa) | Max drag (N) | Apogee (m) |
|---|---|---|---|---|---|---|---|---|---|---|
| F35 | 200 / 0 | 894 | 1.26 | 13.2 | 5.3 g | 56 | 0.17 | 1.9 | 2.4 | 205 |
| F35 + 25 g adapter | 200 / 0 | 919 | 1.11 | 12.8 | 5.2 g | 54 | 0.16 | 1.8 | 2.2 | 194 |
| G115 | 200 / 50 | 1110 | 1.02 | 19.8 | 13.9 g | 93 | 0.28 | 5.3 | 6.7 | 382 |
| G115 | 200 / 100 | 1160 | 1.39 | 20.0 | 13.2 g | 89 | 0.26 | 4.8 | 6.0 | 358 |
| **G154** | **200 / 50** | **1117** | **1.03** | **22.2** | **18.9 g** | **133** | **0.39** | **10.7** | **13.9** | **627** |
| G154 | 200 / 100 | 1167 | 1.37 | 22.8 | 18.0 g | 126 | 0.37 | 9.7 | 12.6 | 598 |
| G154 | 200 / 150 | 1217 | 1.61 | 21.8 | 17.2 g | 121 | 0.36 | 8.9 | 11.5 | 569 |

Peak acceleration is at ≈ 0.2 s (F35) and ≈ 0.6 s (G); max q at burnout (≈ 1 s for G, ≈ 2.1 s for F35, at
45–70 m altitude). Speed at deployment (apogee) is 1–6 m/s in every run; descent 5–5.7 m/s.

### Without ballast the G motors are not stable

| Motor | Extra / ballast (g) | Stab. (cal) | CG / CP (mm from tip) |
|---|---|---|---|
| G115 | 200 / 0 | **0.71 ⚠** | 535 / 577 |
| G154 | 200 / 0 | **0.73 ⚠** | 538 / 581 |
| G154 | 0 / 0 | **−0.40 ✗** | 603 / 579 |

The 284 g G motor moves the CG ≈ 40 mm aft compared with the F35. With the planned +200 g, **≈ 50 g of nose ballast
gives ≈ 1.0–1.1 cal and ≈ 100 g gives ≈ 1.35–1.4 cal.** Every 50 g in the nose ≈ +0.35 cal.

### Envelope (unflyable light configurations, for reference only)
Without extra mass or ballast the G154 would reach 24.7 g, 172 m/s, Mach 0.51, q 18.0 kPa — but at −0.35 cal it
cannot fly. These numbers are an upper bound, not a design case.

## Parachute opening load (estimate, no simulation)

F ≈ Ck · ½ρv² · Cd · A with Ø1 m canopy (A = 0.782 m², Cd 0.8), opening factor Ck ≈ 1.8 (upper value for
small canopies). A conservative upper bound for a light rocket: the real peak is limited by the canopy's inflation
time and by the shock cord's elasticity.

| Speed at deployment | Case | Steady drag | Opening peak (Ck 1.8) |
|---|---|---|---|
| 5 m/s | nominal (apogee) | 9 N | ≈ 17 N |
| 10 m/s | apogee detected ≈ 1 s late | 38 N | ≈ 70 N |
| 20 m/s | ≈ 2 s late | 150 N | ≈ 270 N |
| 30 m/s | ≈ 3 s late / backup | 340 N | ≈ 610 N |
| 50 m/s | deployment near max speed (fault) | 940 N | ≈ 1.7 kN |

**Late deployment, simulated** (`Sim.java … plugged 200 <ballast> 0,0.5,1,2,3,5,8`, last argument = chute delay
after apogee, OpenRocket default wind; 2026-11-21):

| Delay after apogee | G154 +200 g / 50 g: height below apogee, speed | F35 +200 g: height below apogee, speed |
|---|---|---|
| 0 s | 0 m, 1.7 m/s (horizontal only) | 0 m, 5.1 m/s |
| 0.5 s | 1 m, 5 m/s | 1 m, 7 m/s |
| 1 s | 5 m, 9.5 m/s | 4.5 m, 10 m/s |
| 2 s | 19 m, 18 m/s | 19 m, 20 m/s |
| 3 s | 39 m, 23 m/s | 43 m, 29 m/s |
| 5 s | 85 m, 28 m/s | 117 m, 45 m/s |

Free fall from rest gives v = √(2 g h): 30 m/s ≈ 46 m below apogee, ≈ 3 s. (After apogee OpenRocket lets the
G154 configuration fall partly sideways, which slows it to ≈ 28 m/s; a nose-down fall keeps accelerating, as the
F35 run shows. The design case uses the plain v² law.) With an altimeter the realistic opening speed is
≈ 10–13 m/s (detection ≈ 0.5–1 s + ejection and inflation); stronger wind adds horizontal speed at apogee
(weathercocking).

At apogee the load is small. The structure (shock-cord anchor, screw eye, piston, chute retainers) should be sized
for a **late deployment**: which speed to assume is a D-project decision (altimeter logic, backup). Ejection
pressure is S pass 2.

## Takeaways for the next stages

1. **Design load for project S:** G154 in a flyable configuration ≈ **19 g axial, q ≈ 11 kPa, v ≈ 135 m/s,
   Mach 0.4, peak thrust 206 N**, with a **1.5× safety factor** (Lorenzo, 2026-11-20). If the airframe turns out
   tight, Lorenzo prefers to **redesign the propellant grain** for less thrust/impulse rather than change the
   airframe radically. (G115 as tested: 14 g / 5.3 kPa / 153 N.)
2. Compared with the F35, the G154 gives ×3.6 the acceleration, ×5.7 the dynamic pressure and ×2.4 the speed.
   **Fin flutter** (PETG-CF, ≈ 135 m/s) and **lateral loads** from angle of attack/gusts at max q are the cases to
   check, not only axial compression.
3. **Stability:** the G motors need nose ballast (≈ 50–100 g on top of the planned +200 g). This adds to
   the acceleration load on the nose/e-bay joints (in the table above).
4. **Rail exit:** F35 12.8–13.2 m/s on 2 m (low side, OK); G motors 20–23 m/s.
5. Apogee: F35 ≈ 200 m, G115 ≈ 360–380 m, G154 ≈ 600–630 m — check the launch site's altitude limit.
