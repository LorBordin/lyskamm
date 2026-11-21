# Margin table and motor envelope (S pass 1, Task 9)

Generated from `scripts/structural` (`lyskamm_s/envelope.py`, `recovery.py`; sweep data `data/envelope_sweep.json`), 2026-11-21.
All margins: MS = allowable / (SF × load) − 1, SF 1.5 (1.0 for assembly preloads). Washers under the eye nut (Ø9) and the bar-screw heads (Ø7) are the baseline (Lorenzo, 2026-11-21).

## Lowest margins (all checks)

| MS | Item | Mode | Load case | Driver |
|---|---|---|---|---|
| -0.69 | J5 fuselage/lower_closure_v2 | outer wall bearing | LC5 | — |
| -0.62 | J8 low_chute_ret/mid_fuselage | outer wall bearing | LC5 | — |
| -0.48 | J9 mid_fuselage/upper_retainer | outer wall bearing | LC5 | — |
| -0.46 | upper eye screw (lower_closure_v2) | M3 insert pull-out (glue not counted) | LC5 | — |
| -0.45 | J10 upper_retainer/lower_fuselage_v1 | outer wall bearing | LC5 | — |
| -0.31 | J5 fuselage/lower_closure_v2 | outer wall tear-out | LC5 | — |
| -0.27 | J4 mid_closure/fuselage | outer wall bearing | LC5 | — |
| -0.23 | J3 fuselage/mid_closure | outer wall bearing | LC5 | — |
| -0.15 | J8 low_chute_ret/mid_fuselage | outer wall tear-out | LC5 | — |
| -0.11 | J8 low_chute_ret/mid_fuselage | insert tear-out | LC5 | — |
| -0.10 | lower eye screw (low_chute_ret) | nut punching through the plate | LC5 | — |
| -0.00 | J2 upper_closure/fuselage | outer wall bearing | LC5 | — |
| 0.05 | J1 nose_cone/upper_closure | outer wall bearing | LC5 | — |
| 0.08 | G10 aft motor retainer | 2 × M2 holding the burnt motor case | LC5 | — |
| 0.16 | J9 mid_fuselage/upper_retainer | outer wall tear-out | LC5 | — |
| 0.17 | J9 mid_fuselage/upper_retainer | insert tear-out | LC5 | — |
| 0.20 | J5 fuselage/lower_closure_v2 | insert tear-out | LC5 | — |
| 0.22 | e-bay M3 screw heads | head + washer bearing on the printed closure (limits the preload) | assembly | — |
| 0.22 | lower eye screw (low_chute_ret) | nut washer bearing on the printed plate | LC5 | — |
| 0.23 | J10 upper_retainer/lower_fuselage_v1 | outer wall tear-out | LC5 | — |

Driver: a = acceleration (LC1 boost, LC3 rail), q = dynamic pressure (LC2), v = speed (flutter), — = not set by the motor (recovery, assembly).

## Lowest margins, flight loads only (LC1–LC3, flutter)

| MS | Item | Mode | Load case | Driver |
|---|---|---|---|---|
| 0.62 | upper_fins | flutter speed vs max speed | LC2 | v |
| 0.79 | lower_fins | flutter speed vs max speed | LC2 | v |
| 0.85 | J5 fuselage/lower_closure_v2 | outer wall bearing | LC2 | q |
| 0.98 | J4 mid_closure/fuselage | outer wall bearing | LC2 | q |
| 1.09 | J3 fuselage/mid_closure | outer wall bearing | LC2 | q |
| 1.28 | e-bay aluminium bars | tension: preload + bending (bars carry all bending in their plane) | LC2 | q |
| 1.35 | J9 mid_fuselage/upper_retainer | outer wall bearing | LC2 | q |
| 1.45 | J10 upper_retainer/lower_fuselage_v1 | outer wall bearing | LC2 | q |
| 1.55 | J8 low_chute_ret/mid_fuselage | outer wall bearing | LC2 | q |
| 2.03 | J7 parachute_fuselage_seat_v2/low_chute_ret | outer wall bearing | LC2 | q |
| 2.54 | J6 lower_closure_v2/parachute_fuselage_seat_v2 | separation by tension (friction of the fit) | LC2 | q |
| 3.14 | J5 fuselage/lower_closure_v2 | outer wall tear-out | LC2 | q |

## Recovery: maximum opening speed per item (LC5)

Design case stays **30 m/s** (Lorenzo, 2026-11-21): the items below 30 m/s have a negative margin there. F = ½ρv²·Cd·S·Ck ∝ v², so each item holds (MS = 0, SF 1.5) up to v_lim = 30·√(allowable / (1.5 load)).

| v_lim (m/s) | Item | Weakest mode |
|---|---|---|
| 16.6 | J5 fuselage/lower_closure_v2 | outer wall bearing |
| 18.5 | J8 low_chute_ret/mid_fuselage | outer wall bearing |
| 21.6 | J9 mid_fuselage/upper_retainer | outer wall bearing |
| 22.0 | upper eye screw (lower_closure_v2) | M3 insert pull-out (glue not counted) |
| 22.2 | J10 upper_retainer/lower_fuselage_v1 | outer wall bearing |
| 25.7 | J4 mid_closure/fuselage | outer wall bearing |
| 26.4 | J3 fuselage/mid_closure | outer wall bearing |
| 28.4 | lower eye screw (low_chute_ret) | nut punching through the plate |
| 30.0 | J2 upper_closure/fuselage | outer wall bearing |
| 30.7 | J1 nose_cone/upper_closure | outer wall bearing |
| 31.1 | G10 aft motor retainer | 2 × M2 holding the burnt motor case |
| 35.3 | e-bay bars as tension path (lower bay) | M3 head + Ø7 washer pulling through the closure |
| 43.7 | J11 lower_fuselage_v1/rear_transition | outer wall bearing |
| 46.8 | eye screws (M3) | thread tension |
| 216.0 | J7 parachute_fuselage_seat_v2/low_chute_ret | contact bearing (compression) |

For reference (`docs/analysis/flight_loads.md`): ≈ 10 m/s at 1 s after apogee, ≈ 18–20 m/s at 2 s, ≈ 23–29 m/s at 3 s.

## Motor envelope

Every motor-driven load scaled by k (constant parts such as the bar preload kept); the largest k per driver with all MS ≥ 0:

| Driver | k | Set by | G154 design value | Largest allowed |
|---|---|---|---|---|
| a (boost, rail) | 5.86 | J10 upper_retainer/lower_fuselage_v1, outer wall bearing (LC3) | 18.9 g, peak thrust 206 N | 111 g, ≈ 1208 N |
| q (max q + gust) | 1.85 | J5 fuselage/lower_closure_v2, outer wall bearing (LC2) | 10.7 kPa | 19.7 kPa |
| v (flutter) | 2.64 on q (= 1.62 on v) | upper_fins | 132.5 m/s | 215 m/s |

The acceleration limit is far away (the peak thrust is not a structural issue up to several hundred N); **q is the binding limit** (≈ 180 m/s near the ground), before flutter.

### Sim.java sweep (G154 curve shape scaled with `scripts/motor_data/scale_curve.py`; +200 g, 50 g nose ballast, 2 m rail)

Propellant mass scaled with the impulse (same Isp), case 157 g, same 155 mm length (a bigger grain would need a longer case: geometry not checked).

| Impulse (Ns) | Average (N) | a_max (g) | q_max (kPa) | v_max (m/s) | Mach | Stability @rail (cal) | Apogee (m) | Structure |
|---|---|---|---|---|---|---|---|---|
| 154 | 100 | 11.8 | 9.6 | 126 | 0.37 | 0.95 | 616 | OK |
| 154 | 154 | 18.9 | 10.7 | 132 | 0.39 | 1.02 | 626 | OK |
| 154 | 200 | 24.9 | 11.2 | 136 | 0.40 | 1.10 | 630 | OK |
| 154 | 250 | 31.5 | 11.6 | 138 | 0.41 | 1.14 | 633 | OK |
| 154 | 300 | 38.1 | 11.8 | 139 | 0.41 | 1.19 | 635 | OK |
| 175 | 100 | 11.6 | 11.8 | 139 | 0.41 | 0.82 | 719 | OK |
| 175 | 154 | 18.6 | 13.3 | 148 | 0.43 | 0.99 | 729 | OK |
| 175 | 200 | 24.6 | 14.0 | 152 | 0.45 | 1.02 | 732 | OK |
| 175 | 250 | 31.2 | 14.5 | 154 | 0.45 | 1.04 | 734 | OK |
| 175 | 300 | 37.7 | 14.8 | 156 | 0.46 | 1.10 | 735 | OK |
| 200 | 100 | 11.3 | 14.5 | 155 | 0.46 | 0.80 | 837 | OK |
| 200 | 154 | 18.3 | 16.5 | 165 | 0.49 | 0.88 | 844 | OK |
| 200 | 200 | 24.2 | 17.5 | 170 | 0.50 | 0.94 | 846 | OK |
| 200 | 250 | 30.7 | 18.2 | 173 | 0.51 | 0.95 | 846 | OK |
| 200 | 300 | 37.3 | 18.7 | 175 | 0.52 | 0.97 | 847 | OK |
| 225 | 100 | 11.1 | 17.2 | 169 | 0.50 | 0.70 | 948 | OK |
| 225 | 154 | 17.9 | 19.9 | 181 | 0.53 | 0.78 | 950 | over q |
| 225 | 200 | 23.8 | 21.2 | 187 | 0.55 | 0.83 | 950 | over q |
| 225 | 250 | 30.3 | 22.1 | 191 | 0.56 | 0.91 | 950 | over q |
| 225 | 300 | 36.7 | 22.8 | 194 | 0.57 | 0.90 | 950 | over q |
| 250 | 100 | 10.9 | 19.9 | 182 | 0.54 | 0.60 | 1051 | over q |
| 250 | 154 | 17.6 | 23.2 | 196 | 0.58 | 0.76 | 1049 | over q |
| 250 | 200 | 23.4 | 24.9 | 203 | 0.60 | 0.79 | 1047 | over q |
| 250 | 250 | 29.8 | 26.1 | 208 | 0.61 | 0.79 | 1045 | over q |
| 250 | 300 | 36.2 | 27.0 | 211 | 0.62 | 0.81 | 1043 | over q |
| 275 | 100 | 10.6 | 22.5 | 194 | 0.57 | 0.54 | 1148 | over q |
| 275 | 154 | 17.3 | 26.6 | 210 | 0.62 | 0.63 | 1140 | over q |
| 275 | 200 | 23.0 | 28.7 | 218 | 0.64 | 0.64 | 1135 | over q |
| 275 | 250 | 29.3 | 30.2 | 223 | 0.66 | 0.74 | 1131 | over q |
| 275 | 300 | 35.7 | 31.4 | 227 | 0.67 | 0.72 | 1128 | over q |
| 300 | 100 | 10.4 | 25.0 | 205 | 0.60 | 0.44 | 1240 | over q |
| 300 | 154 | 16.9 | 29.8 | 223 | 0.66 | 0.53 | 1224 | over q |
| 300 | 200 | 22.6 | 32.4 | 232 | 0.68 | 0.62 | 1216 | over q |
| 300 | 250 | 28.9 | 34.3 | 238 | 0.70 | 0.60 | 1209 | over q |
| 300 | 300 | 35.1 | 35.7 | 243 | 0.71 | 0.69 | 1204 | over q |

**Reading:** the structure accepts up to **≈ 205–220 Ns** total impulse (≈ 220 at 154 N average, ≈ 205 at 300 N), with any average thrust in 100–300 N. The G154 (154 Ns) uses ≈ 54 % of the q limit: **no grain redesign is needed for structural reasons.** Stability falls below 1 cal above ≈ 175 Ns with 50 g of ballast (more propellant aft) — that, not the structure, limits a bigger motor (more ballast or a longer nose).

**Not inside the envelope:** recovery (opening speed, table above) and the assembly preload; both are independent of the motor.
