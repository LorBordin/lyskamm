"""Black-powder ejection charge sizing (ideal gas of the combustion products).

Method used in amateur rocketry (e.g. the "0.006 · D² · L grams for 15 psi" rule): the charge mass that fills a
volume V with gas at gauge pressure P is m = P·V / (R·T), with the combustion-gas constants for FFFFg black powder
R = 22.16 ft·lbf/(lbm·°R) and T = 3307 °R. Heat loss, leaks and incomplete burning make real pressures lower;
the result is a starting point that ground tests confirm.
"""

FT_LBF = 1.3558179483   # J
LBM = 0.45359237        # kg
RANKINE = 5.0 / 9.0     # K

R_BP = 22.16 * FT_LBF / (LBM * RANKINE)   # J/(kg·K), ≈ 119.2
T_BP = 3307.0 * RANKINE                    # K, ≈ 1837
RT_BP = R_BP * T_BP                        # J/kg, ≈ 2.19e5


def black_powder_mass(volume_m3: float, pressure_pa: float) -> float:
    """Charge mass (kg) that pressurises volume_m3 to pressure_pa (gauge)."""
    return pressure_pa * volume_m3 / RT_BP


def pressure_from_mass(mass_kg: float, volume_m3: float) -> float:
    """Gauge pressure (Pa) of mass_kg of black powder burnt in volume_m3 (upper bound: no losses)."""
    return mass_kg * RT_BP / volume_m3
