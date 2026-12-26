"""Plate temperatures and qubit noise as more drive lines are installed in one fridge.

Cooling curves use the base temperatures and rated cooling powers of a Bluefors XLD400 from
Table 1 of Krinner et al., EPJ Quantum Technol. 6, 2 (2019). The curve between those two points
is a model: p = 1 for the pulse-tube stages (close to linear in that paper), p = 2 for the mixing
chamber (T^2 law), and p = 2 assumed for the Still and cold plate.
"""

import warnings
from dataclasses import replace

from cryo_coax import PlateCooling, default_dilution_fridge_line, simulate_cryo_line

XLD400 = [
    PlateCooling(t_base_k=35.0, t_ref_k=45.0, cooling_power_at_ref_w=30.0, exponent=1.0),
    PlateCooling(t_base_k=2.85, t_ref_k=4.2, cooling_power_at_ref_w=1.5, exponent=1.0),
    PlateCooling(t_base_k=0.882, t_ref_k=1.2, cooling_power_at_ref_w=40e-3, exponent=2.0),
    PlateCooling(t_base_k=0.082, t_ref_k=0.140, cooling_power_at_ref_w=200e-6, exponent=2.0),
    PlateCooling(t_base_k=0.006, t_ref_k=0.020, cooling_power_at_ref_w=19e-6, exponent=2.0),
]


def main() -> None:
    line = [
        replace(seg, cold_plate_cooling=cooling)
        for seg, cooling in zip(default_dilution_fridge_line(), XLD400)
    ]
    p_in_w = 1e-3  # 0 dBm continuous drive on every line: a deliberately heavy load

    print(f"Plate temperatures vs. number of lines (P_in = {p_in_w*1e3:.1f} mW per line, 5 GHz)")
    print(f"{'Lines':>6} {'50K [K]':>9} {'4K [K]':>8} {'Still [K]':>10} {'CP [mK]':>9} {'MXC [mK]':>9} {'n_th':>11}")
    for n_lines in (1, 10, 50, 100, 200):
        with warnings.catch_warnings():
            # The mixing chamber sits just below the 10 mK end of the NbTi conductivity data.
            warnings.filterwarnings("ignore", message=".*conductivity data.*")
            out = simulate_cryo_line(line, p_rf_in_w=p_in_w, n_lines=n_lines)
        t = [s.t_plate_k for s in out]
        print(
            f"{n_lines:>6} {t[0]:>9.2f} {t[1]:>8.3f} {t[2]:>10.3f} {t[3]*1e3:>9.1f} {t[4]*1e3:>9.2f} "
            f"{out[-1].n_photons_after_stage:>11.3e}"
        )


if __name__ == "__main__":
    main()
