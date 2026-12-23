"""Run a coupled electro-thermal and thermal-photon noise simulation for a 5-stage drive line."""

from cryo_coax import default_dilution_fridge_line, simulate_cryo_line


def main() -> None:
    segments = default_dilution_fridge_line()
    p_in_w = 1e-3  # 0 dBm continuous-wave drive at 300 K
    freq_hz = 5.0e9  # 5 GHz qubit drive frequency

    summaries = simulate_cryo_line(segments, p_rf_in_w=p_in_w, freq_hz=freq_hz, n_nodes=121)

    print(f"Cryogenic Coax Electro-Thermal & Noise Summary (P_in = {p_in_w*1e3:.1f} mW, f = {freq_hz/1e9:.1f} GHz)")
    print("-" * 118)
    print(
        f"{'Stage':<14} {'Mat':<6} {'T_cold':>8} {'Coax Load':>13} {'Atten RF':>13} "
        f"{'Total Load':>13} {'Net Load':>13} {'n_th':>11} {'T_eff':>10}"
    )
    print("-" * 118)
    for s in summaries:
        print(
            f"{s.stage_name:<14} {s.material_key:<6} {s.t_cold_k:>7.3f}K "
            f"{s.passive_plus_coax_rf_load_w*1e6:>10.2f} uW "
            f"{s.attenuator_rf_dissipated_w*1e6:>10.2f} uW "
            f"{s.total_cold_stage_load_w*1e6:>10.2f} uW "
            f"{s.net_stage_load_w*1e6:>10.2f} uW "
            f"{s.n_photons_after_stage:>11.3e} "
            f"{s.t_eff_noise_k*1e3:>8.2f} mK"
        )
    print("-" * 118)


if __name__ == "__main__":
    main()
