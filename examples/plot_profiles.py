"""Generate a 4-panel physics dashboard exploring nonlinear cryostat coax behavior.

Produces ``docs/cryo_line_analysis.png``:
  (a) Nonlinear k(T) temperature profile vs. naive linear constant-k & RF self-heating hotspot.
  (b) Attenuator-placement Pareto trade-off (60 dB total) for a 100-line dilution refrigerator.
  (c) Cryogenic thermal conductivity k(T) across normal metals and superconducting NbTi.
  (d) Quantum-noise leakage floor vs. frequency (1-15 GHz) compared to 10 mK equilibrium.

Run directly from PyCharm (right-click -> Run 'plot_profiles') or:
    python examples/plot_profiles.py
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from cryo_coax import (
    CoaxGeometry,
    StageSegment,
    bose_einstein_occupation,
    get_material,
    simulate_cryo_line,
    solve_1d_thermal_pde,
)
from cryo_coax.rf_noise import atten_db_per_m_to_neper_per_m


def _build_line(atten_4k: float, atten_still: float, atten_cp: float, atten_mxc: float) -> list[StageSegment]:
    """Create a 5-stage UT-085 line with configurable attenuation (4K / Still / CP / MXC)."""
    return [
        StageSegment("50K Stage",    300.0, 50.0, 0.25, "SS304", 0.0),
        StageSegment("4K Stage",      50.0,  4.0, 0.25, "SS304", atten_4k),
        StageSegment("Still (0.8K)",   4.0,  0.8, 0.20, "SS304", atten_still),
        StageSegment("CP (0.1K)",      0.8,  0.1, 0.15, "SS304", atten_cp),
        StageSegment("MXC (10mK)",     0.1, 0.01, 0.15, "NbTi",  atten_mxc),
    ]


def _pareto_mask(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return boolean mask of Pareto-optimal points minimizing both x and y."""
    is_optimal = np.ones(len(x), dtype=bool)
    for i in range(len(x)):
        if np.any((x <= x[i]) & (y <= y[i]) & ((x < x[i]) | (y < y[i]))):
            is_optimal[i] = False
    return is_optimal


def make_dashboard(output_path: Path, show: bool = True) -> None:
    """Compute simulations and save the 2x2 diagnostic figure."""
    plt.rcParams.update({
        "font.size": 5.,
        "axes.titlesize": 6.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 6.5,
        "legend.fontsize": 5.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
    })

    fig, axes = plt.subplots(2, 2, figsize=(13., 9.), dpi=150)
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # Panel (a): Nonlinear k(T) profile & RF self-heating hotspot (50K -> 4K)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    geom = CoaxGeometry()
    ss304 = get_material("SS304")
    length_m = 0.25
    t_hot, t_cold = 50.0, 4.0
    alpha_ss = atten_db_per_m_to_neper_per_m(ss304.rf_atten_db_per_m_5ghz)

    res_passive = solve_1d_thermal_pde(
        length_m, geom.metal_area_m2, t_hot, t_cold,
        ss304.thermal_conductivity, ss304.dk_dt, None, n_nodes=201,
    )
    k_avg = ss304.thermal_conductivity(0.5 * (t_hot + t_cold))
    res_linear = solve_1d_thermal_pde(
        length_m, geom.metal_area_m2, t_hot, t_cold,
        lambda t: np.full_like(t, k_avg, dtype=float),
        lambda t: np.zeros_like(t, dtype=float),
        None, n_nodes=201,
    )
    res_10dbm = solve_1d_thermal_pde(
        length_m, geom.metal_area_m2, t_hot, t_cold,
        ss304.thermal_conductivity, ss304.dk_dt,
        lambda x: 2.0 * alpha_ss * 10e-3 * np.exp(-2.0 * alpha_ss * x),
        n_nodes=201,
    )
    res_17dbm = solve_1d_thermal_pde(
        length_m, geom.metal_area_m2, t_hot, t_cold,
        ss304.thermal_conductivity, ss304.dk_dt,
        lambda x: 2.0 * alpha_ss * 50e-3 * np.exp(-2.0 * alpha_ss * x),
        n_nodes=201,
    )

    x_cm = res_passive.x_m * 100.0
    ax.plot(x_cm, res_linear.temp_k, ":", color="#6c757d", lw=1.9,
            label=f"Linear const-k(27 K)  (Q = {res_linear.q_cold_out_w*1e3:.2f} mW)")
    ax.plot(x_cm, res_passive.temp_k, "-", color="#1b365d", lw=2.3,
            label=f"Nonlinear k(T), 0 RF  (Q = {res_passive.q_cold_out_w*1e3:.2f} mW)")
    ax.plot(x_cm, res_10dbm.temp_k, "-", color="#d97706", lw=2.0,
            label=f"+10 dBm (10 mW) RF   (Q = {res_10dbm.q_cold_out_w*1e3:.2f} mW)")
    ax.plot(x_cm, res_17dbm.temp_k, "-", color="#c1121f", lw=2.2,
            label=f"+17 dBm (50 mW) RF   (Q = {res_17dbm.q_cold_out_w*1e3:.2f} mW)")

    mid_idx = len(x_cm) // 2
    ax.annotate(
        f"+{res_passive.temp_k[mid_idx] - res_linear.temp_k[mid_idx]:.1f} K vs. linear",
        xy=(x_cm[mid_idx], res_passive.temp_k[mid_idx]),
        xytext=(14.0, 10.5),
        fontsize=5.0, color="#1b365d", ha="center",
        arrowprops=dict(arrowstyle="->", color="#1b365d", lw=1.0),
    )
    peak_idx = int(np.argmax(res_17dbm.temp_k))
    ax.annotate(
        f"Hotspot: {res_17dbm.temp_k[peak_idx]:.1f} K\n(+{res_17dbm.temp_k[peak_idx] - t_hot:.1f} K above 50 K plate)",
        xy=(x_cm[peak_idx], res_17dbm.temp_k[peak_idx]),
        xytext=(15.4, 87.5),
        fontsize=5., color="#c1121f", ha="left",
        arrowprops=dict(arrowstyle="->", color="#c1121f", lw=1.0),
    )

    ax.set_title("(a) 4 K Stage (50 K → 4 K, SS304): Nonlinear T(x) & RF Self-Heating")
    ax.set_xlabel("Position along UT-085 coax, x [cm]")
    ax.set_ylabel("Temperature, T(x) [K]")
    ax.set_xlim(0.0, 25.0)
    ax.set_ylim(0.0, 102.0)
    ax.grid(True)
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel (b): Same 60 dB Total Attenuation, Vastly Different Outcomes
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    n_lines = 100
    # (label, (4K, Still, CP, MXC), (dx_pt, dy_pt), ha)
    configs = [
        ("20/0/20/20",  (20,  0, 20, 20), (  9,   1), "left"),
        ("10/10/20/20", (10, 10, 20, 20), ( -9,  -8), "right"),
        ("20/10/10/20", (20, 10, 10, 20), (  9,   0), "left"),
        ("30/0/10/20",  (30,  0, 10, 20), (  9,  -1), "left"),
        ("20/20/0/20",  (20, 20,  0, 20), (  9,   1), "left"),
        ("10/0/20/30",  (10,  0, 20, 30), ( -9,  -2), "right"),
        ("20/0/10/30",  (20,  0, 10, 30), ( -9,   2), "right"),
        ("20/0/30/10",  (20,  0, 30, 10), (  0, -17), "center"),
        ("20/10/20/10", (20, 10, 20, 10), (  9,   1), "left"),
        ("30/0/20/10",  (30,  0, 20, 10), (  9,   1), "left"),
        ("40/0/10/10",  (40,  0, 10, 10), (  9,  -1), "left"),
    ]

    mxc_loads_uw, n_ths, still_loads_mw = [], [], []
    for _, (a4, a_st, a_cp, a_mxc), _, _ in configs:
        out = simulate_cryo_line(_build_line(a4, a_st, a_cp, a_mxc), p_rf_in_w=1e-3, freq_hz=5.0e9, n_nodes=81)
        mxc_loads_uw.append(out[-1].total_cold_stage_load_w * 1e6 * n_lines)
        still_loads_mw.append(out[2].net_stage_load_w * 1e3 * n_lines)
        n_ths.append(out[-1].n_photons_after_stage)

    mxc_arr = np.array(mxc_loads_uw)
    nth_arr = np.array(n_ths)
    still_arr = np.array(still_loads_mw)
    pareto = _pareto_mask(mxc_arr, nth_arr)

    p_order = np.argsort(mxc_arr[pareto])
    ax.plot(mxc_arr[pareto][p_order], nth_arr[pareto][p_order], "--", color="#0f766e", lw=1.6, zorder=2,
            label="Pareto frontier (MXC load vs. $n_{\\mathrm{th}}$)")

    sc = ax.scatter(
        mxc_arr, nth_arr,
        c=still_arr, cmap="viridis",
        s=88, edgecolors="black", linewidth=0.8, zorder=4,
    )
    cbar = fig.colorbar(sc, ax=ax, pad=0.02, aspect=26)
    cbar.set_label("Still (0.8 K) net load, 100 lines [mW]", fontsize=5.)

    for i, (name, _, (dx, dy), ha) in enumerate(configs):
        weight = "bold" if name in {"20/0/20/20", "10/10/20/20"} else "normal"
        ax.annotate(
            name,
            xy=(mxc_arr[i], nth_arr[i]),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=5., fontweight=weight, color="#1f2937",
            ha=ha, va="center",
        )

    ax.axhline(1e-2, color="#c1121f", ls=":", lw=1.3, zorder=1)
    ax.text(56.0, 1.18e-2, "$n_{\\mathrm{th}} = 10^{-2}$ guide", fontsize=5., color="#c1121f", ha="right")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.09, 65.0)
    ax.set_ylim(2e-4, 4e-1)
    ax.set_title("(b) 60 dB Attenuator Placement (4K/Still/CP/MXC), 100 Lines, 0 dBm @ 5 GHz")
    ax.set_xlabel("Total MXC (10 mK) heat load, 100 lines [µW]")
    ax.set_ylabel("Qubit thermal photon number, $n_{\\mathrm{th}}$")
    ax.grid(True, which="major")
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel (c): Cryogenic Thermal Conductivity k(T) & Superconducting Gap
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    temps = np.geomspace(0.01, 300.0, 400)
    palette = {
        "BeCu":  ("#d97706", "-."),
        "CuNi":  ("#2a9d8f", "--"),
        "SS304": ("#1b365d", "-"),
        "NbTi":  ("#c1121f", "-"),
    }
    for key, (color, ls) in palette.items():
        mat = get_material(key)
        lbl = f"{key} ({mat.rf_atten_db_per_m_5ghz:.2f} dB/m)"
        ax.plot(temps, mat.thermal_conductivity(temps), color=color, ls=ls, lw=2.2, label=lbl)

    stage_ts = [(0.01, "10 mK"), (0.1, "CP"), (0.8, "Still"), (4.0, "4 K"), (50.0, "50 K")]
    for st_t, st_lbl in stage_ts:
        ax.axvline(st_t, color="#9ca3af", ls=":", lw=0.9, zorder=0)
        ax.text(st_t * 1.08, 185.0, st_lbl, fontsize=5., color="#4b5563", va="top")

    nbti = get_material("NbTi")
    ax.scatter([nbti.tc_k], [nbti.thermal_conductivity(nbti.tc_k)], color="#c1121f", s=38, zorder=5)
    ax.annotate(
        "NbTi $T_c = 9.2$ K\n(steep drop below ~1 K\nisolates MXC passively)",
        xy=(nbti.tc_k, nbti.thermal_conductivity(nbti.tc_k)),
        xytext=(0.95, 1.2e-5),
        fontsize=5., color="#c1121f", ha="left",
        arrowprops=dict(arrowstyle="->", color="#c1121f", lw=1.0),
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.01, 300.0)
    ax.set_ylim(1e-6, 260.0)
    ax.set_title("(c) Library Thermal Conductivity $k(T)$ (Log-Log PCHIP Curves)")
    ax.set_xlabel("Temperature, T [K]")
    ax.set_ylabel("Thermal conductivity, $k(T)$ [W/(m·K)]")
    ax.grid(True, which="major")
    ax.legend(loc="lower right", title="Material (5 GHz loss)", title_fontsize=5.0,
              frameon=True, facecolor="white", framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel (d): Frequency Landscape & Upstream Thermal-Leakage Floor
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    freqs_ghz = np.geomspace(1.0, 15.0, 60)

    curves = [
        ("40 dB  (20 / 0 / 0 / 20)",   (20,  0,  0, 20), "#d97706", "--"),
        ("60 dB  (20 / 0 / 20 / 20)",  (20,  0, 20, 20), "#1b365d", "-"),
        ("60 dB  (10 / 10 / 20 / 20)", (10, 10, 20, 20), "#0f766e", "-."),
        ("70 dB  (20 / 0 / 20 / 30)",  (20,  0, 20, 30), "#7c3aed", "-"),
    ]
    n_60db = None
    for lbl, attens, color, ls in curves:
        line = _build_line(*attens)
        n_vals = [
            simulate_cryo_line(line, freq_hz=float(fg * 1e9), drive_freq_hz=5.0e9, n_nodes=51)[-1].n_photons_after_stage
            for fg in freqs_ghz
        ]
        ax.plot(freqs_ghz, n_vals, color=color, ls=ls, lw=2.2, label=lbl)
        if attens == (20, 0, 20, 20):
            n_60db = n_vals

    n_eq_10mk = [bose_einstein_occupation(fg * 1e9, 0.01) for fg in freqs_ghz]
    ax.plot(freqs_ghz, n_eq_10mk, color="#374151", ls=":", lw=1.8, label="Ideal 10 mK equilibrium")

    ax.axhline(1e-2, color="#c1121f", ls=":", lw=1.2)
    ax.text(14.7, 1.3e-2, "$n_{\\mathrm{th}} = 10^{-2}$", fontsize=5., color="#c1121f", ha="right")

    ax.axvspan(4.0, 6.0, color="#3b82f6", alpha=0.09, zorder=0)
    ax.text(5.0, 2.0, "Typical transmon\nband (4–6 GHz)", ha="center", va="top",
            fontsize=5., color="#1d4ed8")

    ax.annotate(
        "Photons from 4 K and above\nset the leakage floor",
        xy=(10.2, float(np.interp(10.2, freqs_ghz, n_60db))), xytext=(9.4, 3.2e-5),
        fontsize=5., color="#1b365d", ha="center",
        arrowprops=dict(arrowstyle="->", color="#1b365d", lw=0.9),
    )

    ax.set_yscale("log")
    ax.set_xlim(1.0, 15.0)
    ax.set_ylim(1e-5, 3.2)
    ax.set_title("(d) Effective Photon Occupation $n_{\\mathrm{th}}(f)$ vs. Ideal 10 mK Limit")
    ax.set_xlabel("Microwave frequency, $f$ [GHz]")
    ax.set_ylabel("Thermal photon occupation, $n_{\\mathrm{th}}$")
    ax.grid(True, which="major")
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=5.)

    fig.suptitle(
        "cryo-coax-thermal-rf  |  Coupled Electro-Thermal & Quantum-Noise Diagnostics",
        fontsize=5., fontweight="bold", y=0.985, color="#111827",
    )
    fig.text(
        0.5, 0.008,
        "Baseline UT-085 1D steady-state model with ideal stage clamps and √f conductor loss (excludes anomalous skin effect and dielectric loss).",
        ha="center", fontsize=5., color="#6b7280", style="italic",
    )
    fig.tight_layout(rect=[0.0, 0.025, 1.0, 0.96])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    print(f"Saved figure to: {output_path.resolve()}")
    if show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    out_file = Path(__file__).resolve().parent.parent / "docs" / "cryo_line_analysis.png"
    make_dashboard(out_file, show=True)
