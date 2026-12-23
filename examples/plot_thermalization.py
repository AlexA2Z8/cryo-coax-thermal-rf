"""Generate a 4-panel diagnostic figure for imperfect MXC thermalization (Commit #3).

Produces ``docs/kapitza_thermalization.png``:
  (a) Linear Robin clamp conductance sweep (G_clamp -> inf recovers the Dirichlet floor).
  (b) Boundary-law comparison: linear Robin (p=1), Kapitza (p=4), and e-ph (p=5)
      vs. dissipated attenuator power, anchored at one point to Yeh et al., J. Appl. Phys. 121,
      224501 (2017), and compared with the T ~ P^(1/5.4) trend measured there above 1 nW.
  (c) Qubit thermal photon number n_th(f) across 1-15 GHz under ideal vs. self-heated MXC pads.
  (d) Temperature profile T(x) along the MXC NbTi coax segment highlighting the clamp jump dT.

Run directly from PyCharm (right-click -> Run 'plot_thermalization') or:
    python examples/plot_thermalization.py
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from cryo_coax import (
    StageSegment,
    bose_einstein_occupation,
    default_dilution_fridge_line,
    eph_linearized_conductance,
    kapitza_linearized_conductance,
    simulate_cryo_line,
)


def _with_mxc_clamp(
    g_w_per_k: float | None,
    exponent: float = 1.0,
) -> list[StageSegment]:
    """Return the default 5-stage line with configurable MXC clamp parameters."""
    segs = list(default_dilution_fridge_line())
    mxc = segs[-1]
    segs[-1] = StageSegment(
        name=mxc.name,
        t_hot_k=mxc.t_hot_k,
        t_cold_k=mxc.t_cold_k,
        length_m=mxc.length_m,
        material_key=mxc.material_key,
        cold_stage_atten_db=mxc.cold_stage_atten_db,
        geometry=mxc.geometry,
        cold_clamp_conductance_w_per_k=g_w_per_k,
        cold_bc_exponent=exponent,
    )
    return segs


def make_thermalization_dashboard(output_path: Path, show: bool = True) -> None:
    """Compute imperfect-thermalization sweeps and save the 2x2 diagnostic figure."""
    plt.rcParams.update({
        "font.size": 5.,
        "axes.titlesize": 5.,
        "axes.titleweight": "bold",
        "axes.labelsize": 5.,
        "legend.fontsize": 5.,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.3), dpi=150)
    fig.patch.set_facecolor("white")

    t_plate = 0.01  # 10 mK MXC plate
    f_qubit = 5.0e9

    # Anchor parameters to Yeh et al. (2017): 120 mK at 30 nW dissipated (T_plate = 10 mK)
    p_anchor, t_anchor = 30e-9, 0.12
    g_lin_ref = p_anchor / (t_anchor - t_plate)
    c_kapitza = p_anchor / (t_anchor**4 - t_plate**4)
    sigma_vol = p_anchor / (t_anchor**5 - t_plate**5)
    g_kap_ref = kapitza_linearized_conductance(c_kapitza, t_plate)
    g_eph_ref = eph_linearized_conductance(sigma_vol, t_plate)

    # ------------------------------------------------------------------
    # Panel (a): Linear Robin Conductance Sweep -> Dirichlet Limit
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    g_vals = np.geomspace(5e-8, 1e-2, 70)
    drive_levels = [
        (-20, "#0f766e", "-."),
        (-10, "#d97706", "--"),
        (  0, "#c1121f", "-"),
    ]
    for dbm, color, ls in drive_levels:
        p_in = 1e-3 * 10.0 ** (dbm / 10.0)
        n_list = []
        for g_c in g_vals:
            out = simulate_cryo_line(_with_mxc_clamp(float(g_c), 1.0), p_rf_in_w=p_in, freq_hz=f_qubit, n_nodes=61)
            n_list.append(out[-1].n_photons_after_stage)
        p_mxc_nw = out[-1].attenuator_rf_dissipated_w * 1e9
        ax.plot(g_vals, n_list, color=color, ls=ls, lw=2.2,
                label=f"{dbm:+d} dBm @ 300 K ({p_mxc_nw:.2f} nW @ MXC)")

    base_dir = simulate_cryo_line(default_dilution_fridge_line(), p_rf_in_w=1e-3, freq_hz=f_qubit, n_nodes=61)
    n_dir = base_dir[-1].n_photons_after_stage
    ax.axhline(n_dir, color="#1b365d", ls=":", lw=1.7, label=f"Ideal Dirichlet floor ({n_dir:.2e})")
    ax.axhline(1e-2, color="#6b7280", ls="--", lw=1.1, alpha=0.8)
    ax.text(8.5e-3, 1.18e-2, "$n_{\\mathrm{th}} = 10^{-2}$ guide", fontsize=5., color="#4b5563", ha="right")

    ax.annotate(
        "Converges to Dirichlet\n(upstream photon floor)",
        xy=(1.5e-4, n_dir), xytext=(1.2e-4, 2.2e-2),
        fontsize=5., color="#1b365d", ha="center",
        arrowprops=dict(arrowstyle="->", color="#1b365d", lw=0.9),
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(5e-8, 1e-2)
    ax.set_ylim(2e-3, 1.2)
    ax.set_title("(a) Linear Robin Clamp Sweep (p = 1) → Dirichlet Limit")
    ax.set_xlabel("MXC clamp conductance, $G_{\\mathrm{clamp}}$ [W/K]")
    ax.set_ylabel("Qubit thermal photon number, $n_{\\mathrm{th}}$ (5 GHz)")
    ax.grid(True, which="major")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=5.)

    # ------------------------------------------------------------------
    # Panel (b): Power-Law Scaling (p=1 vs. p=4 Kapitza vs. p=5 e-ph)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    p_in_sweep_w = np.geomspace(1e-6, 1e-1, 55)  # -30 dBm to +20 dBm @ 300 K
    models = [
        ("Linear Robin (p = 1)",     g_lin_ref, 1.0, "#6b7280", "--"),
        ("Kapitza phonon (p = 4)",   g_kap_ref, 4.0, "#1b365d", "-"),
        ("Electron–phonon (p = 5)",  g_eph_ref, 5.0, "#c1121f", "-"),
    ]
    for lbl, g_ref, exp_p, color, ls in models:
        p_diss_nw, t_mxc_mk = [], []
        for p_in in p_in_sweep_w:
            out = simulate_cryo_line(
                _with_mxc_clamp(g_ref, exp_p), p_rf_in_w=float(p_in), freq_hz=f_qubit, n_nodes=61
            )
            p_diss_nw.append(out[-1].attenuator_rf_dissipated_w * 1e9)
            t_mxc_mk.append(out[-1].t_cold_actual_k * 1e3)
        ax.plot(p_diss_nw, t_mxc_mk, color=color, ls=ls, lw=2.2, label=lbl)

    # Reference anchor point from Yeh et al., J. Appl. Phys. 121, 224501 (2017)
    ax.scatter([30.0], [120.0], color="#111827", s=65, zorder=6, marker="D",
               label="Anchor: 120 mK @ 30 nW (Yeh et al., 2017)")
    # Measured scaling T_n ~ P_d^(1/5.4), drawn over the measured range above 1 nW (up to 250 nW)
    p_meas_nw = np.geomspace(1.0, 250.0, 40)
    ax.plot(p_meas_nw, 120.0 * (p_meas_nw / 30.0) ** (1.0 / 5.4), color="#d97706", ls=":", lw=3.0, zorder=5,
            label="Measured trend, $P_d^{1/5.4}$ (Yeh et al., 2017)")
    # Horizontal band for typical real idle saturation (30-53 mK)
    ax.axhspan(30.0, 53.0, color="#0f766e", alpha=0.09, zorder=0)
    ax.text(300.0, 40.0, "Typical real idle floor\n(30–53 mK)", fontsize=5., color="#0f766e", va="center")

    ax.annotate(
        "Sub-linear $P_d^{1/5}$ bends away\nfrom linear runaway at high drive",
        xy=(350.0, 195.0), xytext=(3.0, 380.0),
        fontsize=5., color="#c1121f", ha="center",
        arrowprops=dict(arrowstyle="->", color="#c1121f", lw=0.9),
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.025, 2.5e3)
    ax.set_ylim(9.0, 900.0)
    ax.set_title("(b) MXC Attenuator Self-Heating: Boundary-Law Scaling")
    ax.set_xlabel("RF power dissipated in MXC attenuator, $P_d$ [nW]")
    ax.set_ylabel("Actual MXC attenuator temp, $T_{\\mathrm{MXC,eff}}$ [mK]")
    ax.grid(True, which="major")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=5.)

    # ------------------------------------------------------------------
    # Panel (c): Thermal Photon Floor vs. Frequency (1-15 GHz)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    freqs_ghz = np.geomspace(1.0, 15.0, 160)
    scenarios = [
        ("Ideal Dirichlet (10 mK)",            None,      1.0, 1e-3, "#1b365d", "-"),
        ("e–ph clamp, -20 dBm (47.5 mK pad)",  g_eph_ref, 5.0, 1e-5, "#0f766e", "-."),
        ("e–ph clamp, -10 dBm (71.9 mK pad)",  g_eph_ref, 5.0, 1e-4, "#d97706", "--"),
        ("e–ph clamp,   0 dBm (113.5 mK pad)", g_eph_ref, 5.0, 1e-3, "#c1121f", "-"),
    ]
    for lbl, g_c, exp_p, p_in, color, ls in scenarios:
        line = default_dilution_fridge_line() if g_c is None else _with_mxc_clamp(g_c, exp_p)
        n_vals = [
            simulate_cryo_line(
                line, p_rf_in_w=p_in, freq_hz=float(fg * 1e9), drive_freq_hz=f_qubit, n_nodes=51
            )[-1].n_photons_after_stage
            for fg in freqs_ghz
        ]
        ax.plot(freqs_ghz, n_vals, color=color, ls=ls, lw=2.2, label=lbl)

    n_eq_10mk = [bose_einstein_occupation(float(fg * 1e9), 0.01) for fg in freqs_ghz]
    ax.plot(freqs_ghz, n_eq_10mk, color="#374151", ls=":", lw=1.7, label="Ideal 10 mK equilibrium")

    ax.axvspan(4.0, 6.0, color="#3b82f6", alpha=0.09, zorder=0)
    ax.text(5.0, 2.0, "Transmon band\n(4–6 GHz)", ha="center", va="top", fontsize=5., color="#1d4ed8")
    ax.axhline(1e-2, color="#6b7280", ls=":", lw=1.2)
    ax.text(14.7, 1.2e-2, "$n_{\\mathrm{th}} = 10^{-2}$", fontsize=5., color="#4b5563", ha="right")

    ax.set_yscale("log")
    ax.set_xlim(1.0, 15.0)
    ax.set_ylim(1e-4, 3.0)
    ax.set_title("(c) Noise Floor Penalty vs. Frequency (60 dB Total: 20/0/20/20)")
    ax.set_xlabel("Microwave frequency, $f$ [GHz]")
    ax.set_ylabel("Qubit thermal photon number, $n_{\\mathrm{th}}$")
    ax.grid(True, which="major")
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=5.)

    # ------------------------------------------------------------------
    # Panel (d): NbTi Coax Profile T(x) & Clamp Temperature Jump dT
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    profile_cases = [
        ("Ideal Dirichlet ($G \\to \\infty$)",         None,      1.0, "#1b365d", "-"),
        ("Good joint ($G = 10^{-6}$ W/K, p=1)",       1e-6,      1.0, "#0f766e", "-."),
        ("Kapitza (p = 4, $C_K = 1.45\\times10^{-4}$)", g_kap_ref, 4.0, "#d97706", "--"),
        ("e–ph limited (p = 5, 0 dBm CW)",            g_eph_ref, 5.0, "#c1121f", "-"),
    ]
    for lbl, g_c, exp_p, color, ls in profile_cases:
        line = default_dilution_fridge_line() if g_c is None else _with_mxc_clamp(g_c, exp_p)
        res = simulate_cryo_line(line, p_rf_in_w=1e-3, freq_hz=f_qubit, n_nodes=101)[-1].pde_result
        x_cm = res.x_m * 100.0
        t_mk = res.temp_k * 1e3
        ax.plot(x_cm, t_mk, color=color, ls=ls, lw=2.2,
                label=f"{lbl}  (ΔT = {res.delta_t_clamp_k*1e3:.1f} mK)")
        ax.scatter([x_cm[-1]], [t_mk[-1]], color=color, s=36, zorder=5)

    # Vertical arrow showing the boundary jump at x = 15 cm
    ax.annotate(
        "", xy=(15.0, 113.5), xytext=(15.0, 10.0),
        arrowprops=dict(arrowstyle="<->", color="#c1121f", lw=1.3),
    )
    ax.text(14.55, 62.0, "ΔT_clamp\n≈ 104 mK", fontsize=5., color="#c1121f", ha="right", va="center")
    ax.axhline(10.0, color="#6b7280", ls=":", lw=1.0)
    ax.text(0.4, 12.2, "MXC plate (10 mK)", fontsize=5., color="#4b5563")

    ax.set_title("(d) MXC NbTi Coax Profile T(x): Boundary Jump @ 0 dBm CW")
    ax.set_xlabel("Position along MXC NbTi segment, x [cm]")
    ax.set_ylabel("Temperature, T(x) [mK]")
    ax.set_xlim(0.0, 15.6)
    ax.set_ylim(0.0, 130.0)
    ax.grid(True)
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=5.)

    fig.suptitle(
        "cryo-coax-thermal-rf  |  Imperfect Thermalization, Kapitza & Electron–Phonon Limits",
        fontsize=5., fontweight="bold", y=0.985, color="#111827",
    )
    fig.text(
        0.5, 0.008,
        "Clamp laws fitted at one point (120 mK @ 30 nW, Yeh et al., J. Appl. Phys. 121, 224501 (2017)); steady-state 1D model, 5 GHz drive, √f conductor loss.",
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
    out_file = Path(__file__).resolve().parent.parent / "docs" / "kapitza_thermalization.png"
    make_thermalization_dashboard(out_file, show=True)
