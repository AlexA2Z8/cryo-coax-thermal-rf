# `cryo-coax-thermal-rf`

Coupled **1D nonlinear electro-thermal PDE** and **cascaded Bose–Einstein thermal-photon noise** modeling for cryogenic microwave coaxial lines in a dilution refrigerator ($300\,\text{K} \to 10\,\text{mK}$).

## Motivation

Scaling superconducting quantum processors requires balancing two competing cryogenic constraints on every microwave control line:
1. **Thermal budget:** Passive heat conduction plus RF Joule heating along the coax and inside stage attenuators must stay within each temperature stage's cooling power (especially at the 4 K, Still, and 10 mK mixing-chamber stages).
2. **Quantum noise budget:** Room-temperature thermal radiation must be attenuated and thermalized so the effective thermal photon occupation $n_{\text{th}}(f)$ arriving at a $5\,\text{GHz}$ qubit stays well below $10^{-2}$.

This repository implements a transparent, unit-tested scientific Python model that pairs numerical PDE solving with analytical sanity checks and explicitly documents where the model's assumptions break down.

---

## Physics & Numerical Formulation

### 1. 1D Nonlinear Steady-State Heat Conduction PDE
Across each stage segment $x \in [0, L]$ with metallic cross-section $A$ and temperature-dependent thermal conductivity $k(T)$:

$$-\frac{d}{dx}\left(A\,k(T)\frac{dT}{dx}\right) = q'(x), \qquad T(0) = T_{\text{hot}}, \quad T(L) = T_{\text{cold}}$$

where $q'(x) = 2\alpha P_{\text{in}} e^{-2\alpha x}$ is the linear RF Joule dissipation per unit length. For normal metals $\alpha(f) = \alpha(5\,\text{GHz})\sqrt{f / 5\,\text{GHz}}$ (classical skin effect); superconducting NbTi keeps its small 5 GHz value and is only valid below $T_c$.

**Finite thermal clamps (optional).** The ideal condition $T(L) = T_{\text{cold}}$ can be replaced by a finite conductance to the stage plate, through which both the coax heat and the attenuator's dissipated power must flow:

$$Q_{\text{clamp}}(T_L) = \frac{G_{\text{ref}} T_{\text{cold}}}{p}\left[\left(\frac{T_L}{T_{\text{cold}}}\right)^p - 1\right]$$

with $p = 1$ (metallic joint), $p = 4$ (Kapitza boundary) or $p = 5$ (electron–phonon coupling). The raised temperature $T_L$ then sets the attenuator's noise temperature.

**Plate warming (optional).** Give a stage a `PlateCooling` curve and its plate settles where cooling matches the load from `n_lines` identical lines plus any background:

$$n_{\text{lines}} Q_{\text{net}} + Q_{\text{background}} = Q_{\text{ref}}\,\frac{T^p - T_{\text{base}}^p}{T_{\text{ref}}^p - T_{\text{base}}^p}$$

All clamp and plate temperatures along the line are solved together by Newton iteration, so heat passed on to a colder segment counts in every balance. Plates without a curve stay at their nominal temperature. `examples/plate_warming.py` shows this with published cooling powers for a Bluefors XLD400 ([Krinner et al., 2019](https://doi.org/10.1140/epjqt/s40507-019-0072-0)).

* **Discretization:** Conservative node-centered finite-volume scheme with midpoint conductivity $k_{i+1/2} = k((T_i + T_{i+1})/2)$, preserving exact discrete energy conservation across boundary half-cells.
* **Nonlinear solver:** Damped Newton–Raphson iteration using an exact sparse tridiagonal Jacobian (`scipy.sparse.linalg.spsolve`) with positivity-preserving backtracking line search.

### 2. Cascaded Thermal-Photon Noise
Along each lossy coax segment, photons are attenuated and re-emitted at the local cable temperature from the thermal solve:

$$\frac{dn}{dx} = -2\alpha(f)\left[n - n_{\text{BE}}(f, T(x))\right]$$

At each cryogenic attenuator stage $i$ with linear power attenuation $A_i = 10^{A_{\text{dB},i}/10}$ thermalized at temperature $T_i$:

$$n_i = \frac{n_{i-1}}{A_i} + \left(1 - \frac{1}{A_i}\right) n_{\text{BE}}(f, T_i), \qquad n_{\text{BE}}(f, T) = \frac{1}{\exp(hf / k_B T) - 1}$$

By default the drive and the noise share one frequency, `freq_hz`. Pass `drive_freq_hz` to `simulate_cryo_line` to sweep the noise frequency at fixed RF heating.

### 3. Stage Heat Loads
* `total_cold_stage_load_w`: heat arriving at a stage from its warmer side (coax plus attenuator).
* `net_stage_load_w`: the same, minus heat leaving into the next colder segment. Multiply it by the number of lines to compare with cooling power. At high drive the colder segment can push heat back up, making it larger than the total.

`simulate_cryo_line` raises an error for invalid power, mismatched plate temperatures, an unconverged solve, or a superconductor at or above $T_c$, and warns when $k(T)$ is extrapolated beyond its data.

---

## Example Results

![Temperature profiles, attenuator placement, conductivity and noise floor](docs/cryo_line_analysis.png)

![Clamp conductance, attenuator self-heating and noise penalty](docs/kapitza_thermalization.png)

In panel (b) of the second figure, each clamp law is fitted at a single published point (120 mK at 30 nW), so agreement there is by construction. The test is the slope: [Yeh et al. (2017)](https://doi.org/10.1063/1.4984894) measured $T_n \propto P_d^{1/5.4}$ above 1 nW, which the electron–phonon law ($p = 5$) follows most closely.

### Splitting 60 dB between stages

![Best attenuation split against line count and drive power](docs/attenuation_split.png)

`examples/attenuation_split.py` tries every split of 60 dB over the 4K, Still, CP and MXC plates (5 dB steps) and keeps the lowest $n_{\text{th}}$ that leaves every plate within its rated temperature. Splits are written 4K/Still/CP/MXC; panels (a)–(c) use 100 µW continuous drive per line.

* **Ideal attenuators:** the best split puts 30–40 dB at the MXC and moves attenuation to warmer stages as lines are added.
* **Self-heating attenuators** (fitted to Yeh et al.): $n_{\text{th}}$ is over ten times higher and hardly depends on line count. The best split has 15 dB at the MXC. Without a Still attenuator, 25/0/20/15 gives about 20% less noise than the common 20/0/20/20.
* **Cooling limit:** 20/0/20/20 takes the cold plate past its 140 mK rating above 356 lines (68 lines at 1 mW).

`--checks` repeats the search with different cooling-curve exponents, clamp strengths and grid size. The self-heating result applies one measured attenuator to every attenuation value, and assumes continuous drive.

---

## Verification & Analytical Sanity Checks

All checks are automated in `tests/` via `pytest` and GitHub Actions CI:
* **Exact quadratic recovery:** Constant-$k$, uniform-$q'$ case matches the analytical parabola to $<10^{-11}$ relative error.
* **$O(h^2)$ spatial convergence:** Constant-$k$, exponential-$q'(x)$ RF heating verified against its closed-form analytical solution across grid refinements ($N = 21 \to 161$, measured convergence order $>1.95$).
* **Passive conduction integral:** Zero-RF nonlinear `SS304` solve ($300\,\text{K} \to 50\,\text{K}$) matches the exact thermal conductivity integral $(A/L)\int_{T_{\text{cold}}}^{T_{\text{hot}}} k(T)\,dT$ within $10^{-4}$.
* **Discrete energy conservation:** $|(Q_{\text{cold}} - Q_{\text{hot,in}}) - Q_{\text{RF,total}}| < 10^{-13}\,\text{W}$.
* **Whole-line energy balance:** Net stage loads plus transmitted RF equal the heat and RF power entering at 300 K, to $10^{-6}$ relative.
* **Coupled plates:** Every plate's load matches its cooling curve to $10^{-5}$ relative, and a single-stage case matches an independent root find.
* **Finite clamp limits:** Matches the analytical linear-clamp solution, and recovers the ideal ($G \to \infty$) and insulated ($G = 0$) limits.
* **Distributed cable noise:** Matches the lumped-attenuator formula for an isothermal cable and independent quadrature for a 50 K to 4 K cable.
* **Quantum noise limits:** Verifies $0\,\text{dB}$ passthrough, high-attenuation local thermal equilibrium, and exact $n_{\text{BE}} \leftrightarrow T_{\text{eff}}$ inversion.

---

## Assumptions & Limits of Validity (Where This Model Breaks Down)

This model is intentionally a **1D continuum steady-state baseline**. It will diverge from real cryostat measurements when any of the following effects dominate:
1. **Simplified thermalization:** Clamp conductances and cooling curves are user-supplied. Cooling curves are independent of each other: in a real refrigerator, warming one plate also loads the colder ones and changes the $^3$He flow. All lines are assumed identical.
2. **Simplified RF loss:** Conductor loss scales as $\sqrt{f}$ from a fixed 5 GHz value per material. Its temperature dependence and the anomalous skin effect in high-purity metals below $10\,\text{K}$ are not modeled. NbTi has no normal-state loss value, so segments reaching $T_c = 9.2\,\text{K}$ are rejected.
3. **Dielectric conduction and loss:** PTFE dielectric thermal conduction (small compared to metallic shields above $1\,\text{K}$, non-negligible in superconducting NbTi below $1\,\text{K}$) and dielectric loss tangent $\tan\delta(T)$ are neglected.
4. **Radiative heat loads & pulsed duty cycles:** Radiation through imperfect feedthrough shielding and transient self-heating during high-power microwave pulses are not captured by this steady-state 1D formulation.

---

## Quick Start

```bash
pip install -e ".[dev]"
pytest
python examples/run_dilution_line.py
python examples/plate_warming.py

# Regenerate the figures in docs/
python examples/plot_profiles.py
python examples/plot_thermalization.py
python examples/attenuation_split.py
```
