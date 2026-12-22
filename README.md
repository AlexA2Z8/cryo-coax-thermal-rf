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

where $q'(x) = 2\alpha P_{\text{in}} e^{-2\alpha x}$ is the linear RF Joule dissipation per unit length.

* **Discretization:** Conservative node-centered finite-volume scheme with midpoint conductivity $k_{i+1/2} = k((T_i + T_{i+1})/2)$, preserving exact discrete energy conservation across boundary half-cells.
* **Nonlinear solver:** Damped Newton–Raphson iteration using an exact sparse tridiagonal Jacobian (`scipy.sparse.linalg.spsolve`) with positivity-preserving backtracking line search.

### 2. Cascaded Thermal-Photon Noise
At each cryogenic attenuator stage $i$ with linear power attenuation $A_i = 10^{A_{\text{dB},i}/10}$ thermalized at temperature $T_i$:

$$n_i = \frac{n_{i-1}}{A_i} + \left(1 - \frac{1}{A_i}\right) n_{\text{BE}}(f, T_i), \qquad n_{\text{BE}}(f, T) = \frac{1}{\exp(hf / k_B T) - 1}$$

---

## Verification & Analytical Sanity Checks

All checks are automated in `tests/` via `pytest` and GitHub Actions CI:
* **Exact quadratic recovery:** Constant-$k$, uniform-$q'$ case matches the analytical parabola to $<10^{-11}$ relative error.
* **$O(h^2)$ spatial convergence:** Constant-$k$, exponential-$q'(x)$ RF heating verified against its closed-form analytical solution across grid refinements ($N = 21 \to 161$, measured convergence order $>1.95$).
* **Passive conduction integral:** Zero-RF nonlinear `SS304` solve ($300\,\text{K} \to 50\,\text{K}$) matches the exact thermal conductivity integral $(A/L)\int_{T_{\text{cold}}}^{T_{\text{hot}}} k(T)\,dT$ within $10^{-4}$.
* **Discrete energy conservation:** $|(Q_{\text{cold}} - Q_{\text{hot,in}}) - Q_{\text{RF,total}}| < 10^{-13}\,\text{W}$.
* **Quantum noise limits:** Verifies $0\,\text{dB}$ passthrough, high-attenuation local thermal equilibrium, and exact $n_{\text{BE}} \leftrightarrow T_{\text{eff}}$ inversion.

---

## Assumptions & Limits of Validity (Where This Model Breaks Down)

This model is intentionally a **1D continuum steady-state baseline**. It will diverge from real cryostat measurements when any of the following effects dominate:
1. **Imperfect thermalization / Kapitza boundary resistance:** Dirichlet conditions $T(0)=T_{\text{hot}}, T(L)=T_{\text{cold}}$ assume ideal thermal clamping at stage plates. Below $\sim 100\,\text{mK}$, finite clamp conductance and electron–phonon decoupling in attenuator resistive films can raise effective noise temperatures above the stage plate temperature.
2. **Temperature- and frequency-dependent RF attenuation:** The current baseline uses a fixed 5 GHz attenuation constant per material rather than temperature-dependent skin depth $\delta(f, T)$ or the anomalous skin effect in high-purity metals below $10\,\text{K}$.
3. **Dielectric conduction and loss:** PTFE dielectric thermal conduction (small compared to metallic shields above $1\,\text{K}$, non-negligible in superconducting NbTi below $1\,\text{K}$) and dielectric loss tangent $\tan\delta(T)$ are neglected.
4. **Radiative heat loads & pulsed duty cycles:** Radiation through imperfect feedthrough shielding and transient self-heating during high-power microwave pulses are not captured by this steady-state 1D formulation.

---

## Quick Start

```bash
pip install -e ".[dev]"
pytest
python examples/run_dilution_line.py
```
