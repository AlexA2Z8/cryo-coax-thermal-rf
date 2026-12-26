"""How should 60 dB of attenuation be split between stages, and does it change with line count?

Every split of 60 dB over the 4K, Still, cold (CP) and mixing-chamber (MXC) plates, in 5 dB steps
with at most 40 dB per plate, is simulated on a shared Bluefors XLD400 (see plate_warming.py).
All splits have the same total and the same cables, so all deliver the same power to the qubit.
The best split is the one with the lowest n_th that keeps every plate at or below the temperature
where its cooling power is rated.

Two attenuator models are compared:
  * ideal: each attenuator sits exactly at its plate temperature;
  * self-heating: CP and MXC attenuators follow an electron-phonon law, Q = K (T^5 - T_plate^5),
    fitted to 120 mK at 30 nW (Yeh et al., J. Appl. Phys. 121, 224501 (2017)). Applying that one
    measured part to every attenuator value is an assumption.

Writes docs/attenuation_split.png and prints the numbers. Run:
    python examples/attenuation_split.py            # figure and main table
    python examples/attenuation_split.py --checks   # sensitivity to uncertain inputs
"""

from __future__ import annotations

import os

# One maths thread per worker process: the systems are tiny, and many threads exhaust memory.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
import warnings

from plate_warming import XLD400

from cryo_coax import default_dilution_fridge_line, simulate_cryo_line

TOTAL_DB = 60
STEP_DB = 5
MAX_STAGE_DB = 40
STAGES = ("4K", "Still", "CP", "MXC")
STANDARD_SPLIT = (20, 0, 20, 20)
YEH_T_K, YEH_P_W, YEH_T_PLATE_K = 0.120, 30e-9, 0.010
LINE_COUNTS = (1, 20, 50, 100, 150, 200, 300, 500)
P_IN_W = 1e-4
MAX_WORKERS = 8


@dataclass(frozen=True)
class Case:
    """One simulated configuration. The last three fields are only varied by --checks."""

    split: tuple[int, int, int, int]
    n_lines: int
    p_in_w: float = P_IN_W
    self_heating: bool = False
    cold_exponent: float = 2.0  # Still and CP cooling-curve exponent (assumed)
    clamp_scale: float = 1.0
    n_nodes: int = 41


@dataclass(frozen=True)
class Result:
    split: tuple[int, int, int, int]
    n_th: float
    t_plates_k: tuple[float, ...]
    within_rating: bool


def candidate_splits() -> list[tuple[int, int, int, int]]:
    """All 4K/Still/CP/MXC splits of TOTAL_DB within the per-plate limit."""
    steps = range(0, MAX_STAGE_DB + STEP_DB, STEP_DB)
    return [
        (a, b, c, TOTAL_DB - a - b - c)
        for a in steps for b in steps for c in steps
        if 0 <= TOTAL_DB - a - b - c <= MAX_STAGE_DB
    ]


def attenuator_clamp(t_nominal_k: float, scale: float = 1.0) -> dict[str, float]:
    """Segment arguments for the electron-phonon law fitted to Yeh et al."""
    coefficient = scale * YEH_P_W / (YEH_T_K**5 - YEH_T_PLATE_K**5)
    return {
        "cold_clamp_conductance_w_per_k": 5.0 * coefficient * t_nominal_k**4,
        "cold_bc_exponent": 5.0,
    }


def evaluate(case: Case) -> Result:
    """Simulate one case. Solver errors propagate: a missing split could hide the optimum."""
    cooling = list(XLD400)
    for i in (2, 3):
        cooling[i] = replace(cooling[i], exponent=case.cold_exponent)
    line = []
    for i, (seg, cool, atten_db) in enumerate(zip(default_dilution_fridge_line(), cooling, (0, *case.split))):
        clamp = {}
        if case.self_heating and i >= 3 and atten_db > 0:
            clamp = attenuator_clamp(seg.t_cold_k, case.clamp_scale)
        line.append(replace(seg, cold_stage_atten_db=float(atten_db), cold_plate_cooling=cool, **clamp))
    with warnings.catch_warnings():
        # The mixing chamber sits just below the 10 mK end of the NbTi conductivity data.
        warnings.filterwarnings("ignore", message=".*conductivity data.*")
        out = simulate_cryo_line(line, p_rf_in_w=case.p_in_w, n_lines=case.n_lines, n_nodes=case.n_nodes)
    return Result(
        split=case.split,
        n_th=out[-1].n_photons_after_stage,
        t_plates_k=tuple(s.t_plate_k for s in out),
        within_rating=all(s.t_plate_k <= c.t_ref_k for s, c in zip(out, cooling)),
    )


def best(results: list[Result]) -> Result | None:
    """Quietest split that keeps every plate within its rating, or None."""
    return min((r for r in results if r.within_rating), key=lambda r: r.n_th, default=None)


def scan(pool: ProcessPoolExecutor, **settings) -> dict[tuple[int, int, int, int], Result]:
    """Evaluate every candidate split at one operating point."""
    cases = [Case(split=s, **settings) for s in candidate_splits()]
    return {r.split: r for r in pool.map(evaluate, cases, chunksize=16)}


def max_lines(split: tuple[int, int, int, int], limit: int = 5000, **settings) -> int:
    """Largest number of lines for which ``split`` keeps every plate within its rating."""
    low, high = 0, limit
    while high - low > 1:
        mid = (low + high) // 2
        if evaluate(Case(split, n_lines=mid, **settings)).within_rating:
            low = mid
        else:
            high = mid
    return low


def _fmt(split: tuple[int, ...]) -> str:
    return "/".join(str(v) for v in split)


def print_checks(pool: ProcessPoolExecutor) -> None:
    """Best split when the uncertain inputs change."""
    variants = {
        "baseline": {},
        "Still/CP exponent 1": {"cold_exponent": 1.0},
        "Still/CP exponent 3": {"cold_exponent": 3.0},
        "clamp 2x weaker": {"clamp_scale": 0.5},
        "clamp 2x stronger": {"clamp_scale": 2.0},
        "101 grid nodes": {"n_nodes": 101},
    }
    for self_heating in (False, True):
        print(f"\n{'Self-heating' if self_heating else 'Ideal'} attenuators: best split, n_th (20/0/20/20 n_th)")
        for name, extra in variants.items():
            if not self_heating and "clamp_scale" in extra:
                continue
            cells = []
            for n_lines in (1, 100, 300):
                res = scan(pool, n_lines=n_lines, self_heating=self_heating, **extra)
                top = best(list(res.values()))
                cells.append(f"{_fmt(top.split):>12} {top.n_th:.2e} ({res[STANDARD_SPLIT].n_th:.2e})")
            print(f"  {name:<20} " + " | ".join(cells), flush=True)


def make_figure(output_path: Path, scans: dict, power_scans: dict, limit_standard: int) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator

    ink, muted, grid, surface = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
    stage_colors = ("#257de0", "#f47230", "#00b894", "#f2a600")
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": muted,
        "axes.labelcolor": ink, "xtick.color": muted, "ytick.color": muted, "text.color": ink,
        "figure.facecolor": surface, "axes.facecolor": surface, "legend.frameon": False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.6))

    titles = {
        False: "(a) Ideal attenuators: put most at the MXC, less as lines are added",
        True: "(b) Self-heating attenuators: the best split barely changes",
    }
    for ax, heating in zip(axes[0], (False, True)):
        for x, n_lines in enumerate(LINE_COUNTS):
            bottom = 0
            top = best(list(scans[heating, n_lines].values()))
            for value, color, stage in zip(top.split, stage_colors, STAGES):
                ax.bar(x, value, bottom=bottom, width=0.62, color=color, edgecolor=surface, linewidth=2,
                       label=stage if x == 0 else None)
                if value:
                    ax.text(x, bottom + value / 2, str(value), ha="center", va="center", fontsize=8,
                            color="white" if color == "#257de0" else ink)
                bottom += value
        ax.set_xticks(range(len(LINE_COUNTS)), [str(n) for n in LINE_COUNTS])
        ax.set_yticks(range(0, TOTAL_DB + 1, 20))
        ax.set_ylim(0, 72)
        ax.set_xlabel("Number of lines")
        ax.set_ylabel("Attenuation of best split [dB]")
        ax.set_title(titles[heating])
        # Zero-height bars still carry the stage colours into the legend.
        handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in stage_colors]
        ax.legend(handles, STAGES, ncols=4, loc="upper left", fontsize=8.5)

    ax = axes[1][0]
    for heating, color, name in ((True, "#f47230", "self-heating"), (False, "#257de0", "ideal")):
        std = [scans[heating, n][STANDARD_SPLIT] for n in LINE_COUNTS]
        opt = [best(list(scans[heating, n].values())) for n in LINE_COUNTS]
        ax.plot(LINE_COUNTS, [r.n_th for r in std], color=color, lw=2, ls="--", label=f"20/0/20/20, {name}")
        ax.plot(LINE_COUNTS, [r.n_th for r in opt], color=color, lw=2, marker="o", ms=6, mec=surface,
                label=f"Best split, {name}")
    ax.axvline(limit_standard, color=muted, lw=1)
    ax.text(limit_standard - 6, 1.05e-2, f"20/0/20/20 exceeds\nthe CP rating above\n{limit_standard} lines",
            fontsize=8.5, color=muted, va="center", ha="right")
    ax.set_yscale("log")
    ax.set_ylim(2e-4, 0.6)
    ax.set_xlabel("Number of lines")
    ax.set_ylabel(r"Thermal photons at the qubit, $n_{\mathrm{th}}$ (5 GHz)")
    ax.set_title("(c) Self-heating matters far more than line count")
    ax.legend(ncols=2, loc="upper left", fontsize=8.5)

    ax = axes[1][1]
    mxc_values = range(0, MAX_STAGE_DB + 1, STEP_DB)
    for (p_in, res), color in zip(power_scans.items(), ("#86b6ef", "#2a78d6", "#104281")):
        points = [(v, best([r for r in res.values() if r.split[3] == v])) for v in mxc_values]
        points = [(v, r.n_th) for v, r in points if r is not None]
        ax.plot(*zip(*points), color=color, lw=2, label=f"{p_in*1e6:g} µW")
        v_min, n_min = min(points, key=lambda q: q[1])
        ax.plot(v_min, n_min, "o", ms=9, color=color, mec=surface, mew=1.5)
        ax.annotate(f"{v_min} dB", (v_min, n_min), xytext=(0, -14), textcoords="offset points",
                    ha="center", fontsize=8.5)
    ax.set_yscale("log")
    ax.set_ylim(0.013, 1.5)
    ticks = (0.02, 0.05, 0.1, 0.2, 0.5, 1.0)
    ax.set_yticks(ticks, [f"{v:g}" for v in ticks])
    ax.set_xlabel("MXC attenuation [dB], other stages re-optimised")
    ax.set_ylabel(r"Lowest $n_{\mathrm{th}}$ within plate ratings (5 GHz)")
    ax.set_title("(d) Harder drive favours less MXC attenuation (100 lines)")
    ax.legend(title="Drive power per line at 300 K", loc="upper right", ncols=3, fontsize=8.5, alignment="left")

    for ax in axes.flat:
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.set_axisbelow(True)
    for ax in axes[1]:
        ax.yaxis.set_minor_locator(NullLocator())
    fig.suptitle(f"Splitting {TOTAL_DB} dB between fridge stages (Bluefors XLD400 cooling model)",
                 fontsize=13, fontweight="bold", x=0.01, ha="left")
    fig.text(0.01, 0.008,
             f"Panels a-c: {P_IN_W*1e6:g} µW continuous drive per line at 300 K. Splits are listed 4K/Still/CP/MXC, "
             f"5 dB steps, at most {MAX_STAGE_DB} dB per stage. Self-heating: T$^5$ law fitted at 120 mK, 30 nW (Yeh et al. 2017).\n"
             "Steady-state model; Still and CP cooling-curve shapes are assumed.",
             fontsize=8, color=muted)
    fig.tight_layout(rect=(0, 0.045, 1, 0.98))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checks", action="store_true", help="print sensitivity checks instead of the figure")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parents[1] / "docs" / "attenuation_split.png")
    args = parser.parse_args()

    with ProcessPoolExecutor(min(MAX_WORKERS, os.cpu_count() or 1)) as pool:
        if args.checks:
            print_checks(pool)
            return
        scans = {
            (heating, n): scan(pool, n_lines=n, self_heating=heating)
            for heating in (False, True) for n in LINE_COUNTS
        }
        power_scans = {p: scan(pool, n_lines=100, p_in_w=p, self_heating=True) for p in (1e-5, 1e-4, 1e-3)}

    for heating in (False, True):
        print(f"\n{'Self-heating' if heating else 'Ideal'} attenuators, {P_IN_W*1e6:g} uW per line (4K/Still/CP/MXC dB)")
        print(f"{'Lines':>6} {'Best split':>13} {'n_th':>10} {'CP [mK]':>8} {'20/0/20/20':>11} {'CP [mK]':>8}  within rating")
        for n in LINE_COUNTS:
            top, std = best(list(scans[heating, n].values())), scans[heating, n][STANDARD_SPLIT]
            print(f"{n:>6} {_fmt(top.split):>13} {top.n_th:>10.2e} {top.t_plates_k[3]*1e3:>8.1f} "
                  f"{std.n_th:>11.2e} {std.t_plates_k[3]*1e3:>8.1f}  {'yes' if std.within_rating else 'NO'}")

    print("\nBest split vs. drive power (self-heating, 100 lines)")
    for p, res in power_scans.items():
        top = best(list(res.values()))
        print(f"  {p*1e6:>6g} uW: {_fmt(top.split):>12}  n_th {top.n_th:.2e}  (20/0/20/20: {res[STANDARD_SPLIT].n_th:.2e})")

    limit = max_lines(STANDARD_SPLIT)
    print(f"\nMost lines within every plate rating with 20/0/20/20: {limit}")
    make_figure(args.output, scans, power_scans, limit)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
