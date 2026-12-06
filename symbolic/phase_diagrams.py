"""Evaluate and plot the exact MFPT phase boundaries in units v=L=1."""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.optimize import brentq, minimize_scalar

from .phase_transitions import MODES, exact_mfpt
from .rtp_free import occupation_series, occupation_transform


@lru_cache(maxsize=None)
def evaluators(geometry):
    x, r, gamma = sp.symbols("x r gamma", positive=True)
    kernels = list(occupation_series(geometry, 6, x, 1, gamma, 1))
    exact = MODES * occupation_transform(geometry, x, r, 1, gamma, 1) * MODES / 2
    return (sp.lambdify((x, gamma), sp.Matrix.vstack(*kernels), "numpy", cse=True),
            sp.lambdify((x, r, gamma), tuple(exact), "numpy", cse=True))


def wait_memory(wait, rate, law):
    scaled = 2 * rate * np.asarray(wait)
    if law == "fixed":
        return np.exp(-scaled)
    if law == "exponential":
        return 1 / (1 + scaled)
    if law == "erlang2":
        return (1 + scaled / 2) ** -2
    raise ValueError(f"Unknown waiting law: {law}")


@dataclass(frozen=True)
class Boundary:
    wait: float
    rate: float


class BoundedSearch:
    """The closed MFPT and wait advantage for fixed geometry, x and gamma."""

    def __init__(self, geometry, x, gamma):
        self.geometry, self.x, self.gamma = geometry, x, gamma
        series, self._exact = evaluators(geometry)
        self.kernels = series(x, gamma).reshape((-1, 2, 2))
        self.baseline = self.kernels[0, 0, 0]
        distance = min(x, 1 - x) if geometry == "absorbing" else x
        cutoff = 1.0
        while self._tail_bound(cutoff, distance) <= self.baseline:
            cutoff *= 2
        self.cutoff = cutoff

    @staticmethod
    def _tail_bound(rate, distance):
        return np.expm1(min(rate * distance, 700)) / rate

    def _kernel(self, rate):
        rate = np.asarray(rate)
        flat = rate.reshape(-1)
        values = np.empty((4, flat.size))
        small = flat <= 0.005 / (1 + self.gamma)
        if np.any(small):
            values[:, small] = np.polynomial.polynomial.polyval(flat[small], self.kernels.reshape(-1, 4))
        if np.any(~small):
            values[:, ~small] = self._exact(self.x, flat[~small], self.gamma)
        return values.reshape((4,) + rate.shape)

    def coefficients(self, wait, memory):
        active = []
        mix = np.diag([1, memory])
        for n, kernel in enumerate(self.kernels[:4]):
            term = kernel[:, 0].copy()
            for j in range(n):
                term += self.kernels[j] @ mix @ active[n - 1 - j]
            active.append(term)
        return np.array([active[0][0], *(active[n][0] + wait * active[n - 1][0] for n in range(1, 4))])

    def mfpt(self, rate, wait, memory):
        a, b, c, d = self._kernel(rate)
        diagonal = 1 - rate * memory * d
        coupling = rate * memory * b * c
        return (1 + rate * wait) * (a * diagonal + coupling) / ((1 - rate * a) * diagonal - rate * coupling)

    def wait_curve(self, rate, memory):
        """Waiting cost at equality to T0, with a stable value at r=0."""
        rate = np.asarray(rate)
        a, b, c, d = self._kernel(rate)
        small = rate <= 0.005 / (1 + self.gamma)
        difference = np.empty_like(rate, dtype=float)
        np.divide(self.baseline - a, rate, where=~small, out=difference)
        difference[small] = -np.polynomial.polynomial.polyval(rate[small], self.kernels[1:, 0, 0])
        diagonal = 1 - rate * memory * d
        coupling = memory * b * c
        return ((difference - self.baseline * a) * diagonal - (1 + rate * self.baseline) * coupling) / (
            a * diagonal + rate * coupling
        )

    def _rate_grid(self, points):
        return np.r_[0, np.geomspace(1e-5 / (1 + self.gamma), self.cutoff, points)]

    def extrema(self, function, points=512):
        """Refine each sampled local maximum and include both endpoints."""
        rates = self._rate_grid(points)
        sampled = function(rates)
        maxima = [Boundary(float(sampled[0]), 0.), Boundary(float(sampled[-1]), self.cutoff)]
        indices = np.flatnonzero((sampled[1:-1] > sampled[:-2]) & (sampled[1:-1] >= sampled[2:])) + 1
        for i in indices:
            fit = minimize_scalar(lambda rate: -float(function(rate)),
                                  bounds=(rates[i - 1], rates[i + 1]), method="bounded",
                                  options={"xatol": 2e-12})
            maxima.append(Boundary(-float(fit.fun), float(fit.x)))
        return maxima

    def boundary(self, memory, points=512):
        return max(self.extrema(lambda rate: self.wait_curve(rate, memory), points), key=lambda item: item.wait)

    def optimal(self, wait, memory, points=512):
        best = max(self.extrema(lambda rate: -self.mfpt(rate, wait, memory), points), key=lambda item: item.wait)
        return best.rate, -best.wait


def protocol_b_boundaries(search, reference_rate, law="fixed", points=512):
    """Trace every bracketed crossing of the unified wait envelope."""
    if reference_rate == 0:
        boundary = search.boundary(1, points)
        return [boundary] if boundary.wait > 0 else []
    cap = max(search.boundary(0, points).wait, search.boundary(1, points).wait)
    if cap <= 0:
        return []
    cap += max(1e-6, 1e-5 * cap)
    waits = np.r_[0, np.geomspace(cap * 1e-8, cap, 40), np.linspace(0, cap, 65)[1:-1]]
    waits.sort()
    rates = search._rate_grid(points)
    memories = wait_memory(waits, reference_rate, law)
    estimates = search.wait_curve(rates[:, None], memories[None, :]).max(axis=0) - waits

    def advantage(wait):
        memory = wait_memory(wait, reference_rate, law)
        return search.boundary(memory, points).wait - wait

    result = []
    for i in np.flatnonzero(estimates[:-1] * estimates[1:] <= 0):
        left, right = waits[i:i + 2]
        f_left, f_right = advantage(left), advantage(right)
        if f_left * f_right > 0:
            # The coarse rate maximum can slightly underestimate a narrow peak.
            left, right = waits[max(0, i - 1)], waits[min(len(waits) - 1, i + 2)]
            f_left, f_right = advantage(left), advantage(right)
        if f_left * f_right <= 0:
            wait = brentq(advantage, left, right, xtol=1e-12)
            if wait > 0 and all(abs(wait - boundary.wait) > 1e-9 for boundary in result):
                result.append(Boundary(wait, search.boundary(wait_memory(wait, reference_rate, law), points).rate))
    return sorted(result, key=lambda item: item.wait)


def local_protocol_b_wait(search, reference_rate, law="fixed"):
    """Local c1=0 near the calibrated slices, where the root is bracketed."""
    cap = max(float(search.wait_curve(0, memory)) for memory in (0, 1)) + 1e-5
    if cap <= 0:
        return float("nan")

    def residual(wait):
        return float(search.wait_curve(0, wait_memory(wait, reference_rate, law)) - wait)

    return brentq(residual, 0, cap, xtol=1e-13) if residual(0) > 0 else float("nan")


def memory_comparisons():
    """Equal-mean and fixed-rate comparisons, plus each protocol's own optimum."""
    results = []
    for geometry, x, gamma, wait, rate in (
        ("absorbing", 0.05, 0.1, 0.3, 0.8),
        ("absorbing", 0.04, 3, 0.31, 0.5),
        ("reflecting", 0.02, 1, 0.10, 2.0),
        ("reflecting", 0.23, 1, 0.10, 0.2),
    ):
        search = BoundedSearch(geometry, x, gamma)
        protocols = {f"A eta={eta:g}": 1 - 2 * eta for eta in (0, .5, 1)}
        protocols.update({f"B {law}, gamma_ref={ref:g}": wait_memory(wait, ref, law)
                          for law in ("fixed", "exponential", "erlang2") for ref in (0, 1, 10)})
        for name, memory in protocols.items():
            rstar, tstar = search.optimal(wait, memory)
            results.append(dict(geometry=geometry, x=x, gamma=gamma, wait=wait, rate=rate,
                                protocol=name, memory=float(memory), mfpt=float(search.mfpt(rate, wait, memory)),
                                optimal_rate=rstar, optimal_mfpt=tstar))
    return results


def coexistence_profile():
    from mpmath import mp

    search = BoundedSearch("absorbing", 0.05, 0.1)
    boundary = search.boundary(-1, points=2048)
    fit = minimize_scalar(lambda rate: -search.mfpt(rate, boundary.wait, -1),
                          bounds=(0, boundary.rate), method="bounded")
    r = sp.Symbol("r", positive=True)
    active = sp.lambdify(r, exact_mfpt("absorbing", sp.Rational("0.05"), r, 1,
                                      sp.Rational("0.1"), 1, 0, -1), "mpmath", cse=True)

    def stationary_wait(rate):
        slope = mp.diff(active, rate)
        return -slope / (active(rate) + rate * slope)

    with mp.workdps(45):
        fold = mp.findroot(lambda rate: mp.diff(stationary_wait, rate), ("0.4", "0.7"))
        spinodal_rate, spinodal_wait = float(fold), float(stationary_wait(fold))
    return dict(x=search.x, gamma=search.gamma, eta=1, wait=boundary.wait,
                local_wait=float(search.wait_curve(0, -1)), coexistence_rate=boundary.rate,
                positive_spinodal_rate=spinodal_rate, positive_spinodal_wait=spinodal_wait,
                barrier_rate=float(fit.x), barrier_height=float(-fit.fun - search.baseline),
                baseline=search.baseline, c1=search.coefficients(boundary.wait, -1)[1],
                residual=float(search.mfpt(boundary.rate, boundary.wait, -1) - search.baseline))


def two_wait_boundaries_profile():
    search = BoundedSearch("absorbing", 0.03, 0.1)
    reference_rate = 10
    boundaries = protocol_b_boundaries(search, reference_rate, points=2048)
    examples = []
    for wait in (0, 0.1, 0.4):
        rstar, mfpt = search.optimal(wait, wait_memory(wait, reference_rate, "fixed"), points=2048)
        examples.append(dict(wait=wait, optimal_rate=rstar, optimal_mfpt=mfpt))
    return dict(x=search.x, gamma=search.gamma, gamma_ref=reference_rate,
                boundaries=[dict(wait=boundary.wait, coexistence_rate=boundary.rate) for boundary in boundaries],
                examples=examples)


def plot_phase_diagrams(destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    colors = ("#1d5975", "#bb5b28", "#6a4c9c")
    fig, axes = plt.subplots(3, 4, figsize=(15, 8.5), layout="constrained")
    rows = []
    for i, gamma in enumerate((0.1, 1, 10)):
        for geometry_index, geometry in enumerate(("absorbing", "reflecting")):
            domain = 0.5 if geometry == "absorbing" else .995
            positions = np.unique(np.r_[np.geomspace(.002, .05, 35), np.linspace(.05, domain, 110)])
            searches = [BoundedSearch(geometry, float(x), gamma) for x in positions]
            for protocol_index, protocol in enumerate(("A", "B")):
                ax = axes[i, 2 * geometry_index + protocol_index]
                values = (0, .5, 1) if protocol == "A" else (0, 1, 10)
                for value, color in zip(values, colors):
                    samples = []
                    for search in searches:
                        if protocol == "A":
                            boundary = search.boundary(1 - 2 * value)
                            boundaries = [boundary] if boundary.wait > 0 else []
                        else:
                            boundaries = protocol_b_boundaries(search, value)
                        samples.append(boundaries)
                        rows.extend(dict(geometry=geometry, gamma=gamma, x=search.x, protocol=protocol,
                                         parameter=value, wait=boundary.wait, coexistence_rate=boundary.rate)
                                    for boundary in boundaries)
                    for branch in range(max(map(len, samples), default=0)):
                        waits = np.array([sample[branch].wait if branch < len(sample) else np.nan for sample in samples])
                        rates = np.array([sample[branch].rate if branch < len(sample) else np.nan for sample in samples])
                        ax.plot(positions, np.where(rates <= 1e-3, waits, np.nan), color=color, linewidth=1.5)
                        ax.plot(positions, np.where(rates > 1e-3, waits, np.nan), color=color, linestyle="--", linewidth=1.7)
                if i == 0:
                    name = "Two absorbing ends" if geometry == "absorbing" else "Reflecting right end"
                    ax.set_title(f"{name} · {protocol}", fontsize=11)
                    labels = [rf"$\eta={v:g}$" if protocol == "A" else rf"$\gamma_{{\rm ref}}={v:g}$" for v in values]
                    ax.legend([Line2D([], [], color=color) for color in colors], labels, loc="upper right", fontsize=7,
                              frameon=False)
                if geometry_index == 0 and protocol_index == 0:
                    ax.set_ylabel(rf"$\gamma={gamma:g}$" + "\n" + r"Mean wait $\langle\tau\rangle$", fontsize=9)
                if i == 2:
                    ax.set_xlabel(r"Reset position $x_r$")
                ax.set_xlim(0, domain)
                ax.set_ylim(bottom=0)
                ax.grid(alpha=.2)
    fig.suptitle("Optimal resetting boundaries · fixed waiting time · v = L = 1\n"
                 "Solid lines show continuous transitions · dashed lines show first-order coexistence", fontsize=13)
    fig.savefig(destination / "phase_diagrams.png", dpi=180)
    plt.close(fig)
    return rows


def plot_tricritical_sections(destination, certified):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(14, 5.2), layout="constrained")
    results = []
    for i, index in enumerate((0, 3, 2, 4)):
        point = certified[index]
        geometry, gamma, memory, center, ref = (point[key] for key in ("geometry", "gamma", "memory", "x", "gamma_ref"))
        positions = center * np.linspace(.75, 1.25, 101)
        gaps, jumps = [], []
        for x in positions:
            search = BoundedSearch(geometry, float(x), gamma)
            if ref is None:
                boundary = search.boundary(memory, 900)
                local = float(search.wait_curve(0, memory))
            else:
                boundary = protocol_b_boundaries(search, ref, points=900)[-1]
                local = local_protocol_b_wait(search, ref)
            gaps.append(max(0., boundary.wait - local))
            jumps.append(boundary.rate if boundary.wait - local > 5e-13 else 0.)
            results.append(dict(slice=index, x=float(x), local_wait=local, global_wait=boundary.wait,
                                coexistence_rate=jumps[-1]))
        title = ("Absorbing" if geometry == "absorbing" else "Reflecting") + (" · A" if ref is None else " · B")
        parameter = (rf"$\eta={(1 - memory) / 2:g}$" if ref is None else rf"$\gamma_{{\rm ref}}={ref:.4f}$")
        axes[0, i].set_title(title + "\n" + rf"$\gamma={gamma:g}$, " + parameter, fontsize=10)
        for ax, values, color in ((axes[0, i], gaps, "#936125"), (axes[1, i], jumps, "#226581")):
            ax.plot(positions, values, color=color, linewidth=2)
            ax.axvline(center, color="#262632", linestyle=":", linewidth=1.2)
            ax.grid(alpha=.24)
        axes[1, i].set_xlabel(r"Reset position $x_r$")
    axes[0, 0].set_ylabel(r"Global wait $-$ local wait")
    axes[1, 0].set_ylabel(r"Jump in optimal rate $r^*$")
    fig.suptitle("Tricritical sections · fixed waiting time · v = L = 1", fontsize=13)
    fig.savefig(destination / "tricritical_sections.png", dpi=180)
    plt.close(fig)
    return results


def main():
    from .phase_certificate import SLICES, certify

    destination = Path(__file__).resolve().parent.parent / "notes"
    certified = []
    for specification in SLICES:
        x, wait, c3, jacobian, b_rates, cutoff, intervals = certify(specification)
        calibrated = {law: float(rate.mid) for law, rate in b_rates.items()}
        certified.append(dict(geometry=specification.geometry, gamma=float(sp.Rational(specification.gamma)),
                              memory=float(sp.Rational(specification.memory)), x=float(x.mid), wait=float(wait.mid),
                              c3=float(c3.mid), jacobian=float(jacobian.mid),
                              gamma_ref=calibrated.get("fixed"), calibrated_gamma_ref=calibrated,
                              cutoff=cutoff, positive_intervals=intervals))
    print("Certified tricritical points; evaluating phase boundaries.", flush=True)
    panels = plot_phase_diagrams(destination)
    sections = plot_tricritical_sections(destination, certified)
    record = dict(certified=certified, phase_boundaries=panels, tricritical_sections=sections,
                  coexistence=coexistence_profile(), two_wait_boundaries=two_wait_boundaries_profile(),
                  memory_comparisons=memory_comparisons())
    (destination / "phase_results.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote 2 figures and {len(panels)} boundary estimates.", flush=True)


if __name__ == "__main__":
    main()
