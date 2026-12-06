"""Reproducible Stage 5 acceptance against the prior analytic RTP solutions."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from math import erf, exp, sqrt
from pathlib import Path
from platform import python_version

import mpmath as mp
import numba
import numpy as np
import sympy as sp
from scipy.stats import chi2

from symbolic.ness import stationary_moments, stationary_position
from symbolic.phase_diagrams import BoundedSearch
from symbolic.renewal_solver import average_initial_direction, mfpt, protocol_a, protocol_b, survival_transform

from .event_driven_rtp import RTP, sample_first_passage, sample_paired_rates, sample_stationary_rewards


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEED = 20261129
BATCH_SIZE = 125_000
REFERENCE_DIGITS = 40
SCALED_EDGES = np.array([-np.inf, -3, -1, -0.35, 0.35, 1, 3, np.inf])
METRIC_NAMES = ["atom", *(f"bin_{index}" for index in range(1, len(SCALED_EDGES))), "variance", "fourth_moment"]


def precise(value):
    return sp.Float(str(value), REFERENCE_DIGITS)


def exit_kernel(model, s):
    d = precise(model.wait)

    def wait_transform(u):
        if model.law == "fixed":
            return sp.exp(-u * d)
        if model.law == "exponential":
            return 1 / (1 + u * d)
        if model.law == "erlang2":
            return (1 + u * d / 2)**-2
        if model.law == "gamma":
            k = precise(model.shape)
            return (1 + u * d / k)**(-k)
        with mp.workdps(REFERENCE_DIGITS + 5):
            a = mp.mpf(str(model.shape))
            z = mp.mpf(str(u)) * mp.mpf(str(model.wait))
            return sp.Float(str(1 - mp.exp(z) * z**a * mp.gammainc(1 - a, z, mp.inf)), REFERENCE_DIGITS)

    if model.protocol == "A":
        return protocol_a(wait_transform, s, precise(model.eta))
    return protocol_b(wait_transform, s, precise(model.gamma_ref))


def exact_mfpt(model):
    answer = mfpt(model.geometry, precise(model.x0), precise(model.xr), precise(model.v), precise(model.gamma),
                  0 if model.r == 0 else precise(model.r), precise(model.wait), exit_kernel(model, 0), precise(model.L))
    return float(average_initial_direction(answer, precise(model.p0)))


def exact_survival_transform(model, s):
    laplace = precise(s)
    answer = survival_transform(model.geometry, precise(model.x0), precise(model.xr), precise(model.v),
                                precise(model.gamma), 0 if model.r == 0 else precise(model.r), laplace,
                                exit_kernel(model, laplace), precise(model.L))
    return float(average_initial_direction(answer, precise(model.p0)))


def stationary_reference(model):
    atom, _ = stationary_position(sp.Symbol("y"), model.r, model.v, model.gamma, model.wait)
    variance, fourth, _ = stationary_moments(model.r, model.v, model.gamma, model.wait)
    cdf = np.asarray([0.5 * exp(value) if value < 0 else 1 - 0.5 * exp(-value) for value in SCALED_EDGES])
    return np.r_[float(atom), (1 - float(atom)) * np.diff(cdf), float(variance), float(fourth)]


class Moments:
    """Stable merged sample means and centered cross-products of independent paths."""

    def __init__(self):
        self.count = 0
        self.mean = None
        self.centered = None

    def add(self, samples):
        samples = np.asarray(samples, dtype=np.float64)
        batch_mean = np.mean(samples, axis=0)
        deviations = samples - batch_mean
        self.merge(len(samples), batch_mean, deviations.T @ deviations)

    def merge(self, count, mean, centered):
        if self.count == 0:
            self.count, self.mean, self.centered = count, mean.copy(), centered.copy()
            return
        total = self.count + count
        delta = mean - self.mean
        self.centered += centered + np.outer(delta, delta) * (self.count * count / total)
        self.mean += delta * (count / total)
        self.count = total

    def sampling_covariance(self):
        return self.centered / ((self.count - 1) * self.count)

    def raw(self):
        return {"count": self.count, "mean": self.mean.tolist(), "centered_cross_products": self.centered.tolist()}


def metric(estimate, variance, reference, relative_gate=True):
    error = estimate - reference
    se = sqrt(max(variance, 0))
    z = error / se if se else (0.0 if error == 0 else None)
    rel = abs(error / reference) if reference != 0 else None
    return dict(estimate=float(estimate), reference=float(reference), se=se, error=float(error), z=z,
                relative_error=rel, within_2se=bool(abs(error) <= 2 * se),
                below_relative_target=bool(rel < 0.005) if relative_gate and reference != 0 else None)


def ordinary_metrics(moments, names, references, relative_gate=True):
    return {name: metric(value, variance, reference, relative_gate) for name, value, variance, reference in
            zip(names, moments.mean, moments.sampling_covariance().diagonal(), references)}


def stationary_metrics(moments, references):
    totals = moments.mean
    estimates = totals[1:] / totals[0]
    # Delta method keeps the random path-length denominator and its covariance.
    gradients = np.column_stack((-estimates, np.eye(len(estimates)))) / totals[0]
    covariance = gradients @ moments.sampling_covariance() @ gradients.T
    results = {name: metric(value, var, expected) for name, value, var, expected in
               zip(METRIC_NAMES, estimates, covariance.diagonal(), references)}
    return results, covariance


def frozen_plan():
    phase = json.loads((ROOT / "notes" / "phase_results.json").read_text(encoding="utf-8"))
    means = {
        "half_A_preserve": RTP("half_line", x0=0.8, xr=1., r=0.75, gamma=0.75, p0=1., law="exponential", wait=0.22),
        "half_B_erlang": RTP("half_line", x0=0.75, xr=1.15, r=0.55, gamma=1.2, p0=0., protocol="B",
                             gamma_ref=1.4, law="erlang2", wait=0.28),
        "half_A_zero_wait": RTP("half_line", x0=0.4, xr=0.8, r=0.65, gamma=1.1, eta=0.5),
        "absorbing_no_reset": RTP("absorbing", x0=0.17, xr=0.32, r=0., gamma=0.7),
        "absorbing_A_gamma": RTP("absorbing", x0=0.31, xr=0.21, r=1.4, gamma=0.65, eta=0.5,
                                law="gamma", wait=0.15, shape=3.5),
        "reflecting_no_reset": RTP("reflecting", x0=0.64, xr=0.18, p0=0.8, r=0., gamma=1.4),
        "reflecting_B_fixed": RTP("reflecting", x0=0.63, xr=0.18, p0=0.72, r=0.75, gamma=1.4,
                                  protocol="B", gamma_ref=1., wait=0.14),
        "absorbing_diffusive_rtp": RTP("absorbing", x0=0.22, xr=0.15, v=sqrt(48), gamma=80., r=0.9,
                                      protocol="B", gamma_ref=3., law="exponential", wait=0.08),
    }
    steady = {
        "ness_A_preserve": RTP("whole_line", xr=-0.4, v=1.3, r=0.9, gamma=0.7, wait=0.32),
        "ness_A_reverse": RTP("whole_line", xr=-0.4, v=1.3, r=0.9, gamma=0.7, wait=0.32, eta=1.),
        "ness_B_exponential": RTP("whole_line", xr=0.7, v=0.85, r=1.35, gamma=1.1, protocol="B", gamma_ref=1.7,
                                  law="exponential", wait=0.42),
        "ness_B_erlang": RTP("whole_line", xr=0.2, v=1.2, r=1.1, gamma=0.8, protocol="B", gamma_ref=0.9,
                           law="erlang2", wait=0.36),
        "ness_B_zero_wait": RTP("whole_line", r=1., gamma=0.75, protocol="B", gamma_ref=4.),
    }
    continuous = BoundedSearch("absorbing", 0.1, 0.1)
    continuous_wait = continuous.boundary(-1.).wait
    probe = continuous.optimal(continuous_wait - 0.06, -1.)[0]
    coex = phase["coexistence"]
    pairs = {
        "continuous_below": RTP("absorbing", x0=0.1, xr=0.1, gamma=0.1, r=probe, eta=1., wait=continuous_wait - 0.06),
        "continuous_above": RTP("absorbing", x0=0.1, xr=0.1, gamma=0.1, r=probe, eta=1., wait=continuous_wait + 0.06),
    }
    for suffix, shift in (("below", -0.025), ("coexistence", 0.), ("above", 0.025)):
        pairs[f"first_order_{suffix}"] = RTP("absorbing", x0=coex["x"], xr=coex["x"], gamma=coex["gamma"],
                                             eta=coex["eta"], r=coex["coexistence_rate"], wait=coex["wait"] + shift)
    for label, index, rate in (("tricritical_A", 0, 0.25), ("tricritical_B", 4, 0.2)):
        anchor = phase["certified"][index]
        ref = anchor["gamma_ref"]
        pairs[label] = RTP(anchor["geometry"], x0=anchor["x"], xr=anchor["x"], gamma=anchor["gamma"], r=rate,
                           protocol="A" if ref is None else "B", eta=(1 - anchor["memory"]) / 2,
                           gamma_ref=0. if ref is None else ref, wait=anchor["wait"])
    reentry = phase["two_wait_boundaries"]
    for suffix, example in zip(("zero_wait", "intermediate", "long_wait"), reentry["examples"]):
        pairs[f"B_reentry_{suffix}"] = RTP("absorbing", x0=reentry["x"], xr=reentry["x"], gamma=reentry["gamma"],
                                          r=reentry["examples"][1]["optimal_rate"], protocol="B",
                                          gamma_ref=reentry["gamma_ref"], wait=example["wait"])
    divergent = {
        "half_no_reset_infinite_mfpt": (RTP("half_line", x0=1., xr=1., gamma=0.9, r=0.), 0.5),
        "heavy_tail_infinite_mfpt": (RTP("absorbing", x0=0.2, xr=0.2, r=2.1, protocol="B", gamma_ref=1.,
                                        law="lomax", shape=0.5, wait=0.3), 0.5),
    }
    return means, steady, pairs, divergent


def seed_for(master, label, replication, batch):
    digest = hashlib.blake2s(f"rtp-stage5|{master}|{label}|{replication}|{batch}".encode(), digest_size=4).digest()
    return int.from_bytes(digest, "little")


def simulate_case(label, model, kind, n, replications, cycles, master, pool, seed_registry, s=None):
    scale = sqrt(model.r * (model.r + 2 * model.gamma)) / model.v if model.r > 0 else 0.0

    def simulate_batch(job):
        size, seed = job
        if kind == "steady":
            data = sample_stationary_rewards(model, size, cycles, SCALED_EDGES / scale, seed)
            if not np.allclose(data[:, 1:-2].sum(axis=1), data[:, 0], rtol=3e-12, atol=1e-13):
                raise ArithmeticError("Stationary path occupations do not sum to elapsed time")
        elif kind == "pair":
            branch = sample_paired_rates(model, size, seed)
            data = np.column_stack((branch, branch[:, 1] - branch[:, 0]))
        elif kind == "divergent":
            duration, _ = sample_first_passage(model, size, seed, horizon=256.)
            data = np.column_stack((-np.expm1(-s * duration) / s, np.minimum(duration, 16.),
                                    np.minimum(duration, 64.), duration))
        else:
            duration, absorbed = sample_first_passage(model, size, seed)
            if not np.all(absorbed):
                raise ArithmeticError("Finite MFPT cases must absorb without censoring")
            data = duration[:, None]
        if not np.all(np.isfinite(data)):
            raise ArithmeticError("Nonfinite trajectory statistics")
        moments = Moments()
        moments.add(data)
        return moments

    pooled, independent, all_seeds = Moments(), [], []
    for replication in range(replications):
        jobs = [(min(BATCH_SIZE, n - start), seed_for(master, label, replication, batch))
                for batch, start in enumerate(range(0, n, BATCH_SIZE))]
        seeds = [seed for _, seed in jobs]
        if any(seed in seed_registry for seed in seeds) or len(set(seeds)) != len(seeds):
            raise ArithmeticError("RNG stream collision")
        seed_registry.update(seeds)
        all_seeds.append(seeds)
        result = Moments()
        for batch in pool.map(simulate_batch, jobs):
            result.merge(batch.count, batch.mean, batch.centered)
        pooled.merge(result.count, result.mean, result.centered)
        independent.append(result)

    report = dict(id=label, kind=kind, model=asdict(model), total_paths=pooled.count,
                  seeds=all_seeds, raw=pooled.raw(), replications=[entry.raw() for entry in independent])
    if kind == "steady":
        references = stationary_reference(model)
        report["cycles_per_path"] = cycles
        report["scaled_bin_edges"] = [float(edge) if np.isfinite(edge) else None for edge in SCALED_EDGES]
        report["metrics"], covariance = stationary_metrics(pooled, references)
        report["metric_covariance"] = covariance.tolist()
        report["replication_metrics"] = [stationary_metrics(entry, references)[0] for entry in independent]
        report["primary"] = METRIC_NAMES[:-2]
    elif kind == "pair":
        before, after = exact_mfpt(replace(model, r=0.)), exact_mfpt(model)
        report["metrics"] = ordinary_metrics(pooled, ("zero_rate", "positive_rate", "difference"),
                                             (before, after, after - before))
        report["replication_metrics"] = [ordinary_metrics(entry, ("zero_rate", "positive_rate", "difference"),
                                                          (before, after, after - before)) for entry in independent]
        for group in [report["metrics"], *report["replication_metrics"]]:
            group["difference"]["below_relative_target"] = None
        report["primary"] = ["zero_rate", "positive_rate"]
    elif kind == "divergent":
        reference = exact_survival_transform(model, s)
        report.update(s=s, cutoff=256., cutoff_bias_bound=exp(-256 * s) / s, primary=[],
                      metrics=ordinary_metrics(pooled, ["survival_transform"], [reference]),
                      truncated_means={str(horizon): dict(estimate=float(pooled.mean[i]),
                                                         se=sqrt(pooled.sampling_covariance()[i, i]))
                                       for i, horizon in enumerate((16, 64, 256), 1)})
    else:
        reference = exact_mfpt(model)
        report["metrics"] = ordinary_metrics(pooled, ["mfpt"], [reference])
        report["replication_metrics"] = [ordinary_metrics(entry, ["mfpt"], [reference]) for entry in independent]
        report["primary"] = ["mfpt"]
    return report


def summarize(cases):
    checks = [(case["id"], name, case["metrics"][name]) for case in cases for name in case["primary"]]
    missed = [(label, name) for label, name, result in checks if not result["within_2se"]]
    relative_missed = [(label, name) for label, name, result in checks if result["below_relative_target"] is False]
    enough_paths = all(case["total_paths"] >= 100_000 for case in cases if case["primary"])
    return dict(parameter_points=sum(len(case["primary"]) if case["kind"] == "pair" else 1
                                     for case in cases if case["primary"]),
                primary_checks=len(checks), within_2se=len(checks) - len(missed), outside_2se=missed,
                below_relative_target=sum(result["below_relative_target"] is True for _, _, result in checks),
                relative_target_misses=relative_missed, gaussian_two_se_nominal_coverage=erf(sqrt(2)),
                path_count_requirement_met=enough_paths, strict_pass=enough_paths and not missed and not relative_missed)


def stationary_joint_test(cases):
    """Supplementary Wald check in the stochastic subspace of the bin estimates."""
    statistic, degrees = 0.0, 0
    eigenvalue_rtol = 1e-10
    for case in cases:
        if case["kind"] != "steady":
            continue
        names = case["primary"]
        error = np.asarray([case["metrics"][name]["error"] for name in names])
        covariance = np.asarray(case["metric_covariance"])[:len(names), :len(names)]
        eigenvalues, vectors = np.linalg.eigh(covariance)
        keep = eigenvalues > eigenvalue_rtol * eigenvalues[-1]
        projected = vectors[:, keep].T @ error
        statistic += float(np.sum(projected**2 / eigenvalues[keep]))
        degrees += int(np.count_nonzero(keep))
    return dict(statistic=statistic, degrees_of_freedom=degrees, eigenvalue_rtol=eigenvalue_rtol,
                p_value=float(chi2.sf(statistic, degrees)) if degrees else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=1_000_000, help="Independent paths per case per replication")
    parser.add_argument("--replications", type=int, default=2)
    parser.add_argument("--cycles", type=int, default=8, help="Complete steady-state cycles per independent path")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, default=ROOT / "notes" / "monte_carlo_results.json")
    args = parser.parse_args()
    if args.n < 2 or min(args.replications, args.cycles, args.workers) < 1:
        parser.error("Use at least two paths per replication and positive remaining counts")
    cases, used_seeds = [], set()
    means, steady, pairs, divergent = frozen_plan()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for kind, specifications in (("mean", means), ("steady", steady), ("pair", pairs), ("divergent", divergent)):
            for label, specification in specifications.items():
                model, s = specification if kind == "divergent" else (specification, None)
                case = simulate_case(label, model, kind, args.n, args.replications, args.cycles, args.seed, pool, used_seeds, s)
                cases.append(case)
                passed = sum(case["metrics"][name]["within_2se"] for name in case["primary"])
                if case["primary"]:
                    detail = f"{passed}/{len(case['primary'])} within 2 SE"
                else:
                    detail = f"survival transform z = {case['metrics']['survival_transform']['z']:+.3f}"
                print(f"{label:34s} {case['total_paths']:9,d} paths  {detail}", flush=True)
    summary = summarize(cases)
    result = dict(master_seed=args.seed, n_per_replication=args.n, replications=args.replications,
                  batch_size=BATCH_SIZE, python=python_version(), numpy=np.__version__, numba=numba.__version__,
                  summary=summary, stationary_joint=stationary_joint_test(cases), cases=cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
