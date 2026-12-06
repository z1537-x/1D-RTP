"""Independent checks of all stationary cases and two higher-precision phase probes."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .validate_analytics import BATCH_SIZE, DEFAULT_SEED, ROOT, frozen_plan, simulate_case, stationary_joint_test, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stationary-n", type=int, default=2_000_000, help="Paths per stationary replication")
    parser.add_argument("--tricritical-n", type=int, default=128_000_000, help="Pairs per tricritical replication")
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--baseline", type=Path, default=ROOT / "notes" / "monte_carlo_results.json")
    parser.add_argument("--output", type=Path, default=ROOT / "notes" / "monte_carlo_followup.json")
    args = parser.parse_args()
    if min(args.stationary_n, args.tricritical_n) < 2 or args.workers < 1:
        parser.error("Use at least two paths per replication and at least one worker")

    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    used_seeds = {seed for case in baseline["cases"] for batch_seeds in case["seeds"] for seed in batch_seeds}
    _, steady, pairs, _ = frozen_plan()
    cases = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for kind, models, n in (
            ("pair", {label: pairs[label] for label in ("tricritical_A", "tricritical_B")}, args.tricritical_n),
            ("steady", steady, args.stationary_n),
        ):
            for label, model in models.items():
                case = simulate_case(f"{label}_followup", model, kind, n, 2, 8, DEFAULT_SEED, pool, used_seeds)
                case["baseline_case"] = label
                cases.append(case)
                if kind == "pair":
                    delta = case["metrics"]["difference"]
                    diagnostic = f"delta {delta['estimate']:.8g}, SE {delta['se']:.4g}"
                else:
                    diagnostic = f"{sum(case['metrics'][name]['within_2se'] for name in case['primary'])}/8 within 2 SE"
                print(f"{case['id']:34s} {case['total_paths']:11,d} paths  {diagnostic}", flush=True)
    result = dict(master_seed=DEFAULT_SEED, replications=2, batch_size=BATCH_SIZE, summary=summarize(cases),
                  stationary_joint=stationary_joint_test(cases), cases=cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
