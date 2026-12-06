"""Plot the pointwise stationary and phase checks saved by the validation runs."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle


NOTES = Path(__file__).resolve().parents[1] / "notes"
STATIONARY_LABELS = ("A, preserve", "A, reverse", "B, exponential", "B, Erlang-2", "B, zero wait")
BIN_LABELS = ("Atom", r"$(-\infty,-3)$", r"$[-3,-1)$", r"$[-1,-.35)$", r"$[-.35,.35)$",
              r"$[.35,1)$", r"$[1,3)$", r"$[3,\infty)$")
PHASE_NAMES = ("continuous_below", "continuous_above", "first_order_below", "first_order_coexistence",
               "first_order_above", "tricritical_A", "tricritical_B")
PHASE_LABELS = ("Continuous: below", "Continuous: above", "First order: below", "First order: coexistence",
                "First order: above", "Tricritical A", "Tricritical B")


def stationary_panel(axis, data, title):
    cases = [case for case in data if case["kind"] == "steady"]
    metrics = [[case["metrics"][name] for name in case["primary"]] for case in cases]
    scores = np.asarray([[result["z"] for result in row] for row in metrics])
    image = axis.imshow(scores, cmap="RdBu_r", vmin=-3, vmax=3, aspect="auto")
    for y, row in enumerate(metrics):
        for x, entry in enumerate(row):
            structural_zero = entry["se"] == 0
            score = entry["z"]
            if structural_zero:
                number = "0 exact"
            elif abs(score) < 0.005:
                number = "0.00"
            elif 1.95 < abs(score) < 2.05:
                number = f"{score:+.3f}"
            else:
                number = f"{score:+.2f}"
            color = "white" if abs(entry["z"]) > 1.8 else "#263347"
            axis.text(x, y, number, ha="center", va="center", fontsize=9, color=color)
            if not entry["within_2se"]:
                axis.add_patch(Rectangle((x - 0.47, y - 0.45), 0.94, 0.90, fill=False, lw=1.5, color="#171717"))
    axis.set(xticks=np.arange(len(BIN_LABELS)), xticklabels=BIN_LABELS,
             yticks=np.arange(len(STATIONARY_LABELS)), yticklabels=STATIONARY_LABELS,
             xlabel=r"Stationary bins in $y=(x-x_r)\sqrt{r(r+2\gamma)}/v$", title=title)
    plt.setp(axis.get_xticklabels(), rotation=34, ha="right", rotation_mode="anchor", fontsize=9)
    axis.tick_params(length=0)
    return image


def phase_panel(axis, cases, names, labels, title):
    for i, name in enumerate(names):
        result = cases[name]["metrics"]["difference"]
        axis.errorbar(result["estimate"], i, xerr=2 * result["se"], fmt="o", ms=5,
                      color="#1b6a83", capsize=3, label="Simulation ± 2 SE" if i == 0 else None)
        axis.scatter(result["reference"], i, marker="D", facecolors="none", edgecolors="#93361b",
                     s=43, zorder=4, label="Analytical" if i == 0 else None)
    axis.axvline(0, color="#535a66", lw=1, ls="--")
    axis.set(yticks=np.arange(len(names)), yticklabels=labels, xlabel=r"$\Delta=T(r)-T(0)$", title=title)
    axis.invert_yaxis()
    axis.grid(axis="x", alpha=0.20)
    axis.spines[["right", "top"]].set_visible(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=NOTES / "monte_carlo_results.json")
    parser.add_argument("--followup", type=Path, default=NOTES / "monte_carlo_followup.json")
    parser.add_argument("--output", type=Path, default=NOTES / "monte_carlo_validation.png")
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))["cases"]
    followup = json.loads(args.followup.read_text(encoding="utf-8"))["cases"]
    cases = {case["id"]: case for case in baseline + followup}

    plt.rcParams.update({"font.size": 10, "axes.titleweight": "bold", "axes.labelcolor": "#263347"})
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.5), layout="constrained", gridspec_kw={"height_ratios": [1, 1.25]})
    colors = stationary_panel(axes[0, 0], baseline, "A   Stationary distribution · primary run")
    stationary_panel(axes[0, 1], followup, "B   Stationary distribution · independent follow-up")
    fig.colorbar(colors, ax=axes[0, :], shrink=0.83, pad=0.02, label="Signed error / SE")
    phase_panel(axes[1, 0], cases, PHASE_NAMES[:5], PHASE_LABELS[:5], "C   Continuous and first-order transitions")
    phase_panel(axes[1, 1], cases,
                ("tricritical_A", "tricritical_A_followup", "tricritical_B", "tricritical_B_followup"),
                ("A · primary", "A · follow-up", "B · primary", "B · follow-up"),
                "D   Resolution at the two tricritical anchors")
    axes[1, 0].legend(loc="upper right", frameon=False)
    axes[1, 1].ticklabel_format(axis="x", style="sci", scilimits=(-3, -3))
    fig.suptitle("Event-driven Monte Carlo validation of 1D RTP resetting", fontsize=17, fontweight="bold")
    fig.savefig(args.output, dpi=210, facecolor="white")


if __name__ == "__main__":
    main()
