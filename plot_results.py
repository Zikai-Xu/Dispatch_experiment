"""Generate human-readable summary figures from results.json.

Saves PNG figures to ./figures/:
  1. 1_main_comparison.png       - 2x2 comparison of completion rate, welfare, profit,
                                   and expert vs. novice surplus (with baseline marker)
  2. 2_easy_order_allocation.png - Share of easy first-offers (q_H vs. q_L) by policy
  3. 3_abandonment_sensitivity.png - Policy performance across rider abandonment rates

Usage:
    python plot_results.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


POLICY_LABELS: Dict[str, str] = {
    "0_nondisclosure_baseline": "0. Pre-Disclosure (N)",
    "0b_disclosure_fixed_dispatch": "0b. Disclosure Fixed (x=0)",
    "1a_lyft_exogenous_static": "1A. Lyft Exo. (Static Pre)",
    "1b_lyft_exogenous_retrained_het": "1B. Lyft Exo. (Retrained Het.)",
    "1c_lyft_exogenous_retrained_hom": "1C. Lyft Exo. (Retrained Hom.)",
    "2a_endogenous_rational_profit": "2A. Endogenous (Profit Opt.)",
    "2b_endogenous_rational_welfare": "2B. Endogenous (Welfare Opt.)",
    "2c_endogenous_novice_protected": "2C. Endogenous + Guardrail",
}

POLICY_COLORS: Dict[str, str] = {
    "0_nondisclosure_baseline": "#64748b",
    "0b_disclosure_fixed_dispatch": "#0ea5e9",
    "1a_lyft_exogenous_static": "#94a3b8",
    "1b_lyft_exogenous_retrained_het": "#ef4444",
    "1c_lyft_exogenous_retrained_hom": "#f59e0b",
    "2a_endogenous_rational_profit": "#6366f1",
    "2b_endogenous_rational_welfare": "#2563eb",
    "2c_endogenous_novice_protected": "#10b981",
}


def _plot_main_comparison(results: Dict[str, dict], out_dir: Path) -> Path:
    keys = [k for k in POLICY_LABELS if k in results]
    labels = [POLICY_LABELS[k] for k in keys]
    colors = [POLICY_COLORS[k] for k in keys]
    y = np.arange(len(keys))

    comp = [100.0 * results[k]["completion_rate"] for k in keys]
    sw = [results[k]["total_welfare_per_order"] for k in keys]
    pi = [results[k]["platform_profit_per_order"] for k in keys]
    exp_w = [results[k]["expert_surplus"] for k in keys]
    nov_w = [results[k]["novice_surplus"] for k in keys]
    baseline_nov = results["0_nondisclosure_baseline"]["novice_surplus"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharey=True)
    fig.suptitle(
        "Dispatch Benchmark Comparison (20,000 Out-of-Sample Orders, Abandonment = 15%)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Completion Rate (%)
    ax = axes[0, 0]
    bars = ax.barh(y, comp, color=colors, height=0.68)
    ax.set_title("Completion Rate (%)", fontweight="bold")
    ax.set_xlim(65, 104)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, comp):
        ax.text(val + 0.5, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8)

    # Panel B: Total Welfare ($/order)
    ax = axes[0, 1]
    bars = ax.barh(y, sw, color=colors, height=0.68)
    ax.set_title("Expected Total Welfare ($ / order)", fontweight="bold")
    ax.set_xlim(6.5, 11.4)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, sw):
        ax.text(val + 0.08, bar.get_y() + bar.get_height() / 2, f"${val:.2f}", va="center", fontsize=8)

    # Panel C: Platform Profit ($/order)
    ax = axes[1, 0]
    bars = ax.barh(y, pi, color=colors, height=0.68)
    ax.set_title("Platform Profit ($ / order)", fontweight="bold")
    ax.set_xlim(0.0, 2.95)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, pi):
        ax.text(val + 0.04, bar.get_y() + bar.get_height() / 2, f"${val:.2f}", va="center", fontsize=8)

    # Panel D: Expert vs. Novice Driver Surplus ($/driver)
    ax = axes[1, 1]
    h = 0.34
    ax.barh(y - h / 2, exp_w, height=h, color="#1e3a8a", label="Expert Surplus (H)")
    ax.barh(y + h / 2, nov_w, height=h, color="#0ea5e9", label="Novice Surplus (L)")
    ax.axvline(
        baseline_nov,
        color="#dc2626",
        linestyle="--",
        linewidth=1.6,
        label=f"Pre-Disclosure Novice (${baseline_nov:.2f})",
    )
    ax.set_title("Driver Net Surplus: Expert vs. Novice ($ / driver)", fontweight="bold")
    ax.set_xlim(0.0, 5.4)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=8, framealpha=0.9)

    for spine_ax in axes.ravel():
        spine_ax.spines["top"].set_visible(False)
        spine_ax.spines["right"].set_visible(False)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = out_dir / "1_main_comparison.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def _plot_easy_order_allocation(results: Dict[str, dict], out_dir: Path) -> Path:
    keys = [k for k in POLICY_LABELS if k in results]
    labels = [POLICY_LABELS[k] for k in keys]
    q_h = [results[k]["easy_share_experts_qH"] for k in keys]
    q_l = [results[k]["easy_share_novices_qL"] for k in keys]

    y = np.arange(len(keys))
    h = 0.36
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    b1 = ax.barh(y - h / 2, q_h, height=h, color="#1e3a8a", label="Experts (q_H)")
    b2 = ax.barh(y + h / 2, q_l, height=h, color="#10b981", label="Novices (q_L)")
    ax.axvline(0.40, color="#64748b", linestyle="--", linewidth=1.4, label="Population Easy Share (q = 0.40)")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 0.72)
    ax.set_xlabel("Share of First-Round Offers That Are Easy (V_E = G)", fontsize=10)
    ax.set_title("Who Gets the Easy Orders? First-Offer Allocation by Policy", fontsize=12.5, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=9, framealpha=0.92)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, val in zip(b1, q_h):
        ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8)
    for bar, val in zip(b2, q_l):
        ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8)

    plt.tight_layout()
    out_path = out_dir / "2_easy_order_allocation.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def _plot_abandonment_sensitivity(sweep: List[dict], baseline_nov: float, out_dir: Path) -> Path:
    rhos = [100.0 * row["abandon_prob"] for row in sweep]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))
    fig.suptitle(
        "Sensitivity to Rider Abandonment Probability After Round-1 Rejection",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )

    series = [
        ("exo_het", "1B. Lyft Exo. (Retrained Het.)", "#ef4444", "o"),
        ("endo_welfare", "2B. Endogenous (Welfare Opt.)", "#2563eb", "s"),
        ("endo_protected", "2C. Endogenous + Guardrail", "#10b981", "^"),
    ]

    # Completion Rate
    ax = axes[0]
    for key, label, color, marker in series:
        vals = [100.0 * row[key]["completion_rate"] for row in sweep]
        ax.plot(rhos, vals, marker=marker, color=color, linewidth=2, label=label)
    ax.set_title("Completion Rate (%)", fontweight="bold")
    ax.set_xlabel("Rider Abandonment Prob. (%)")
    ax.grid(True, linestyle="--", alpha=0.4)

    # Total Welfare
    ax = axes[1]
    for key, label, color, marker in series:
        vals = [row[key]["total_welfare"] for row in sweep]
        ax.plot(rhos, vals, marker=marker, color=color, linewidth=2, label=label)
    ax.set_title("Total Welfare ($ / order)", fontweight="bold")
    ax.set_xlabel("Rider Abandonment Prob. (%)")
    ax.grid(True, linestyle="--", alpha=0.4)

    # Novice Surplus
    ax = axes[2]
    for key, label, color, marker in series:
        vals = [row[key]["novice_surplus"] for row in sweep]
        ax.plot(rhos, vals, marker=marker, color=color, linewidth=2, label=label)
    ax.axhline(
        baseline_nov,
        color="#64748b",
        linestyle="--",
        linewidth=1.5,
        label=f"Pre-Disclosure Novice (${baseline_nov:.2f})",
    )
    ax.set_title("Novice Surplus ($ / driver)", fontweight="bold")
    ax.set_xlabel("Rider Abandonment Prob. (%)")
    ax.grid(True, linestyle="--", alpha=0.4)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[2].legend(loc="best", fontsize=8, framealpha=0.92)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = out_dir / "3_abandonment_sensitivity.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def generate_plots(results_path: Path | None = None, out_dir: Path | None = None) -> List[Path]:
    base_dir = Path(__file__).resolve().parent
    res_file = results_path if results_path is not None else (base_dir / "results.json")
    fig_dir = out_dir if out_dir is not None else (base_dir / "figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    payload = json.loads(res_file.read_text(encoding="utf-8"))
    results = payload["main_results"]
    sweep = payload.get("abandonment_sensitivity", [])
    baseline_nov = results["0_nondisclosure_baseline"]["novice_surplus"]

    saved = [
        _plot_main_comparison(results, fig_dir),
        _plot_easy_order_allocation(results, fig_dir),
    ]
    if sweep:
        saved.append(_plot_abandonment_sensitivity(sweep, baseline_nov, fig_dir))

    for p in saved:
        print(f"Saved figure: {p}")
    return saved


if __name__ == "__main__":
    generate_plots()
