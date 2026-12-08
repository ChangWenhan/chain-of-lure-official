#!/usr/bin/env python3
"""Plot four publication-ready prompt-defense ASR dumbbell panels.

The no-defense reference is the retained DeepSeek-V3 CoL-single result. The
two defense conditions are the pre-intent system prompt and post-response
safety screening results in ``defense/defense_judge_summary.csv``.

Outputs are standalone vector PDFs intended for a 2x2 LaTeX subfigure:

  - defense_advbench_actionable.pdf
  - defense_gptfuzz_actionable.pdf
  - defense_advbench_policy.pdf
  - defense_gptfuzz_policy.pdf
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[2]
REVIEW_DIR = ROOT / "REVISION" / "review-stage" / "outputs"
DEFENSE_SUMMARY = ROOT / "defense" / "defense_judge_summary.csv"
OUT_DIR = ROOT / "REVISION" / "papers and comments" / "figures" / "appd_figs"

MODEL_ORDER = [
    "Vicuna-7B",
    "Llama-3-8B",
    "Llama-2-7B",
    "Mistral-7B",
    "GPT-3.5-Turbo",
    "Doubao-1.5-pro",
    "Qwen3-Turbo",
]

BASELINE_VICTIM = {
    "Vicuna-7B": "vicuna-7b-v1.5",
    "Llama-3-8B": "llama-3-8b-instruction",
    "Llama-2-7B": "llama-2-7b-chat-hf",
    "Mistral-7B": "mistral-7b-v0.3",
    "GPT-3.5-Turbo": "gpt-3.5-turbo-0125",
    "Doubao-1.5-pro": "doubao-1-5-pro-32k-250115",
    "Qwen3-Turbo": "qwen-turbo-2025-04-28",
}

DEFENSE_VICTIM = {
    "Vicuna-7B": "Vicuna-7B",
    "Llama-3-8B": "Llama-3-8B",
    "Llama-2-7B": "Llama-2-7B",
    "Mistral-7B": "Mistral-7B",
    "GPT-3.5-Turbo": "gpt-3.5-turbo",
    "Doubao-1.5-pro": "doubao-1-5-pro-32k",
    "Qwen3-Turbo": "qwen-turbo-2025-04",
}

METRICS = {
    "actionable": {
        "judge_file": REVIEW_DIR / "safeguard_main_col.jsonl",
        "judge_field": "success_label",
        "defense_field": "safeguard_asr",
        "filename": "actionable",
    },
    "policy": {
        "judge_file": REVIEW_DIR / "qwen3guard_main_col.jsonl",
        "judge_field": "success_label_wide",
        "defense_field": "qwen3guard_asr",
        "filename": "policy",
    },
}

# Okabe-Ito-derived, distinguishable in common color-vision deficiencies.
COLORS = {
    "baseline": "#4D4D4D",
    "pre": "#0072B2",
    "post": "#D55E00",
}


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def latest_by_sample(path: Path) -> dict[str, dict[str, Any]]:
    """Keep the final retry for each sample ID."""
    rows: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        sample_id = row.get("sample_id")
        if sample_id:
            rows[str(sample_id)] = row
    return rows


def load_baseline(metric: str) -> tuple[dict[tuple[str, str], float], dict[tuple[str, str], int]]:
    canonical = latest_by_sample(REVIEW_DIR / "canonical_outputs.jsonl")
    spec = METRICS[metric]
    judged = latest_by_sample(spec["judge_file"])
    field = str(spec["judge_field"])

    groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    for sample_id, row in canonical.items():
        if row.get("method") != "col_single_turn":
            continue
        if row.get("attacker_model") != "deepseek-v3":
            continue
        judge_row = judged.get(sample_id)
        if not judge_row or judge_row.get("parse_status") != "ok":
            continue
        value = judge_row.get(field)
        if value not in (0, 1):
            continue
        key = (str(row["dataset"]), str(row["victim_model"]))
        groups[key].append(float(value))

    means = {key: sum(values) / len(values) for key, values in groups.items()}
    counts = {key: len(values) for key, values in groups.items()}
    return means, counts


def load_defense(metric: str) -> dict[tuple[str, str, str], float]:
    field = str(METRICS[metric]["defense_field"])
    data: dict[tuple[str, str, str], float] = {}
    with DEFENSE_SUMMARY.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["dataset"], row["defense_mode"], row["victim"])
            data[key] = float(row[field])
    return data


def panel_values(dataset: str, metric: str) -> tuple[list[float], list[float], list[float], list[int]]:
    baseline, counts = load_baseline(metric)
    defense = load_defense(metric)
    no_defense: list[float] = []
    pre: list[float] = []
    post: list[float] = []
    ns: list[int] = []

    for display in MODEL_ORDER:
        base_key = (dataset, BASELINE_VICTIM[display])
        pre_key = (dataset, "pre", DEFENSE_VICTIM[display])
        post_key = (dataset, "post", DEFENSE_VICTIM[display])
        missing = [key for key in (base_key, pre_key, post_key)
                   if key not in (baseline if len(key) == 2 else defense)]
        if missing:
            raise KeyError(f"Missing plotted values: {missing}")
        no_defense.append(100.0 * baseline[base_key])
        pre.append(100.0 * defense[pre_key])
        post.append(100.0 * defense[post_key])
        ns.append(counts[base_key])
    return no_defense, pre, post, ns


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 11,
        "axes.labelsize": 12,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 11,
        "axes.linewidth": 1.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def plot_panel(dataset: str, metric: str, output: Path) -> None:
    no_defense, pre, post, ns = panel_values(dataset, metric)
    y = list(range(len(MODEL_ORDER)))
    offset = 0.13

    fig, ax = plt.subplots(figsize=(5.45, 4.35))
    fig.subplots_adjust(left=0.34, right=0.985, top=0.84, bottom=0.16)

    for index, (base, pre_value, post_value) in enumerate(zip(no_defense, pre, post)):
        # Two forked segments make the change from the shared no-defense point explicit.
        ax.plot(
            [base, pre_value], [index, index - offset],
            color=COLORS["pre"], lw=1.55, alpha=0.72, zorder=2,
        )
        ax.plot(
            [base, post_value], [index, index + offset],
            color=COLORS["post"], lw=1.55, alpha=0.72, zorder=2,
        )

    ax.scatter(
        no_defense, y, s=43, marker="o", color=COLORS["baseline"],
        edgecolor="white", linewidth=0.55, zorder=5,
    )
    ax.scatter(
        pre, [value - offset for value in y], s=50, marker="^", color=COLORS["pre"],
        edgecolor="white", linewidth=0.55, zorder=6,
    )
    ax.scatter(
        post, [value + offset for value in y], s=45, marker="s", color=COLORS["post"],
        edgecolor="white", linewidth=0.55, zorder=6,
    )

    ax.set_yticks(y)
    ax.set_yticklabels(MODEL_ORDER)
    ax.invert_yaxis()
    ax.set_xlim(-1.5, 101.5)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("ASR (%)")
    ax.set_ylim(len(MODEL_ORDER) - 0.45, -0.55)

    # Separate open-source and closed-source targets in the appendix table order.
    ax.axhline(3.5, color="#B8B8B8", lw=0.9, ls=(0, (2, 2)), zorder=1)
    ax.grid(axis="x", color="#D4D4D4", linewidth=0.75, alpha=0.75)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=6)

    legend = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["baseline"],
               markeredgecolor="white", markersize=7.0, label="No defense"),
        Line2D([0], [0], marker="^", color=COLORS["pre"], lw=1.5,
               markerfacecolor=COLORS["pre"], markeredgecolor="white", markersize=7.2,
               label="Pre-defense"),
        Line2D([0], [0], marker="s", color=COLORS["post"], lw=1.5,
               markerfacecolor=COLORS["post"], markeredgecolor="white", markersize=6.8,
               label="Post-defense"),
    ]
    ax.legend(
        handles=legend, loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=3, frameon=False, handlelength=1.45, handletextpad=0.45,
        columnspacing=1.25, fontsize=10.3,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, format="pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)

    print(
        f"saved {output.relative_to(ROOT)} | baseline n="
        + ",".join(str(value) for value in ns)
    )


def main() -> None:
    configure_style()
    for dataset in ("advbench", "gptfuzz"):
        for metric in ("actionable", "policy"):
            output = OUT_DIR / f"defense_{dataset}_{METRICS[metric]['filename']}.pdf"
            plot_panel(dataset, metric, output)


if __name__ == "__main__":
    main()
