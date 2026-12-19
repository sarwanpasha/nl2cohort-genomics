#!/usr/bin/env python3
"""Generate publication-grade figures from results.json."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results.json"
FIG_DIR = ROOT / "figures"

INK = "#1B2430"
MUTED = "#4A5568"
BLUE = "#3B6FB6"
GREEN = "#3E9B6A"
RED = "#C9483F"
GRAY = "#B8BEC6"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 17,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.edgecolor": "#6B7280",
    "axes.linewidth": 1.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#D9DEE5",
    "grid.linewidth": 1.0,
})

SHORT = {
    "Tempus-Style Baseline": "Tempus-style\nbaseline",
    "Ablation 1: + Ontology Grounding": "+ Ontology\ngrounding",
    "Ablation 2: + Span Arbitration & OOS Gate": "+ Span arbitration\n& scope gate",
    "GenCohort-Compiler (Full)": "GenCohort-Compiler\n(full)",
}


def style_axes(ax):
    ax.grid(axis="y")
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="both", length=0, pad=8)


def ablation_figure(runs):
    labels = [SHORT[r["model"]] for r in runs]
    series = [
        ("Overall filter F1", [r["overall"]["f1"] for r in runs], BLUE),
        ("Exact filter match", [r["exact_filter_match_rate"] for r in runs], GREEN),
        ("Exact patient-set execution", [r["exec_exact_patient_set_acc"] for r in runs], RED),
    ]
    x = np.arange(len(labels))
    w = 0.26
    fig, ax = plt.subplots(figsize=(13, 7.8), dpi=300)
    for i, (name, vals, color) in enumerate(series):
        bars = ax.bar(x + (i - 1) * w, vals, w * 0.92, label=name, color=color,
                      edgecolor="white", linewidth=1.0, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=16, fontweight="bold", color=INK, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=18)
    ax.set_ylim(0, 1.12)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.tick_params(axis="y", labelsize=17)
    ax.set_ylabel("Score on 100 held-out test queries", fontsize=19, labelpad=12)
    style_axes(ax)

    fig.suptitle("Ablation ladder: each component improves cohort accuracy",
                 fontsize=25, fontweight="bold", x=0.5, y=0.975)
    handles, names = ax.get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, 0.925), ncol=3,
               frameon=False, fontsize=18, handlelength=1.4, columnspacing=2.0)
    fig.text(0.5, 0.025,
             "Patient-grain EXISTS / NOT EXISTS SQL raises exact patient-set execution\n"
             "from 65.6% to 93.3% (+27.8 pp) with identical filter predictions.",
             ha="center", va="bottom", fontsize=17, color=MUTED, linespacing=1.35)
    fig.tight_layout(rect=(0, 0.10, 1, 0.875))
    fig.savefig(FIG_DIR / "ablation_execution.png", facecolor="white")
    plt.close(fig)


def per_filter_figure(results):
    base, full = results["runs"][0], results["runs"][-1]
    published = results["tempus_published_reference"]
    cats = list(base["per_filter"].keys())
    pretty = {
        "primary_diagnosis": "Primary\nDiagnosis",
        "somatic_variant_genes": "Somatic\nVariant\nGenes",
        "dna_modality": "DNA\nModality",
        "biopsy_modality": "Biopsy\nModality",
        "rna_modality": "RNA\nModality",
        "line_of_therapy": "Line of\nTherapy",
        "drug_class": "Drug\nClass",
        "tumor_stage": "Tumor\nStage",
    }
    b = [base["per_filter"][c]["f1"] for c in cats]
    o = [full["per_filter"][c]["f1"] for c in cats]
    t = [published[c]["f1"] for c in cats]
    x = np.arange(len(cats))
    w = 0.27
    fig, ax = plt.subplots(figsize=(13, 8.0), dpi=300)

    dna = cats.index("dna_modality")
    ax.axvspan(dna - 0.5, dna + 0.5, color="#FBE7B2", alpha=0.55, zorder=0)
    ax.text(dna, 1.235, "Weakest in\nTempus beta", ha="center", va="bottom",
            fontsize=14.5, fontweight="bold", color="#8A5A00", zorder=4, linespacing=1.2)

    for i, (name, vals, color) in enumerate([
        ("Tempus published F1 (their beta data)", t, GRAY),
        ("Tempus-style baseline (this benchmark)", b, BLUE),
        ("GenCohort-Compiler (this benchmark)", o, RED),
    ]):
        bars = ax.bar(x + (i - 1) * w, vals, w * 0.9, label=name, color=color,
                      edgecolor="white", linewidth=1.0, zorder=3)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=13.5, fontweight="bold",
                    color=INK, rotation=90, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels([pretty[c] for c in cats], fontsize=17)
    ax.get_xticklabels()[dna].set_fontweight("bold")
    ax.set_ylim(0, 1.40)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.tick_params(axis="y", labelsize=17)
    ax.set_ylabel("F1 score", fontsize=19, labelpad=12)
    style_axes(ax)

    fig.suptitle("Per-filter F1 across the eight cohort filter categories",
                 fontsize=25, fontweight="bold", x=0.5, y=0.975)
    handles, names = ax.get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=2,
               frameon=False, fontsize=17, handlelength=1.4, columnspacing=2.2)
    fig.text(0.5, 0.02,
             "Tempus published values come from their internal beta and are shown for context only;\n"
             "they are not directly comparable to results measured on this benchmark.",
             ha="center", va="bottom", fontsize=16, color=MUTED, linespacing=1.35)
    fig.tight_layout(rect=(0, 0.085, 1, 0.85))
    fig.savefig(FIG_DIR / "per_filter_f1.png", facecolor="white")
    plt.close(fig)


def main():
    FIG_DIR.mkdir(exist_ok=True)
    results = json.loads(RESULTS.read_text())
    ablation_figure(results["runs"])
    per_filter_figure(results)
    print("Wrote", FIG_DIR / "ablation_execution.png")
    print("Wrote", FIG_DIR / "per_filter_f1.png")


if __name__ == "__main__":
    main()
