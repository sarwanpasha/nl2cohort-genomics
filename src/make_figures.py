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

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
})

SHORT = {
    "Tempus-Style Baseline": "Tempus-style\nbaseline",
    "Ablation 1: + Ontology Grounding": "+ Ontology\ngrounding",
    "Ablation 2: + Span Arbitration & OOS Gate": "+ Span arbitration\n& scope gate",
    "GenCohort-Compiler (Full)": "GenCohort-Compiler\n(full)",
}


def ablation_figure(runs):
    labels = [SHORT[r["model"]] for r in runs]
    series = [
        ("Overall filter F1", [r["overall"]["f1"] for r in runs], "#4C72B0"),
        ("Exact filter match", [r["exact_filter_match_rate"] for r in runs], "#55A868"),
        ("Exact patient-set execution", [r["exec_exact_patient_set_acc"] for r in runs], "#C44E52"),
    ]
    x = np.arange(len(labels))
    w = 0.26
    fig, ax = plt.subplots(figsize=(9.5, 5.4), dpi=200)
    for i, (name, vals, color) in enumerate(series):
        bars = ax.bar(x + (i - 1) * w, vals, w, label=name, color=color, edgecolor="white", linewidth=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}" if v < 1 else "1.000",
                    ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score (held-out test queries)")
    ax.set_title("Ablation ladder on 100 held-out cohort queries", fontsize=13, pad=12)
    ax.legend(loc="upper left", frameon=False, ncol=3, bbox_to_anchor=(0.0, 1.0))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.text(0.5, 0.015, "Patient-grain EXISTS / NOT EXISTS SQL compilation raises exact patient-set execution from 65.6% to 93.3% (+27.8 pp) with identical filter predictions.",
             ha="center", va="bottom", fontsize=9, color="#333333")
    fig.savefig(FIG_DIR / "ablation_execution.png")
    plt.close(fig)


def per_filter_figure(results):
    base, full = results["runs"][0], results["runs"][-1]
    published = results["tempus_published_reference"]
    cats = list(base["per_filter"].keys())
    pretty = {
        "primary_diagnosis": "Primary\nDiagnosis",
        "somatic_variant_genes": "Somatic\nVariant Genes",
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
    fig, ax = plt.subplots(figsize=(11, 5.4), dpi=200)
    for i, (name, vals, color) in enumerate([
        ("Tempus published F1 (their beta data)", t, "#B0B0B0"),
        ("Tempus-style baseline (this benchmark)", b, "#4C72B0"),
        ("GenCohort-Compiler (this benchmark)", o, "#C44E52"),
    ]):
        bars = ax.bar(x + (i - 1) * w, vals, w, label=name, color=color, edgecolor="white", linewidth=0.6)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8)
    dna = cats.index("dna_modality")
    ax.axvspan(dna - 0.5, dna + 0.5, color="#F2C14E", alpha=0.18, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels([pretty[c] for c in cats])
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("F1")
    ax.set_title("Per-filter F1 by category (DNA Modality highlighted)", fontsize=13, pad=12)
    ax.legend(loc="upper left", frameon=False, ncol=3, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "per_filter_f1.png")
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
