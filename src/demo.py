#!/usr/bin/env python3
"""CLI demo: run a natural-language cohort query through the baseline and GenCohort-Compiler.

Usage:
    python -m src.demo "Lung cancer patients with EGFR mutation who received first-line targeted therapy."
    python -m src.demo            # runs a few built-in example queries
"""

import sys

import duckdb

from .baseline_tempus import TempusStyleBaseline
from .benchmark_data import FILTER_CATEGORIES, get_benchmark
from .evaluate import DB_PATH
from .gencohort_compiler import GenCohortCompiler

EXAMPLES = [
    "Find patients with lung cancer who received chemotherapy as a first-line treatment.",
    "Melanoma patients treated with a BRAF inhibitor in first line.",
    "Colorectal cancer patients with APC mutation who are KRAS wild-type and NRAS wild-type.",
    "Patients with circulating tumor DNA panel testing and TP53 mutation.",
    "Show patients with overall survival greater than 36 months and ECOG status 0.",
]


def fmt_filters(filters):
    parts = [f"{c}={filters[c]}" for c in FILTER_CATEGORIES if filters.get(c)]
    return "; ".join(parts) if parts else "(no filters)"


def run_query(query, baseline, compiler, con):
    print("=" * 100)
    print("Query:", query)
    for name, model in [("Tempus-style baseline", baseline), ("GenCohort-Compiler", compiler)]:
        pred = model.predict(query)
        print(f"\n  [{name}] in_scope={pred['in_scope']}")
        print("   filters:", fmt_filters(pred["pred_filters"]))
        if pred["pred_sql"]:
            n = con.execute(f"SELECT COUNT(*) FROM ({pred['pred_sql']})").fetchone()[0]
            print("   SQL:", pred["pred_sql"])
            print(f"   patients matched: {n}")


def main():
    train = [c for c in get_benchmark() if c["split"] == "train"]
    baseline, compiler = TempusStyleBaseline(), GenCohortCompiler()
    baseline.fit(train)
    compiler.fit(train)
    con = duckdb.connect(DB_PATH, read_only=True)
    queries = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else EXAMPLES
    for q in queries:
        run_query(q, baseline, compiler, con)
    con.close()


if __name__ == "__main__":
    main()
