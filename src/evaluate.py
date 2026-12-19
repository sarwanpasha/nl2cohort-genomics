#!/usr/bin/env python3
"""
Rigorous held-out evaluation & ablation suite comparing:
  1. Tempus-Style Baseline (decoupled parallel per-filter extractors + naive SQL)
  2. Ablation A: + Biomedical Ontology Grounding (no span arbitration, no OOS gate, naive SQL)
  3. Ablation B: + Joint Cross-Filter Span Arbitration & OOS Gate (naive SQL)
  4. Full GenCohort-Compiler (+ Scoped Boolean AST + Execution-Verified Patient-Grain SQL)

Evaluates on the strictly held-out 100-query test split (90 in-scope + 10 out-of-scope).
"""

import json
from pathlib import Path
import time
from collections import defaultdict
import duckdb
try:
    from benchmark_data import FILTER_CATEGORIES, get_benchmark
    from baseline_tempus import TempusStyleBaseline
    from gencohort_compiler import GenCohortCompiler
except ImportError:  # package import
    from .benchmark_data import FILTER_CATEGORIES, get_benchmark
    from .baseline_tempus import TempusStyleBaseline
    from .gencohort_compiler import GenCohortCompiler

DB_PATH = str(Path(__file__).resolve().parents[1] / "data/cohort.duckdb")
RESULTS_PATH = str(Path(__file__).resolve().parents[1] / "results.json")

TEMPUS_PUBLISHED = {
    "Overall": {"precision": 0.775, "recall": 0.820, "f1": 0.797, "accuracy": 0.663},
    "primary_diagnosis": {"precision": 0.886, "recall": 0.986, "f1": 0.933, "accuracy": 0.875},
    "somatic_variant_genes": {"precision": 0.774, "recall": 0.960, "f1": 0.857, "accuracy": 0.750},
    "dna_modality": {"precision": 0.458, "recall": 0.880, "f1": 0.603, "accuracy": 0.431},
    "biopsy_modality": {"precision": 0.625, "recall": 0.909, "f1": 0.741, "accuracy": 0.588},
    "rna_modality": {"precision": 0.826, "recall": 0.864, "f1": 0.844, "accuracy": 0.731},
    "line_of_therapy": {"precision": 1.000, "recall": 0.714, "f1": 0.833, "accuracy": 0.714},
    "drug_class": {"precision": 1.000, "recall": 0.750, "f1": 0.857, "accuracy": 0.750},
    "tumor_stage": {"precision": 0.667, "recall": 0.857, "f1": 0.750, "accuracy": 0.600},
}


def prf1(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / (tp + fp) if (tp + fp) else 1.0
    r = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    acc = tp / (tp + fp + fn) if (tp + fp + fn) else 1.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4), "accuracy": round(acc, 4)}


def canonicalize_ast(ast):
    if ast is None:
        return None
    if "op" in ast:
        children = [canonicalize_ast(c) for c in ast["children"]]
        children.sort(key=lambda x: json.dumps(x, sort_keys=True))
        return {"op": ast["op"], "children": children}
    return {"category": ast["category"], "value": ast["value"], "negated": bool(ast.get("negated", False))}


def evaluate_model(name: str, model, test_cases: list[dict], con: duckdb.DuckDBPyConnection) -> dict:
    cat_counts = {c: {"tp": 0, "fp": 0, "fn": 0} for c in FILTER_CATEGORIES}
    tot_tp = tot_fp = tot_fn = 0
    exact_filter_matches = 0
    exact_ast_matches = 0
    in_scope_total = 0
    exec_exact_matches = 0
    exec_jaccards = []
    sql_errors = 0

    oos_tp = oos_fp = oos_fn = 0
    by_category = defaultdict(lambda: {"n": 0, "exact_filter": 0, "exec_exact": 0, "jaccard_sum": 0.0})
    errors = []

    t0 = time.perf_counter()
    for tc in test_cases:
        pred = model.predict(tc["query"])
        gold_f = {c: set(tc["gold_filters"][c]) for c in FILTER_CATEGORIES}
        pred_f = {c: set(pred["pred_filters"][c]) for c in FILTER_CATEGORIES}

        # OOS metrics
        gold_oos = not tc["in_scope"]
        pred_oos = not pred["in_scope"]
        if gold_oos and pred_oos:
            oos_tp += 1
        elif (not gold_oos) and pred_oos:
            oos_fp += 1
        elif gold_oos and (not pred_oos):
            oos_fn += 1

        # Per-filter TP/FP/FN across ALL 80 test queries (including OOS where gold is empty!)
        all_match = True
        for c in FILTER_CATEGORIES:
            tp = len(gold_f[c] & pred_f[c])
            fp = len(pred_f[c] - gold_f[c])
            fn = len(gold_f[c] - pred_f[c])
            cat_counts[c]["tp"] += tp
            cat_counts[c]["fp"] += fp
            cat_counts[c]["fn"] += fn
            tot_tp += tp
            tot_fp += fp
            tot_fn += fn
            if gold_f[c] != pred_f[c]:
                all_match = False

        if all_match:
            exact_filter_matches += 1
        if canonicalize_ast(tc["gold_ast"]) == canonicalize_ast(pred["pred_ast"]):
            exact_ast_matches += 1

        qcat = tc["category"]
        by_category[qcat]["n"] += 1
        if all_match:
            by_category[qcat]["exact_filter"] += 1

        # DuckDB Execution evaluation on in-scope queries
        if tc["in_scope"]:
            in_scope_total += 1
            gold_set = {r[0] for r in con.execute(tc["gold_sql"]).fetchall()}
            pred_set = set()
            if pred["pred_sql"]:
                try:
                    pred_set = {r[0] for r in con.execute(pred["pred_sql"]).fetchall()}
                except Exception:
                    sql_errors += 1
                    pred_set = set()
            if gold_set == pred_set:
                exec_exact_matches += 1
                by_category[qcat]["exec_exact"] += 1
                jac = 1.0
            else:
                union = gold_set | pred_set
                jac = len(gold_set & pred_set) / len(union) if union else 0.0
            exec_jaccards.append(jac)
            by_category[qcat]["jaccard_sum"] += jac

            if not all_match or gold_set != pred_set:
                errors.append({
                    "id": tc["id"],
                    "category": qcat,
                    "query": tc["query"],
                    "gold_filters": {k: v for k, v in tc["gold_filters"].items() if v},
                    "pred_filters": {k: v for k, v in pred["pred_filters"].items() if v},
                    "gold_n": len(gold_set),
                    "pred_n": len(pred_set),
                    "jaccard": round(jac, 4),
                })
        else:
            if not all_match:
                errors.append({
                    "id": tc["id"],
                    "category": qcat,
                    "query": tc["query"],
                    "gold_filters": {},
                    "pred_filters": {k: v for k, v in pred["pred_filters"].items() if v},
                    "gold_n": 0,
                    "pred_n": -1,
                    "jaccard": 0.0,
                })

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    per_filter = {c: prf1(**cat_counts[c]) for c in FILTER_CATEGORIES}
    overall = prf1(tot_tp, tot_fp, tot_fn)
    oos_metrics = prf1(oos_tp, oos_fp, oos_fn)

    cat_summary = {}
    for qcat, d in by_category.items():
        n = d["n"]
        cat_summary[qcat] = {
            "n": n,
            "exact_filter_acc": round(d["exact_filter"] / n, 4),
            "exec_exact_acc": round(d["exec_exact"] / n, 4) if qcat != "out_of_scope" else round(d["exact_filter"] / n, 4),
            "mean_jaccard": round(d["jaccard_sum"] / n, 4) if qcat != "out_of_scope" else None,
        }

    return {
        "model": name,
        "test_queries": len(test_cases),
        "in_scope_queries": in_scope_total,
        "overall": overall,
        "per_filter": per_filter,
        "exact_filter_match_rate": round(exact_filter_matches / len(test_cases), 4),
        "exact_ast_match_rate": round(exact_ast_matches / len(test_cases), 4),
        "exec_exact_patient_set_acc": round(exec_exact_matches / in_scope_total, 4),
        "exec_mean_jaccard": round(sum(exec_jaccards) / len(exec_jaccards), 4),
        "sql_errors": sql_errors,
        "oos_detection": oos_metrics,
        "by_query_category": cat_summary,
        "avg_latency_ms": round(elapsed_ms / len(test_cases), 3),
        "error_count": len(errors),
        "sample_errors": errors[:15],
    }


def main():
    cases = get_benchmark()
    train_cases = [c for c in cases if c["split"] == "train"]
    test_cases = [c for c in cases if c["split"] == "test"]
    con = duckdb.connect(DB_PATH, read_only=True)

    models = [
        ("Tempus-Style Baseline", TempusStyleBaseline()),
        ("Ablation 1: + Ontology Grounding", GenCohortCompiler(DB_PATH, use_ontology=True, use_span_arbitration=False, use_oos_gate=False, use_patient_grain_sql=False)),
        ("Ablation 2: + Span Arbitration & OOS Gate", GenCohortCompiler(DB_PATH, use_ontology=True, use_span_arbitration=True, use_oos_gate=True, use_patient_grain_sql=False)),
        ("GenCohort-Compiler (Full)", GenCohortCompiler(DB_PATH, use_ontology=True, use_span_arbitration=True, use_oos_gate=True, use_patient_grain_sql=True)),
    ]

    results = {"tempus_published_reference": TEMPUS_PUBLISHED, "runs": []}
    for name, m in models:
        m.fit(train_cases)
        res = evaluate_model(name, m, test_cases, con)
        results["runs"].append(res)

    con.close()
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)

    print(f"=== HEAD-TO-HEAD SUMMARY ({len(test_cases)} HELD-OUT TEST QUERIES) ===")
    print(f"{'Model':<42} {'Overall F1':>10} {'DNA Mod F1':>10} {'Exact Flt':>10} {'Exec Exact':>10} {'Jaccard':>8} {'OOS F1':>8} {'ms/q':>7}")
    print("-" * 112)
    for r in results["runs"]:
        print(
            f"{r['model']:<42} "
            f"{r['overall']['f1']:>10.4f} "
            f"{r['per_filter']['dna_modality']['f1']:>10.4f} "
            f"{r['exact_filter_match_rate']:>10.4f} "
            f"{r['exec_exact_patient_set_acc']:>10.4f} "
            f"{r['exec_mean_jaccard']:>8.4f} "
            f"{r['oos_detection']['f1']:>8.4f} "
            f"{r['avg_latency_ms']:>7.2f}"
        )

    print("\n=== PER-FILTER COMPARISON: TEMPUS PUBLISHED vs BASELINE vs GENCOHORT-COMPILER ===")
    base = results["runs"][0]
    full = results["runs"][-1]
    print(f"{'Filter':<24} {'Tempus F1':>10} {'Base P/R/F1':>22} {'Ours P/R/F1':>22}")
    print("-" * 82)
    for c in FILTER_CATEGORIES:
        tp = TEMPUS_PUBLISHED[c]["f1"]
        b = base["per_filter"][c]
        o = full["per_filter"][c]
        print(f"{c:<24} {tp:>10.3f} {b['precision']:>6.3f}/{b['recall']:>6.3f}/{b['f1']:>6.3f}   {o['precision']:>6.3f}/{o['recall']:>6.3f}/{o['f1']:>6.3f}")

    print(f"\nFull GenCohort-Compiler remaining errors: {full['error_count']}")
    for e in full["sample_errors"]:
        print("  ERR:", e["id"], e["category"], "|", e["query"])
        print("     gold:", e["gold_filters"], "pred:", e["pred_filters"], f"gold_n={e['gold_n']} pred_n={e['pred_n']}")


if __name__ == "__main__":
    main()
