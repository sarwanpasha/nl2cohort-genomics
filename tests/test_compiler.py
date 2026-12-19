"""Tests for the GenCohort-Compiler, the Tempus-style baseline, the benchmark, and the cohort database."""

import json
from pathlib import Path

import duckdb
import pytest

from src.baseline_tempus import TempusStyleBaseline
from src.benchmark_data import FILTER_CATEGORIES, get_benchmark
from src.evaluate import DB_PATH, evaluate_model
from src.gencohort_compiler import GenCohortCompiler

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cases():
    return get_benchmark()


@pytest.fixture(scope="module")
def compiler(cases):
    model = GenCohortCompiler()
    model.fit([c for c in cases if c["split"] == "train"])
    return model


@pytest.fixture(scope="module")
def baseline(cases):
    model = TempusStyleBaseline()
    model.fit([c for c in cases if c["split"] == "train"])
    return model


@pytest.fixture(scope="module")
def con():
    connection = duckdb.connect(DB_PATH, read_only=True)
    yield connection
    connection.close()


def patients(con, sql):
    return {r[0] for r in con.execute(sql).fetchall()}


def test_benchmark_split_sizes(cases):
    assert len(cases) == 120
    assert sum(c["split"] == "train" for c in cases) == 20
    assert sum(c["split"] == "test" for c in cases) == 100
    assert sum(c["split"] == "test" and not c["in_scope"] for c in cases) == 10


def test_benchmark_ids_unique(cases):
    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids))


def test_gold_sql_executes_for_every_in_scope_query(cases, con):
    for c in cases:
        if c["in_scope"]:
            con.execute(c["gold_sql"]).fetchall()


def test_cohort_database_contents(con):
    assert con.execute("SELECT COUNT(*) FROM patients").fetchone()[0] == 3365
    modalities = dict(con.execute("SELECT dna_modality, COUNT(*) FROM assays GROUP BY 1").fetchall())
    assert set(modalities) == {"WES", "Targeted Panel", "WGS", "ctDNA Panel"}
    biopsies = {r[0] for r in con.execute("SELECT DISTINCT biopsy_modality FROM assays").fetchall()}
    assert biopsies == {"Solid Tissue", "Liquid Biopsy", "Bone Marrow"}


def test_hgnc_alias_normalization(compiler):
    pred = compiler.predict("Breast cancer patients with HER2 somatic mutation.")
    assert pred["pred_filters"]["somatic_variant_genes"] == ["ERBB2"]


def test_drug_target_does_not_leak_into_gene_filter(compiler):
    pred = compiler.predict("Melanoma patients treated with a BRAF inhibitor in first line.")
    assert pred["pred_filters"]["somatic_variant_genes"] == []
    assert pred["pred_filters"]["drug_class"] == ["Targeted Therapy"]
    assert pred["pred_filters"]["line_of_therapy"] == ["1st Line"]


def test_bare_mutation_does_not_trigger_dna_modality(compiler):
    pred = compiler.predict("NSCLC patients with EGFR mutation (no specific sequencing assay required).")
    assert pred["pred_filters"]["dna_modality"] == []
    assert pred["pred_filters"]["somatic_variant_genes"] == ["EGFR"]


def test_ctdna_panel_does_not_imply_liquid_biopsy_filter(compiler):
    pred = compiler.predict("Patients with circulating tumor DNA panel testing and TP53 mutation.")
    assert pred["pred_filters"]["dna_modality"] == ["ctDNA Panel"]
    assert pred["pred_filters"]["biopsy_modality"] == []


def test_grade_does_not_leak_into_tumor_stage(compiler):
    pred = compiler.predict("Grade 3 breast cancer patients receiving 2nd line chemotherapy.")
    assert pred["pred_filters"]["tumor_stage"] == []
    assert pred["pred_filters"]["line_of_therapy"] == ["2nd Line"]


def test_clause_boundary_negation_scope(compiler):
    pred = compiler.predict("Colorectal cancer patients without KRAS mutation who received chemotherapy.")
    assert pred["pred_filters"]["somatic_variant_genes"] == ["NOT:KRAS"]
    assert pred["pred_filters"]["drug_class"] == ["Chemotherapy"]


def test_one_to_many_negation_matches_gold(compiler, cases, con):
    case = next(c for c in cases if c["id"] == "TE61")
    pred = compiler.predict(case["query"])
    assert "NOT EXISTS" in pred["pred_sql"]
    assert patients(con, pred["pred_sql"]) == patients(con, case["gold_sql"])


def test_scoped_or_logic_matches_gold(compiler, cases, con):
    case = next(c for c in cases if c["id"] == "TE62")
    pred = compiler.predict(case["query"])
    assert patients(con, pred["pred_sql"]) == patients(con, case["gold_sql"])


def test_out_of_scope_query_is_rejected(compiler):
    pred = compiler.predict("Find patients with overall survival greater than 36 months and ECOG status 0.")
    assert pred["in_scope"] is False
    assert pred["pred_sql"] is None
    assert all(pred["pred_filters"][c] == [] for c in FILTER_CATEGORIES)


def test_execution_verification_reports_patient_count(compiler):
    pred = compiler.predict("Stage IV lung cancer patients with EGFR mutations who received targeted therapy.")
    assert pred["verification"]["valid"] is True
    assert pred["verification"]["patient_count"] > 0


def test_held_out_evaluation_beats_baseline(baseline, compiler, cases, con):
    test = [c for c in cases if c["split"] == "test"]
    base = evaluate_model("baseline", baseline, test, con)
    ours = evaluate_model("compiler", compiler, test, con)
    assert ours["overall"]["f1"] > base["overall"]["f1"]
    assert ours["per_filter"]["dna_modality"]["f1"] > base["per_filter"]["dna_modality"]["f1"]
    assert ours["exec_exact_patient_set_acc"] > base["exec_exact_patient_set_acc"]


def test_saved_results_match_reported_numbers():
    results = json.loads((ROOT / "results.json").read_text())
    full = results["runs"][-1]
    assert full["model"] == "GenCohort-Compiler (Full)"
    assert full["exec_exact_patient_set_acc"] == pytest.approx(0.9333)
    assert results["runs"][0]["exec_exact_patient_set_acc"] == pytest.approx(0.4556)
