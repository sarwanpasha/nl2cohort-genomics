#!/usr/bin/env python3
"""
120-query NL-to-Cohort Oncology & Genomics Benchmark Suite (20 train, 100 held-out test).

Covers all 8 Tempus Lens Cohort Builder filter categories:
  1. primary_diagnosis
  2. somatic_variant_genes
  3. dna_modality
  4. biopsy_modality
  5. rna_modality
  6. line_of_therapy
  7. drug_class
  8. tumor_stage

Plus boolean logic (AND/OR/NOT), 1-to-many negation traps, HGNC/OncoTree/RxNorm aliases,
cross-filter interference traps, and Out-of-Scope (OOS) queries.
"""

from dataclasses import dataclass, field
from typing import Any
from pathlib import Path
from pathlib import Path

import duckdb

FILTER_CATEGORIES = [
    "primary_diagnosis",
    "somatic_variant_genes",
    "dna_modality",
    "biopsy_modality",
    "rna_modality",
    "line_of_therapy",
    "drug_class",
    "tumor_stage",
]


def _p(cat: str, val: str, negated: bool = False) -> dict[str, Any]:
    return {"category": cat, "value": val, "negated": negated}


def _and(*nodes) -> dict[str, Any]:
    return {"op": "AND", "children": list(nodes)}


def _or(*nodes) -> dict[str, Any]:
    return {"op": "OR", "children": list(nodes)}


def compile_ast_to_gold_sql(ast: dict[str, Any] | None) -> str | None:
    """Compile canonical gold boolean AST to exact patient-grain DuckDB SQL."""
    if not ast:
        return None

    def compile_node(node: dict[str, Any]) -> str:
        if "op" in node:
            op = node["op"]
            parts = [compile_node(c) for c in node["children"]]
            if not parts:
                return "1=1"
            return "(" + f" {op} ".join(parts) + ")"
        cat = node["category"]
        val = node["value"].replace("'", "''")
        neg = node.get("negated", False)

        if cat == "primary_diagnosis":
            return f"p.primary_diagnosis {'!=' if neg else '='} '{val}'"
        if cat == "tumor_stage":
            return f"p.tumor_stage {'!=' if neg else '='} '{val}'"
        if cat == "dna_modality":
            ex = "NOT EXISTS" if neg else "EXISTS"
            return f"{ex} (SELECT 1 FROM assays a WHERE a.patient_id = p.patient_id AND a.dna_modality = '{val}')"
        if cat == "rna_modality":
            ex = "NOT EXISTS" if neg else "EXISTS"
            return f"{ex} (SELECT 1 FROM assays a WHERE a.patient_id = p.patient_id AND a.rna_modality = '{val}')"
        if cat == "biopsy_modality":
            ex = "NOT EXISTS" if neg else "EXISTS"
            return f"{ex} (SELECT 1 FROM assays a WHERE a.patient_id = p.patient_id AND a.biopsy_modality = '{val}')"
        if cat == "somatic_variant_genes":
            ex = "NOT EXISTS" if neg else "EXISTS"
            return f"{ex} (SELECT 1 FROM somatic_mutations m WHERE m.patient_id = p.patient_id AND m.hugo_gene_symbol = '{val}')"
        if cat == "line_of_therapy":
            ex = "NOT EXISTS" if neg else "EXISTS"
            return f"{ex} (SELECT 1 FROM treatments t WHERE t.patient_id = p.patient_id AND t.line_of_therapy = '{val}')"
        if cat == "drug_class":
            ex = "NOT EXISTS" if neg else "EXISTS"
            return f"{ex} (SELECT 1 FROM treatments t WHERE t.patient_id = p.patient_id AND t.drug_class = '{val}')"
        raise ValueError(f"Unknown category: {cat}")

    where = compile_node(ast)
    return f"SELECT DISTINCT p.patient_id FROM patients p WHERE {where}"


def ast_to_filter_sets(ast: dict[str, Any] | None) -> dict[str, set[str]]:
    """Flatten AST into per-category canonical filter sets (prefix 'NOT:' if negated)."""
    out = {c: set() for c in FILTER_CATEGORIES}
    if not ast:
        return out

    def walk(node: dict[str, Any]):
        if "op" in node:
            for c in node["children"]:
                walk(c)
        else:
            val = f"NOT:{node['value']}" if node.get("negated") else node["value"]
            out[node["category"]].add(val)

    walk(ast)
    return out


def make_case(qid: str, split: str, category: str, query: str, ast: dict[str, Any] | None, in_scope: bool = True) -> dict[str, Any]:
    return {
        "id": qid,
        "split": split,
        "category": category,
        "query": query,
        "in_scope": in_scope,
        "gold_ast": ast,
        "gold_filters": {k: sorted(v) for k, v in ast_to_filter_sets(ast).items()},
        "gold_sql": compile_ast_to_gold_sql(ast) if in_scope else None,
    }


def get_benchmark() -> list[dict[str, Any]]:
    cases = [
        # =====================================================================
        # TRAIN SPLIT (20 queries — used only to train statistical/ML models)
        # =====================================================================
        make_case("TR01", "train", "standard",
                  "Find patients with lung cancer who received chemotherapy as a first-line treatment.",
                  _and(_p("primary_diagnosis", "Lung Cancer"), _p("drug_class", "Chemotherapy"), _p("line_of_therapy", "1st Line"))),
        make_case("TR02", "train", "standard",
                  "Stage IV breast cancer patients with PIK3CA mutations.",
                  _and(_p("primary_diagnosis", "Breast Cancer"), _p("tumor_stage", "Stage IV"), _p("somatic_variant_genes", "PIK3CA"))),
        make_case("TR03", "train", "standard",
                  "Colorectal cancer patients with APC and TP53 somatic mutations.",
                  _and(_p("primary_diagnosis", "Colorectal Cancer"), _p("somatic_variant_genes", "APC"), _p("somatic_variant_genes", "TP53"))),
        make_case("TR04", "train", "standard",
                  "Melanoma patients with BRAF mutation who received immunotherapy.",
                  _and(_p("primary_diagnosis", "Melanoma"), _p("somatic_variant_genes", "BRAF"), _p("drug_class", "Immunotherapy"))),
        make_case("TR05", "train", "modality_hard",
                  "Lung cancer patients profiled with whole-exome sequencing and bulk RNA-seq on solid tissue.",
                  _and(_p("primary_diagnosis", "Lung Cancer"), _p("dna_modality", "WES"), _p("rna_modality", "Bulk RNA-seq"), _p("biopsy_modality", "Solid Tissue"))),
        make_case("TR06", "train", "modality_hard",
                  "Patients sequenced with a targeted DNA panel on solid tissue biopsy.",
                  _and(_p("dna_modality", "Targeted Panel"), _p("biopsy_modality", "Solid Tissue"))),
        make_case("TR07", "train", "modality_hard",
                  "Liquid biopsy cohort with ctDNA panel sequencing.",
                  _and(_p("biopsy_modality", "Liquid Biopsy"), _p("dna_modality", "ctDNA Panel"))),
        make_case("TR08", "train", "modality_hard",
                  "Patients with whole-genome sequencing and pancreatic cancer.",
                  _and(_p("dna_modality", "WGS"), _p("primary_diagnosis", "Pancreatic Cancer"))),
        make_case("TR09", "train", "modality_hard",
                  "Acute myeloid leukemia patients with bone marrow biopsy and FLT3 mutation.",
                  _and(_p("primary_diagnosis", "Acute Myeloid Leukemia"), _p("biopsy_modality", "Bone Marrow"), _p("somatic_variant_genes", "FLT3"))),
        make_case("TR10", "train", "modality_hard",
                  "Patients with targeted RNA fusion panel and targeted DNA panel.",
                  _and(_p("rna_modality", "Targeted RNA Panel"), _p("dna_modality", "Targeted Panel"))),
        make_case("TR11", "train", "standard",
                  "Stage II or Stage III renal cell carcinoma patients with VHL mutation.",
                  _and(_p("primary_diagnosis", "Renal Cell Carcinoma"), _or(_p("tumor_stage", "Stage II"), _p("tumor_stage", "Stage III")), _p("somatic_variant_genes", "VHL"))),
        make_case("TR12", "train", "standard",
                  "Glioblastoma patients receiving second-line targeted therapy.",
                  _and(_p("primary_diagnosis", "Glioblastoma"), _p("line_of_therapy", "2nd Line"), _p("drug_class", "Targeted Therapy"))),
        make_case("TR13", "train", "standard",
                  "Breast cancer patients receiving hormone therapy in first line.",
                  _and(_p("primary_diagnosis", "Breast Cancer"), _p("drug_class", "Hormone Therapy"), _p("line_of_therapy", "1st Line"))),
        make_case("TR14", "train", "standard",
                  "Stage III ovarian cancer patients with BRCA1 somatic mutation.",
                  _and(_p("primary_diagnosis", "Ovarian Cancer"), _p("tumor_stage", "Stage III"), _p("somatic_variant_genes", "BRCA1"))),
        make_case("TR15", "train", "standard",
                  "Prostate cancer patients who received third-line chemotherapy.",
                  _and(_p("primary_diagnosis", "Prostate Cancer"), _p("line_of_therapy", "3rd+ Line"), _p("drug_class", "Chemotherapy"))),
        make_case("TR16", "train", "boolean_logic",
                  "Lung cancer patients with EGFR mutation and without KRAS mutation.",
                  _and(_p("primary_diagnosis", "Lung Cancer"), _p("somatic_variant_genes", "EGFR"), _p("somatic_variant_genes", "KRAS", True))),
        make_case("TR17", "train", "standard",
                  "Pancreatic cancer patients with KRAS and SMAD4 mutations and bulk RNA-seq.",
                  _and(_p("primary_diagnosis", "Pancreatic Cancer"), _p("somatic_variant_genes", "KRAS"), _p("somatic_variant_genes", "SMAD4"), _p("rna_modality", "Bulk RNA-seq"))),
        make_case("TR18", "train", "out_of_scope",
                  "Show patients with overall survival greater than 36 months and ECOG status 0.",
                  None, in_scope=False),
        make_case("TR19", "train", "out_of_scope",
                  "Find patients with serum creatinine below 1.2 mg/dL and normal liver enzymes.",
                  None, in_scope=False),
        make_case("TR20", "train", "out_of_scope",
                  "Retrieve H&E whole-slide pathology images with high tumor-infiltrating lymphocytes.",
                  None, in_scope=False),

        # =====================================================================
        # HELD-OUT TEST SPLIT (100 queries — never used during training)
        # =====================================================================

        # --- Category 1: Standard Multi-Filter Queries (15) ---
        make_case("TE01", "test", "standard",
                  "Find Stage IV lung cancer patients with EGFR mutations who received targeted therapy.",
                  _and(_p("primary_diagnosis", "Lung Cancer"), _p("tumor_stage", "Stage IV"), _p("somatic_variant_genes", "EGFR"), _p("drug_class", "Targeted Therapy"))),
        make_case("TE02", "test", "standard",
                  "Breast cancer patients with TP53 mutations in Stage II.",
                  _and(_p("primary_diagnosis", "Breast Cancer"), _p("somatic_variant_genes", "TP53"), _p("tumor_stage", "Stage II"))),
        make_case("TE03", "test", "standard",
                  "Colorectal cancer patients with KRAS mutation treated with first-line chemotherapy.",
                  _and(_p("primary_diagnosis", "Colorectal Cancer"), _p("somatic_variant_genes", "KRAS"), _p("line_of_therapy", "1st Line"), _p("drug_class", "Chemotherapy"))),
        make_case("TE04", "test", "standard",
                  "Melanoma patients with NRAS mutation in Stage III.",
                  _and(_p("primary_diagnosis", "Melanoma"), _p("somatic_variant_genes", "NRAS"), _p("tumor_stage", "Stage III"))),
        make_case("TE05", "test", "standard",
                  "Pancreatic cancer patients harboring TP53 and KRAS mutations.",
                  _and(_p("primary_diagnosis", "Pancreatic Cancer"), _p("somatic_variant_genes", "TP53"), _p("somatic_variant_genes", "KRAS"))),
        make_case("TE06", "test", "standard",
                  "Glioblastoma patients with PTEN and EGFR mutations.",
                  _and(_p("primary_diagnosis", "Glioblastoma"), _p("somatic_variant_genes", "PTEN"), _p("somatic_variant_genes", "EGFR"))),
        make_case("TE07", "test", "standard",
                  "Renal cell carcinoma patients with PBRM1 mutation treated with immunotherapy.",
                  _and(_p("primary_diagnosis", "Renal Cell Carcinoma"), _p("somatic_variant_genes", "PBRM1"), _p("drug_class", "Immunotherapy"))),
        make_case("TE08", "test", "standard",
                  "Acute myeloid leukemia patients with DNMT3A and NPM1 mutations.",
                  _and(_p("primary_diagnosis", "Acute Myeloid Leukemia"), _p("somatic_variant_genes", "DNMT3A"), _p("somatic_variant_genes", "NPM1"))),
        make_case("TE09", "test", "standard",
                  "Prostate cancer patients receiving first-line hormone therapy.",
                  _and(_p("primary_diagnosis", "Prostate Cancer"), _p("line_of_therapy", "1st Line"), _p("drug_class", "Hormone Therapy"))),
        make_case("TE10", "test", "standard",
                  "Ovarian cancer patients with BRCA2 mutations who received second-line targeted therapy.",
                  _and(_p("primary_diagnosis", "Ovarian Cancer"), _p("somatic_variant_genes", "BRCA2"), _p("line_of_therapy", "2nd Line"), _p("drug_class", "Targeted Therapy"))),
        make_case("TE11", "test", "standard",
                  "Stage I lung cancer patients with STK11 mutation.",
                  _and(_p("primary_diagnosis", "Lung Cancer"), _p("tumor_stage", "Stage I"), _p("somatic_variant_genes", "STK11"))),
        make_case("TE12", "test", "standard",
                  "Stage IV colorectal cancer patients receiving second-line immunotherapy.",
                  _and(_p("primary_diagnosis", "Colorectal Cancer"), _p("tumor_stage", "Stage IV"), _p("line_of_therapy", "2nd Line"), _p("drug_class", "Immunotherapy"))),
        make_case("TE13", "test", "standard",
                  "Breast cancer patients with ARID1A mutation and Stage III disease.",
                  _and(_p("primary_diagnosis", "Breast Cancer"), _p("somatic_variant_genes", "ARID1A"), _p("tumor_stage", "Stage III"))),
        make_case("TE14", "test", "standard",
                  "Glioblastoma patients with IDH1 mutation treated with first-line chemotherapy.",
                  _and(_p("primary_diagnosis", "Glioblastoma"), _p("somatic_variant_genes", "IDH1"), _p("line_of_therapy", "1st Line"), _p("drug_class", "Chemotherapy"))),
        make_case("TE15", "test", "standard",
                  "Melanoma patients with CDKN2A mutation who received second-line immunotherapy.",
                  _and(_p("primary_diagnosis", "Melanoma"), _p("somatic_variant_genes", "CDKN2A"), _p("line_of_therapy", "2nd Line"), _p("drug_class", "Immunotherapy"))),

        # --- Category 2: Hard DNA / RNA / Biopsy Modality Disambiguation (18) ---
        make_case("TE16", "test", "modality_hard",
                  "NSCLC patients with EGFR mutation (no specific sequencing assay required).",
                  _and(_p("primary_diagnosis", "Lung Cancer"), _p("somatic_variant_genes", "EGFR"))),
        make_case("TE17", "test", "modality_hard",
                  "Patients with MSK-IMPACT targeted panel sequencing and KRAS mutations.",
                  _and(_p("dna_modality", "Targeted Panel"), _p("somatic_variant_genes", "KRAS"))),
        make_case("TE18", "test", "modality_hard",
                  "Breast cancer patients with whole exome data and bulk transcriptome profiling.",
                  _and(_p("primary_diagnosis", "Breast Cancer"), _p("dna_modality", "WES"), _p("rna_modality", "Bulk RNA-seq"))),
        make_case("TE19", "test", "modality_hard",
                  "Stage IV patients with plasma cfDNA liquid biopsy and ctDNA panel sequencing.",
                  _and(_p("tumor_stage", "Stage IV"), _p("biopsy_modality", "Liquid Biopsy"), _p("dna_modality", "ctDNA Panel"))),
        make_case("TE20", "test", "modality_hard",
                  "Patients who underwent blood-based liquid biopsy for lung cancer.",
                  _and(_p("biopsy_modality", "Liquid Biopsy"), _p("primary_diagnosis", "Lung Cancer"))),
        make_case("TE21", "test", "modality_hard",
                  "Colorectal cancer patients with whole genome sequencing on archival solid tissue.",
                  _and(_p("primary_diagnosis", "Colorectal Cancer"), _p("dna_modality", "WGS"), _p("biopsy_modality", "Solid Tissue"))),
        make_case("TE22", "test", "modality_hard",
                  "Lung adenocarcinoma patients with targeted RNA fusion panel.",
                  _and(_p("primary_diagnosis", "Lung Cancer"), _p("rna_modality", "Targeted RNA Panel"))),
        make_case("TE23", "test", "modality_hard",
                  "Melanoma patients with WES and BRAF mutation.",
                  _and(_p("primary_diagnosis", "Melanoma"), _p("dna_modality", "WES"), _p("somatic_variant_genes", "BRAF"))),
        make_case("TE24", "test", "modality_hard",
                  "AML patients with bone marrow aspirate and WES.",
                  _and(_p("primary_diagnosis", "Acute Myeloid Leukemia"), _p("biopsy_modality", "Bone Marrow"), _p("dna_modality", "WES"))),
        make_case("TE25", "test", "modality_hard",
                  "Patients with TP53 somatic variants detected in breast cancer.",
                  _and(_p("somatic_variant_genes", "TP53"), _p("primary_diagnosis", "Breast Cancer"))),
        make_case("TE26", "test", "modality_hard",
                  "Pancreatic adenocarcinoma patients profiled by WGS with bulk RNA-seq.",
                  _and(_p("primary_diagnosis", "Pancreatic Cancer"), _p("dna_modality", "WGS"), _p("rna_modality", "Bulk RNA-seq"))),
        make_case("TE27", "test", "modality_hard",
                  "Solid tissue biopsy patients with focused gene panel DNA sequencing and ALK mutation.",
                  _and(_p("biopsy_modality", "Solid Tissue"), _p("dna_modality", "Targeted Panel"), _p("somatic_variant_genes", "ALK"))),
        make_case("TE28", "test", "modality_hard",
                  "Patients with circulating tumor DNA panel testing and TP53 mutation.",
                  _and(_p("dna_modality", "ctDNA Panel"), _p("somatic_variant_genes", "TP53"))),
        make_case("TE29", "test", "modality_hard",
                  "Renal cell carcinoma patients with whole-transcriptome RNA-seq.",
                  _and(_p("primary_diagnosis", "Renal Cell Carcinoma"), _p("rna_modality", "Bulk RNA-seq"))),
        make_case("TE30", "test", "modality_hard",
                  "Patients with FFPE tissue biopsy and targeted DNA panel in colorectal cancer.",
                  _and(_p("biopsy_modality", "Solid Tissue"), _p("dna_modality", "Targeted Panel"), _p("primary_diagnosis", "Colorectal Cancer"))),
        make_case("TE31", "test", "modality_hard",
                  "Glioblastoma patients with exome sequencing and bulk RNA-seq.",
                  _and(_p("primary_diagnosis", "Glioblastoma"), _p("dna_modality", "WES"), _p("rna_modality", "Bulk RNA-seq"))),
        make_case("TE32", "test", "modality_hard",
                  "Patients with PIK3CA mutation in solid tumors.",
                  _and(_p("somatic_variant_genes", "PIK3CA"))),
        make_case("TE33", "test", "modality_hard",
                  "Patients with liquid biopsy and EGFR mutation.",
                  _and(_p("biopsy_modality", "Liquid Biopsy"), _p("somatic_variant_genes", "EGFR"))),

        # --- Category 3: HGNC Gene Aliases & Somatic vs Drug/Germline/Expression Traps (15) ---
        make_case("TE34", "test", "gene_alias_trap",
                  "Breast cancer patients with HER2 somatic mutation.",
                  _and(_p("primary_diagnosis", "Breast Cancer"), _p("somatic_variant_genes", "ERBB2"))),
        make_case("TE35", "test", "gene_alias_trap",
                  "Lung adenocarcinoma patients with p53 and K-Ras mutations.",
                  _and(_p("primary_diagnosis", "Lung Cancer"), _p("somatic_variant_genes", "TP53"), _p("somatic_variant_genes", "KRAS"))),
        make_case("TE36", "test", "gene_alias_trap",
                  "NSCLC patients with c-MET mutation treated with targeted therapy.",
                  _and(_p("primary_diagnosis", "Lung Cancer"), _p("somatic_variant_genes", "MET"), _p("drug_class", "Targeted Therapy"))),
        make_case("TE37", "test", "gene_alias_trap",
                  "Melanoma patients with p16 somatic alteration.",
                  _and(_p("primary_diagnosis", "Melanoma"), _p("somatic_variant_genes", "CDKN2A"))),
        make_case("TE38", "test", "gene_alias_trap",
                  "AML patients with MLL mutation and bone marrow biopsy.",
                  _and(_p("primary_diagnosis", "Acute Myeloid Leukemia"), _p("somatic_variant_genes", "KMT2A"), _p("biopsy_modality", "Bone Marrow"))),
        make_case("TE39", "test", "gene_alias_trap",
                  "Melanoma patients treated with a BRAF inhibitor in first line.",
                  _and(_p("primary_diagnosis", "Melanoma"), _p("drug_class", "Targeted Therapy"), _p("line_of_therapy", "1st Line"))),
        make_case("TE40", "test", "gene_alias_trap",
                  "Breast cancer patients who received HER2-targeted therapy.",
                  _and(_p("primary_diagnosis", "Breast Cancer"), _p("drug_class", "Targeted Therapy"))),
        make_case("TE41", "test", "gene_alias_trap",
                  "Lung cancer patients treated with anti-PD-1 immunotherapy.",
                  _and(_p("primary_diagnosis", "Lung Cancer"), _p("drug_class", "Immunotherapy"))),
        make_case("TE42", "test", "gene_alias_trap",
                  "NSCLC patients who received an EGFR TKI as frontline therapy.",
                  _and(_p("primary_diagnosis", "Lung Cancer"), _p("drug_class", "Targeted Therapy"), _p("line_of_therapy", "1st Line"))),
        make_case("TE43", "test", "gene_alias_trap",
                  "Colorectal cancer patients with Stage IV disease treated with anti-EGFR targeted therapy.",
                  _and(_p("primary_diagnosis", "Colorectal Cancer"), _p("tumor_stage", "Stage IV"), _p("drug_class", "Targeted Therapy"))),
        make_case("TE44", "test", "gene_alias_trap",
                  "Breast cancer patients with PIK3CA mutation who received HER2-targeted therapy.",
                  _and(_p("primary_diagnosis", "Breast Cancer"), _p("somatic_variant_genes", "PIK3CA"), _p("drug_class", "Targeted Therapy"))),
        make_case("TE45", "test", "gene_alias_trap",
                  "Lung cancer patients with ALK mutation who received first-line targeted therapy.",
                  _and(_p("primary_diagnosis", "Lung Cancer"), _p("somatic_variant_genes", "ALK"), _p("line_of_therapy", "1st Line"), _p("drug_class", "Targeted Therapy"))),
        make_case("TE46", "test", "gene_alias_trap",
                  "Breast cancer patients with somatic BRCA1 mutation (excluding germline-only queries) on WES.",
                  _and(_p("primary_diagnosis", "Breast Cancer"), _p("somatic_variant_genes", "BRCA1"), _p("dna_modality", "WES"))),
        make_case("TE47", "test", "gene_alias_trap",
                  "Stage IV lung cancer patients with high PD-L1 expression treated with immunotherapy.",
                  _and(_p("primary_diagnosis", "Lung Cancer"), _p("tumor_stage", "Stage IV"), _p("drug_class", "Immunotherapy"))),
        make_case("TE48", "test", "gene_alias_trap",
                  "CRC patients with p53 mutation and APC mutation.",
                  _and(_p("primary_diagnosis", "Colorectal Cancer"), _p("somatic_variant_genes", "TP53"), _p("somatic_variant_genes", "APC"))),

        # --- Category 4: Clinical Treatment Shorthand & Stage/Line/Grade Disambiguation (12) ---
        make_case("TE49", "test", "treatment_stage",
                  "Metastatic NSCLC patients treated with osimertinib in 1L.",
                  _and(_p("primary_diagnosis", "Lung Cancer"), _p("tumor_stage", "Stage IV"), _p("drug_class", "Targeted Therapy"), _p("line_of_therapy", "1st Line"))),
        make_case("TE50", "test", "treatment_stage",
                  "Metastatic melanoma patients treated with pembrolizumab or nivolumab.",
                  _and(_p("primary_diagnosis", "Melanoma"), _p("tumor_stage", "Stage IV"), _p("drug_class", "Immunotherapy"))),
        make_case("TE51", "test", "treatment_stage",
                  "Breast cancer patients treated with tamoxifen or letrozole as frontline therapy.",
                  _and(_p("primary_diagnosis", "Breast Cancer"), _p("drug_class", "Hormone Therapy"), _p("line_of_therapy", "1st Line"))),
        make_case("TE52", "test", "treatment_stage",
                  "Pancreatic cancer patients receiving FOLFIRINOX as initial therapy.",
                  _and(_p("primary_diagnosis", "Pancreatic Cancer"), _p("drug_class", "Chemotherapy"), _p("line_of_therapy", "1st Line"))),
        make_case("TE53", "test", "treatment_stage",
                  "Ovarian cancer patients treated with a PARP inhibitor like olaparib in 2L.",
                  _and(_p("primary_diagnosis", "Ovarian Cancer"), _p("drug_class", "Targeted Therapy"), _p("line_of_therapy", "2nd Line"))),
        make_case("TE54", "test", "treatment_stage",
                  "Locally advanced lung cancer patients who received platinum doublet chemotherapy.",
                  _and(_p("primary_diagnosis", "Lung Cancer"), _p("tumor_stage", "Stage III"), _p("drug_class", "Chemotherapy"))),
        make_case("TE55", "test", "treatment_stage",
                  "Stage IIIB colorectal cancer patients treated with FOLFOX.",
                  _and(_p("primary_diagnosis", "Colorectal Cancer"), _p("tumor_stage", "Stage III"), _p("drug_class", "Chemotherapy"))),
        make_case("TE56", "test", "treatment_stage",
                  "Glioblastoma patients receiving temozolomide in 1st line.",
                  _and(_p("primary_diagnosis", "Glioblastoma"), _p("drug_class", "Chemotherapy"), _p("line_of_therapy", "1st Line"))),
        make_case("TE57", "test", "treatment_stage",
                  "Renal cell carcinoma patients receiving 2L cabozantinib.",
                  _and(_p("primary_diagnosis", "Renal Cell Carcinoma"), _p("line_of_therapy", "2nd Line"), _p("drug_class", "Targeted Therapy"))),
        make_case("TE58", "test", "treatment_stage",
                  "Grade 3 breast cancer patients receiving 2nd line chemotherapy.",
                  _and(_p("primary_diagnosis", "Breast Cancer"), _p("line_of_therapy", "2nd Line"), _p("drug_class", "Chemotherapy"))),
        make_case("TE59", "test", "treatment_stage",
                  "Prostate cancer patients treated with androgen deprivation therapy in 1L.",
                  _and(_p("primary_diagnosis", "Prostate Cancer"), _p("drug_class", "Hormone Therapy"), _p("line_of_therapy", "1st Line"))),
        make_case("TE60", "test", "treatment_stage",
                  "Stage IV lung cancer patients on checkpoint inhibitor in 2L after chemotherapy.",
                  _and(_p("primary_diagnosis", "Lung Cancer"), _p("tumor_stage", "Stage IV"), _p("drug_class", "Immunotherapy"), _p("line_of_therapy", "2nd Line"))),

        # --- Category 5: Complex Boolean Logic (AND/OR/NOT) & 1-to-Many Negation (10) ---
        make_case("TE61", "test", "boolean_logic",
                  "Colorectal cancer patients with APC mutation who are KRAS wild-type and NRAS wild-type.",
                  _and(_p("primary_diagnosis", "Colorectal Cancer"), _p("somatic_variant_genes", "APC"), _p("somatic_variant_genes", "KRAS", True), _p("somatic_variant_genes", "NRAS", True))),
        make_case("TE62", "test", "boolean_logic",
                  "Lung cancer patients with EGFR or ALK mutations who received first-line targeted therapy.",
                  _and(_p("primary_diagnosis", "Lung Cancer"), _or(_p("somatic_variant_genes", "EGFR"), _p("somatic_variant_genes", "ALK")), _p("line_of_therapy", "1st Line"), _p("drug_class", "Targeted Therapy"))),
        make_case("TE63", "test", "boolean_logic",
                  "Stage IV melanoma patients with BRAF mutation who have not received immunotherapy.",
                  _and(_p("primary_diagnosis", "Melanoma"), _p("tumor_stage", "Stage IV"), _p("somatic_variant_genes", "BRAF"), _p("drug_class", "Immunotherapy", True))),
        make_case("TE64", "test", "boolean_logic",
                  "Breast cancer patients with BRCA1 or BRCA2 somatic mutations who did not receive hormone therapy.",
                  _and(_p("primary_diagnosis", "Breast Cancer"), _or(_p("somatic_variant_genes", "BRCA1"), _p("somatic_variant_genes", "BRCA2")), _p("drug_class", "Hormone Therapy", True))),
        make_case("TE65", "test", "boolean_logic",
                  "Patients with lung cancer or melanoma who have bulk RNA-seq and solid tissue biopsy.",
                  _and(_or(_p("primary_diagnosis", "Lung Cancer"), _p("primary_diagnosis", "Melanoma")), _p("rna_modality", "Bulk RNA-seq"), _p("biopsy_modality", "Solid Tissue"))),
        make_case("TE66", "test", "boolean_logic",
                  "Pancreatic cancer patients with KRAS mutation and without TP53 mutation.",
                  _and(_p("primary_diagnosis", "Pancreatic Cancer"), _p("somatic_variant_genes", "KRAS"), _p("somatic_variant_genes", "TP53", True))),
        make_case("TE67", "test", "boolean_logic",
                  "Lung cancer patients profiled by WES or targeted DNA panel with KRAS mutation.",
                  _and(_p("primary_diagnosis", "Lung Cancer"), _or(_p("dna_modality", "WES"), _p("dna_modality", "Targeted Panel")), _p("somatic_variant_genes", "KRAS"))),
        make_case("TE68", "test", "boolean_logic",
                  "Stage III or Stage IV breast cancer patients with TP53 mutation excluding ERBB2 mutations.",
                  _and(_p("primary_diagnosis", "Breast Cancer"), _or(_p("tumor_stage", "Stage III"), _p("tumor_stage", "Stage IV")), _p("somatic_variant_genes", "TP53"), _p("somatic_variant_genes", "ERBB2", True))),
        make_case("TE69", "test", "boolean_logic",
                  "Colorectal cancer patients without KRAS mutation who received chemotherapy.",
                  _and(_p("primary_diagnosis", "Colorectal Cancer"), _p("somatic_variant_genes", "KRAS", True), _p("drug_class", "Chemotherapy"))),
        make_case("TE70", "test", "boolean_logic",
                  "Renal cell carcinoma patients with VHL or PBRM1 mutation and WES.",
                  _and(_p("primary_diagnosis", "Renal Cell Carcinoma"), _or(_p("somatic_variant_genes", "VHL"), _p("somatic_variant_genes", "PBRM1")), _p("dna_modality", "WES"))),

        # --- Category 6: Out-of-Scope (OOS) Queries (10) ---
        make_case("TE71", "test", "out_of_scope",
                  "Find patients with progression-free survival longer than 18 months and ECOG performance status 1.",
                  None, in_scope=False),
        make_case("TE72", "test", "out_of_scope",
                  "Retrieve chest CT radiomics scans with primary tumor diameter above 4.5 cm.",
                  None, in_scope=False),
        make_case("TE73", "test", "out_of_scope",
                  "Patients with baseline hemoglobin above 11 g/dL and platelet count over 150,000.",
                  None, in_scope=False),
        make_case("TE74", "test", "out_of_scope",
                  "Show patients enrolled in NCT phase III randomized clinical trials at academic centers.",
                  None, in_scope=False),
        make_case("TE75", "test", "out_of_scope",
                  "Find patients with digital pathology H&E slides showing necrosis > 30%.",
                  None, in_scope=False),
        make_case("TE76", "test", "out_of_scope",
                  "Identify patients with germline pathogenic BRCA1 variants from hereditary counseling.",
                  None, in_scope=False),
        make_case("TE77", "test", "out_of_scope",
                  "Patients with insurance claim denials for PET-CT imaging in 2024.",
                  None, in_scope=False),
        make_case("TE78", "test", "out_of_scope",
                  "Show patients with elevated serum CEA levels above 20 ng/mL at diagnosis.",
                  None, in_scope=False),
        make_case("TE79", "test", "out_of_scope",
                  "Find patients with Karnofsky performance score >= 80 and brain MRI volumetric data.",
                  None, in_scope=False),
        make_case("TE80", "test", "out_of_scope",
                  "Patients with IHC PD-L1 combined positive score >= 50 and no genomic testing.",
                  None, in_scope=False),

        # --- Category 7: Adversarial / Noisy Real-World Clinician Shorthand & Edge Cases (20) ---
        make_case("TE81", "test", "adversarial",
                  "lung ca pts w/ EGFR mut on 1L osimertinib",
                  _and(_p("primary_diagnosis", "Lung Cancer"), _p("somatic_variant_genes", "EGFR"), _p("line_of_therapy", "1st Line"), _p("drug_class", "Targeted Therapy"))),
        make_case("TE82", "test", "adversarial",
                  "metastatic colon ca, KRAS wt, treated w/ FOLFOX",
                  _and(_p("primary_diagnosis", "Colorectal Cancer"), _p("tumor_stage", "Stage IV"), _p("somatic_variant_genes", "KRAS", True), _p("drug_class", "Chemotherapy"))),
        make_case("TE83", "test", "adversarial",
                  "stage 4 NSCLC, liquid biopsy, ctDNA panel, TP53 mutated",
                  _and(_p("tumor_stage", "Stage IV"), _p("primary_diagnosis", "Lung Cancer"), _p("biopsy_modality", "Liquid Biopsy"), _p("dna_modality", "ctDNA Panel"), _p("somatic_variant_genes", "TP53"))),
        make_case("TE84", "test", "adversarial",
                  "GBM pts w/ IDH1 alteration receiving temozolomide",
                  _and(_p("primary_diagnosis", "Glioblastoma"), _p("somatic_variant_genes", "IDH1"), _p("drug_class", "Chemotherapy"))),
        make_case("TE85", "test", "adversarial",
                  "TNBC patients with BRCA2 mutation treated with a PARP inhibitor",
                  _and(_p("primary_diagnosis", "Breast Cancer"), _p("somatic_variant_genes", "BRCA2"), _p("drug_class", "Targeted Therapy"))),
        make_case("TE86", "test", "adversarial",
                  "Melanoma cases where BRAF is altered and bulk RNA-seq is available, excluding those who got immunotherapy.",
                  _and(_p("primary_diagnosis", "Melanoma"), _p("somatic_variant_genes", "BRAF"), _p("rna_modality", "Bulk RNA-seq"), _p("drug_class", "Immunotherapy", True))),
        make_case("TE87", "test", "adversarial",
                  "Breast cancer patients with either PIK3CA or PTEN mutation profiled on MSK-IMPACT.",
                  _and(_p("primary_diagnosis", "Breast Cancer"), _or(_p("somatic_variant_genes", "PIK3CA"), _p("somatic_variant_genes", "PTEN")), _p("dna_modality", "Targeted Panel"))),
        make_case("TE88", "test", "adversarial",
                  "Stage IV kidney cancer with VHL mutation on nivolumab.",
                  _and(_p("tumor_stage", "Stage IV"), _p("primary_diagnosis", "Renal Cell Carcinoma"), _p("somatic_variant_genes", "VHL"), _p("drug_class", "Immunotherapy"))),
        make_case("TE89", "test", "adversarial",
                  "Lung cancer patients who received immunotherapy — do not restrict by DNA sequencing modality.",
                  _and(_p("primary_diagnosis", "Lung Cancer"), _p("drug_class", "Immunotherapy"))),
        make_case("TE90", "test", "adversarial",
                  "Pancreatic cancer patients who have not received chemotherapy yet, sequenced by exome.",
                  _and(_p("primary_diagnosis", "Pancreatic Cancer"), _p("drug_class", "Chemotherapy", True), _p("dna_modality", "WES"))),
        make_case("TE91", "test", "adversarial",
                  "AML pts w/ FLT3 or NPM1 mut, bone marrow aspirate",
                  _and(_p("primary_diagnosis", "Acute Myeloid Leukemia"), _or(_p("somatic_variant_genes", "FLT3"), _p("somatic_variant_genes", "NPM1")), _p("biopsy_modality", "Bone Marrow"))),
        make_case("TE92", "test", "adversarial",
                  "Stage 3B NSCLC, STK11 mutant, no prior IO",
                  _and(_p("tumor_stage", "Stage III"), _p("primary_diagnosis", "Lung Cancer"), _p("somatic_variant_genes", "STK11"), _p("drug_class", "Immunotherapy", True))),
        make_case("TE93", "test", "adversarial",
                  "Metastatic breast ca, HER2 mutated, solid tissue biopsy, WES",
                  _and(_p("tumor_stage", "Stage IV"), _p("primary_diagnosis", "Breast Cancer"), _p("somatic_variant_genes", "ERBB2"), _p("biopsy_modality", "Solid Tissue"), _p("dna_modality", "WES"))),
        make_case("TE94", "test", "adversarial",
                  "Colorectal cancer patients with APC mutation, BRAF wild-type, on 1L chemo",
                  _and(_p("primary_diagnosis", "Colorectal Cancer"), _p("somatic_variant_genes", "APC"), _p("somatic_variant_genes", "BRAF", True), _p("line_of_therapy", "1st Line"), _p("drug_class", "Chemotherapy"))),
        make_case("TE95", "test", "adversarial",
                  "Prostate cancer patients on enzalutamide or leuprolide (hormone therapy) with WGS.",
                  _and(_p("primary_diagnosis", "Prostate Cancer"), _p("drug_class", "Hormone Therapy"), _p("dna_modality", "WGS"))),
        make_case("TE96", "test", "adversarial",
                  "NSCLC pts with ROS1 or RET fusion/mutation and targeted RNA fusion panel.",
                  _and(_p("primary_diagnosis", "Lung Cancer"), _or(_p("somatic_variant_genes", "ROS1"), _p("somatic_variant_genes", "RET")), _p("rna_modality", "Targeted RNA Panel"))),
        make_case("TE97", "test", "adversarial",
                  "Grade 2 lung adenocarcinoma patients in 2L immunotherapy without EGFR mutation.",
                  _and(_p("primary_diagnosis", "Lung Cancer"), _p("line_of_therapy", "2nd Line"), _p("drug_class", "Immunotherapy"), _p("somatic_variant_genes", "EGFR", True))),
        make_case("TE98", "test", "adversarial",
                  "Ovarian cancer patients with TP53 mutation who received 2nd line olaparib.",
                  _and(_p("primary_diagnosis", "Ovarian Cancer"), _p("somatic_variant_genes", "TP53"), _p("line_of_therapy", "2nd Line"), _p("drug_class", "Targeted Therapy"))),
        make_case("TE99", "test", "adversarial",
                  "Stage II or III melanoma with NF1 mutation and bulk RNA-seq.",
                  _and(_or(_p("tumor_stage", "Stage II"), _p("tumor_stage", "Stage III")), _p("primary_diagnosis", "Melanoma"), _p("somatic_variant_genes", "NF1"), _p("rna_modality", "Bulk RNA-seq"))),
        make_case("TE100", "test", "adversarial",
                  "Patients with PDAC, KRAS and CDKN2A mutations, solid tissue, targeted panel.",
                  _and(_p("primary_diagnosis", "Pancreatic Cancer"), _p("somatic_variant_genes", "KRAS"), _p("somatic_variant_genes", "CDKN2A"), _p("biopsy_modality", "Solid Tissue"), _p("dna_modality", "Targeted Panel"))),
    ]
    return cases


if __name__ == "__main__":
    con = duckdb.connect(str(Path(__file__).resolve().parents[1] / "data/cohort.duckdb"), read_only=True)
    cases = get_benchmark()
    train_n = sum(1 for c in cases if c["split"] == "train")
    test_n = sum(1 for c in cases if c["split"] == "test")
    print(f"Total benchmark queries: {len(cases)} (train={train_n}, test={test_n})")
    zero_count = []
    for c in cases:
        if c["in_scope"]:
            cnt = con.execute(f"SELECT COUNT(*) FROM ({c['gold_sql']})").fetchone()[0]
            if cnt == 0:
                zero_count.append((c["id"], c["query"]))
    print(f"In-scope queries verified against DuckDB: {sum(1 for c in cases if c['in_scope'])}, zero-patient queries: {len(zero_count)}")
    for z in zero_count:
        print("  ZERO:", z)
    con.close()
