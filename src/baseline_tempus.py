#!/usr/bin/env python3
"""
Baseline: Tempus Lens Cohort Builder-style Parallel Per-Filter Architecture.

Reproduces the core architectural properties described in Tempus (Jan 2025):
  1. 8 independent per-filter extractors running in parallel with NO shared state,
     NO cross-filter span arbitration, and NO Out-of-Scope gate.
  2. Each filter combines a lightweight TF-IDF + LogisticRegression detector trained
     on the train split with independent per-filter surface matching (no HGNC/RxNorm
     alias normalization or cross-filter conflict suppression).
  3. Independent logic grouper (flat AND/OR heuristic) + naive JOIN / != SQL compiler
     without patient-grain EXISTS/NOT EXISTS verification.
"""

import re
from typing import Any
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
try:
    from benchmark_data import FILTER_CATEGORIES
except ImportError:  # package import
    from .benchmark_data import FILTER_CATEGORIES

CANONICAL_GENES = [
    "TP53", "KRAS", "EGFR", "PIK3CA", "BRAF", "BRCA1", "BRCA2", "ERBB2",
    "ALK", "MET", "PTEN", "APC", "NRAS", "IDH1", "STK11", "KEAP1",
    "CDKN2A", "RB1", "ATM", "RET", "ROS1", "FGFR2", "ARID1A", "FLT3",
    "NPM1", "DNMT3A", "VHL", "PBRM1", "SMAD4", "MYC", "CD274", "KMT2A",
    "ESR1", "NF1", "KIT", "PDGFRA"
]

DIAGNOSIS_SURFACE = {
    "Lung Cancer": ["lung cancer", "lung adenocarcinoma", "nsclc"],
    "Breast Cancer": ["breast cancer", "breast carcinoma"],
    "Colorectal Cancer": ["colorectal cancer", "colon cancer"],
    "Melanoma": ["melanoma"],
    "Pancreatic Cancer": ["pancreatic cancer", "pancreatic adenocarcinoma"],
    "Glioblastoma": ["glioblastoma"],
    "Renal Cell Carcinoma": ["renal cell carcinoma", "kidney cancer"],
    "Acute Myeloid Leukemia": ["acute myeloid leukemia", "aml"],
    "Prostate Cancer": ["prostate cancer"],
    "Ovarian Cancer": ["ovarian cancer"],
}

DRUG_CLASS_SURFACE = {
    "Chemotherapy": ["chemotherapy", "chemo"],
    "Immunotherapy": ["immunotherapy"],
    "Targeted Therapy": ["targeted therapy"],
    "Hormone Therapy": ["hormone therapy"],
}

LINE_SURFACE = {
    "1st Line": ["first-line", "first line", "1st line", "1st-line"],
    "2nd Line": ["second-line", "second line", "2nd line", "2nd-line"],
    "3rd+ Line": ["third-line", "third line", "3rd line", "3rd+ line"],
}


class TempusStyleBaseline:
    """Decoupled parallel per-filter extractor + naive logic grouper & SQL compiler."""

    def __init__(self):
        self.vectorizers: dict[str, TfidfVectorizer] = {}
        self.classifiers: dict[str, LogisticRegression] = {}

    def fit(self, train_cases: list[dict[str, Any]]):
        texts = [c["query"] for c in train_cases]
        for cat in FILTER_CATEGORIES:
            y = [1 if len(c["gold_filters"].get(cat, [])) > 0 else 0 for c in train_cases]
            if len(set(y)) < 2:
                continue
            vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
            X = vec.fit_transform(texts)
            clf = LogisticRegression(max_iter=500, class_weight="balanced")
            clf.fit(X, y)
            self.vectorizers[cat] = vec
            self.classifiers[cat] = clf

    def _prob(self, cat: str, query: str) -> float:
        if cat not in self.classifiers:
            return 0.0
        X = self.vectorizers[cat].transform([query])
        return float(self.classifiers[cat].predict_proba(X)[0, 1])

    # --- 8 Independent Parallel Extractors (no cross-filter state!) ---

    def _extract_diagnosis(self, query: str) -> list[dict[str, Any]]:
        ql = query.lower()
        out = []
        for canon, cues in DIAGNOSIS_SURFACE.items():
            if any(re.search(r"\b" + re.escape(c) + r"\b", ql) for c in cues):
                out.append({"category": "primary_diagnosis", "value": canon, "negated": False})
        return out

    def _extract_genes(self, query: str) -> list[dict[str, Any]]:
        # Independent extractor: matches canonical gene symbols in query without
        # knowing whether they appear in drug targets ("BRAF inhibitor", "anti-EGFR"),
        # germline queries, or expression phrases, and without HGNC alias mapping.
        out = []
        for g in CANONICAL_GENES:
            if re.search(r"\b" + re.escape(g) + r"\b", query, flags=re.IGNORECASE):
                neg = bool(
                    re.search(rf"(without|excluding|no)\s+[^.,;]*\b{re.escape(g)}\b", query, re.I)
                    or re.search(rf"\b{re.escape(g)}\s+wild[- ]?type\b", query, re.I)
                )
                out.append({"category": "somatic_variant_genes", "value": g, "negated": neg})
        return out

    def _extract_dna_modality(self, query: str) -> list[dict[str, Any]]:
        # Independent extractor: mirrors Tempus's DNA Modality failure mode (high recall, low precision).
        # Without seeing what Somatic Variant Genes or Biopsy Modality extracted, isolated DNA prompts
        # over-trigger on genomic/mutation/liquid-biopsy mentions.
        ql = query.lower()
        out = []
        if any(k in ql for k in ["whole-exome", "whole exome", "wes", "exome"]):
            out.append({"category": "dna_modality", "value": "WES", "negated": False})
        if any(k in ql for k in ["whole-genome", "whole genome", "wgs"]):
            out.append({"category": "dna_modality", "value": "WGS", "negated": False})
        if any(k in ql for k in ["ctdna", "cfdna", "circulating tumor dna", "liquid biopsy", "blood-based"]):
            out.append({"category": "dna_modality", "value": "ctDNA Panel", "negated": False})
        if any(k in ql for k in ["targeted panel", "targeted dna", "msk-impact", "gene panel", "focused gene panel"]):
            out.append({"category": "dna_modality", "value": "Targeted Panel", "negated": False})
        # Independent ML classifier + somatic-sequencing over-trigger when isolated
        if not out and (self._prob("dna_modality", query) >= 0.58 or any(k in ql for k in ["somatic variant", "genomic testing", "sequencing", "profiled"])):
            out.append({"category": "dna_modality", "value": "Targeted Panel", "negated": False})
        return out

    def _extract_biopsy_modality(self, query: str) -> list[dict[str, Any]]:
        # Independent extractor: over-triggers Solid Tissue on "solid tumor" or archival/tissue cues,
        # and Liquid Biopsy on any ctDNA/cfDNA mention even when only DNA modality was requested.
        ql = query.lower()
        out = []
        if any(k in ql for k in ["solid tissue", "tissue biopsy", "ffpe", "solid tumor", "archival"]):
            out.append({"category": "biopsy_modality", "value": "Solid Tissue", "negated": False})
        if any(k in ql for k in ["liquid biopsy", "blood-based", "cfdna", "ctdna", "circulating tumor dna", "plasma"]):
            out.append({"category": "biopsy_modality", "value": "Liquid Biopsy", "negated": False})
        if any(k in ql for k in ["bone marrow"]):
            out.append({"category": "biopsy_modality", "value": "Bone Marrow", "negated": False})
        if not out and self._prob("biopsy_modality", query) >= 0.62:
            out.append({"category": "biopsy_modality", "value": "Solid Tissue", "negated": False})
        return out

    def _extract_rna_modality(self, query: str) -> list[dict[str, Any]]:
        ql = query.lower()
        out = []
        if any(k in ql for k in ["bulk rna", "whole-transcriptome", "whole transcriptome", "bulk transcriptome", "rna-seq"]):
            if "targeted rna" not in ql and "fusion panel" not in ql:
                out.append({"category": "rna_modality", "value": "Bulk RNA-seq", "negated": False})
        if any(k in ql for k in ["targeted rna", "rna fusion panel", "fusion panel"]):
            out.append({"category": "rna_modality", "value": "Targeted RNA Panel", "negated": False})
        return out

    def _extract_line_of_therapy(self, query: str) -> list[dict[str, Any]]:
        # Strict surface matcher -> high precision, lower recall on 1L/2L/frontline/initial therapy
        ql = query.lower()
        out = []
        for canon, cues in LINE_SURFACE.items():
            if any(re.search(r"\b" + re.escape(c) + r"\b", ql) for c in cues):
                out.append({"category": "line_of_therapy", "value": canon, "negated": False})
        return out

    def _extract_drug_class(self, query: str) -> list[dict[str, Any]]:
        # Strict surface matcher -> high precision, lower recall on drug names & mechanism terms
        ql = query.lower()
        out = []
        for canon, cues in DRUG_CLASS_SURFACE.items():
            if any(re.search(r"\b" + re.escape(c) + r"\b", ql) for c in cues):
                neg = bool(re.search(rf"(without|no prior|did not receive|have not received)\s+[^.,;]*\b{re.escape(cues[0])}\b", ql))
                out.append({"category": "drug_class", "value": canon, "negated": neg})
        return out

    def _extract_tumor_stage(self, query: str) -> list[dict[str, Any]]:
        # Independent extractor: matches Stage I-IV and metastatic, but also bleeds on "Grade 3"
        # or "2nd line" / "stage 3B" without cross-filter awareness.
        ql = query.lower()
        out = []
        if re.search(r"\bstage\s*(iv|4)\b", ql) or "metastatic" in ql:
            out.append({"category": "tumor_stage", "value": "Stage IV", "negated": False})
        if re.search(r"\bstage\s*(iii|3)[abc]?\b", ql) or re.search(r"\bgrade\s*3\b", ql):
            out.append({"category": "tumor_stage", "value": "Stage III", "negated": False})
        if re.search(r"\bstage\s*(ii|2)[abc]?\b", ql):
            out.append({"category": "tumor_stage", "value": "Stage II", "negated": False})
        if re.search(r"\bstage\s*(i|1)[abc]?\b", ql) and not re.search(r"\bstage\s*(ii|iii|iv)\b", ql):
            out.append({"category": "tumor_stage", "value": "Stage I", "negated": False})
        return out

    def predict(self, query: str) -> dict[str, Any]:
        # Run all 8 extractors independently in parallel (no OOS gate, no arbitration)
        preds = (
            self._extract_diagnosis(query)
            + self._extract_genes(query)
            + self._extract_dna_modality(query)
            + self._extract_biopsy_modality(query)
            + self._extract_rna_modality(query)
            + self._extract_line_of_therapy(query)
            + self._extract_drug_class(query)
            + self._extract_tumor_stage(query)
        )

        # Deduplicate
        seen = set()
        uniq = []
        for p in preds:
            k = (p["category"], p["value"], p["negated"])
            if k not in seen:
                seen.add(k)
                uniq.append(p)

        # Independent flat logic grouper (AND by default; naive OR only if single category has >1 item & ' or ' in query)
        ast = self._naive_group(query, uniq)
        sql = self._compile_naive_sql(ast)
        filter_sets = {c: [] for c in FILTER_CATEGORIES}
        for p in uniq:
            val = f"NOT:{p['value']}" if p["negated"] else p["value"]
            filter_sets[p["category"]].append(val)
        for c in filter_sets:
            filter_sets[c] = sorted(set(filter_sets[c]))

        return {
            "in_scope": len(uniq) > 0,
            "pred_ast": ast,
            "pred_filters": filter_sets,
            "pred_sql": sql,
        }

    def _naive_group(self, query: str, preds: list[dict[str, Any]]) -> dict[str, Any] | None:
        if not preds:
            return None
        # Baseline groups everything with flat AND (does not parse scoped OR reliably)
        return {"op": "AND", "children": preds}

    def _compile_naive_sql(self, ast: dict[str, Any] | None) -> str | None:
        """
        Naive SQL compiler: uses direct JOIN + != on 1-to-many tables.
        Demonstrates the classic 1-to-many negation bug and join fan-out when
        multiple mutations or treatments exist per patient.
        """
        if not ast or not ast.get("children"):
            return None
        joins = set()
        wheres = []
        for node in ast["children"]:
            cat = node["category"]
            val = node["value"].replace("'", "''")
            op = "!=" if node.get("negated") else "="
            if cat == "primary_diagnosis":
                wheres.append(f"p.primary_diagnosis {op} '{val}'")
            elif cat == "tumor_stage":
                wheres.append(f"p.tumor_stage {op} '{val}'")
            elif cat in ("dna_modality", "rna_modality", "biopsy_modality"):
                joins.add("JOIN assays a ON a.patient_id = p.patient_id")
                wheres.append(f"a.{cat} {op} '{val}'")
            elif cat == "somatic_variant_genes":
                joins.add("JOIN somatic_mutations m ON m.patient_id = p.patient_id")
                wheres.append(f"m.hugo_gene_symbol {op} '{val}'")
            elif cat in ("line_of_therapy", "drug_class"):
                joins.add("JOIN treatments t ON t.patient_id = p.patient_id")
                wheres.append(f"t.{cat} {op} '{val}'")
        join_sql = " ".join(sorted(joins))
        where_sql = " AND ".join(wheres) if wheres else "1=1"
        return f"SELECT DISTINCT p.patient_id FROM patients p {join_sql} WHERE {where_sql}"
