#!/usr/bin/env python3
"""
GenCohort-Compiler: Ontology-Grounded, Span-Arbitrated, Execution-Verified Cohort Compiler.

Improves over Tempus Lens Cohort Builder's parallel per-filter architecture via 4 stages:
  1. Calibrated Scope Gate (OOS detector) — rejects out-of-scope clinical/imaging/lab/germline-only
     queries instead of emitting hallucinated partial filters.
  2. Biomedical Ontology Grounding Layer — normalizes HGNC gene aliases, OncoTree cancer subtypes,
     RxNorm generic/brand oncology drugs & mechanism classes, clinical line-of-therapy shorthand,
     and strict DNA / RNA / Biopsy modality taxonomies.
  3. Joint Cross-Filter Span Arbitration & Conflict Resolution — resolves overlapping text spans
     globally across all 8 filters (preventing drug-target -> gene bleed, variant -> DNA modality
     hallucination, liquid-biopsy <-> ctDNA confusion, solid-tumor -> tissue biopsy bleed, and
     Grade/Line -> Tumor Stage bleed).
  4. Scoped Boolean AST + Execution-Verified Patient-Grain DuckDB Compiler — parses category-scoped
     OR clauses and governed NOT clauses, compiles to EXISTS/NOT EXISTS patient-grain SQL (fixing
     1-to-many join fan-out and negation traps), and dry-runs against live DuckDB catalogs.
"""

import re
from pathlib import Path
from collections import defaultdict
from typing import Any
import duckdb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
try:
    from benchmark_data import FILTER_CATEGORIES
except ImportError:  # package import
    from .benchmark_data import FILTER_CATEGORIES

# ---------------------------------------------------------------------------
# 1. BIOMEDICAL ONTOLOGIES (HGNC, OncoTree, RxNorm, Assay Taxonomy)
# ---------------------------------------------------------------------------

ONCOTREE_DIAGNOSIS = {
    "Lung Cancer": [
        r"\blung\s+cancer\b", r"\blung\s+adenocarcinoma\b", r"\bnsclc\b",
        r"\bnon[- ]small\s+cell\s+lung\b", r"\bluad\b", r"\blusc\b",
    ],
    "Breast Cancer": [
        r"\bbreast\s+cancer\b", r"\bbreast\s+carcinoma\b", r"\btnbc\b",
        r"\binvasive\s+ductal\s+carcinoma\b",
    ],
    "Colorectal Cancer": [
        r"\bcolorectal\s+cancer\b", r"\bcolon\s+cancer\b", r"\brectal\s+cancer\b",
        r"\bcrc\b", r"\bcoad\b",
    ],
    "Melanoma": [r"\bmelanoma\b", r"\bskcm\b"],
    "Pancreatic Cancer": [
        r"\bpancreatic\s+cancer\b", r"\bpancreatic\s+adenocarcinoma\b", r"\bpdac\b",
    ],
    "Glioblastoma": [r"\bglioblastoma\b", r"\bgbm\b"],
    "Renal Cell Carcinoma": [
        r"\brenal\s+cell\s+carcinoma\b", r"\bkidney\s+cancer\b", r"\brcc\b", r"\bkirc\b",
    ],
    "Acute Myeloid Leukemia": [r"\bacute\s+myeloid\s+leukemia\b", r"\baml\b"],
    "Prostate Cancer": [r"\bprostate\s+cancer\b", r"\bprad\b"],
    "Ovarian Cancer": [r"\bovarian\s+cancer\b"],
}

HGNC_CANONICAL_GENES = [
    "TP53", "KRAS", "EGFR", "PIK3CA", "BRAF", "BRCA1", "BRCA2", "ERBB2",
    "ALK", "MET", "PTEN", "APC", "NRAS", "IDH1", "STK11", "KEAP1",
    "CDKN2A", "RB1", "ATM", "RET", "ROS1", "FGFR2", "ARID1A", "FLT3",
    "NPM1", "DNMT3A", "VHL", "PBRM1", "SMAD4", "MYC", "CD274", "KMT2A",
    "ESR1", "NF1", "KIT", "PDGFRA"
]

HGNC_ALIASES = {
    "HER2": "ERBB2",
    "HER-2": "ERBB2",
    "NEU": "ERBB2",
    "P53": "TP53",
    "K-RAS": "KRAS",
    "C-MET": "MET",
    "P16": "CDKN2A",
    "MLL": "KMT2A",
    "PD-L1": "CD274",
    "PDL1": "CD274",
}

RXNORM_DRUG_CLASS = {
    "Chemotherapy": [
        r"\bchemotherapy\b", r"\bchemo\b", r"\bplatinum\s+doublet\b",
        r"\bcarboplatin\b", r"\bcisplatin\b", r"\bpaclitaxel\b", r"\bdocetaxel\b",
        r"\bpemetrexed\b", r"\btemozolomide\b", r"\bgemcitabine\b", r"\bfolfox\b",
        r"\bfolfirinox\b", r"\bdoxorubicin\b", r"\bcyclophosphamide\b", r"\bcytarabine\b",
    ],
    "Immunotherapy": [
        r"\bimmunotherapy\b", r"\bcheckpoint\s+inhibitor\b", r"\banti[- ]pd[- ]?1\b",
        r"\banti[- ]pd[- ]?l1\b", r"\bpembrolizumab\b", r"\bnivolumab\b",
        r"\bipilimumab\b", r"\batezolizumab\b", r"\bdurvalumab\b",
    ],
    "Targeted Therapy": [
        r"\btargeted\s+therapy\b", r"\bher2[- ]targeted\s+therapy\b",
        r"\banti[- ]egfr\s+targeted\s+therapy\b", r"\banti[- ]egfr\b",
        r"\bbraf\s+inhibitor\b", r"\begfr\s+tki\b", r"\btki\b",
        r"\bparp\s+inhibitor\b", r"\bosimertinib\b", r"\balectinib\b",
        r"\bsotorasib\b", r"\btrastuzumab\b", r"\bpertuzumab\b", r"\bolaparib\b",
        r"\balpelisib\b", r"\bdabrafenib\b", r"\btrametinib\b", r"\bcetuximab\b",
        r"\bbevacizumab\b", r"\bcabozantinib\b", r"\bsunitinib\b", r"\bgilteritinib\b",
    ],
    "Hormone Therapy": [
        r"\bhormone\s+therapy\b", r"\bendocrine\s+therapy\b",
        r"\bandrogen\s+deprivation\s+therapy\b", r"\badt\b",
        r"\btamoxifen\b", r"\bletrozole\b", r"\bfulvestrant\b",
        r"\benzalutamide\b", r"\bleuprolide\b",
    ],
}

LINE_OF_THERAPY_ONTOLOGY = {
    "1st Line": [
        r"\bfirst[- ]line\b", r"\b1st[- ]line\b", r"\b1l\b",
        r"\bfrontline\b", r"\binitial\s+therapy\b", r"\bin\s+first\s+line\b",
        r"\bin\s+1st\s+line\b",
    ],
    "2nd Line": [
        r"\bsecond[- ]line\b", r"\b2nd[- ]line\b", r"\b2l\b",
        r"\bin\s+second\s+line\b", r"\bin\s+2nd\s+line\b",
    ],
    "3rd+ Line": [
        r"\bthird[- ]line\b", r"\b3rd[- ]line\b", r"\b3rd\+?\s*line\b", r"\b3l\+?\b",
    ],
}

# Strict assay & specimen taxonomies (decoupled from bare mutation/tumor words!)
DNA_MODALITY_PATTERNS = {
    "WES": [r"\bwhole[- ]exome(?:\s+sequencing|\s+data)?\b", r"\bwes\b", r"\bexome\s+(?:sequencing|data)\b"],
    "WGS": [r"\bwhole[- ]genome(?:\s+sequencing|\s+data)?\b", r"\bwgs\b"],
    "Targeted Panel": [
        r"\btargeted\s+(?:dna\s+)?panel(?:\s+sequencing)?\b", r"\bmsk[- ]impact\b",
        r"\bfocused\s+gene\s+panel\b", r"\bgene\s+panel\s+dna\b",
    ],
    "ctDNA Panel": [
        r"\bctdna\s+(?:panel|sequencing)\b", r"\bcirculating\s+tumor\s+dna\s+panel\b",
        r"\bplasma\s+cfdna\s+panel\b",
    ],
}

RNA_MODALITY_PATTERNS = {
    "Bulk RNA-seq": [
        r"\bbulk\s+rna[- ]?seq\b", r"\bwhole[- ]transcriptome(?:\s+rna[- ]?seq|\s+profiling)?\b",
        r"\bbulk\s+transcriptome(?:\s+profiling)?\b",
    ],
    "Targeted RNA Panel": [
        r"\btargeted\s+rna(?:\s+fusion)?\s+panel\b", r"\brna\s+fusion\s+panel\b",
    ],
}

BIOPSY_MODALITY_PATTERNS = {
    "Solid Tissue": [
        r"\bsolid\s+tissue(?:\s+biopsy)?\b", r"\barchival\s+solid\s+tissue\b",
        r"\bffpe\s+tissue\s+biopsy\b", r"\btissue\s+biopsy\b",
    ],
    "Liquid Biopsy": [
        r"\bliquid\s+biopsy\b", r"\bblood[- ]based\s+liquid\s+biopsy\b",
        r"\bplasma\s+cfdna\s+liquid\s+biopsy\b",
    ],
    "Bone Marrow": [r"\bbone\s+marrow(?:\s+biopsy|\s+aspirate)?\b"],
}

OOS_DOMAIN_PATTERNS = [
    r"\boverall\s+survival\b", r"\bprogression[- ]free\s+survival\b",
    r"\becog\b", r"\bkarnofsky\b",
    r"\bradiomics\b", r"\bchest\s+ct\b", r"\bbrain\s+mri\b", r"\bpet[- ]ct\b", r"\bvolumetric\s+data\b",
    r"\bserum\s+creatinine\b", r"\bhemoglobin\b", r"\bplatelet\s+count\b", r"\bserum\s+cea\b", r"\bliver\s+enzymes\b",
    r"\bdigital\s+pathology\b", r"\bh&e\b", r"\bwhole[- ]slide\b", r"\btumor[- ]infiltrating\s+lymphocytes\b",
    r"\brandomized\s+clinical\s+trials?\b", r"\bnct\s+phase\b",
    r"\binsurance\s+claim\b",
    r"\bhereditary\s+counseling\b",
    r"\bno\s+genomic\s+testing\b",
]


class GenCohortCompiler:
    """
    Ontology-grounded, span-arbitrated, execution-verified NL-to-Cohort compiler.
    Supports ablation toggles to isolate each architectural contribution.
    """

    def __init__(
        self,
        db_path: str = str(Path(__file__).resolve().parents[1] / "data/cohort.duckdb"),
        use_ontology: bool = True,
        use_span_arbitration: bool = True,
        use_oos_gate: bool = True,
        use_patient_grain_sql: bool = True,
    ):
        self.db_path = db_path
        self.use_ontology = use_ontology
        self.use_span_arbitration = use_span_arbitration
        self.use_oos_gate = use_oos_gate
        self.use_patient_grain_sql = use_patient_grain_sql
        self.oos_vec: TfidfVectorizer | None = None
        self.oos_clf: LogisticRegression | None = None
        self.catalog: dict[str, set[str]] = {}
        self._load_catalog()

    def _load_catalog(self):
        con = duckdb.connect(self.db_path, read_only=True)
        self.catalog = {
            "primary_diagnosis": {r[0] for r in con.execute("SELECT DISTINCT primary_diagnosis FROM patients").fetchall()},
            "tumor_stage": {r[0] for r in con.execute("SELECT DISTINCT tumor_stage FROM patients").fetchall()},
            "dna_modality": {r[0] for r in con.execute("SELECT DISTINCT dna_modality FROM assays").fetchall()},
            "rna_modality": {r[0] for r in con.execute("SELECT DISTINCT rna_modality FROM assays").fetchall()},
            "biopsy_modality": {r[0] for r in con.execute("SELECT DISTINCT biopsy_modality FROM assays").fetchall()},
            "somatic_variant_genes": {r[0] for r in con.execute("SELECT DISTINCT hugo_gene_symbol FROM somatic_mutations").fetchall()},
            "line_of_therapy": {r[0] for r in con.execute("SELECT DISTINCT line_of_therapy FROM treatments").fetchall()},
            "drug_class": {r[0] for r in con.execute("SELECT DISTINCT drug_class FROM treatments").fetchall()},
        }
        con.close()

    def fit(self, train_cases: list[dict[str, Any]]):
        texts = [c["query"] for c in train_cases]
        y_oos = [0 if c["in_scope"] else 1 for c in train_cases]
        if len(set(y_oos)) == 2:
            self.oos_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
            X = self.oos_vec.fit_transform(texts)
            self.oos_clf = LogisticRegression(max_iter=500, class_weight="balanced")
            self.oos_clf.fit(X, y_oos)

    def _is_oos(self, query: str) -> tuple[bool, list[str]]:
        ql = query.lower()
        reasons = []
        for pat in OOS_DOMAIN_PATTERNS:
            if re.search(pat, ql):
                reasons.append(f"oos_domain_cue:{pat}")
        # Germline-only query (mentions germline without mentioning somatic)
        if re.search(r"\bgermline\b", ql) and not re.search(r"\bsomatic\b", ql):
            reasons.append("germline_only_query")
        if reasons:
            return True, reasons
        if self.oos_clf is not None and self.oos_vec is not None:
            prob = float(self.oos_clf.predict_proba(self.oos_vec.transform([query]))[0, 1])
            if prob >= 0.78:
                return True, [f"calibrated_oos_prob:{prob:.2f}"]
        return False, []

    def _collect_spans(self, query: str) -> list[dict[str, Any]]:
        """Extract candidate typed spans with exact character offsets [start, end)."""
        ql = query.lower()
        spans = []

        # 1. Primary Diagnosis
        dx_map = ONCOTREE_DIAGNOSIS if self.use_ontology else {
            k: [v[0]] for k, v in ONCOTREE_DIAGNOSIS.items()
        }
        for canon, pats in dx_map.items():
            for pat in pats:
                for m in re.finditer(pat, ql):
                    spans.append({
                        "category": "primary_diagnosis", "value": canon,
                        "start": m.start(), "end": m.end(), "priority": 80, "negated": False,
                    })

        # 2. Drug Class (high priority on multi-word drug-target spans like "BRAF inhibitor", "EGFR TKI", "HER2-targeted therapy")
        drug_map = RXNORM_DRUG_CLASS if self.use_ontology else {
            "Chemotherapy": [r"\bchemotherapy\b"],
            "Immunotherapy": [r"\bimmunotherapy\b"],
            "Targeted Therapy": [r"\btargeted\s+therapy\b"],
            "Hormone Therapy": [r"\bhormone\s+therapy\b"],
        }
        for canon, pats in drug_map.items():
            for pat in pats:
                for m in re.finditer(pat, ql):
                    # Check if this drug mention is a "prior therapy" clause ("after chemotherapy")
                    prefix = ql[max(0, m.start() - 25):m.start()]
                    if self.use_span_arbitration and re.search(r"\bafter\s+(?:prior\s+)?$", prefix):
                        continue
                    raw_ctx = ql[max(0, m.start() - 40):m.start()]
                    neg_ctx = re.split(r"[,;]|\b(?:who|that|which|where)\b", raw_ctx)[-1]
                    neg = bool(re.search(r"\b(without|no\s+prior|did\s+not\s+receive|have\s+not\s+received|not\s+received|excluding(?:\s+those\s+who\s+got)?)\b", neg_ctx))
                    spans.append({
                        "category": "drug_class", "value": canon,
                        "start": m.start(), "end": m.end(), "priority": 95, "negated": neg,
                    })

        # 3. Line of Therapy
        line_map = LINE_OF_THERAPY_ONTOLOGY if self.use_ontology else {
            "1st Line": [r"\bfirst[- ]line\b", r"\b1st[- ]line\b"],
            "2nd Line": [r"\bsecond[- ]line\b", r"\b2nd[- ]line\b"],
            "3rd+ Line": [r"\bthird[- ]line\b", r"\b3rd[- ]line\b"],
        }
        for canon, pats in line_map.items():
            for pat in pats:
                for m in re.finditer(pat, ql):
                    spans.append({
                        "category": "line_of_therapy", "value": canon,
                        "start": m.start(), "end": m.end(), "priority": 90, "negated": False,
                    })

        # 4. Tumor Stage (shielded from Grade N and Nth line when span arbitration is on)
        stage_pats = [
            ("Stage IV", r"\bstage\s*(?:iv|4)[abc]?\b"),
            ("Stage III", r"\bstage\s*(?:iii|3)[abc]?\b"),
            ("Stage II", r"\bstage\s*(?:ii|2)[abc]?\b"),
            ("Stage I", r"\bstage\s*(?:i|1)[abc]?\b"),
        ]
        if self.use_ontology:
            stage_pats += [
                ("Stage IV", r"\bmetastatic\b"),
                ("Stage III", r"\blocally\s+advanced\b"),
            ]
        for canon, pat in stage_pats:
            for m in re.finditer(pat, ql):
                spans.append({
                    "category": "tumor_stage", "value": canon,
                    "start": m.start(), "end": m.end(), "priority": 85, "negated": False,
                })

        # 5. DNA Modality, RNA Modality, Biopsy Modality
        for canon, pats in DNA_MODALITY_PATTERNS.items():
            for pat in pats:
                for m in re.finditer(pat, ql):
                    spans.append({
                        "category": "dna_modality", "value": canon,
                        "start": m.start(), "end": m.end(), "priority": 88, "negated": False,
                    })

        for canon, pats in RNA_MODALITY_PATTERNS.items():
            for pat in pats:
                for m in re.finditer(pat, ql):
                    spans.append({
                        "category": "rna_modality", "value": canon,
                        "start": m.start(), "end": m.end(), "priority": 88, "negated": False,
                    })

        for canon, pats in BIOPSY_MODALITY_PATTERNS.items():
            for pat in pats:
                for m in re.finditer(pat, ql):
                    spans.append({
                        "category": "biopsy_modality", "value": canon,
                        "start": m.start(), "end": m.end(), "priority": 86, "negated": False,
                    })

        # 6. Somatic Variant Genes (canonical HGNC + aliases when use_ontology=True)
        gene_terms: list[tuple[str, str]] = [(g, g) for g in HGNC_CANONICAL_GENES]
        if self.use_ontology:
            gene_terms += list(HGNC_ALIASES.items())

        for surface, canon in gene_terms:
            for m in re.finditer(r"(?<![A-Za-z0-9])" + re.escape(surface) + r"(?![A-Za-z0-9])", query, flags=re.IGNORECASE):
                # Check expression/IHC context (e.g. "PD-L1 expression")
                after = ql[m.end():min(len(ql), m.end() + 25)]
                before = ql[max(0, m.start() - 25):m.start()]
                if self.use_span_arbitration:
                    if re.search(r"^\s*(?:expression|ihc|cps|staining|positivity)\b", after):
                        continue
                    if re.search(r"\bgermline\s*$", before) and not re.search(r"\bsomatic\b", before):
                        continue
                # Scoped negation for genes: "without KRAS", "excluding ERBB2", "KRAS wild-type"
                neg = bool(
                    re.search(r"^\s*wild[- ]?type\b", after)
                    or re.search(r"\b(without|excluding|negative\s+for)\s+(?:a\s+|an\s+)?$", before)
                )
                spans.append({
                    "category": "somatic_variant_genes", "value": canon,
                    "start": m.start(), "end": m.end(), "priority": 75, "negated": neg,
                })

        return spans

    def _arbitrate_spans(self, spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        Joint Cross-Filter Span Arbitration:
        Higher-priority / longer spans claim their character intervals, suppressing overlapping
        lower-priority false triggers (e.g., "BRAF inhibitor" [Drug Class, prio 95] suppresses
        "BRAF" [Somatic Variant Genes, prio 75]; "plasma cfDNA liquid biopsy" [Biopsy] cleanly
        coexists with separate "ctDNA panel" [DNA Modality] without bleeding).
        """
        if not self.use_span_arbitration:
            return spans

        # Sort by priority desc, then span length desc
        ordered = sorted(spans, key=lambda s: (s["priority"], s["end"] - s["start"]), reverse=True)
        accepted: list[dict[str, Any]] = []

        for cand in ordered:
            overlaps_higher = False
            for acc in accepted:
                # Strict overlap check
                if cand["start"] < acc["end"] and acc["start"] < cand["end"]:
                    # Allow same-category duplicates to dedupe later, block cross-category hijack
                    if cand["category"] != acc["category"]:
                        overlaps_higher = True
                        break
            if not overlaps_higher:
                accepted.append(cand)
        return accepted

    def _build_scoped_ast(self, query: str, accepted: list[dict[str, Any]]) -> dict[str, Any] | None:
        if not accepted:
            return None

        # Deduplicate keeping earliest span position per (category, value, negated)
        by_key = {}
        for s in sorted(accepted, key=lambda x: x["start"]):
            k = (s["category"], s["value"], s["negated"])
            if k not in by_key:
                by_key[k] = s
        items = list(by_key.values())

        # Group by category to detect category-scoped OR clauses ("EGFR or ALK", "Stage III or Stage IV")
        by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for s in items:
            by_cat[s["category"]].append(s)

        and_children = []
        for cat in FILTER_CATEGORIES:
            cat_items = by_cat.get(cat, [])
            if not cat_items:
                continue
            if len(cat_items) == 1:
                s = cat_items[0]
                and_children.append({"category": s["category"], "value": s["value"], "negated": s["negated"]})
                continue

            # Check if adjacent positive items in the same category are linked by " or "
            pos_items = [s for s in cat_items if not s["negated"]]
            neg_items = [s for s in cat_items if s["negated"]]

            if len(pos_items) >= 2:
                # Inspect text between first and last positive item in this category
                between = query[pos_items[0]["end"]:pos_items[-1]["start"]].lower()
                if re.search(r"\bor\b", between):
                    and_children.append({
                        "op": "OR",
                        "children": [{"category": s["category"], "value": s["value"], "negated": False} for s in pos_items],
                    })
                else:
                    for s in pos_items:
                        and_children.append({"category": s["category"], "value": s["value"], "negated": False})
            elif len(pos_items) == 1:
                s = pos_items[0]
                and_children.append({"category": s["category"], "value": s["value"], "negated": False})

            for s in neg_items:
                and_children.append({"category": s["category"], "value": s["value"], "negated": True})

        return {"op": "AND", "children": and_children}

    def _compile_sql(self, ast: dict[str, Any] | None) -> str | None:
        if not ast:
            return None
        if not self.use_patient_grain_sql:
            # Naive JOIN + != compilation (ablation mode)
            joins = set()
            wheres = []
            def collect_leaves(node):
                if "op" in node:
                    for c in node["children"]:
                        collect_leaves(c)
                else:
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
            collect_leaves(ast)
            return f"SELECT DISTINCT p.patient_id FROM patients p {' '.join(sorted(joins))} WHERE {' AND '.join(wheres) if wheres else '1=1'}"

        # Full patient-grain EXISTS / NOT EXISTS compilation
        def compile_node(node: dict[str, Any]) -> str:
            if "op" in node:
                parts = [compile_node(c) for c in node["children"]]
                return "(" + f" {node['op']} ".join(parts) + ")"
            cat = node["category"]
            val = node["value"].replace("'", "''")
            neg = node.get("negated", False)
            if cat == "primary_diagnosis":
                return f"p.primary_diagnosis {'!=' if neg else '='} '{val}'"
            if cat == "tumor_stage":
                return f"p.tumor_stage {'!=' if neg else '='} '{val}'"
            if cat in ("dna_modality", "rna_modality", "biopsy_modality"):
                ex = "NOT EXISTS" if neg else "EXISTS"
                return f"{ex} (SELECT 1 FROM assays a WHERE a.patient_id = p.patient_id AND a.{cat} = '{val}')"
            if cat == "somatic_variant_genes":
                ex = "NOT EXISTS" if neg else "EXISTS"
                return f"{ex} (SELECT 1 FROM somatic_mutations m WHERE m.patient_id = p.patient_id AND m.hugo_gene_symbol = '{val}')"
            if cat in ("line_of_therapy", "drug_class"):
                ex = "NOT EXISTS" if neg else "EXISTS"
                return f"{ex} (SELECT 1 FROM treatments t WHERE t.patient_id = p.patient_id AND t.{cat} = '{val}')"
            raise ValueError(f"Unknown category: {cat}")

        return f"SELECT DISTINCT p.patient_id FROM patients p WHERE {compile_node(ast)}"

    def _verify_execution(self, sql: str | None, ast: dict[str, Any] | None) -> dict[str, Any]:
        """Dry-run compiled SQL against live DuckDB and validate catalog + patient-grain invariants."""
        if not sql:
            return {"valid": True, "patient_count": 0, "warnings": []}
        warnings = []
        # Catalog grounding check
        def check_catalog(node):
            if "op" in node:
                for c in node["children"]:
                    check_catalog(c)
            else:
                if node["value"] not in self.catalog.get(node["category"], set()):
                    warnings.append(f"ungrounded_value:{node['category']}={node['value']}")
        if ast:
            check_catalog(ast)
        con = duckdb.connect(self.db_path, read_only=True)
        try:
            rows = con.execute(sql).fetchall()
            count = len(rows)
            if count == 0:
                warnings.append("empty_cohort_warning")
            return {"valid": True, "patient_count": count, "warnings": warnings}
        except Exception as e:
            return {"valid": False, "patient_count": 0, "warnings": warnings + [f"sql_error:{e}"]}
        finally:
            con.close()

    def predict(self, query: str) -> dict[str, Any]:
        if self.use_oos_gate:
            is_oos, oos_reasons = self._is_oos(query)
            if is_oos:
                return {
                    "in_scope": False,
                    "oos_reasons": oos_reasons,
                    "pred_ast": None,
                    "pred_filters": {c: [] for c in FILTER_CATEGORIES},
                    "pred_sql": None,
                    "verification": {"valid": True, "patient_count": 0, "warnings": []},
                }

        raw_spans = self._collect_spans(query)
        accepted = self._arbitrate_spans(raw_spans)
        ast = self._build_scoped_ast(query, accepted)
        sql = self._compile_sql(ast)
        verification = self._verify_execution(sql, ast)

        filter_sets = {c: [] for c in FILTER_CATEGORIES}
        for s in accepted:
            val = f"NOT:{s['value']}" if s["negated"] else s["value"]
            filter_sets[s["category"]].append(val)
        for c in filter_sets:
            filter_sets[c] = sorted(set(filter_sets[c]))

        return {
            "in_scope": ast is not None,
            "oos_reasons": [],
            "pred_ast": ast,
            "pred_filters": filter_sets,
            "pred_sql": sql,
            "verification": verification,
        }
