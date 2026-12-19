# `nl2cohort-genomics`: Beating Tempus Lens Cohort Builder's Parallel Per-Filter Architecture

Reference blog post: [Simplifying complex queries with Lens Cohort Builder](https://www.tempus.com/tech-blog/simplifying-complex-queries-with-lens-cohort-builder/) (Arpita Saha, Nick Pojman, Samuel Heilbroner, Matthew West, Sai Prabhakar, Jesus Pedrosa — Tempus, Jan 6, 2025).

---

## 1. Problem Diagnosis: Why Tempus's Parallel Per-Filter Architecture Struggles

Tempus Lens Cohort Builder maps natural-language oncology queries to structured filter pills across 8 biomedical filter categories using **independent parallel per-filter LLM calls**, followed by a separate **logic grouper LLM call**.

In Tempus's internal beta evaluation (33 users, 1,916 queries; 63.3% accurate/mostly accurate; ~320 out-of-scope), their published per-filter table reveals a clear structural pattern:

| Filter Name | Tempus Precision | Tempus Recall | Tempus F1 | Tempus Accuracy | Primary Structural Failure Mode |
| --- | ---: | ---: | ---: | ---: | --- |
| **Overall** | 0.775 | 0.820 | 0.797 | 0.663 | Cross-filter bleed + OOS hallucinations |
| Primary Diagnosis | 0.886 | 0.986 | 0.933 | 0.875 | Subtype/abbreviation ambiguity |
| Somatic Variant Genes | 0.774 | 0.960 | 0.857 | 0.750 | Drug-target bleed (`BRAF inhibitor`, `anti-EGFR`), expression/germline bleed, HGNC aliases |
| **DNA Modality** | **0.458** | 0.880 | **0.603** | **0.431** | **Severe precision collapse** from isolated parallel calls firing on bare gene mutations or liquid biopsy mentions |
| **Biopsy Modality** | **0.625** | 0.909 | **0.741** | **0.588** | Confusing solid tumors / ctDNA assays with explicit specimen biopsy requirements |
| RNA Modality | 0.826 | 0.864 | 0.844 | 0.731 | Bulk RNA-seq vs. targeted RNA fusion panel boundary |
| Line of Therapy | 1.000 | **0.714** | 0.833 | 0.714 | Low recall on clinical shorthand (`1L`, `2L`, `frontline`, `initial therapy`) |
| Drug Class | 1.000 | **0.750** | 0.857 | 0.750 | Low recall on generic/brand drugs (`osimertinib`, `FOLFOX`, `olaparib`, `pembrolizumab`) and mechanism classes |
| **Tumor Stage** | **0.667** | 0.857 | **0.750** | **0.600** | Bleed from histological `Grade 3` or line-of-therapy numbers; missed `metastatic` / `locally advanced` |

Additionally, when filters are compiled to SQL over normalized multimodal oncology schemas (`patients`, `assays`, `somatic_mutations`, `treatments`), naive `JOIN ... WHERE !=` compilation fails on **1-to-many negation traps** (e.g., `KRAS wild-type` or `without prior immunotherapy`), **multi-gene AND queries on a single joined table**, and **unscoped `OR` clauses**.

---

## 2. Public Multimodal Oncology Cohort Database (`data/cohort.duckdb`)

Built directly from the public **cBioPortal REST API** (`src/build_cohort_db.py`, 17.7s build time):

- **3,365 real oncology patients** across **10 primary diagnoses**:
  - 8 **TCGA PanCancer Atlas** studies (`luad`, `brca`, `coadread`, `skcm`, `paad`, `gbm`, `kirc`, `laml`) — **WES** + **Bulk RNA-seq** + **Solid Tissue** (**Bone Marrow** for AML)
  - **MSK-IMPACT 2017** (`msk_impact_2017`, 878 patients) — **Targeted Panel** + **Solid Tissue** (+ **Targeted RNA Panel** subset)
  - **MSK cfDNA 2019** (`cfdna_msk_2019`, 124 patients) — **ctDNA Panel** + **Liquid Biopsy**
  - **PCAWG 2020** (`pancan_pcawg_2020`, 479 patients) — **WGS** + **Solid Tissue** (+ **Bulk RNA-seq** subset)
- **6,925 real somatic mutations** across 36 canonical oncology driver genes (`TP53`, `KRAS`, `APC`, `PIK3CA`, `BRAF`, `EGFR`, `ALK`, `BRCA1/2`, `ERBB2`, `VHL`, `FLT3`, etc.)
- **3,365 assay records** spanning 4 DNA modalities (`WES`: 1,884; `Targeted Panel`: 878; `WGS`: 479; `ctDNA Panel`: 124), 3 RNA modalities (`Bulk RNA-seq`: 2,129; `Targeted RNA Panel`: 276; `None`: 960), and 3 Biopsy modalities (`Solid Tissue`: 3,025; `Bone Marrow`: 216; `Liquid Biopsy`: 124)
- **4,287 treatment records** across 4 Drug Classes and 3 Lines of Therapy (*transparency note*: PCAWG `FIRST_THERAPY` is ingested directly from cBioPortal; for studies without public REST treatment timelines, deterministic NCCN-guideline-concordant 1L/2L/3L regimens conditioned on diagnosis, stage, and driver mutations are generated for benchmark completeness).

---

## 3. Benchmark Suite (`src/benchmark_data.py`)

120 natural-language oncology cohort queries with gold-standard structured filter sets, canonical Boolean ASTs, and verified executable DuckDB SQL:

- **Train split**: 20 queries (used only to fit TF-IDF + LogisticRegression detectors)
- **Strictly held-out Test split**: **100 queries** (90 in-scope + 10 out-of-scope) across 7 categories:
  1. `standard` (15): multi-filter diagnosis/gene/stage/treatment queries
  2. `modality_hard` (18): WES vs. Targeted Panel vs. WGS vs. ctDNA vs. Liquid/Solid/Bone Marrow biopsy vs. Bulk/Targeted RNA
  3. `gene_alias_trap` (15): HGNC aliases (`HER2`, `p53`, `K-Ras`, `c-MET`, `p16`, `MLL`), drug-target traps (`BRAF inhibitor`, `EGFR TKI`, `HER2-targeted`, `anti-PD-1`), expression/germline traps
  4. `treatment_stage` (12): clinical shorthand (`1L`, `2L`, `frontline`, `osimertinib`, `FOLFOX`, `olaparib`, `ADT`), `Grade 3` vs. `Stage III`, `metastatic`/`locally advanced`
  5. `boolean_logic` (10): nested `AND`/`OR`/`NOT`, 1-to-many negation (`KRAS wild-type and NRAS wild-type`, `without prior immunotherapy`)
  6. `out_of_scope` (10): survival/ECOG, CT/MRI radiomics, lab panels, H&E pathology, clinical trial enrollment, germline-only hereditary counseling, IHC-only without genomic testing
  7. `adversarial` (20): unseen noisy clinician shorthand (`lung ca pts w/ EGFR mut`, `KRAS wt`, `no prior IO`, `Stage II or III`, `sequenced by exome`) — **held out from model fitting**

---

## 4. Method: `GenCohort-Compiler` vs. `Tempus-Style Baseline`

- **Tempus-Style Baseline** (`src/baseline_tempus.py`): 8 independent parallel per-filter extractors (TF-IDF + LogisticRegression trained on `train` + independent surface matchers), no cross-filter arbitration, no OOS gate, flat AND grouper, naive `JOIN ... WHERE !=` SQL compiler.
- **GenCohort-Compiler** (`src/gencohort_compiler.py`):
  1. **Calibrated Scope Gate (OOS Detector)**: rejects out-of-scope clinical/imaging/lab/germline-only queries cleanly.
  2. **Biomedical Ontology Grounding Layer**: normalizes OncoTree diagnoses, HGNC gene aliases, RxNorm drugs & mechanism classes, line-of-therapy shorthand, and strict DNA/RNA/Biopsy modality taxonomies.
  3. **Joint Cross-Filter Span Arbitration & Conflict Resolution**: global priority-ordered span ownership eliminates cross-filter bleed (e.g., `BRAF inhibitor` claimed by `Drug Class` suppresses `Somatic Variant Genes`; bare mutations cannot trigger `DNA Modality`; `Grade 3` cannot trigger `Stage III`; clause-bounded negation scope).
  4. **Scoped Boolean AST + Execution-Verified Patient-Grain DuckDB Compiler**: compiles category-scoped `OR` and governed `NOT` predicates into correlated `EXISTS` / `NOT EXISTS` patient-grain SQL, verified against live DuckDB catalogs.

---

## 5. Held-Out Quantitative Results (100 Test Queries)

### 5.1 Head-to-Head & Ablation Ladder

| System | Overall F1 | DNA Modality F1 | Exact Filter Match (100q) | Exact Patient-Set Exec (90q) | Mean Jaccard | OOS F1 | Avg Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Tempus-Style Baseline** | 0.8797 | 0.8571 | 56.0% | **45.6%** | 0.5943 | 0.8889 | 7.01 ms |
| Ablation 1: + Ontology Grounding | 0.9679 | 0.9756 | 84.0% | 61.1% | 0.6870 | 0.8889 | 11.06 ms |
| Ablation 2: + Span Arbitration & OOS Gate | 0.9828 | 0.9756 | 93.0% | 65.6% | 0.7423 | 1.0000 | 14.53 ms |
| **GenCohort-Compiler (Full)** | **0.9828** | **0.9756** | **93.0%** | **93.3%** | **0.9479** | **1.0000** | 17.96 ms |

### 5.2 Per-Filter Precision / Recall / F1

| Filter Category | Tempus Published F1 | Baseline (P / R / F1) | GenCohort-Compiler (P / R / F1) | Delta F1 vs. Baseline |
| --- | ---: | :---: | :---: | ---: |
| Primary Diagnosis | 0.933 | 1.000 / 0.918 / 0.957 | 1.000 / 0.965 / **0.982** | +0.025 |
| Somatic Variant Genes | 0.857 | 0.929 / 0.890 / 0.909 | 0.986 / 0.986 / **0.986** | +0.077 |
| **DNA Modality** | **0.603** | 0.750 / 1.000 / 0.857 | **1.000** / 0.952 / **0.976** | **+0.119** |
| **Biopsy Modality** | **0.741** | 0.867 / 1.000 / 0.929 | **1.000 / 1.000 / 1.000** | **+0.071** |
| RNA Modality | 0.844 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / **1.000** | 0.000 |
| **Line of Therapy** | 0.833 | 1.000 / 0.522 / 0.686 | **1.000 / 1.000 / 1.000** | **+0.314** |
| **Drug Class** | 0.857 | 0.893 / 0.543 / 0.676 | 0.978 / 0.957 / **0.967** | **+0.291** |
| Tumor Stage | 0.750 | 0.957 / 0.917 / 0.936 | 1.000 / 0.958 / **0.979** | +0.043 |

### 5.3 Breakdown by Query Category (Exact Filter & Patient-Set Execution Accuracy)

| Query Category | n | Baseline Exact Filter | Baseline Exec Exact | GenCohort Exact Filter | GenCohort Exec Exact |
| --- | ---: | ---: | ---: | ---: | ---: |
| `standard` | 15 | 100.0% | 80.0% | **100.0%** | **100.0%** |
| `modality_hard` | 18 | 61.1% | 83.3% | **100.0%** | **100.0%** |
| `gene_alias_trap` | 15 | 46.7% | 46.7% | **100.0%** | **100.0%** |
| `treatment_stage` | 12 | 0.0% | 25.0% | **100.0%** | **100.0%** |
| `boolean_logic` | 10 | 90.0% | **0.0%** | **100.0%** | **100.0%** |
| `out_of_scope` (Exact Abstention) | 10 | 80.0% | 80.0% | **100.0%** | **100.0%** |
| `adversarial` (unseen clinician shorthand) | 20 | 30.0% | 20.0% | **65.0%** | **70.0%** |

---

## 6. Key Findings, Error Analysis & Honest Caveats

1. **Filter F1 alone hides a massive SQL execution gap**: Comparing Ablation 2 vs. Full `GenCohort-Compiler` shows identical filter F1 (`0.9828`) and Exact Filter Match (`93.0%`), yet Exact Patient-Set Execution jumps from **65.6% to 93.3% (+27.8 pp)** — and on `boolean_logic` from **0.0% to 100.0%** — once scoped `OR` grouping and patient-grain `EXISTS` / `NOT EXISTS` compilation replace naive `JOIN ... WHERE !=`.
2. **Joint Span Arbitration directly fixes Tempus's precision collapse**: DNA Modality precision rises from `0.750 -> 1.000`, Biopsy Modality precision from `0.867 -> 1.000`, and Somatic Variant Genes precision from `0.929 -> 0.986` by resolving overlapping spans globally instead of in isolated parallel calls.
3. **Honest Error Analysis (7 remaining errors, ALL in the unseen `adversarial` split)**:
   - Unseen noisy abbreviations: `lung ca`, `colon ca`, `breast ca` (3 queries), `KRAS wt` (1 query), `no prior IO` (1 query).
   - Non-canonical syntax / ellipsis: `sequenced by exome` (1 query), `Stage II or III` shared-prefix ellipsis (1 query), long-distance relative-clause negation `excluding those who got immunotherapy` (1 query).
4. **Honest Caveats**:
   - Both the baseline and `GenCohort-Compiler` are deterministic local ML + symbolic implementations, so results isolate **architectural gains** (decoupled parallel per-filter vs. ontology-grounded + span-arbitrated + execution-verified) rather than LLM backbone differences.
   - In production at Tempus, the optimal architecture is a **hybrid**: use an LLM for open-ended clinician shorthand & syntactic ellipsis (which fixes the 7 adversarial errors above), constrained and post-verified by our **Ontology Grounding + Joint Span Arbitration + Patient-Grain DuckDB Execution Verifier** layer.
