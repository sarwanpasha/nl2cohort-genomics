# nl2cohort-genomics

**Ontology-grounded, span-arbitrated, execution-verified compilation of natural-language oncology cohort queries.**

This repository studies the natural-language cohort query problem described in Tempus's engineering post
[**"Simplifying complex queries with Lens Cohort Builder"**](https://www.tempus.com/tech-blog/simplifying-complex-queries-with-lens-cohort-builder/)
(Arpita Saha, Nick Pojman, Samuel Heilbroner, Matthew West, Sai Prabhakar, Jesus Pedrosa; January 6, 2025).
It builds a reproducible benchmark on public multimodal oncology data from cBioPortal, reproduces the decoupled
parallel per-filter architecture as a baseline, and evaluates a compiler design that improves on it.

## The problem

Tempus Lens lets researchers build oncology cohorts by combining biomedical filter "pills". Lens Cohort Builder
adds a natural-language interface on top: each filter is tied to its own LLM call with a custom prompt, the
filters are processed **in parallel**, and a subsequent LLM call groups them into logical relationships.

In Tempus's internal beta (33 users, 1,916 queries), 63.3% of queries were rated accurate or mostly accurate,
and about 320 queries fell outside the tool's intended scope. Their published per-filter results show a
characteristic pattern:

| Filter | Precision | Recall | F1 | Accuracy |
| --- | ---: | ---: | ---: | ---: |
| Overall | 0.775 | 0.820 | 0.797 | 0.663 |
| Primary Diagnosis | 0.886 | 0.986 | 0.933 | 0.875 |
| Somatic Variant Genes | 0.774 | 0.960 | 0.857 | 0.750 |
| **DNA Modality** | **0.458** | 0.880 | **0.603** | **0.431** |
| Biopsy Modality | 0.625 | 0.909 | 0.741 | 0.588 |
| RNA Modality | 0.826 | 0.864 | 0.844 | 0.731 |
| Line of Therapy | 1.000 | 0.714 | 0.833 | 0.714 |
| Drug Class | 1.000 | 0.750 | 0.857 | 0.750 |
| Tumor Stage | 0.667 | 0.857 | 0.750 | 0.600 |

Reading the table structurally:

- **DNA Modality** has high recall but very low precision (0.458). An extractor that only sees its own filter
  tends to fire on related mentions such as somatic mutations or liquid biopsy requests.
- **Biopsy Modality** and **Tumor Stage** show the same precision drop from cross-concept confusion.
- **Line of Therapy** and **Drug Class** have perfect precision but lower recall, consistent with missed
  clinical shorthand (`1L`, `frontline`) and drug names.
- A separate logic grouper and downstream SQL generation add a second failure surface: negation and `OR`
  over one-to-many tables (mutations, treatments) can silently return the wrong patient set even when the
  extracted filters look right.

## Approach

```mermaid
flowchart LR
    Q[Natural-language cohort query] --> S{Scope gate}
    S -- out of scope --> X[Abstain: no filters]
    S -- in scope --> O[Ontology grounding<br/>OncoTree, HGNC aliases,<br/>RxNorm drugs and classes,<br/>assay and specimen taxonomy]
    O --> A[Joint cross-filter<br/>span arbitration]
    A --> B[Scoped boolean AST<br/>AND / OR / NOT]
    B --> C[Patient-grain SQL<br/>EXISTS / NOT EXISTS]
    C --> V{DuckDB dry-run<br/>and catalog check}
    V --> R[Cohort patient set]

    subgraph Baseline[Tempus-style baseline]
        direction TB
        P1[Filter 1 extractor] --> G[Logic grouper]
        P2[Filter 2 extractor] --> G
        Pn[Filter N extractor] --> G
        G --> N[Naive JOIN ... != SQL]
    end
```

**1. Scope gate.** Queries about concepts outside the schema (survival, ECOG, radiomics, lab values,
pathology slides, trial enrollment, germline-only requests) are rejected instead of being mapped to partial,
misleading filters.

**2. Ontology grounding.** Surface mentions are normalized to catalog values: OncoTree-style cancer types
(`NSCLC`, `CRC`, `PDAC`), HGNC gene aliases (`HER2` to `ERBB2`, `p53` to `TP53`, `MLL` to `KMT2A`),
RxNorm-style drug names and mechanism classes (`osimertinib`, `FOLFOX`, `PARP inhibitor`), line-of-therapy
shorthand (`1L`, `frontline`), and a strict assay/specimen taxonomy that separates DNA modality
(WES, WGS, targeted panel, ctDNA panel), RNA modality, and biopsy modality.

**3. Joint cross-filter span arbitration.** All candidate spans from all eight filters are collected with
character offsets and resolved together by priority and length. A longer, higher-priority span owns its text:
`BRAF inhibitor` is claimed by Drug Class, so `BRAF` is not emitted as a somatic gene; expression phrases
such as `PD-L1 expression` are suppressed; `Grade 3` cannot become `Stage III`. This is the step the
parallel architecture cannot perform, because each filter is extracted without seeing the others.

**4. Scoped boolean AST and patient-grain SQL.** Category-scoped `OR` clauses and negations (`without`,
`wild-type`, `excluding`) are compiled into a boolean AST, then into correlated
`EXISTS` / `NOT EXISTS` subqueries at patient grain. This avoids join fan-out and the one-to-many negation
bug where `gene != 'KRAS'` on a joined mutation table keeps patients who do have a KRAS mutation.

**5. Execution verification.** The compiled SQL is dry-run against DuckDB, every predicted value is checked
against the live catalog, and empty or invalid cohorts are flagged.

## Data

`data/cohort.duckdb` (2.8 MB, included) is built from the public cBioPortal REST API by `src/build_cohort_db.py`:

| Table | Rows | Contents |
| --- | ---: | --- |
| `patients` | 3,365 | 10 primary diagnoses across TCGA PanCancer Atlas (8 studies), MSK-IMPACT 2017, MSK cfDNA 2019, PCAWG 2020 |
| `assays` | 3,365 | DNA modality (WES 1,884; Targeted Panel 878; WGS 479; ctDNA Panel 124), RNA modality, biopsy modality |
| `somatic_mutations` | 6,925 | Real somatic mutations in 36 driver genes |
| `treatments` | 4,287 | Drug class and line of therapy |

Patients, diagnoses, stages, assay sources, and mutations come from cBioPortal. Treatment records use PCAWG
`FIRST_THERAPY` where available; the remaining studies do not expose treatment timelines through the public
API, so their regimens are assigned deterministically and in a guideline-concordant way from diagnosis, stage,
and driver mutations (see `generate_guideline_treatments`).

## Benchmark

`src/benchmark_data.py` defines 120 natural-language queries, each with gold structured filters, a gold boolean
AST, and gold executable SQL: 20 training queries and **100 held-out test queries** (90 in scope, 10 out of
scope). Test categories: standard (15), hard modality (18), gene alias and drug-target traps (15), treatment and
stage shorthand (12), boolean logic (10), out of scope (10), and adversarial clinician shorthand (20).

## Results (100 held-out test queries)

![Ablation ladder](figures/ablation_execution.png)

| System | Overall F1 | DNA Modality F1 | Exact filter match | Exact patient-set execution | Mean Jaccard | Out-of-scope F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tempus-style baseline | 0.880 | 0.857 | 56.0% | 45.6% | 0.594 | 0.889 |
| + Ontology grounding | 0.968 | 0.976 | 84.0% | 61.1% | 0.687 | 0.889 |
| + Span arbitration and scope gate | 0.983 | 0.976 | 93.0% | 65.6% | 0.742 | 1.000 |
| **GenCohort-Compiler (full)** | **0.983** | **0.976** | **93.0%** | **93.3%** | **0.948** | **1.000** |

![Per-filter F1](figures/per_filter_f1.png)

| Filter | Tempus published F1 | Baseline P / R / F1 | GenCohort-Compiler P / R / F1 |
| --- | ---: | :---: | :---: |
| Primary Diagnosis | 0.933 | 1.000 / 0.918 / 0.957 | 1.000 / 0.965 / 0.982 |
| Somatic Variant Genes | 0.857 | 0.929 / 0.890 / 0.909 | 0.986 / 0.986 / 0.986 |
| **DNA Modality** | **0.603** | 0.750 / 1.000 / 0.857 | **1.000 / 0.952 / 0.976** |
| Biopsy Modality | 0.741 | 0.867 / 1.000 / 0.929 | 1.000 / 1.000 / 1.000 |
| RNA Modality | 0.844 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| Line of Therapy | 0.833 | 1.000 / 0.522 / 0.686 | 1.000 / 1.000 / 1.000 |
| Drug Class | 0.857 | 0.893 / 0.543 / 0.676 | 0.978 / 0.957 / 0.967 |
| Tumor Stage | 0.750 | 0.957 / 0.917 / 0.936 | 1.000 / 0.958 / 0.979 |

The Tempus published column is shown for context only. It comes from Tempus's own beta queries and data model,
which are not public, so it is not directly comparable to the numbers measured on this benchmark.

### By query category

| Category | n | Baseline exact filter | Baseline exact execution | GenCohort exact filter | GenCohort exact execution |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard | 15 | 100.0% | 80.0% | 100.0% | 100.0% |
| Hard modality | 18 | 61.1% | 83.3% | 100.0% | 100.0% |
| Gene alias traps | 15 | 46.7% | 46.7% | 100.0% | 100.0% |
| Treatment and stage | 12 | 0.0% | 25.0% | 100.0% | 100.0% |
| Boolean logic | 10 | 90.0% | 0.0% | 100.0% | 100.0% |
| Out of scope | 10 | 80.0% | 80.0% | 100.0% | 100.0% |
| Adversarial shorthand | 20 | 30.0% | 20.0% | 65.0% | 70.0% |

### What the ablations show

- **Ontology grounding** recovers recall on Line of Therapy and Drug Class and removes most modality confusion.
- **Span arbitration and the scope gate** remove the remaining cross-filter bleed and reject out-of-scope queries.
- **Patient-grain SQL** is invisible to filter-level metrics: the last two rows have identical filter scores,
  yet exact patient-set execution rises from 65.6% to 93.3%, and boolean-logic execution from 0% to 100%.

### Remaining errors

All 7 remaining GenCohort-Compiler errors are in the adversarial split: abbreviations such as `lung ca`,
`colon ca`, `breast ca`, `KRAS wt`, `no prior IO`; `sequenced by exome`; the shared-prefix ellipsis
`Stage II or III`; and long-distance negation in `excluding those who got immunotherapy`.

## Quickstart

```bash
git clone https://github.com/sarwanpasha/nl2cohort-genomics.git
cd nl2cohort-genomics
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Optional: rebuild the cohort database from the cBioPortal API (about 20 seconds)
python -m src.build_cohort_db

# Run the held-out evaluation and ablations (writes results.json)
python -m src.evaluate

# Regenerate the figures
python -m src.make_figures

# CLI demo: built-in examples, or your own query
python -m src.demo
python -m src.demo "Melanoma patients treated with a BRAF inhibitor in first line."

# Tests
pytest -q
```

## Repository layout

```
data/cohort.duckdb          Public multimodal oncology cohort (DuckDB)
data/cohort_summary.json    Cohort counts by diagnosis, modality, stage, treatment
figures/                    Ablation and per-filter figures
src/build_cohort_db.py      cBioPortal ingestion into DuckDB
src/benchmark_data.py       120-query benchmark with gold filters, ASTs, and SQL
src/baseline_tempus.py      Tempus-style parallel per-filter baseline
src/gencohort_compiler.py   GenCohort-Compiler
src/evaluate.py             Held-out evaluation and ablation ladder
src/make_figures.py         Figure generation
src/demo.py                 CLI demo
tests/test_compiler.py      Test suite
results.json                Evaluation output
RESULTS.md                  Detailed results notes
```

## Scope and limitations

- This is a deterministic local benchmark built to isolate **architectural** differences: decoupled parallel
  per-filter extraction versus ontology grounding, joint span arbitration, and execution-verified patient-grain
  SQL. It does not call an LLM, and it does not reproduce Tempus's proprietary models or data.
- The benchmark queries and gold labels were written for this study. They target the failure patterns visible
  in Tempus's published table, but they are not Tempus's internal query set.
- The schema is a simplified version of a production multimodal oncology model, with eight filter categories.
- In production, the natural pairing is an LLM front-end for open-ended phrasing, abbreviations, and ellipsis
  (the source of the remaining adversarial errors), constrained by ontology grounding and span arbitration and
  checked by the patient-grain execution verifier before a cohort is returned.

## Reference

Saha, A., Pojman, N., Heilbroner, S., West, M., Prabhakar, S., and Pedrosa, J. (2025).
*Simplifying complex queries with Lens Cohort Builder.* Tempus Tech Blog.
https://www.tempus.com/tech-blog/simplifying-complex-queries-with-lens-cohort-builder/

Cohort data: [cBioPortal for Cancer Genomics](https://www.cbioportal.org/).

## License

MIT License. Copyright (c) 2026 Sarwan Ali.
