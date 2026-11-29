# Success criteria (written BEFORE any experiment)

Date fixed: 2026-11-27. Changes after this date must be logged in `DECISIONS.md` with a reason.

## What counts as a finished project
1. Reproducible: a clean Colab/CPU run from the README builds the corpus list, index and evaluation table.
2. Evaluated on a frozen **test split** that was not used for any tuning decision.
3. Every headline number has a confidence interval (bootstrap over questions) and is reported per language (RU / EN).
4. A written error analysis: at least 20 failures categorised (retrieval miss, wrong section, hallucination, bad refusal, parsing).
5. Limitations section that states what the evaluation does NOT show.

## Comparative claims (relative, not absolute)
- C1: hybrid retrieval vs BM25-only vs dense-only on recall@5 and MRR.
- C2: reranker vs no reranker.
- C3: section-aware chunking vs fixed-size chunking.
- C4: quality of refusals on unanswerable questions (refusal precision and recall).
- C5: citation accuracy (does the cited paper/section contain the supporting text?).

A claim is "supported" only if the paired bootstrap 95% CI of the difference excludes zero on the test split.
Absolute target thresholds are set after the baseline is measured on the **dev** split and before the test split is opened. They are recorded in `DECISIONS.md`.

## Not goals
- Beating published systems. A UI. Scaling beyond ~200-300 papers.
