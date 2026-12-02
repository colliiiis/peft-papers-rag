# Decision log

| Date | Decision | Reason | Alternatives rejected |
|---|---|---|---|
| 2026-11-27 | Corpus: arXiv papers on PEFT/LoRA/QLoRA, ~200 papers | Answers are verifiable by the author; licences are checkable per paper; topic reused in project 2 | Russian legal texts (unverifiable gold answers, no parallel English), GOST (licence unclear, Russian only) |
| 2026-11-27 | Bilingual = RU and EN queries over an English corpus (cross-lingual retrieval) | University requirement RU+EN; realistic use case | Translating the corpus (adds noise) |
| 2026-11-27 | No paid APIs; generation with a local quantised model on free Colab T4 | Budget is zero | Hosted LLM APIs |
| 2026-11-27 | Repo stores corpus IDs and download script, not paper PDFs | Avoid licence risk | Committing PDFs |
| 2026-12-02 | Corpus frozen as data/corpus/corpus.csv (448 papers). 15 papers have no arXiv HTML and are excluded: 2210.17451, 2402.01376, 2410.01841, 2501.07853, 2502.10497, 2507.13743, 2508.02711, 2509.18093, 2511.00101, 2511.00382, 2603.21970, 2604.15589, 2608.21408, 2611.04462, 2611.10797 | arXiv search ranking is not stable between runs, so the list of papers, not the query, is the source of truth | Re-running the search at evaluation time |
| 2026-12-02 | Dev/test split by paper with dev fraction 0.4 (was 0.5 in the config) | A larger test split narrows confidence intervals; the dev set only guides a few settings | 0.5 |
