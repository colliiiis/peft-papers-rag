# Decision log

| Date | Decision | Reason | Alternatives rejected |
|---|---|---|---|
| 2026-11-27 | Corpus: arXiv papers on PEFT/LoRA/QLoRA, ~200 papers | Answers are verifiable by the author; licences are checkable per paper; topic reused in project 2 | Russian legal texts (unverifiable gold answers, no parallel English), GOST (licence unclear, Russian only) |
| 2026-11-27 | Bilingual = RU and EN queries over an English corpus (cross-lingual retrieval) | University requirement RU+EN; realistic use case | Translating the corpus (adds noise) |
| 2026-11-27 | No paid APIs; generation with a local quantised model on free Colab T4 | Budget is zero | Hosted LLM APIs |
| 2026-11-27 | Repo stores corpus IDs and download script, not paper PDFs | Avoid licence risk | Committing PDFs |
| 2026-11-29 | Licence policy B: any arXiv licence allowed; the repo stores IDs, licence class and our own annotations, never paper text or PDFs | Probe of 100 top-relevance candidates: 52 open CC, 37 arXiv default, 11 restricted CC; portfolio project, local processing only | A: open licences only (smaller corpus, not needed) |
