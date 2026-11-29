# peft-papers-rag

Bilingual (Russian / English) retrieval-augmented question answering over a narrow corpus of arXiv papers on
parameter-efficient fine-tuning (LoRA, QLoRA, adapters), built around a **rigorous evaluation protocol**.

**Status:** work in progress. No results yet; none are claimed.

## What this project is about
- Cross-lingual retrieval: questions in RU or EN over English papers.
- Section-aware chunking, citations to paper and section, refusal when the corpus has no answer.
- Evaluation first: frozen test split, bootstrap confidence intervals, per-language results, error analysis.

## Constraints
Zero budget: free Colab T4, open models only. The repository stores paper IDs and a download script, not PDFs.

## Documents
- [Success criteria](docs/SUCCESS_CRITERIA.md) - fixed before experiments
- [Evaluation protocol](docs/EVAL_PROTOCOL.md)
- [Decision log](docs/DECISIONS.md)

## Development
```bash
pip install -e ".[dev]"
ruff check . && pytest
```

Russian version: [README.ru.md](README.ru.md)
