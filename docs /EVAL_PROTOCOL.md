# Evaluation protocol

## Question set
- 60-100 questions, balanced RU/EN (parallel where possible: same question in both languages counts as two items sharing gold docs).
- Types: `factoid`, `numeric`, `multi_hop`, `unanswerable` (10-15 items, no answer in the corpus).
- Format: JSONL, see `src/peft_rag/schema.py`. Validate with `pytest`.

## Splits
- `dev` for development decisions, `test` for final numbers. Split by **paper**, not by question, so test papers never leak into dev.
- Test split is frozen before experiments start (seed in `configs/default.yaml`). Look at it once, at the end.

## Annotation rules
- Drafts may be LLM-generated; every item is verified by a human against the source text.
- Record gold paper id and section. Answers must be supported by the text, not by general knowledge.
- Unanswerable questions must be plausible for the topic but really absent from the corpus (checked by keyword search).

## Metrics
- Retrieval: recall@{1,3,5,10}, MRR, nDCG@10 at paper level and section level.
- Generation: answer correctness (human-labelled on a subset, LLM judge on the rest), citation accuracy, refusal precision/recall.
- LLM judge is calibrated on 30 human-labelled items; report agreement (Cohen's kappa) and do not trust it below a threshold fixed in advance in `DECISIONS.md`.

## Statistics
- Bootstrap CIs over questions (1000+ resamples). Paired bootstrap for comparisons. Report per language.
