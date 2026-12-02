# Annotation guide for the evaluation question set

Goal: ~70 base questions about the sampled papers (`data/eval/papers.csv`), each written in English and
in Russian (parallel items), so retrieval can be measured per language.

## What to write
| type | count (base) | what it is |
|---|---|---|
| factoid | ~28 | one fact from one section: a mechanism, a definition, a design choice, a name |
| numeric | ~16 | the answer is a number or a metric value stated in running text |
| multi_hop | ~14 | needs two sections of the same paper (or two papers from the same split) |
| unanswerable | ~12 | plausible for the topic, but the answer is NOT in the corpus |

Mix of authorship: about half written by hand, the rest drafted by an LLM and then rewritten by you.
Mark each row `source` = `human` or `llm_edited`; the analysis reports both.

## Rules for a good question
1. Ask like a user who has NOT read the paper. Do not copy the paper's sentences: paraphrase.
   (Copied wording makes keyword search look better than it is.)
2. The question must name enough (method, model, task) to identify its paper. Bad: "Which learning rate was used?".
3. No yes/no questions. One correct answer, at most ~25 words.
4. Numbers: use only values that appear clearly in the extracted text (not figures; be careful with wide tables).
5. `evidence`: a short verbatim snippet (at most 12 words, in English) copied from the gold section. The checker
   looks for it in the parsed text, so a wrong section id or a text that did not survive parsing is caught early.
6. `section`: the section id as printed in the paper (`4.1`, `A`, `D.1`). For multi_hop separate ids with `;`
   (`2110.08329:3.3;2110.08329:5.1`). Single-section questions can use just `5.1`.
7. unanswerable: leave `paper`, `section`, `answer`, `evidence` empty. Check at least three keyword variants
   in the papers before you call a question unanswerable.
8. All gold papers of a question must be in the same split (see `split` in papers.csv).

## Russian version
Same `base_id`, `lang = ru`. Natural Russian; keep method names (LoRA, QLoRA, prefix-tuning) and numbers as they are.
`answer` and `evidence` stay in English in both rows.

## Columns (`data/eval/questions.csv`)
`base_id` (b001, b002, ...), `lang` (en/ru), `type`, `source`, `paper` (arXiv id, or ids separated by `;`),
`section`, `question`, `answer`, `evidence`, `notes`.
Item id = `<base_id>-<lang>`. Do not edit papers.csv: it fixes the dev/test split.
