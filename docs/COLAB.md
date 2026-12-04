# Working in Google Colab: one cell

Paste this into ONE Colab cell and run it at the start of every session (it is safe to run again and again):

```
from google.colab import drive
drive.mount('/content/drive')
!test -d /content/peft-papers-rag || git clone -q https://github.com/colliiiis/peft-papers-rag /content/peft-papers-rag
%cd /content/peft-papers-rag
!git fetch -q origin && git reset -q --hard origin/main
!pip install -q -e . pytest
!python -m peft_rag.session
```

What it does, in order: updates the code from GitHub, runs the tests, checks `data/corpus/corpus.csv`,
restores `data/processed/sections.jsonl` from a Google Drive backup if the local file is missing or incomplete,
creates `data/eval/papers.csv` if it does not exist yet, validates `data/eval/questions.csv` if it exists,
and backs the data up to `MyDrive/peft-papers-rag-backup-latest`.

If the report says `sections.jsonl` is missing or incomplete and Drive has no good copy, change the last line to
`!python -m peft_rag.session --parse` (about 25 minutes when the page cache is empty).

Files that must live in the repository (Colab's disk is wiped between sessions):
`data/corpus/corpus.csv`, `data/corpus/review_decisions.json`, `data/eval/papers.csv`, `data/eval/questions.csv`.
