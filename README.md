# AskAgent — Campus Assistant (AI4009 Project, Track 1, Option 1)

## Part A: RAG pipeline

```
data/raw/            your downloaded documents (PDF, TXT, MD, HTML)
data/manifest.csv    one row per document: doc_id, title, source, date, file, pages
src/config.py        all settings (chunk size, top-k, thresholds, model)
src/ingest.py        load -> chunk -> embed (all-MiniLM-L6-v2) -> store (Chroma)
src/rag.py           retrieve top-k -> answer with [n] citations, or refuse
src/llm.py           Groq API wrapper
eval/test_set.csv    30 questions: 18 doc, 6 tool, 2 doc+tool, 4 unanswerable
eval/check_retrieval.py   recall@k + similarity scores per question
tests/smoke_test.py  offline check of the whole pipeline (no internet / API key)
```

### Setup
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env          # then paste your Groq key into .env
```

### Run
```bash
python -m tests.smoke_test                 # 1. plumbing works?
python -m src.ingest                       # 2. build the vector store from data/raw + manifest
python -m eval.check_retrieval             # 3. recall@k and similarity scores
python -m src.rag "Can I withdraw from a course in my first semester?"
```

### Adding documents
1. Save the file into `data/raw/`.
2. Add a row to `data/manifest.csv`. `pages` is optional: `5-7` takes only those PDF pages,
   which lets one long handbook become several documents (one per chapter).
   Rows whose file is missing or whose pages are `TODO` are skipped.
3. Re-run `python -m src.ingest` (it rebuilds the index from scratch).

**Page numbers:** `pages` uses the PDF's page index (1 = first page of the file), not the
number printed on the page. The handbook has roman-numbered front pages, so check the offset.

## Design decisions (for the report)
- **Chunk size 200 tokens, overlap 40.** all-MiniLM-L6-v2 truncates input at 256 word-piece
  tokens, so the suggested 300-token chunks would lose their last part when embedded. We count
  tokens with the model's own tokenizer and pack whole sentences.
- **Cosine similarity with normalised embeddings** in Chroma.
- **Two refusal guards:** (1) if the best chunk's similarity is below `MIN_SIMILARITY`, we refuse
  without calling the LLM; (2) the prompt tells the LLM to reply with a fixed refusal sentence
  when the context does not contain the answer.
- **Only cited passages** are listed as sources.
- **temperature = 0** so evaluation runs are repeatable.
