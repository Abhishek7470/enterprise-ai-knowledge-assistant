# Enterprise AI Knowledge Assistant

A local RAG (Retrieval-Augmented Generation) app. Upload PDFs, ask questions in plain language, and get an answer with the source file and page. If the documents don't contain the answer, it says so. It runs fully on a laptop with no paid API.

![The same question asked as the hr user and as the employee user](screenshot.png)

*The same question asked by two users. The `hr` user can read the HR policy and gets an answer. The `employee` user cannot see that document, so the model never receives its text and says the documents don't mention it.*

## Features

- **Ingestion:** PDF text extraction with PyMuPDF, section-aware chunking, footnote-number cleanup
- **Search:** ChromaDB vector search, BM25 keyword search, rank fusion and a cross-encoder reranker
- **Answers:** local LLM through Ollama, answers grounded in the retrieved text, with sources
- **Chat memory:** follow-up questions are rewritten into standalone questions before searching
- **Access control:** login with roles (admin, hr, employee). Documents are filtered *before* retrieval, so restricted text never reaches the model
- **Incremental indexing:** only new or changed PDFs are re-processed
- **API and UI:** FastAPI backend, Streamlit front end
- **Evaluation:** `evaluate.py` runs a question set and reports retrieval and answer accuracy

## Architecture

```
PDF -> extract (PyMuPDF) -> chunk by section/sentence -> embeddings (MiniLM) -> ChromaDB
Question -> vector search + BM25 -> rank fusion -> reranker -> top 4 chunks
         -> prompt -> Llama 3.2 3B (Ollama) -> answer + sources
Streamlit UI <-> FastAPI (login, /ask, /upload, /index) <-> the pipeline above
```

## Evaluation

Test set: 33 answerable and 7 unanswerable questions written from two real public PDFs
(a 64-page food safety code and an 82-page government conduct-rules compilation, about 600 chunks).
Model: Llama 3.2 3B on a CPU-only laptop with about 8 GB RAM.

| Run | Answer accuracy | Correct refusals | Notes |
|---|---|---|---|
| First run | 25/33 | 6/8 | 41 questions, baseline |
| After fixes | 29/33 | 7/7 | 40 questions |

What changed between the runs: footnote numbers glued onto amounts ("19Rs.5,000") were removed in
extraction, overly strict keywords were loosened, a badly designed question was dropped, and the refusal check
was improved. Several fixes were made together, so the gain cannot be split between them.
The refusal score of the second run was confirmed by reading the answers.

Findings:
- Hybrid search plus reranking did **not** beat vector-only search on this set. The answer text appeared in the
  top-4 chunks for 32/33 questions with both methods.
- Of the 4 remaining failures, 1 is a retrieval miss and 3 are mistakes by the small model, for example
  confusing two nearby thresholds.

Limits of this evaluation: a small question set written by the project author, scoring by keyword match,
and only one model tested.

## Run it (Windows)

Requires Python 3.12 and [Ollama](https://ollama.com).

```powershell
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama pull llama3.2:3b
python auth.py            # set passwords for admin, hr and employee
uvicorn api:app           # window 1
streamlit run app.py      # window 2
```

Put your PDFs in `data/`, log in as `admin` and click **Index documents**.
To evaluate, write questions in `tests.csv` (columns: question, file, keyword) and run `python evaluate.py [model]`.

## Known limitations

- Scanned PDFs are not supported (no OCR).
- Section names are wrong on some documents, which can add noise to the search text.
- Very short chunks can be missed by retrieval.
- Authentication is a demo: tokens reset when the API restarts, and there is no HTTPS or login-attempt limit.
- A 3B model sometimes mixes up neighbouring rules. Larger models were not tested.

## Next steps

Docker, a larger test set with a held-out portion, OCR, a bigger local model, and a retrieval fix for very short chunks.
