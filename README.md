# Enterprise AI Knowledge Assistant

A local RAG (Retrieval-Augmented Generation) app. Upload PDFs, ask questions in plain language, and get an answer with the source file and page. If the documents don't contain the answer, it says so. It runs fully on a laptop with no paid API.

## Demo

![Demo: questions asked as the employee user and as the hr user](demo.gif)

*Waiting time is cut. Answers took about 5 to 20 seconds each on a CPU-only laptop.*

### Same question, two roles

![The same question asked as the hr user and as the employee user](screenshot.png)

*The same question asked by two users. The `hr` user can read the HR policy and gets an answer. The `employee` user cannot see that document, so the model never receives its text and says the documents don't mention it.*

## Results at a glance

- **29 of 33** answerable questions correct, **7 of 7** unanswerable questions refused, on two real public PDFs
- Runs on a CPU-only laptop with about 8 GB RAM
- Full results, including what did not work, are in [Evaluation](#evaluation)

## Tech stack

| Part | Tool |
|---|---|
| Language | Python 3.12 |
| LLM | Llama 3.2 3B through Ollama |
| Embeddings | all-MiniLM-L6-v2 (Sentence Transformers) |
| Reranker | ms-marco-MiniLM-L-6-v2 cross-encoder |
| Vector database | ChromaDB |
| Keyword search | BM25 (rank-bm25) |
| PDF extraction | PyMuPDF |
| Backend and UI | FastAPI, Streamlit |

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

Requires Python 3.12, Git and [Ollama](https://ollama.com).

```powershell
git clone https://github.com/Abhishek7470/enterprise-ai-knowledge-assistant.git
cd enterprise-ai-knowledge-assistant
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama pull llama3.2:3b
python auth.py            # set passwords for admin, hr and employee
```

Start the API and the UI in two separate windows, with the virtual environment active in both:

```powershell
uvicorn api:app           # window 1
streamlit run app.py      # window 2
```

Log in as `admin`, upload your PDFs in the sidebar and click **Index documents**.
No PDFs are included in this repo.

### Choose who can read each document

Permissions are set in the `ACCESS` dictionary in `auth.py`. A PDF that is not listed there is visible to `admin` only.
Restart the API after changing it.

```python
ACCESS = {
    "hr_policy.pdf": {"hr"},
    "travel_policy.pdf": {"hr", "employee"},
}
```

### Run the evaluation

Put the PDFs in `data/`, write questions in `tests.csv` (columns: question, file, keyword) and run `python evaluate.py`.
Leave `file` empty for questions the documents do not answer. The included `tests.csv` needs the two PDFs
it was written for, which are not in the repo.

## API

| Endpoint | Who | What it does |
|---|---|---|
| `POST /login` | anyone | Returns a token, valid for 8 hours |
| `POST /ask` | logged-in users | Returns the answer with its sources |
| `GET /documents` | logged-in users | Lists the documents that role can read |
| `POST /upload` | admin | Saves a PDF |
| `POST /index` | admin | Indexes new or changed PDFs and removes deleted ones |
| `GET /health` | anyone | Status and number of chunks |

With the API running, interactive docs are at `http://127.0.0.1:8000/docs`.

## Project structure

```
api.py            FastAPI backend and prompts
app.py            Streamlit UI
auth.py           users, login tokens and document permissions
ingest.py         PDF extraction and chunking
vector_store.py   indexing, hybrid search and reranking
evaluate.py       evaluation script
tests.csv         evaluation questions
```

## Known limitations

- Scanned PDFs are not supported (no OCR).
- Section names are wrong on some documents, which can add noise to the search text.
- Very short chunks can be missed by retrieval.
- Authentication is a demo: tokens reset when the API restarts, and there is no HTTPS or login-attempt limit.
- A 3B model sometimes mixes up neighbouring rules. Larger models were not tested.

## Next steps

Docker, a larger test set with a held-out portion, OCR, a bigger local model, and a retrieval fix for very short chunks.
