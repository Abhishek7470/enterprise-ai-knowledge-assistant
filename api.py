"""REST API for the knowledge assistant. All RAG logic lives here."""
from pathlib import Path

import ollama
from fastapi import Depends, FastAPI, HTTPException, UploadFile
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

import auth
from vector_store import VectorStore

MODEL_NAME = "llama3.2:3b"
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Enterprise AI Knowledge Assistant")
store = VectorStore()


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    history: list[str] = []  # earlier user questions


class Login(BaseModel):
    username: str
    password: str


bearer = HTTPBearer()


def current_role(credentials: HTTPAuthorizationCredentials = Depends(bearer)):
    role = auth.role_for(credentials.credentials)
    if role is None:
        raise HTTPException(401, "Please log in again.")
    return role


def admin_only(role: str = Depends(current_role)):
    if role != "admin":
        raise HTTPException(403, "Only admin can do this.")


def ask_llm(prompt):
    try:
        reply = ollama.chat(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0},
        )
    except Exception as error:
        raise HTTPException(503, f"Model unavailable: {error}")
    return reply["message"]["content"].strip()


def standalone_question(question, history):
    if not history:
        return question
    earlier = "\n".join(history[-3:])
    return ask_llm(
        "Rewrite the new question so it makes sense on its own, using the earlier "
        "questions only if it depends on them. If it is already complete, repeat it "
        "unchanged. Ask only what the new question asks, without repeating earlier "
        "topics. Reply with the question only.\n\n"
        f"Earlier questions:\n{earlier}\n\nNew question: {question}"
    )


@app.get("/health")
def health():
    return {"status": "ok", "chunks": store.collection.count()}


@app.post("/login")
def login(body: Login):
    result = auth.login(body.username, body.password)
    if result is None:
        raise HTTPException(401, "Wrong username or password.")
    return {"token": result[0], "role": result[1]}


@app.get("/documents")
def documents(role: str = Depends(current_role)):
    return sorted(p.name for p in DATA_DIR.glob("*.pdf") if auth.can_read(role, p.name))


@app.post("/upload", dependencies=[Depends(admin_only)])
def upload(file: UploadFile):
    name = Path(file.filename).name
    if not name.endswith(".pdf"):
        raise HTTPException(400, "Only .pdf files are allowed.")
    (DATA_DIR / name).write_bytes(file.file.read())
    return {"saved": name}


@app.post("/index", dependencies=[Depends(admin_only)])
def index():
    return store.sync(DATA_DIR)


@app.post("/ask")
def ask(body: Question, role: str = Depends(current_role)):
    query = standalone_question(body.question, body.history)
    hits = store.search(query, can_read=lambda name: auth.can_read(role, name))
    if not hits:
        raise HTTPException(409, "No documents are available to you.")

    context = "\n\n".join(f"[{h['file']}, page {h['page']}]\n{h['text']}" for h in hits)
    # Keep this the same as the prompt in evaluate.py
    answer = ask_llm(
        "You are a company assistant. Read the context and answer the question "
        "in one or two sentences. If the context does not contain the answer, "
        "say the documents do not mention it.\n\n"
        f"Context:\n{context}\n\nQuestion: {query}"
    )
    sources = [{k: h[k] for k in ("file", "page", "section", "text")} for h in hits]
    return {"answer": answer, "searched_for": query, "sources": sources}
