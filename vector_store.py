"""ChromaDB storage with incremental indexing, hybrid search and reranking."""
import hashlib
import re
from pathlib import Path

import chromadb
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from ingest import chunk_pdf

PIPELINE_VERSION = "v4"  # change this after editing chunking to force re-indexing
CANDIDATES = 20          # results taken from each search before reranking


def tokenize(text):
    return re.findall(r"\w+", text.lower())


class VectorStore:
    def __init__(self, path="chroma_db"):
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        self._cache = None
        client = chromadb.PersistentClient(path=path)
        self.collection = client.get_or_create_collection(
            "documents_v2", metadata={"hnsw:space": "cosine"}
        )

    def _embed(self, texts):
        return self.embedder.encode(texts, batch_size=32, normalize_embeddings=True).tolist()

    def _indexed_files(self):
        stored = self.collection.get(include=["metadatas"])["metadatas"]
        return {m["file"]: m["hash"] for m in stored}

    def sync(self, data_dir):
        """Index new or changed PDFs and remove deleted ones."""
        self._cache = None  # rebuild the keyword index after syncing
        indexed = self._indexed_files()
        stats = {"added": 0, "skipped": 0, "removed": 0, "failed": []}
        seen = set()

        for path in Path(data_dir).glob("*.pdf"):
            seen.add(path.name)
            digest = hashlib.sha256(path.read_bytes() + PIPELINE_VERSION.encode()).hexdigest()
            if indexed.get(path.name) == digest:
                stats["skipped"] += 1
                continue
            try:
                chunks = chunk_pdf(path)
            except Exception as error:
                stats["failed"].append(f"{path.name}: {error}")
                continue
            if not chunks:
                stats["failed"].append(f"{path.name}: no text found (scanned PDF?)")
                continue

            self.collection.delete(where={"file": path.name})
            texts = [f"{c['section']}\n{c['text']}".strip() for c in chunks]
            self.collection.add(
                ids=[f"{path.name}-{i}" for i in range(len(chunks))],
                documents=texts,
                embeddings=self._embed(texts),
                metadatas=[
                    {"file": path.name, "page": c["page"], "section": c["section"], "hash": digest}
                    for c in chunks
                ],
            )
            stats["added"] += 1

        for name in set(indexed) - seen:
            self.collection.delete(where={"file": name})
            stats["removed"] += 1
        return stats

    def _load(self):
        if self._cache is None:
            data = self.collection.get(include=["documents", "metadatas", "embeddings"])
            if not data["ids"]:
                return None
            tokens = [tokenize(t) for t in data["documents"]]
            self._cache = (
                data["documents"], data["metadatas"], np.array(data["embeddings"]),
                tokens, BM25Okapi(tokens),
            )
        return self._cache

    def search(self, question, k=4, can_read=lambda name: True, mode="hybrid"):
        loaded = self._load()
        if loaded is None:
            return []
        texts, metadata, embeddings, tokens, bm25 = loaded

        # Permissions are applied before ranking, so hidden text never reaches the model
        allowed = {i for i, m in enumerate(metadata) if can_read(m["file"])}
        if not allowed:
            return []

        # 1. Vector search (by meaning)
        similarity = embeddings @ np.array(self._embed([question])[0])
        dense = [i for i in np.argsort(-similarity) if i in allowed][:CANDIDATES]

        if mode == "vector":  # used only to compare against hybrid in evaluate.py
            return [{"text": texts[i], "distance": float(1 - similarity[i]), **metadata[i]}
                    for i in dense[:k]]

        # 2. Keyword search (by exact words)
        words = tokenize(question)
        scores = bm25.get_scores(words)
        keyword = [i for i in np.argsort(-scores) if i in allowed and set(words) & set(tokens[i])][:CANDIDATES]

        # 3. Reciprocal rank fusion: reward chunks ranked high in either list
        fused = {}
        for ranking in (dense, keyword):
            for rank, i in enumerate(ranking):
                fused[int(i)] = fused.get(int(i), 0) + 1 / (60 + rank + 1)
        candidates = sorted(fused, key=fused.get, reverse=True)[:CANDIDATES]

        # 4. Rerank by reading the question and each chunk together
        relevance = self.reranker.predict([(question, texts[i]) for i in candidates])
        best = sorted(zip(candidates, relevance), key=lambda pair: -pair[1])[:k]

        return [
            {"text": texts[i], "distance": float(1 - similarity[i]), **metadata[i]}
            for i, _ in best
        ]
