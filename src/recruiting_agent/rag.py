"""RAG: ingesta de documentos, índice vectorial y recuperación con citas."""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import settings

log = logging.getLogger("recruiting_agent.rag")

SUPPORTED = {".md", ".txt", ".pdf"}


@dataclass
class RetrievedChunk:
    text: str
    source: str
    score: float


def load_documents(docs_dir: Path) -> list[Document]:
    """Carga .md/.txt/.pdf de `docs_dir`. Un archivo ilegible se registra y se salta."""
    docs: list[Document] = []
    if not docs_dir.exists():
        log.warning("rag.docs_dir_missing", extra={"path": str(docs_dir)})
        return docs
    for path in sorted(docs_dir.rglob("*")):
        if path.suffix.lower() not in SUPPORTED or not path.is_file():
            continue
        try:
            if path.suffix.lower() == ".pdf":
                from pypdf import PdfReader

                reader = PdfReader(str(path))
                for i, page in enumerate(reader.pages):
                    text = (page.extract_text() or "").strip()
                    if text:
                        docs.append(Document(page_content=text, metadata={"source": f"{path.name} (p. {i + 1})"}))
            else:
                text = path.read_text(encoding="utf-8").strip()
                if text:
                    docs.append(Document(page_content=text, metadata={"source": path.name}))
        except Exception as exc:  # noqa: BLE001
            log.error("rag.load_failed", extra={"path": str(path), "error": str(exc)})
    return docs


def split_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.rag_chunk_size,
        chunk_overlap=settings.rag_chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " "],
    )
    return splitter.split_documents(docs)


def _fingerprint(docs_dir: Path, embed_model: str) -> str:
    h = hashlib.sha256(embed_model.encode())
    if docs_dir.exists():
        for p in sorted(docs_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in SUPPORTED:
                h.update(p.name.encode())
                h.update(p.read_bytes())
    return h.hexdigest()[:16]


class KnowledgeBase:
    def __init__(self, embeddings: Embeddings, index_path: Path, docs_dir: Path, embed_model: str = ""):
        self.embeddings = embeddings
        self.index_path = Path(index_path)
        self.meta_path = self.index_path.with_suffix(".meta.json")
        self.docs_dir = Path(docs_dir)
        self.embed_model = embed_model or settings.embed_model
        self.store: InMemoryVectorStore | None = None

    # ---- construcción / carga ----
    def build(self) -> int:
        chunks = split_documents(load_documents(self.docs_dir))
        if not chunks:
            raise RuntimeError(f"No hay documentos que indexar en {self.docs_dir}")
        store = InMemoryVectorStore(self.embeddings)
        store.add_documents(chunks)
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        store.dump(str(self.index_path))
        self.meta_path.write_text(
            json.dumps({"fingerprint": _fingerprint(self.docs_dir, self.embed_model),
                        "embed_model": self.embed_model, "chunks": len(chunks)}),
            encoding="utf-8",
        )
        self.store = store
        log.info("rag.index_built", extra={"chunks": len(chunks), "path": str(self.index_path)})
        return len(chunks)

    def is_stale(self) -> bool:
        if not (self.index_path.exists() and self.meta_path.exists()):
            return True
        try:
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return True
        return meta.get("fingerprint") != _fingerprint(self.docs_dir, self.embed_model)

    def load_or_build(self) -> None:
        if self.is_stale():
            log.info("rag.index_stale_rebuilding")
            self.build()
        else:
            self.store = InMemoryVectorStore.load(str(self.index_path), self.embeddings)
            log.info("rag.index_loaded", extra={"path": str(self.index_path)})

    # ---- consulta ----
    def search(self, query: str, k: int | None = None, min_score: float | None = None) -> list[RetrievedChunk]:
        if self.store is None:
            self.load_or_build()
        assert self.store is not None
        k = k or settings.rag_top_k
        threshold = settings.rag_min_score if min_score is None else min_score
        results = self.store.similarity_search_with_score(query, k=k)
        chunks = [
            RetrievedChunk(text=doc.page_content, source=doc.metadata.get("source", "?"), score=float(score))
            for doc, score in results
            if score >= threshold
        ]
        log.info("rag.search", extra={"query": query[:120], "hits": len(chunks),
                                      "top_score": round(results[0][1], 3) if results else None})
        return chunks


def format_chunks(chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return ("SIN_RESULTADOS: la base de conocimiento no contiene información relevante para esta consulta. "
                "Dilo claramente al usuario y no inventes datos.")
    parts = [f"[{i}] (fuente: {c.source}; relevancia {c.score:.2f})\n{c.text}" for i, c in enumerate(chunks, 1)]
    return "\n\n".join(parts)
