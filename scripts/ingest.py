"""(Re)construye el índice RAG a partir de data/docs (.md, .txt, .pdf).

Uso:  python scripts/ingest.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recruiting_agent.config import settings  # noqa: E402
from recruiting_agent.llm import check_llm, get_embeddings  # noqa: E402
from recruiting_agent.observability import setup_logging  # noqa: E402
from recruiting_agent.rag import KnowledgeBase  # noqa: E402


def main() -> int:
    setup_logging()
    ok, detail = check_llm()
    if not ok:
        print(f"ERROR: {detail}")
        return 1
    kb = KnowledgeBase(get_embeddings(), settings.index_path, settings.docs_dir, settings.embed_model)
    n = kb.build()
    print(f"Índice creado con {n} fragmentos en {settings.index_path}")
    for hit in kb.search("¿Se pueden dar becas deportivas en División III?", k=2, min_score=0):
        print(f"  prueba → {hit.source} ({hit.score:.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
