"""Configuración central del agente, leída de variables de entorno (.env)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # python-dotenv es opcional
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

ROOT_DIR = Path(__file__).resolve().parents[2]


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


def _provider() -> str:
    p = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    return p if p in ("ollama", "gemini") else "ollama"


# Valores por defecto según el proveedor (se pueden sobrescribir con CHAT_MODEL / EMBED_MODEL)
_DEFAULTS = {
    "ollama": {"chat": "qwen2.5:3b", "embed": "nomic-embed-text", "min_score": 0.35},
    "gemini": {"chat": "gemini-3.6-flash", "embed": "gemini-embedding-001", "min_score": 0.5},
}


@dataclass(frozen=True)
class Settings:
    # --- Modelo ---
    llm_provider: str = field(default_factory=_provider)
    ollama_base_url: str = field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    chat_model: str = field(default_factory=lambda: os.getenv("CHAT_MODEL") or _DEFAULTS[_provider()]["chat"])
    embed_model: str = field(default_factory=lambda: os.getenv("EMBED_MODEL") or _DEFAULTS[_provider()]["embed"])
    fallback_chat_model: str = field(default_factory=lambda: os.getenv("FALLBACK_CHAT_MODEL", "gemini-3.5-flash-lite"))
    temperature: float = field(default_factory=lambda: _env_float("TEMPERATURE", 0.2))
    llm_timeout_s: int = field(default_factory=lambda: _env_int("LLM_TIMEOUT_S", 120))
    num_ctx: int = field(default_factory=lambda: _env_int("NUM_CTX", 8192))

    # --- Agente ---
    max_tool_steps: int = field(default_factory=lambda: _env_int("MAX_TOOL_STEPS", 4))
    max_history_tokens: int = field(default_factory=lambda: _env_int("MAX_HISTORY_TOKENS", 3000))
    max_input_chars: int = field(default_factory=lambda: _env_int("MAX_INPUT_CHARS", 2000))

    # --- Datos y persistencia ---
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("DATA_DIR", ROOT_DIR / "data")))
    storage_dir: Path = field(default_factory=lambda: Path(os.getenv("STORAGE_DIR", ROOT_DIR / "storage")))

    # --- RAG ---
    rag_top_k: int = field(default_factory=lambda: _env_int("RAG_TOP_K", 4))
    rag_chunk_size: int = field(default_factory=lambda: _env_int("RAG_CHUNK_SIZE", 800))
    rag_chunk_overlap: int = field(default_factory=lambda: _env_int("RAG_CHUNK_OVERLAP", 120))
    rag_min_score: float = field(default_factory=lambda: _env_float("RAG_MIN_SCORE", _DEFAULTS[_provider()]["min_score"]))

    # --- Observabilidad ---
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    @property
    def docs_dir(self) -> Path:
        return self.data_dir / "docs"

    @property
    def programs_csv(self) -> Path:
        return self.data_dir / "programs.csv"

    @property
    def index_path(self) -> Path:
        return self.storage_dir / "rag_index.json"

    @property
    def memory_db(self) -> Path:
        return self.storage_dir / "memory.sqlite"

    @property
    def checkpoint_db(self) -> Path:
        return self.storage_dir / "checkpoints.sqlite"

    @property
    def log_file(self) -> Path:
        return self.storage_dir / "logs" / "agent.jsonl"

    @property
    def langfuse_enabled(self) -> bool:
        return bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))


settings = Settings()
