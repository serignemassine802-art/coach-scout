from __future__ import annotations

import hashlib
import math
import re
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from langchain_core.embeddings import Embeddings  # noqa: E402
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from recruiting_agent.config import Settings  # noqa: E402
from recruiting_agent.memory import LongTermMemory  # noqa: E402


class KeywordEmbeddings(Embeddings):
    """Embeddings deterministas tipo bolsa de palabras (sin Ollama) para tests."""

    dim = 256

    def _embed(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for w in re.findall(r"\w{3,}", text.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_documents(self, texts):
        return [self._embed(t) for t in texts]

    def embed_query(self, text):
        return self._embed(text)


class ScriptedChatModel(GenericFakeChatModel):
    """LLM falso que devuelve respuestas guionizadas y acepta bind_tools."""

    def bind_tools(self, tools, **kwargs):  # noqa: D401
        return self


class FailingChatModel(ScriptedChatModel):
    exc: Exception = ConnectionError("connection refused")

    def _generate(self, *args, **kwargs):
        raise self.exc


@pytest.fixture
def cfg(tmp_path) -> Settings:
    data = tmp_path / "data"
    shutil.copytree(ROOT / "data", data)
    return Settings(data_dir=data, storage_dir=tmp_path / "storage")


@pytest.fixture
def memory() -> LongTermMemory:
    return LongTermMemory(":memory:")


@pytest.fixture
def embeddings() -> KeywordEmbeddings:
    return KeywordEmbeddings()


@pytest.fixture
def make_agent(cfg, memory, embeddings):
    from recruiting_agent.agent import RecruitingAgent

    def _make(llm):
        return RecruitingAgent(llm=llm, embeddings=embeddings, cfg=cfg, checkpointer=InMemorySaver(), memory=memory)

    return _make
