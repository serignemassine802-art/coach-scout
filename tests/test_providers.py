"""Configuración por proveedor (Ollama / Gemini) y errores típicos de la API en la nube."""
from __future__ import annotations

from langchain_core.messages import AIMessage, SystemMessage

from conftest import ScriptedChatModel
from recruiting_agent.config import Settings
from recruiting_agent.graph import classify_llm_error
from recruiting_agent.config import settings


def test_defaults_ollama(monkeypatch):
    for k in ("LLM_PROVIDER", "CHAT_MODEL", "EMBED_MODEL", "RAG_MIN_SCORE"):
        monkeypatch.delenv(k, raising=False)
    s = Settings()
    assert (s.llm_provider, s.chat_model, s.embed_model, s.rag_min_score) == ("ollama", "qwen2.5:3b", "nomic-embed-text", 0.35)


def test_defaults_gemini_and_overrides(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("CHAT_MODEL", "")  # vacío = valor por defecto
    monkeypatch.delenv("EMBED_MODEL", raising=False)
    s = Settings()
    assert s.llm_provider == "gemini" and s.chat_model.startswith("gemini") and s.embed_model.startswith("gemini")
    monkeypatch.setenv("CHAT_MODEL", "otro-modelo")
    assert Settings().chat_model == "otro-modelo"


def test_unknown_provider_falls_back_to_ollama(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "patata")
    assert Settings().llm_provider == "ollama"


def test_rate_limit_and_auth_errors():
    assert classify_llm_error(Exception("429 RESOURCE_EXHAUSTED: quota exceeded"))[0] == "llm_rate_limit"
    assert classify_llm_error(Exception("403 PERMISSION_DENIED: API key not valid"))[0] == "llm_auth"


def test_gemini_missing_key_reported(monkeypatch):
    import recruiting_agent.llm as llm

    monkeypatch.setattr(llm, "settings", Settings(llm_provider="gemini"))
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    ok, detail = llm.check_llm()
    assert not ok and "GOOGLE_API_KEY" in detail


def test_only_one_system_message_when_out_of_steps(make_agent):
    """Gemini solo admite un mensaje de sistema al principio: el aviso de 'sin más herramientas' va dentro."""
    seen = []

    class Recording(ScriptedChatModel):
        def _generate(self, messages, *args, **kwargs):
            seen.append(messages)
            return super()._generate(messages, *args, **kwargs)

    loop = [AIMessage(content="", tool_calls=[{"name": "dias_hasta", "args": {"fecha_iso": "2999-01-01"},
                                                "id": f"c{i}", "type": "tool_call"}]) for i in range(settings.max_tool_steps)]
    agent = make_agent(Recording(messages=iter(loop + [AIMessage(content="fin")])))
    assert agent.chat("¿Cuántos días?", user_id="u", thread_id="t").text == "fin"
    last = seen[-1]
    assert isinstance(last[0], SystemMessage) and "IMPORTANTE" in last[0].content
    assert sum(isinstance(m, SystemMessage) for m in last) == 1


def test_list_content_from_provider_is_joined(make_agent):
    msg = AIMessage(content=[{"type": "text", "text": "Hola "}, {"type": "text", "text": "Serigne"}])
    r = make_agent(ScriptedChatModel(messages=iter([msg]))).chat("hola", user_id="u", thread_id="t")
    assert r.text == "Hola Serigne"


def test_overloaded_error_is_classified():
    code, msg = classify_llm_error(Exception("503 UNAVAILABLE: This model is currently experiencing high demand"))
    assert code == "llm_overloaded" and "saturado" in msg


def test_fallback_model_is_used_when_primary_fails(make_agent, cfg, memory, embeddings):
    from langgraph.checkpoint.memory import InMemorySaver

    from conftest import FailingChatModel
    from recruiting_agent.agent import RecruitingAgent

    primary = FailingChatModel(messages=iter([]))
    object.__setattr__(primary, "exc", RuntimeError("503 UNAVAILABLE high demand"))
    backup = ScriptedChatModel(messages=iter([AIMessage(content="respuesta del respaldo")]))
    agent = RecruitingAgent(llm=primary, embeddings=embeddings, cfg=cfg, checkpointer=InMemorySaver(),
                            memory=memory, fallback_llm=backup)
    r = agent.chat("hola", user_id="u", thread_id="t")
    assert r.error is None and r.text == "respuesta del respaldo"
