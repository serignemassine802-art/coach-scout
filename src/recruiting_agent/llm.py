"""Fábrica de modelos: chat y embeddings.

Dos proveedores intercambiables con la variable LLM_PROVIDER:
- ``ollama`` (por defecto): modelos abiertos en local, sin coste ni claves.
- ``gemini``: API de Google (capa gratuita). Se usa en el despliegue en la nube,
  donde no hay RAM/CPU para servir un modelo propio. Necesita GOOGLE_API_KEY.

El resto del agente solo ve interfaces de LangChain (BaseChatModel / Embeddings),
así que el grafo, las herramientas y el RAG no cambian según el proveedor.
"""
from __future__ import annotations

import os
from functools import lru_cache

from .config import settings


def _gemini_chat(model: str):
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=model,
        google_api_key=os.getenv("GOOGLE_API_KEY") or None,
        timeout=settings.llm_timeout_s,
        max_retries=2,
    )


@lru_cache(maxsize=1)
def get_fallback_chat_model():
    """Modelo de respaldo (solo Gemini): se usa si el principal da 503/429. Vacío = sin respaldo."""
    name = settings.fallback_chat_model
    if settings.llm_provider != "gemini" or not name or name == settings.chat_model:
        return None
    return _gemini_chat(name)


@lru_cache(maxsize=1)
def get_chat_model():
    if settings.llm_provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=settings.chat_model,
            google_api_key=os.getenv("GOOGLE_API_KEY") or None,
            temperature=settings.temperature,
            timeout=settings.llm_timeout_s,
            max_retries=2,  # reintenta 429/5xx puntuales de la capa gratuita
        )
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=settings.chat_model,
        base_url=settings.ollama_base_url,
        temperature=settings.temperature,
        num_ctx=settings.num_ctx,
        client_kwargs={"timeout": settings.llm_timeout_s},
    )


@lru_cache(maxsize=1)
def get_embeddings():
    if settings.llm_provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(model=settings.embed_model,
                                            google_api_key=os.getenv("GOOGLE_API_KEY") or None)
    from langchain_ollama import OllamaEmbeddings

    return OllamaEmbeddings(model=settings.embed_model, base_url=settings.ollama_base_url)


def check_llm() -> tuple[bool, str]:
    """Comprueba que el proveedor de modelos está listo (sin gastar cuota de la API)."""
    if settings.llm_provider == "gemini":
        if not os.getenv("GOOGLE_API_KEY"):
            return False, "Falta la variable de entorno GOOGLE_API_KEY (clave de Google AI Studio)."
        return True, f"gemini configurado (chat: {settings.chat_model}, embeddings: {settings.embed_model})"
    return check_ollama()


def check_ollama() -> tuple[bool, str]:
    """Comprueba que Ollama responde y que los modelos necesarios están descargados."""
    if settings.llm_provider != "ollama":
        return check_llm()
    try:
        import ollama

        client = ollama.Client(host=settings.ollama_base_url, timeout=5)
        listed = client.list()
        names = {m.model for m in listed.models}
    except Exception as exc:  # noqa: BLE001
        return False, f"Ollama no responde en {settings.ollama_base_url}: {exc}"

    def present(name: str) -> bool:
        return any(n == name or n.startswith(name + ":") or n.split(":")[0] == name for n in names)

    missing = [m for m in (settings.chat_model, settings.embed_model) if not present(m)]
    if missing:
        return False, "Faltan modelos en Ollama: " + ", ".join(missing) + " (usa `ollama pull <modelo>`)"
    return True, "ok"
