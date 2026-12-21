"""Servicio de alto nivel: une grafo, memoria, RAG, herramientas y observabilidad.

La UI (Gradio), la CLI y los tests usan solo `RecruitingAgent.chat()`, que nunca
lanza excepciones: siempre devuelve un `ChatResult` con un texto para el usuario.
"""
from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.errors import GraphRecursionError

from .config import Settings, settings as default_settings
from .graph import build_graph, classify_llm_error, remove_turn, tool_calls_in_turn
from .memory import LongTermMemory, get_checkpointer
from .observability import get_callbacks, metrics, setup_logging, trace_id_var
from .rag import KnowledgeBase
from .tools import build_tools

log = logging.getLogger("recruiting_agent.agent")


@dataclass
class ChatResult:
    text: str
    trace_id: str
    latency_s: float
    tools_used: list[str] = field(default_factory=list)
    error: str | None = None


class RecruitingAgent:
    def __init__(self, llm: BaseChatModel | None = None, embeddings: Embeddings | None = None,
                 cfg: Settings | None = None, checkpointer=None, memory: LongTermMemory | None = None,
                 fallback_llm: BaseChatModel | None = None):
        setup_logging()
        self.cfg = cfg or default_settings
        if llm is None or embeddings is None:
            from .llm import get_chat_model, get_embeddings, get_fallback_chat_model

            if llm is None:
                fallback_llm = fallback_llm or get_fallback_chat_model()
            llm = llm or get_chat_model()
            embeddings = embeddings or get_embeddings()
        self.memory = memory or LongTermMemory(self.cfg.memory_db)
        self.kb = KnowledgeBase(embeddings, self.cfg.index_path, self.cfg.docs_dir, self.cfg.embed_model)
        self.tools = build_tools(self.memory, self.kb, self.cfg.programs_csv)
        self.checkpointer = checkpointer if checkpointer is not None else get_checkpointer(self.cfg.checkpoint_db)
        self.graph = build_graph(llm, self.tools, self.memory, self.checkpointer, fallback_llm=fallback_llm)

    def warmup(self) -> None:
        """Carga (o construye) el índice RAG al arrancar para no penalizar la 1.ª pregunta."""
        try:
            self.kb.load_or_build()
        except Exception as exc:  # noqa: BLE001
            log.error("rag.warmup_failed", extra={"error": repr(exc)})

    def chat(self, message: str, user_id: str, thread_id: str) -> ChatResult:
        trace_id = uuid.uuid4().hex[:12]
        token = trace_id_var.set(trace_id)
        start = time.perf_counter()
        metrics.incr("requests")
        user_id = (user_id or "anon").strip()[:64] or "anon"
        thread_id = (thread_id or "default").strip()[:64] or "default"
        config = {
            "configurable": {"thread_id": f"{user_id}:{thread_id}", "user_id": user_id},
            "callbacks": get_callbacks(),
            "recursion_limit": 2 * self.cfg.max_tool_steps + 6,
            "metadata": {"langfuse_session_id": f"{user_id}:{thread_id}", "langfuse_user_id": user_id,
                         "trace_id": trace_id},
            "run_name": "recruiting-agent",
        }
        log.info("request.start", extra={"user_id": user_id, "thread_id": thread_id, "chars": len(message or "")})
        error = None
        tools_used: list[str] = []
        try:
            state = self.graph.invoke({"messages": [HumanMessage(content=message or "")]}, config)
            error = state.get("error")
            if state.get("final_text"):  # bloqueo o error: respuesta que no se guarda en el historial
                text = state["final_text"]
            else:
                last = state["messages"][-1] if state.get("messages") else None
                text = last.text if isinstance(last, AIMessage) else "No he podido generar una respuesta."
                tools_used = tool_calls_in_turn(state["messages"])
        except GraphRecursionError:
            error = "recursion"
            metrics.incr("error.recursion")
            log.error("request.recursion_limit")
            text = "La consulta ha requerido demasiados pasos. Prueba a dividirla en preguntas más concretas."
            self._rollback_turn(config)
        except Exception as exc:  # noqa: BLE001 — último recurso: la UI nunca ve un traceback
            code, text = classify_llm_error(exc)
            error = code
            metrics.incr(f"error.{code}")
            log.exception("request.failed")
            text += f" (referencia: {trace_id})"
            self._rollback_turn(config)
        finally:
            latency = time.perf_counter() - start
            metrics.observe_request(latency)
            trace_id_var.reset(token)
        log.info("request.end", extra={"trace_id": trace_id, "latency_s": round(latency, 3),
                                       "tools": tools_used, "error": error})
        return ChatResult(text=text, trace_id=trace_id, latency_s=latency, tools_used=tools_used, error=error)

    def _rollback_turn(self, config: dict) -> None:
        """Tras una excepción, borra del historial el turno a medias (p. ej. tool_calls sin respuesta)."""
        try:
            snap = self.graph.get_state(config)
            removals = remove_turn((snap.values or {}).get("messages", []))
            if removals:
                self.graph.update_state(config, {"messages": removals}, as_node="agent")
        except Exception:  # noqa: BLE001
            log.exception("memory.rollback_failed")

    def forget_user(self, user_id: str) -> None:
        """Derecho al olvido: borra perfil, seguimiento y conversaciones del usuario."""
        self.memory.delete_profile(user_id)
        deleted = 0
        try:
            prefix = f"{user_id}:"
            threads = {c.config["configurable"]["thread_id"] for c in self.checkpointer.list(None)}
            for tid in threads:
                if str(tid).startswith(prefix):
                    self.checkpointer.delete_thread(tid)
                    deleted += 1
        except Exception:  # noqa: BLE001
            log.exception("memory.thread_delete_failed")
        log.info("memory.user_deleted", extra={"user_id": user_id, "threads_deleted": deleted})
