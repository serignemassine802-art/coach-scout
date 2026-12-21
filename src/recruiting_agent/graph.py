"""Grafo LangGraph del agente.

    START → guard ──(entrada no válida)──────────────────────────► END
              │
              ▼
            agent ──(tool_calls y quedan pasos)──► tools ──► agent
              │
              └──(respuesta final / sin pasos)───────────────────► END

- guard: valida la entrada (vacía, demasiado larga, prompt injection...).
- agent: LLM con herramientas; recibe el perfil del jugador (memoria larga) en el
  prompt de sistema y un historial recortado (memoria corta) para no saturar el contexto.
- tools: ejecuta herramientas; los errores vuelven al LLM como mensaje para que corrija.
- Si se agota MAX_TOOL_STEPS, el agente responde sin herramientas (evita bucles).
- Higiene de la memoria corta: los mensajes bloqueados por el guardrail y los turnos
  que fallan por un error del LLM NO se quedan en el historial (se eliminan con
  RemoveMessage); la respuesta para el usuario viaja en `final_text`.
"""
from __future__ import annotations

import logging
from datetime import date
from typing import Annotated, Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, RemoveMessage, SystemMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately, trim_messages
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from .config import settings
from .guardrails import validate_user_input
from .memory import LongTermMemory, profile_as_text
from .observability import metrics
from .tools import ToolInputError

log = logging.getLogger("recruiting_agent.graph")

SYSTEM_PROMPT = """Eres "Coach Scout", un asesor experto en recruiting universitario de fútbol (soccer) en EE. UU.
Ayudas a jugadores internacionales a conseguir plaza y beca en programas NCAA (D1, D2, D3), NAIA y NJCAA.

Reglas:
1. Responde SIEMPRE en el idioma del usuario (por defecto español), de forma clara y concisa.
2. Para normas, elegibilidad, becas, visados o plazos usa primero `buscar_documentacion` y cita la fuente entre corchetes, p. ej. [contactar_entrenadores.md]. Si la herramienta devuelve SIN_RESULTADOS, dilo y recomienda consultar la web oficial (NCAA Eligibility Center, NAIA PlayNAIA). Nunca inventes normas, cifras ni fechas.
3. Cuando el usuario cuente datos sobre sí mismo (posición, altura, club, GPA, vídeo, preferencias...), guárdalos con `guardar_dato_perfil` (un dato por llamada).
4. Para buscar universidades usa `buscar_programas`; para el seguimiento usa `registrar_contacto` y `ver_seguimiento`; para emails usa `redactar_email_entrenador` y después mejora el texto si hace falta.
5. Si una herramienta devuelve un error, corrige los argumentos una vez; si vuelve a fallar, explica el problema al usuario.
6. Si la petición no tiene que ver con recruiting, estudios o fútbol universitario, explica amablemente qué puedes hacer.
7. No pidas ni guardes datos sensibles innecesarios (pasaporte, cuentas bancarias, etc.).

Fecha de hoy: {today}

Perfil guardado del jugador (memoria a largo plazo):
{profile}
"""

FALLBACK_NO_TOOLS = ("Has alcanzado el máximo de pasos con herramientas para esta pregunta. "
                     "Responde ahora al usuario con la información que ya tienes, sin llamar más herramientas.")


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    tool_steps: int
    blocked: bool
    final_text: str | None  # respuesta que NO se guarda en el historial (bloqueos, errores)
    error: str | None


def _current_turn(messages: list[AnyMessage]) -> list[AnyMessage]:
    """Mensajes desde la última pregunta del usuario (incluida)."""
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            return messages[i:]
    return []


def remove_turn(messages: list[AnyMessage]) -> list[RemoveMessage]:
    """Órdenes para borrar del historial el turno actual completo."""
    return [RemoveMessage(id=m.id) for m in _current_turn(messages) if m.id]


def _last_human(messages: list[AnyMessage]) -> HumanMessage | None:
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            return m
    return None


def _handle_tool_error(exc: Exception) -> str:
    if isinstance(exc, (ToolInputError, ValueError, TypeError)):
        return f"ERROR_HERRAMIENTA: {exc}. Corrige los argumentos o explica el problema al usuario."
    log.exception("tool.unexpected_error")
    return "ERROR_HERRAMIENTA: fallo interno de la herramienta. Informa al usuario y continúa sin ella."


def classify_llm_error(exc: Exception) -> tuple[str, str]:
    """Traduce errores del proveedor del modelo a (código, mensaje para el usuario)."""
    text = f"{type(exc).__name__}: {exc}".lower()
    provider = "Gemini" if settings.llm_provider == "gemini" else "Ollama"
    if any(s in text for s in ("503", "unavailable", "overloaded", "high demand")):
        return "llm_overloaded", ("El modelo está saturado en este momento (alta demanda en el proveedor). "
                                  "Espera unos segundos y vuelve a intentarlo.")
    if any(s in text for s in ("resourceexhausted", "resource_exhausted", "429", "quota", "rate limit")):
        return "llm_rate_limit", ("Se ha alcanzado el límite de peticiones del modelo (capa gratuita). "
                                  "Espera un minuto y vuelve a intentarlo.")
    if any(s in text for s in ("api key", "api_key", "permissiondenied", "permission_denied", "unauthenticated",
                               "401", "403", "default credentials")):
        return "llm_auth", (f"El servidor no tiene una clave válida para {provider}. "
                            "Avisa al administrador (revisa GOOGLE_API_KEY).")
    if any(s in text for s in ("connecterror", "connection refused", "failed to connect", "name or service")):
        return "llm_unavailable", ("El modelo de lenguaje no está disponible ahora mismo "
                                   f"(no puedo conectar con {provider}). Inténtalo de nuevo en unos minutos.")
    if "timeout" in text or "timed out" in text:
        return "llm_timeout", "El modelo ha tardado demasiado en responder. Prueba con una pregunta más corta o inténtalo de nuevo."
    if "not found" in text and "model" in text:
        return "llm_model_missing", "El modelo configurado no está descargado en el servidor. Avisa al administrador."
    if "context" in text and ("length" in text or "window" in text):
        return "llm_context", "La conversación es demasiado larga para el modelo. Empieza una conversación nueva."
    return "llm_error", "Ha ocurrido un error al generar la respuesta. Inténtalo de nuevo."


def build_graph(llm: BaseChatModel, tools: list, memory: LongTermMemory, checkpointer: Any = None,
                fallback_llm: BaseChatModel | None = None):
    llm_with_tools = llm.bind_tools(tools)
    if fallback_llm is not None:
        # Si el modelo principal falla (p. ej. 503 "alta demanda" en la API), se reintenta con el de respaldo
        llm_with_tools = llm_with_tools.with_fallbacks([fallback_llm.bind_tools(tools)])
    tool_node = ToolNode(tools, handle_tool_errors=_handle_tool_error)

    # ---------------- nodos ----------------
    def guard(state: AgentState) -> dict:
        human = _last_human(state.get("messages", []))
        result = validate_user_input(human.content if human else None)
        reset = {"tool_steps": 0, "final_text": None, "error": None}
        if not result.ok:
            metrics.incr(f"guard.{result.reason}")
            log.info("guard.blocked", extra={"reason": result.reason})
            # El mensaje bloqueado no se guarda: así no vuelve a enviarse al LLM en turnos futuros
            removals = [RemoveMessage(id=human.id)] if human is not None and human.id else []
            return {**reset, "blocked": True, "final_text": result.message, "error": "blocked", "messages": removals}
        out: dict = {**reset, "blocked": False}
        if result.text != human.content:
            # Se sustituye (mismo id) por la versión normalizada y sin caracteres de control
            out["messages"] = [HumanMessage(content=result.text, id=human.id)]
        return out

    def agent(state: AgentState, config: RunnableConfig) -> dict:
        user_id = (config.get("configurable") or {}).get("user_id", "anon")
        system = SystemMessage(SYSTEM_PROMPT.format(today=date.today().isoformat(),
                                                    profile=profile_as_text(memory.get_profile(user_id))))
        history = trim_messages(
            state["messages"],
            max_tokens=settings.max_history_tokens,
            strategy="last",
            token_counter=count_tokens_approximately,
            start_on="human",
            allow_partial=False,
        )
        last_h = _last_human(state["messages"])
        if last_h is not None and not any(m is last_h for m in history):
            # el turno actual (pregunta + resultados de herramientas) supera el límite:
            # se conserva entero y se descarta el historial anterior
            idx = max(i for i, m in enumerate(state["messages"]) if m is last_h)
            history = state["messages"][idx:]

        steps = state.get("tool_steps", 0)
        out_of_steps = steps >= settings.max_tool_steps
        # Siempre con herramientas declaradas: Gemini rechaza un historial con llamadas a
        # funciones si no se declaran. Si se agotan los pasos, se ignoran las nuevas tool_calls.
        model = llm_with_tools
        if out_of_steps:
            # Va dentro del único mensaje de sistema: algunos proveedores (Gemini) solo aceptan uno al principio
            system = SystemMessage(f"{system.content}\n\nIMPORTANTE: {FALLBACK_NO_TOOLS}")
        prompt = [system, *history]
        if out_of_steps:
            metrics.incr("agent.max_steps_reached")
            log.warning("agent.max_steps_reached", extra={"steps": steps})
        try:
            response = model.invoke(prompt, config)
        except Exception as exc:  # noqa: BLE001
            code, user_msg = classify_llm_error(exc)
            metrics.incr(f"error.{code}")
            log.error("agent.llm_failed", extra={"code": code, "error": repr(exc)[:500]})
            # Se descarta el turno entero (pregunta + pasos de herramientas) para que el
            # historial no quede con mensajes de error ni a medias; el usuario puede reintentar.
            return {"messages": remove_turn(state["messages"]), "final_text": user_msg, "error": code}

        if out_of_steps and getattr(response, "tool_calls", None):
            response = AIMessage(content=response.text or "No he podido completar la consulta con las herramientas disponibles. ¿Puedes concretar un poco más?")
        if not response.tool_calls and not response.text.strip():
            response = AIMessage(content="No he sabido generar una respuesta. ¿Puedes reformular la pregunta?")
        return {"messages": [response]}

    def tools(state: AgentState, config: RunnableConfig) -> dict:
        result = tool_node.invoke(state, config)
        msgs = result["messages"] if isinstance(result, dict) else result
        return {"messages": msgs, "tool_steps": state.get("tool_steps", 0) + 1}

    # ---------------- rutas ----------------
    def after_guard(state: AgentState) -> str:
        return END if state.get("blocked") else "agent"

    def after_agent(state: AgentState) -> str:
        if state.get("error"):
            return END
        last = state["messages"][-1] if state.get("messages") else None
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return END

    g = StateGraph(AgentState)
    g.add_node("guard", guard)
    g.add_node("agent", agent)
    g.add_node("tools", tools)
    g.add_edge(START, "guard")
    g.add_conditional_edges("guard", after_guard, {"agent": "agent", END: END})
    g.add_conditional_edges("agent", after_agent, {"tools": "tools", END: END})
    g.add_edge("tools", "agent")
    return g.compile(checkpointer=checkpointer)


def tool_calls_in_turn(messages: list[AnyMessage]) -> list[str]:
    """Nombres de herramientas usadas desde el último mensaje del usuario."""
    names: list[str] = []
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            break
        if isinstance(m, ToolMessage):
            names.append(m.name or "?")
    return list(reversed(names))
