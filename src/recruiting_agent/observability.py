"""Observabilidad: logs estructurados (JSON), métricas en memoria y trazas en Langfuse.

- Cada petición tiene un `trace_id` que aparece en todos los logs y en la UI.
- `MetricsCallback` mide latencia del LLM, tokens, llamadas a herramientas y errores.
- Si hay claves LANGFUSE_* en el entorno, se añade el CallbackHandler de Langfuse y
  cada conversación queda trazada (sesión = thread_id, usuario = user_id).
"""
from __future__ import annotations

import json
import logging
import statistics
import threading
import time
from collections import Counter, deque
from contextvars import ContextVar
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler

from .config import settings

trace_id_var: ContextVar[str] = ContextVar("trace_id", default="-")

_STD_ATTRS = set(vars(logging.LogRecord("", 0, "", 0, "", (), None))) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
            "trace_id": trace_id_var.get(),
        }
        payload.update({k: v for k, v in record.__dict__.items() if k not in _STD_ATTRS})
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


_configured = False


def setup_logging() -> None:
    global _configured
    if _configured:
        return
    root = logging.getLogger("recruiting_agent")
    root.setLevel(settings.log_level.upper())
    root.propagate = False
    fmt = JsonFormatter()
    stream = logging.StreamHandler()
    stream.setFormatter(fmt)
    root.addHandler(stream)
    try:
        settings.log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(settings.log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(fh)
    except OSError:
        root.warning("observability.log_file_unavailable")
    _configured = True


class Metrics:
    """Métricas agregadas del proceso (se muestran en la pestaña 'Métricas')."""

    def __init__(self, window: int = 500):
        self._lock = threading.Lock()
        self.counters: Counter[str] = Counter()
        self.request_latency: deque[float] = deque(maxlen=window)
        self.llm_latency: deque[float] = deque(maxlen=window)
        self.tool_usage: Counter[str] = Counter()
        self.tokens_in = 0
        self.tokens_out = 0

    def incr(self, key: str, n: int = 1) -> None:
        with self._lock:
            self.counters[key] += n

    def observe_request(self, seconds: float) -> None:
        with self._lock:
            self.request_latency.append(seconds)

    def observe_llm(self, seconds: float, tin: int, tout: int) -> None:
        with self._lock:
            self.llm_latency.append(seconds)
            self.tokens_in += tin
            self.tokens_out += tout

    def tool(self, name: str) -> None:
        with self._lock:
            self.tool_usage[name] += 1

    def snapshot(self) -> dict[str, Any]:
        def pct(values: deque[float], q: float) -> float | None:
            if not values:
                return None
            data = sorted(values)
            return round(data[min(len(data) - 1, int(q * len(data)))], 2)

        with self._lock:
            return {
                "peticiones": self.counters["requests"],
                "errores": {k.removeprefix("error."): v for k, v in self.counters.items() if k.startswith("error.")},
                "bloqueadas_por_guardrail": {k.removeprefix("guard."): v for k, v in self.counters.items() if k.startswith("guard.")},
                "latencia_peticion_s": {"p50": pct(self.request_latency, 0.5), "p95": pct(self.request_latency, 0.95),
                                        "media": round(statistics.mean(self.request_latency), 2) if self.request_latency else None},
                "latencia_llm_s": {"p50": pct(self.llm_latency, 0.5), "p95": pct(self.llm_latency, 0.95)},
                "llamadas_llm": len(self.llm_latency),
                "tokens": {"entrada": self.tokens_in, "salida": self.tokens_out},
                "uso_herramientas": dict(self.tool_usage),
            }


metrics = Metrics()


class MetricsCallback(BaseCallbackHandler):
    """Callback de LangChain que alimenta métricas y logs por cada paso del agente."""

    def __init__(self, sink: Metrics = metrics):
        self.sink = sink
        self._starts: dict[UUID, float] = {}
        self.log = logging.getLogger("recruiting_agent.trace")

    def on_chat_model_start(self, serialized, messages, *, run_id: UUID, **kw):
        self._starts[run_id] = time.perf_counter()

    def on_llm_start(self, serialized, prompts, *, run_id: UUID, **kw):
        self._starts[run_id] = time.perf_counter()

    def on_llm_end(self, response, *, run_id: UUID, **kw):
        dt = time.perf_counter() - self._starts.pop(run_id, time.perf_counter())
        tin = tout = 0
        try:
            msg = response.generations[0][0].message
            usage = getattr(msg, "usage_metadata", None) or {}
            tin, tout = int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))
            n_calls = len(getattr(msg, "tool_calls", []) or [])
        except (AttributeError, IndexError):
            n_calls = 0
        self.sink.observe_llm(dt, tin, tout)
        self.log.info("llm.end", extra={"latency_s": round(dt, 3), "tokens_in": tin, "tokens_out": tout,
                                        "tool_calls": n_calls})

    def on_llm_error(self, error, *, run_id: UUID, **kw):
        self._starts.pop(run_id, None)
        self.sink.incr("error.llm")
        self.log.error("llm.error", extra={"error": repr(error)})

    def on_tool_start(self, serialized, input_str, *, run_id: UUID, **kw):
        name = (serialized or {}).get("name", "?")
        self._starts[run_id] = time.perf_counter()
        self.sink.tool(name)
        self.log.info("tool.start", extra={"tool": name, "input": str(input_str)[:300]})

    def on_tool_end(self, output, *, run_id: UUID, **kw):
        dt = time.perf_counter() - self._starts.pop(run_id, time.perf_counter())
        self.log.info("tool.end", extra={"latency_s": round(dt, 3), "output_chars": len(str(output))})

    def on_tool_error(self, error, *, run_id: UUID, **kw):
        self._starts.pop(run_id, None)
        self.sink.incr("error.tool")
        self.log.warning("tool.error", extra={"error": str(error)[:300]})


def get_callbacks() -> list[BaseCallbackHandler]:
    callbacks: list[BaseCallbackHandler] = [MetricsCallback()]
    if settings.langfuse_enabled:
        try:
            from langfuse.langchain import CallbackHandler

            callbacks.append(CallbackHandler())
        except Exception as exc:  # noqa: BLE001 — la observabilidad nunca debe tumbar el agente
            logging.getLogger("recruiting_agent").warning("langfuse.unavailable", extra={"error": str(exc)})
    return callbacks
