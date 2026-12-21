"""Interfaz web (Gradio) del agente Coach Scout.

Local:   python app.py            → http://localhost:7860
Docker / Hugging Face Spaces: lo arranca start.sh
"""
from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import gradio as gr  # noqa: E402

from recruiting_agent.agent import RecruitingAgent  # noqa: E402
from recruiting_agent.config import settings  # noqa: E402
from recruiting_agent.llm import check_llm  # noqa: E402
from recruiting_agent.observability import metrics  # noqa: E402

agent = RecruitingAgent()
agent.warmup()

EXAMPLES = [
    "Hola, soy delantero centro, mido 1,88 y juego en Italia. ¿Qué diferencia hay entre NCAA D1, D2 y NAIA?",
    "Busca programas NAIA en Texas",
    "¿Qué pasos tiene el visado F-1?",
    "Redacta un email para el entrenador de Biscayne University (DEMO)",
    "Apunta que he escrito a Gulf Coast State (DEMO) y estoy esperando respuesta",
    "¿Cómo va mi seguimiento?",
]


def _clean_user(name: str) -> str:
    name = (name or "").strip().lower().replace(" ", "_")
    return "".join(ch for ch in name if ch.isalnum() or ch in "_-.")[:64]


def respond(message: str, history: list, user_name: str, thread_id: str):
    user_id = _clean_user(user_name)
    if not user_id:
        gr.Warning("Escribe tu nombre de usuario para que el agente recuerde tu perfil.")
        return "", history, "⚠️ Falta el nombre de usuario."
    result = agent.chat(message, user_id=user_id, thread_id=thread_id)
    history = history + [{"role": "user", "content": message},
                         {"role": "assistant", "content": result.text}]
    tools = ", ".join(result.tools_used) or "ninguna"
    status = f"🧭 traza `{result.trace_id}` · ⏱️ {result.latency_s:.1f} s · 🛠️ herramientas: {tools}"
    if result.error:
        status += f" · ⚠️ {result.error}"
    return "", history, status


def new_conversation():
    return [], uuid.uuid4().hex[:8], "Nueva conversación iniciada (tu perfil guardado se mantiene)."


def forget_me(user_name: str):
    user_id = _clean_user(user_name)
    if not user_id:
        return "Indica primero tu nombre de usuario."
    agent.forget_user(user_id)
    return f"Se han borrado el perfil y el seguimiento de «{user_id}»."


def health():
    ok, detail = check_llm()
    return {"proveedor": settings.llm_provider, "modelo": "ok" if ok else "error", "detalle": detail,
            "modelo_chat": settings.chat_model,
            "modelo_embeddings": settings.embed_model, "rag_index": settings.index_path.exists()}


with gr.Blocks(title="Coach Scout · Recruiting universitario") as demo:
    gr.Markdown("# ⚽ Coach Scout\nAsistente de recruiting para jugar al fútbol en universidades de EE. UU. "
                "(NCAA, NAIA, NJCAA). *Proyecto académico: el catálogo de universidades es de ejemplo.*")
    thread = gr.State(lambda: uuid.uuid4().hex[:8])
    with gr.Tab("Chat"):
        with gr.Row():
            user_name = gr.Textbox(label="Tu nombre de usuario", placeholder="p. ej. serigne", scale=3)
            new_btn = gr.Button("Nueva conversación", scale=1)
            forget_btn = gr.Button("Borrar mis datos", variant="stop", scale=1)
        chatbot = gr.Chatbot(height=480, label="Coach Scout")
        msg = gr.Textbox(label="Mensaje", placeholder="Pregunta sobre universidades, becas, emails a entrenadores…")
        status = gr.Markdown()
        gr.Examples(EXAMPLES, inputs=msg)
        msg.submit(respond, [msg, chatbot, user_name, thread], [msg, chatbot, status])
        new_btn.click(new_conversation, None, [chatbot, thread, status])
        forget_btn.click(forget_me, user_name, status)
    with gr.Tab("Métricas"):
        gr.Markdown("Métricas del proceso (latencias, tokens, herramientas, errores). Los logs JSON completos están en "
                    "`storage/logs/agent.jsonl` y, si se configura, en Langfuse.")
        metrics_view = gr.JSON(value=metrics.snapshot)
        gr.Button("Actualizar").click(metrics.snapshot, None, metrics_view)
    with gr.Tab("Estado"):
        health_view = gr.JSON(value=health)
        gr.Button("Comprobar").click(health, None, health_view)


if __name__ == "__main__":
    demo.queue(default_concurrency_limit=2).launch(
        server_name=os.getenv("HOST", "0.0.0.0"), server_port=int(os.getenv("PORT", "7860"))
    )
