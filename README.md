# ⚽ Coach Scout — Agente conversacional de recruiting universitario

Proyecto final del programa. **Coach Scout** ayuda a futbolistas internacionales a conseguir plaza (y beca) en universidades de EE. UU. (NCAA D1/D2/D3, NAIA, NJCAA):

- responde dudas sobre divisiones, becas, elegibilidad, transferencias y visado F-1 **citando sus fuentes** (RAG);
- busca universidades por estado, ciudad y división;
- **recuerda el perfil del jugador** entre conversaciones (posición, altura, GPA, vídeo…);
- redacta emails para entrenadores con ese perfil;
- lleva el **seguimiento** de cada universidad contactada.

## 🚀 Demo desplegada

**URL:** https://coach-scout.onrender.com · **Código:** https://github.com/serignemassine802-art/coach-scout

Prueba rápida: escribe un nombre de usuario (p. ej. `demo`) y pulsa uno de los ejemplos. La pestaña **Métricas** muestra latencias, tokens y uso de herramientas, y la pestaña **Estado** comprueba el proveedor del modelo y el índice RAG. En el plan gratuito de Render el servicio se duerme tras 15 min sin visitas: la primera carga puede tardar ~1 minuto.

Evidencias del funcionamiento (capturas de la demo desplegada, 21/12/2026):

**Chat con herramientas + RAG con citas** — guarda el perfil (`guardar_dato_perfil` ×3) y responde citando `[divisiones_y_becas.md]`:

![Chat](docs/img/chat.jpg)

**Memoria a largo plazo** — en una conversación nueva el agente recuerda posición y altura (`ver_perfil`):

![Memoria](docs/img/memoria.jpg)

**Observabilidad** — pestaña *Métricas* (latencias p50/p95, tokens, herramientas y errores; los errores `llm` corresponden a respuestas 503 del modelo principal que resolvió el modelo de respaldo):

![Métricas](docs/img/metricas.jpg)

---

En local funciona 100 % con modelos abiertos servidos por **Ollama**; la demo pública se despliega gratis en **Render** usando la capa gratuita de **Gemini** (se cambia con una variable de entorno, `LLM_PROVIDER`).

> ⚠️ El catálogo `data/programs.csv` contiene universidades **ficticias (DEMO)** para la demostración. Sustitúyelo por tu lista real verificada.

---

## Cómo cubre los requisitos

| Requisito | Implementación | Dónde |
|---|---|---|
| **Agente / grafo** | `StateGraph` de LangGraph: `guard → agent ⇄ tools → END`, con límite de pasos | `src/recruiting_agent/graph.py` |
| **Memoria** | Corto plazo: historial por conversación en checkpointer SQLite + recorte por tokens. Largo plazo: perfil y seguimiento por usuario en SQLite, inyectado en el prompt | `memory.py`, `graph.py` |
| **Herramientas** | 8 herramientas validadas: `buscar_documentacion`, `buscar_programas`, `guardar_dato_perfil`, `ver_perfil`, `registrar_contacto`, `ver_seguimiento`, `redactar_email_entrenador`, `dias_hasta` | `tools.py` |
| **RAG** | Ingesta de `.md/.txt/.pdf` → troceado → embeddings (`nomic-embed-text` en local, `gemini-embedding-001` en la nube) → índice vectorial persistido; umbral de relevancia y citas `[fuente]` | `rag.py`, `scripts/ingest.py`, `data/docs/` |
| **Observabilidad** | Logs JSON con `trace_id` por petición, métricas (latencia p50/p95, tokens, herramientas, errores) en la pestaña *Métricas*, trazas opcionales en **Langfuse** | `observability.py` |
| **Despliegue** | Público y gratuito en Render (Docker, modelo vía Gemini) + imagen Docker con Ollama para local | `Dockerfile.render`, `render.yaml`, `Dockerfile`, `start.sh`, `llm.py` |
| **Errores y casos límite** | Guardrails de entrada, errores de herramientas devueltos al LLM, modelo caído/timeout/límite de peticiones, bucles de herramientas, contexto largo, respuestas vacías, índice obsoleto… | `guardrails.py`, `graph.py`, `agent.py` |
| **Pruebas** | 45 tests con LLM guionizado (sin Ollama) + prueba de humo con modelo real | `tests/`, `scripts/smoke_test.py` |

Detalles de diseño: **[docs/ARQUITECTURA.md](docs/ARQUITECTURA.md)**.

---

## Puesta en marcha local (Windows / PowerShell)

Requisitos: Python 3.11 o 3.12 y [Ollama para Windows](https://ollama.com/download).

```powershell
# 1. Modelos
ollama pull qwen2.5:3b
ollama pull nomic-embed-text

# 2. Entorno Python
cd recruiting-agent
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
Copy-Item .env.example .env

# 3. Índice RAG (se reconstruye solo si cambian los documentos)
python scripts\ingest.py

# 4. Interfaz web → http://localhost:7860
python app.py

# (alternativa) chat en terminal
python scripts\cli.py --user serigne
```

> Si PowerShell bloquea `Activate.ps1`: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

### Tests

```powershell
pytest -q                       # 45 tests, no necesitan Ollama
python scripts\smoke_test.py    # prueba real con Ollama: latencias y casos límite
```

### Añadir conocimiento

Copia PDFs oficiales (guías NCAA/NAIA, normativa de tu universidad…) o `.md` en `data/docs/` y vuelve a ejecutar `python scripts\ingest.py`.

---

## Despliegue

El agente admite dos proveedores de modelos, elegidos con `LLM_PROVIDER` (el código del grafo, las herramientas y el RAG es el mismo):

| Entorno | Proveedor | Modelos | Cómo |
|---|---|---|---|
| Local / Docker con Ollama | `ollama` | `qwen2.5:3b` + `nomic-embed-text` | `python app.py` o `Dockerfile` |
| **Nube (demo pública)** | `gemini` | `gemini-3.6-flash` (respaldo automático: `gemini-3.5-flash-lite`) + `gemini-embedding-001` (capa gratuita) | `Dockerfile.render` + `render.yaml` en **Render** |

¿Por qué no Hugging Face Spaces? Desde 2026 los Spaces con Docker o Gradio exigen el plan PRO de pago, y los planes gratuitos de Render/Koyeb (512 MB de RAM, 0,1 CPU) no pueden ejecutar un modelo propio. Por eso, en la nube el modelo se consume por API y en local se sigue usando Ollama.

### Render (gratis)

1. Sube el proyecto a un repositorio de GitHub (la raíz del repo debe contener `render.yaml`).
2. Crea una clave gratuita en [Google AI Studio](https://aistudio.google.com/apikey).
3. En [Render](https://render.com) → **New → Blueprint** → elige el repositorio. Render lee `render.yaml`, crea el servicio web (plan *Free*) y pide el valor de `GOOGLE_API_KEY`: pégalo ahí (nunca en el código).
4. Espera al build (~5 min). La URL será `https://coach-scout.onrender.com` (o similar) y la pestaña **Estado** de la app debe mostrar `"modelo": "ok"`.
5. (Opcional) Añade `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` y `LANGFUSE_BASE_URL` en *Environment* para ver trazas en Langfuse.

Limitaciones del plan gratuito: el servicio se duerme tras 15 min sin tráfico, el disco es efímero (la memoria SQLite y el índice RAG se regeneran al reiniciar; el índice se reconstruye solo al arrancar) y la capa gratuita de Gemini limita las peticiones por minuto (el agente reintenta y, si se agota, avisa al usuario con un mensaje claro).

### Docker con Ollama (local)

```powershell
docker build -t coach-scout .
docker run -d --name coach-scout -p 7860:7860 -v coach-scout-data:/app/storage coach-scout
# http://localhost:7860
```

---

## Estructura

```
recruiting-agent/
├── app.py                    # UI Gradio (Chat · Métricas · Estado)
├── src/recruiting_agent/
│   ├── config.py             # configuración por variables de entorno
│   ├── llm.py                # proveedor de modelos (Ollama o Gemini) + health check
│   ├── graph.py              # grafo LangGraph y prompt de sistema
│   ├── agent.py              # servicio: chat() nunca lanza excepciones
│   ├── tools.py              # herramientas del agente
│   ├── memory.py             # memoria corto/largo plazo (SQLite)
│   ├── rag.py                # ingesta, índice vectorial y búsqueda
│   ├── guardrails.py         # validación de entrada
│   └── observability.py      # logs JSON, métricas, Langfuse
├── data/docs/                # base de conocimiento (RAG)
├── data/programs.csv         # catálogo de universidades (DEMO)
├── scripts/                  # ingest.py · cli.py · smoke_test.py
├── tests/                    # pytest
├── docs/ARQUITECTURA.md
├── Dockerfile · start.sh     # Docker con Ollama (local)
├── Dockerfile.render · render.yaml  # despliegue en Render (Gemini)
└── requirements*.txt · .env.example
```

## Aviso

La información de `data/docs` es un resumen orientativo para fines académicos. Las normas de la NCAA/NAIA y de inmigración cambian: verifica siempre en las fuentes oficiales.
