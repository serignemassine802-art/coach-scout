# Arquitectura de Coach Scout

## 1. Visión general

```mermaid
flowchart LR
    U[Usuario] --> UI[Gradio<br/>Chat · Métricas · Estado]
    UI --> S[RecruitingAgent.chat<br/>trace_id · try/except global]
    S --> G
    subgraph G[Grafo LangGraph]
        direction TB
        START((START)) --> GU[guard<br/>validación de entrada]
        GU -- no válida --> END1((END))
        GU -- válida --> AG[agent<br/>LLM + herramientas]
        AG -- tool_calls y pasos < MAX --> T[tools<br/>ToolNode]
        T --> AG
        AG -- respuesta final --> END2((END))
    end
    AG <--> OL[(Ollama<br/>qwen2.5:3b)]
    T --> RAG[(Índice vectorial<br/>nomic-embed-text)]
    T --> DB[(SQLite<br/>perfil · seguimiento)]
    T --> CSV[(programs.csv)]
    G <--> CP[(SQLite checkpointer<br/>historial por hilo)]
    S -.callbacks.-> OBS[Logs JSON · Métricas · Langfuse]
```

Todo se ejecuta en un único contenedor: Ollama sirve el modelo de chat y el de embeddings en `127.0.0.1:11434` y la aplicación Gradio escucha en el puerto 7860.

## 2. El grafo

| Nodo | Responsabilidad |
|---|---|
| `guard` | Valida el último mensaje del usuario (`guardrails.py`). Si no es válido, añade una respuesta amable y termina **sin llamar al LLM** (ahorra coste y evita prompt injection). Reinicia el contador de pasos del turno. |
| `agent` | Construye el prompt: instrucciones + fecha + **perfil del jugador (memoria larga)** + historial recortado (**memoria corta**). Llama al LLM con las herramientas enlazadas. Captura errores del proveedor y los traduce a un mensaje para el usuario. |
| `tools` | `ToolNode` con `handle_tool_errors`: si una herramienta falla por argumentos, el error vuelve al LLM como `ERROR_HERRAMIENTA` para que se corrija. Incrementa `tool_steps`. |

Rutas: `agent → tools` solo si hay `tool_calls`. Cuando `tool_steps ≥ MAX_TOOL_STEPS` el nodo `agent` llama al modelo **sin herramientas** y con una instrucción de cerrar la respuesta, de modo que nunca hay bucles infinitos. Además `recursion_limit` actúa como segunda red de seguridad.

Estado (`AgentState`): `messages` (reductor `add_messages`), `tool_steps`, `blocked`.

## 3. Memoria

| Tipo | Qué guarda | Clave | Implementación |
|---|---|---|---|
| Corto plazo | Mensajes de la conversación (incluidas llamadas y resultados de herramientas) | `thread_id = user_id:hilo` | `SqliteSaver` de LangGraph |
| Largo plazo | Perfil del jugador (campos en lista blanca) y seguimiento de universidades | `user_id` | `LongTermMemory` (SQLite) |

- El historial se recorta con `trim_messages` (estrategia *last*, empezando en un mensaje humano) a `MAX_HISTORY_TOKENS`, para que el modelo pequeño no se quede sin contexto. Si el turno actual por sí solo excede el límite, se conserva el turno entero.
- El perfil se inyecta en el prompt de sistema en **cada** turno, así que el agente "recuerda" al jugador aunque empiece una conversación nueva.
- **Higiene del historial**: los mensajes bloqueados por el guardrail y los turnos que fallan por un error del modelo se eliminan del checkpoint con `RemoveMessage`. Así, un intento de *prompt injection* o un mensaje de error no se vuelve a enviar al LLM en turnos posteriores, y el historial nunca queda a medias (p. ej. una `tool_call` sin respuesta). La respuesta para el usuario viaja en el campo de estado `final_text`, que no forma parte del historial.
- La entrada se normaliza (NFC, sin caracteres de control) **antes** de guardarla y enviarla al modelo: el guardrail sustituye el mensaje por su versión limpia (mismo `id`).
- Privacidad: solo se aceptan campos de perfil permitidos (no se guarda pasaporte, cuentas, etc.) y el botón **Borrar mis datos** elimina perfil, seguimiento **y todas las conversaciones** del usuario (`forget_user` → `checkpointer.delete_thread`).

## 4. RAG

1. `load_documents`: lee `.md`, `.txt` y `.pdf` (por página) de `data/docs`. Un archivo corrupto se registra y se salta.
2. `RecursiveCharacterTextSplitter` (800 caracteres, solape 120, separando primero por títulos `##`).
3. Embeddings `nomic-embed-text` (Ollama) e `InMemoryVectorStore`, **persistido a JSON** en `storage/rag_index.json`.
4. Un *fingerprint* (hash de los documentos + modelo de embeddings) detecta si el índice está obsoleto y lo reconstruye automáticamente.
5. Búsqueda por similitud coseno con `top_k=4` y **umbral mínimo** (`RAG_MIN_SCORE`). Si nada lo supera, la herramienta devuelve `SIN_RESULTADOS` y el prompt obliga al modelo a decirlo en lugar de inventar.
6. Cada fragmento lleva su fuente; el modelo cita `[archivo.md]`.

El RAG se expone como herramienta (`buscar_documentacion`) en vez de como paso fijo: el agente solo recupera cuando la pregunta lo necesita (no en "hola" ni al guardar datos).

## 5. Herramientas

| Herramienta | Función | Validaciones |
|---|---|---|
| `buscar_documentacion` | RAG sobre normas y procesos | consulta ≥ 3 caracteres, máx. 500 |
| `buscar_programas` | Filtra `programs.csv` por estado, ciudad/área y división | división normalizada (`d1`, `juco`, `division II`…), `max_resultados` 1–20, catálogo inexistente |
| `guardar_dato_perfil` / `ver_perfil` | Memoria larga del jugador | campo en lista blanca, alias (`position→posicion`), email válido, longitud |
| `registrar_contacto` / `ver_seguimiento` | Seguimiento de universidades | estado en enumeración, email válido, *upsert* sin perder datos previos |
| `redactar_email_entrenador` | Borrador EN/ES con el perfil | si faltan nombre, posición, club o vídeo devuelve `FALTAN_DATOS` |
| `dias_hasta` | Días hasta una fecha límite | formato ISO |

El `user_id` llega a las herramientas por `RunnableConfig` (no lo elige el modelo), de modo que un usuario no puede leer el perfil de otro.

## 6. Observabilidad

- **Trazabilidad**: cada petición genera un `trace_id` (se muestra en la UI bajo cada respuesta) que aparece en todos los logs de esa petición gracias a un `ContextVar`.
- **Logs estructurados JSON** en stdout y en `storage/logs/agent.jsonl`: `request.start/end`, `llm.end` (latencia, tokens de entrada/salida, nº de tool calls), `tool.start/end/error`, `rag.search` (nº de aciertos y mejor puntuación), `guard.blocked`, `agent.max_steps_reached`, errores con su código.
- **Métricas** agregadas (pestaña *Métricas*): peticiones, latencia p50/p95 de petición y de LLM, tokens, uso de cada herramienta, errores por tipo y bloqueos del guardrail.
- **Langfuse** (opcional): si existen `LANGFUSE_PUBLIC_KEY/SECRET_KEY`, se añade su `CallbackHandler`; cada conversación aparece como sesión (`user_id:hilo`) con el árbol completo de nodos, llamadas al LLM y herramientas. Si Langfuse falla, el agente sigue funcionando.
- **Estado**: la pestaña *Estado* comprueba que Ollama responde y que los modelos están descargados.

## 7. Manejo de errores y casos límite

| Situación | Comportamiento | Test |
|---|---|---|
| Mensaje vacío, solo espacios o caracteres de control | Respuesta guía sin llamar al LLM | `test_guard_blocks` |
| Mensaje > `MAX_INPUT_CHARS` | Pide resumirlo | `test_guard_blocks` |
| Prompt injection ("ignora las instrucciones…") | Rechazo educado; el mensaje no se guarda en el historial | `test_guardrail_blocks_without_calling_llm`, `test_blocked_message_is_not_kept_in_history` |
| Caracteres de control en la entrada | Se eliminan antes de llegar al LLM y al historial | `test_control_characters_are_removed_before_llm` |
| Argumentos inválidos en una herramienta | Error devuelto al LLM, que corrige o explica | `test_tool_error_is_returned_to_llm` |
| El LLM inventa una herramienta | `ToolNode` devuelve error; la conversación sigue | `test_unknown_tool_does_not_crash` |
| Bucle de llamadas a herramientas | Tras `MAX_TOOL_STEPS` responde sin herramientas | `test_max_tool_steps_forces_final_answer` |
| Ollama caído | Mensaje "modelo no disponible" + log `llm_unavailable` | `test_llm_unavailable_returns_friendly_message` |
| Timeout del modelo | Mensaje específico + log `llm_timeout` | `test_llm_timeout` |
| Error del modelo a mitad de turno (tras usar herramientas) | Se revierte el turno completo; el usuario puede reintentar | `test_llm_error_turn_is_rolled_back`, `test_llm_error_after_tool_call_rolls_back_whole_turn` |
| Respuesta vacía del modelo | Pide reformular | `test_empty_llm_answer_gets_fallback` |
| RAG sin resultados relevantes | `SIN_RESULTADOS` → el agente lo admite | `test_rag_no_results_message` |
| Documentos nuevos / índice obsoleto | Reconstrucción automática | `test_rag_build_search_and_reload` |
| Carpeta de documentos vacía | Error claro en la ingesta; la app arranca igualmente | `test_rag_empty_docs_dir` |
| Faltan datos para el email | `FALTAN_DATOS` → el agente los pide | `test_email_requires_profile_then_generates` |
| Usuario sin identificar | Las herramientas de memoria se niegan | `test_profile_tools_need_user` |
| Cualquier otra excepción | `chat()` la captura, la registra con traceback, revierte el turno y devuelve un mensaje con la referencia `trace_id` | — |
| "Borrar mis datos" | Borra perfil, seguimiento y conversaciones solo de ese usuario | `test_forget_user_deletes_profile_and_conversations` |

## 8. Decisiones y alternativas

- **Ollama + qwen2.5:3b**: modelo abierto con buen soporte de *tool calling* y español, que funciona en una CPU normal. Alternativas: `llama3.2:3b` o `qwen2.5:7b` (mejor calidad, más lento). Cambiar de modelo es solo una variable de entorno.
- **LangGraph** en lugar de un `AgentExecutor`: control explícito del flujo (guardrail previo, límite de pasos, persistencia por hilo).
- **InMemoryVectorStore persistido** en lugar de Chroma/FAISS: cero dependencias nativas y suficiente para decenas de documentos. Para miles de documentos se cambiaría por Chroma o pgvector.
- **SQLite** para memoria: sin servicios extra. En producción real se usaría Postgres (hay `PostgresSaver` para LangGraph) porque el disco del plan gratuito es efímero.
- **Proveedor de modelos intercambiable** (`LLM_PROVIDER`): `ollama` en local (sin coste, datos en tu máquina) y `gemini` en la nube. Todo el agente trabaja con las interfaces `BaseChatModel`/`Embeddings` de LangChain, así que cambiar de proveedor no toca el grafo ni las herramientas. Para que el grafo sea compatible con ambos: un único mensaje de sistema (Gemini no admite varios), herramientas siempre declaradas y lectura del texto con `.text` (Gemini puede devolver el contenido en bloques).
- **Render (Docker, plan gratuito)** para la demo pública: Hugging Face Spaces pasó a exigir plan PRO para Docker/Gradio, y los planes gratuitos con 512 MB de RAM no pueden servir un modelo propio; la app sin Ollama ocupa ~250 MB. El secreto `GOOGLE_API_KEY` se define en el panel de Render (`sync: false` en `render.yaml`), nunca en el repositorio.

## 9. Limitaciones y trabajo futuro

- Latencia de varios segundos por respuesta en CPU; un modelo de 3B a veces elige mal la herramienta (mitigado con validación y reintento).
- Persistencia efímera en Render (plan gratuito) → migrar a Postgres gestionado.
- La capa gratuita de Gemini limita las peticiones por minuto y a veces responde 503 ("alta demanda"). Mitigación: reintentos automáticos y un **modelo de respaldo** (`FALLBACK_CHAT_MODEL`, por defecto `gemini-3.5-flash-lite`) encadenado con `with_fallbacks`; si ambos fallan, el usuario ve un aviso claro (`llm_overloaded` / `llm_rate_limit`) y el turno no se guarda en el historial.
- El catálogo de universidades es de demostración → importar la lista real del jugador o conectar una fuente de datos.
- Evaluación automática de calidad del RAG (p. ej. conjunto de preguntas con respuesta esperada y métricas de *faithfulness*).
- Autenticación real de usuarios (ahora el usuario se identifica por un nombre).
