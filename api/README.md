# `api/` — La API

Una FastAPI con un endpoint por fase. Los contratos de entrada y salida están en
[`schemas.py`](schemas.py), y [`backends.py`](backends.py) carga cada fase la primera vez que
se llama y la reutiliza en las siguientes.

```bash
uv run --extra train --extra rag arca-api   # http://localhost:8000/docs
docker compose up api
```

> **Sin GPU, pon `ARCA_WARMUP=0` en `.env`.** Al arrancar, la API carga el modelo de cada fase
> en segundo plano. En CPU cada copia de Qwen3-1.7B ocupa unos 7 GB en float32, y las cuatro
> juntas superan la memoria que Docker Desktop da al contenedor. Entonces el contenedor se cae
> y las peticiones fallan con la conexión cerrada. Con `ARCA_WARMUP=0` cada fase carga su
> modelo con su primera petición. Conviene probar las fases de una en una.

| Método y ruta | Fase | Estado | Detrás |
|---|---|---|---|
| `GET /health` | — | Listo | Estado de cada fase, equipo y dominio |
| `POST /reasoning` | 1 | Listo | `rlm.inference.ReasoningModel`: Qwen3-1.7B con el LoRA GRPO final |
| `POST /tools` | 2 | Listo | `tool_use.executor.ToolLoop` con `calcular_imv`, `consultar_ayudas` y `guardar_informe` |
| `POST /rag` | 3 | Listo | `rag.generate.RagPipeline`: recuperación híbrida sobre la normativa del IMV y respuesta con citas |
| `POST /agent` | 4 | Listo | `agent.react_agent.ReActAgent`: bucle ReAct con las herramientas de la fase 2 y la base de conocimiento de la fase 3 |

`/reasoning` recibe `question` y, opcionalmente, `expected_answer` y `max_new_tokens`. Devuelve:

- `thinking` y `answer`, por separado;
- `has_valid_format`;
- el veredicto del verificador IMV, si la petición trae `expected_answer`;
- `tokens_generated`;
- `truncated`, si la generación llegó al máximo de tokens. El máximo por defecto es 1024, el
  mismo presupuesto con el que se entrenó.

`/tools` recibe `query` y `max_turns`. Devuelve la respuesta, cada llamada (nombre,
argumentos, resultado, error y latencia) y el número de turnos.

`/rag` recibe `question`, `top_k` y `retriever` (`hybrid`, que es el valor por defecto, `dense` o `bm25`).
Devuelve la respuesta, los fragmentos recuperados con su fuente y puntuación, y las citas.
Todas las citas apuntan a fragmentos recuperados; si no hay ninguna válida, la respuesta es
«No lo sé».

`/agent` recibe `task`, `max_steps`, `brain` (`base`, `rlm` o `thinking`) y, para conversar en
varios turnos, `session_id`: `"new"` abre una conversación y la respuesta trae el id que hay que
enviar en los turnos siguientes. Devuelve la respuesta final y todos los pasos (pensamiento,
acción y observación). Al arrancar, la API hace una llamada corta a cada fase en segundo plano,
para que la primera petición real no pague la carga de los modelos (`ARCA_WARMUP=0` lo desactiva).

## Configuración

Todo se configura en `.env`. Hay una plantilla en [`.env.example`](../.env.example).

| Variable | Valor | Para qué |
|---|---|---|
| `ARCA_RLM_ADAPTER` | `JES0406/imv-sft-lora/grpo_final` o una carpeta local | LoRA de `/reasoning`. Si está vacía, la fase 1 queda pendiente |
| `ARCA_RLM_VERIFIER` | `imv` (por defecto) | Verificador de `/reasoning` |
| `ARCA_TOOLS_BRAIN` | `base` (por defecto) o `rlm` | Cerebro de `/tools`. `base` es el que mejor resultado da |
| `ARCA_IMV_REPORTS_DIR` | `reports/imv` (por defecto) | Dónde escribe `guardar_informe` |
| `ARCA_TOOLS_TRACE_DIR` | vacía | Si se define, guarda una traza completa de cada petición a `/tools` |
| `ARCA_RAG_CHUNKING`, `ARCA_RAG_LAMBDA`, `ARCA_RAG_MIN_SCORE` | `recursive:800:100`, `0.2`, `0` (por defecto) | Configuración de `/rag`; los valores por defecto son los elegidos en `rag/README.md` |
| `ARCA_AGENT_TOKEN_BUDGET`, `ARCA_AGENT_SESSION_BUDGET` | `6000`, `1500` (por defecto) | Presupuesto de tokens de la memoria de `/agent` dentro de una ejecución y entre turnos |
| `ARCA_WARMUP` | `1` (por defecto) | `0` desactiva la llamada de calentamiento a cada fase al arrancar |
| `ARCA_TEAM`, `ARCA_DOMAIN` | — | Aparecen en `/health` |
| `HF_TOKEN`, `HF_HOME` | — | Descarga de modelos de Hugging Face |

## Exponerla para la corrección

Las dos formas usan [ngrok](https://ngrok.com/) y leen `NGROK_AUTHTOKEN` de `.env`. Con
`NGROK_ARGS=--url=<dominio>.ngrok-free.app` la URL no cambia entre arranques.

- **Con Docker:**

  ```bash
  docker compose up api ngrok
  ```

  La URL pública aparece en http://localhost:4040.
- **En la DGX,** que no tiene Docker ni puertos públicos, pero ngrok solo necesita conexión
  saliente:

  ```bash
  source smoke/dgx_env.sh && bash smoke/serve_ngrok.sh
  ```

Antes de pasar la URL hay que comprobar en `/health` que las cuatro fases aparecen como `ready`.

Los tests de [`tests/test_api.py`](../tests/test_api.py) comprueban que la API arranca sin
modelos y que valida las entradas.
