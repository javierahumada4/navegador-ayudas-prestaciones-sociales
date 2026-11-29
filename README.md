# Navegador IMV/CAPI — práctica ARCA

Asistente para orientar sobre el **Ingreso Mínimo Vital (IMV)** y el **Complemento de Ayuda
para la Infancia (CAPI)**. A partir de la descripción de un hogar, calcula la cuantía mensual
que le correspondería en 2026, explica qué requisito falla cuando no hay derecho, busca otras
convocatorias públicas en la Base de Datos Nacional de Subvenciones (BDNS) y guarda un informe
para el usuario. También responde preguntas sobre la normativa citando los artículos en los
que se apoya, y un agente combina todo eso para resolver peticiones de varios pasos.

Es la práctica final de Modelos Generativos Profundos (Máster en Inteligencia Artificial,
ICAI, 2026-2027). Está construida sobre la plantilla ARCA. El enunciado está en
[`docs/enunciado.pdf`](docs/enunciado.pdf), y la propuesta de tema aprobada en
[`docs/propuesta.md`](docs/propuesta.md). El informe técnico, con el cuaderno de experimentos
como anexo, está en [`docs/informe.pdf`](docs/informe.pdf).

> Las cuantías son una **simulación orientativa** sobre casos normalizados, no una resolución
> de la Seguridad Social.

## Arquitectura

Cada fase es un endpoint de la API y funciona sola. El agente de la fase 4 las une: usa el
modelo de la fase 1 como cerebro, llama a las herramientas de la fase 2 y consulta la normativa
con el recuperador de la fase 3. Un motor de reglas determinista etiqueta y verifica los datos
de la fase 1, y es también lo que ejecuta `calcular_imv`, así que ninguna cuantía sale del
modelo.

```mermaid
flowchart TD
    API["API FastAPI<br/>/reasoning · /tools · /rag · /agent"]
    AG["Fase 4 · Agente ReAct<br/>bucle con límites, memoria y tres cerebros"]
    F1["Fase 1 · Razonamiento<br/>Qwen3-1.7B + LoRA SFT y GRPO"]
    F2["Fase 2 · Herramientas<br/>calcular_imv · consultar_ayudas · guardar_informe"]
    F3["Fase 3 · Conocimiento<br/>Ley 19/2021 y normativa del IMV<br/>BM25 + denso, respuestas con citas"]
    M["Motor IMV/CAPI 2026<br/>oráculo determinista"]
    BDNS[("BDNS<br/>API pública")]

    API --> AG
    API -.-> F1 & F2 & F3
    AG -- cerebro --> F1
    AG -- herramientas --> F2
    AG -- search_knowledge_base --> F3
    F1 -- etiquetas y verificador --> M
    F2 -- calcular_imv --> M
    F2 -- consultar_ayudas --> BDNS
```

Las flechas discontinuas son los endpoints de cada fase por separado.

## Demo

Una tarea del banco de la fase 4 (T01) pide a `/agent` dos datos de fuentes distintas: uno de
la normativa y otro del motor. Con la API levantada:

```bash
curl -s http://localhost:8000/agent -H 'Content-Type: application/json' -d '{
  "brain": "rlm",
  "task": "Busca en la base de conocimiento la edad mínima para ser titular del IMV y calcula con el motor este caso: {\"application_date\":\"2026-06-01\",\"applicant_id\":\"adult\",\"persons\":[{\"id\":\"adult\",\"date_of_birth\":\"1980-01-01\",\"legal_residence_in_spain\":true,\"effective_residence_in_spain\":true,\"continuous_legal_effective_residence_since\":\"2020-01-01\"}],\"domicile\":{\"co_resident_ids\":[\"adult\"],\"same_domicile_since\":\"2020-01-01\"},\"relationships\":[],\"applicant_history\":{\"independent_from_parents_since\":\"2010-01-01\"},\"economic\":{\"countable_income_annual_eur\":0,\"net_worth_eur\":0,\"non_corporate_assets_eur\":0}}. Dime la edad mínima y el total mensual."
}'
```

Esto es lo que hizo el agente con el cerebro de la fase 1 (LoRA GRPO), resumido de
[`results/fase4/phase4_json.json`](results/fase4/phase4_json.json):

| Paso | Acción | Observación |
|---|---|---|
| 1 | `search_knowledge_base("Edad mínima para ser titular del IMV")` | Fragmento `ss-imv-0007` de la página de la Seguridad Social: los titulares deben tener «una edad mínima de 23 años» |
| 2 | `calcular_imv(case=…)` con el caso de la petición | `status: eligible`, IMV 733,60 €, CAPI 0,00 €, total 733,60 € |
| 3 | `final_answer` | «La edad mínima para ser titular del IMV es 23 años. El total mensual es 733.6 euros. Fragmentos consultados: [ss-imv-0007]» |

La respuesta es correcta, cita su fuente y usa las dos herramientas que pide la tarea; gastó
13.574 tokens. La respuesta completa de la API trae además el pensamiento de cada paso, el
modelo usado y `tokens_used`. Las otras 22 tareas, con sus aciertos y fallos, están en el
mismo fichero.

## Estado

| Fase | Carpeta | Endpoint | Estado |
|---|---|---|---|
| 1. Razonamiento | [`rlm/`](rlm/README.md) | `POST /reasoning` | Hecha: Qwen3-1.7B destilado de Qwen3-4B, SFT + GRPO |
| 2. Herramientas | [`tool_use/`](tool_use/README.md) | `POST /tools` | Hecha: `calcular_imv`, `consultar_ayudas`, `guardar_informe` |
| 3. Conocimiento | [`rag/`](rag/README.md) | `POST /rag` | Hecha: Ley 19/2021 y normativa del IMV, recuperación híbrida y respuestas con citas |
| 4. Agente | [`agent/`](agent/README.md) | `POST /agent` | Hecha: bucle ReAct propio con las herramientas y el RAG, tres cerebros, memoria multi-turno y agente de código como contraste |

## Resultados principales

**Fase 1.** Pass@1 sobre 200 casos de test con un importe exacto en euros, y sobre tres
conjuntos fuera de distribución de 50 casos:

| Modelo | Test | CAPI sin IMV | Umbrales | Redacción |
|---|---:|---:|---:|---:|
| Qwen3-1.7B base | 0,065 | 0,000 | 0,000 | 0,080 |
| + SFT | 0,375 | 0,460 | 0,220 | 0,560 |
| + SFT + GRPO | **0,490** | **0,500** | **0,300** | 0,540 |

**Fase 2.** Banco de 40 casos, éxito de principio a fin: herramienta, argumentos, importes,
fichero y explicación correctos.

| Cerebro | Con herramientas | Sin herramientas |
|---|---:|---:|
| Qwen3-1.7B base | **0,750** | 0,150 |
| Qwen3-1.7B + LoRA GRPO | 0,650 | 0,125 |

**Fase 3.** 50 preguntas sobre la normativa del IMV, validadas por el equipo. Configuración
elegida: troceado recursivo 800/100, instrucción de consulta en español y λ = 0,2.

| Recall@5 | MRR | Responde | Cita un fragmento relevante | Se abstiene sin respuesta |
|---:|---:|---:|---:|---:|
| 0,70 | 0,56 | 0,82 | 0,56 | 6 de 8 |

**Fase 4.** Banco de 20 tareas que encadenan al menos dos herramientas, más 3 imposibles.
Una tarea cuenta como resuelta si la respuesta es correcta y se llamaron todas las herramientas
que pide.

| Agente | Cerebro | Resueltas | Imposibles bien resueltos | Pasos | Tokens | Memoria (5 conversaciones) |
|---|---|---:|---:|---:|---:|---:|
| JSON | base | 0,20 | 1 de 3 | 3,2 | 15.345 | 3 de 5 |
| JSON | LoRA GRPO de la fase 1 | **0,25** | **3 de 3** | 2,7 | 12.591 | **4 de 5** |
| JSON | thinking | 0,10 | 2 de 3 | 2,7 | 14.543 | 3 de 5 |
| Código (smolagents) | base | 0,10 | 0 de 3 | 4,9 | 36.949 | — |

El análisis de cada resultado, con sus fallos, está en el README de cada fase. El registro
fechado de lo que hemos probado está en [`EXPERIMENTS.md`](EXPERIMENTS.md).

## Estructura

```
rlm/                 Fase 1: motor IMV/CAPI, generador, verificador, destilación, SFT, GRPO
  imv_engine.py      Oráculo determinista de la cuantía (Ley 19/2021, cuantías 2026)
  rulesets/          Cuantías y umbrales por año
  pipeline.py        Lanza el pipeline completo, de los datos a la evaluación
tool_use/            Fase 2: herramientas, bucle de cinco pasos, banco y métricas
  domain_tools.py    calcular_imv, consultar_ayudas (BDNS) y guardar_informe
  executor.py        Bucle prompt → generación → parseo → ejecución → observación
  bench/             Banco de 40 casos y bancos por herramienta
rag/                 Fase 3: corpus legal, troceado, BM25/denso/híbrido, respuestas con citas
  corpus/            Snapshot de la Ley 19/2021, reales decretos y página de la Seguridad Social
  gold/              Conjunto dorado de 50 preguntas y 8 sin respuesta
agent/               Fase 4: bucle ReAct, tres cerebros, memoria, agente de código y visor de trazas
  bench/             20 tareas encadenadas, 3 imposibles y 5 conversaciones de memoria
api/                 FastAPI con los cuatro endpoints de la práctica
results/
  rlm_final/         Datos, trazas, informes y curvas de la ejecución final de la fase 1
  fase2/             Salidas completas de la evaluación de la fase 2
  fase3/             Troceado, λ, calibración, fallos y respuestas de la fase 3
  fase4/             Banco por cerebro, agente de código, ablaciones y memoria de la fase 4
tests/               Tests sin GPU de motor, generador, recompensas, paso GRPO, herramientas, RAG y agente
docs/                Enunciado, rúbrica, guías de la plantilla, propuesta e informe técnico
```

## Puesta en marcha

Hace falta Python 3.11 y [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/javierahumada4/navegador-ayudas-prestaciones-sociales.git
cd navegador-ayudas-prestaciones-sociales
cp .env.example .env
uv sync --extra train --extra rag --extra agent          # torch, transformers, TRL, PEFT, RAG y smolagents
uv run --extra train --extra rag --extra agent pytest    # todos los tests; ninguno necesita GPU
make test-logic                                # solo motor, generador, validación y recompensas
```

**Levantar la API:**

```bash
uv run --extra train --extra rag arca-api      # http://localhost:8000/docs
```

Para que `/reasoning` y `/tools` respondan hay que configurar `.env`:

- `ARCA_RLM_ADAPTER` apunta al LoRA de la fase 1. Puede ser una carpeta local o el repositorio
  de Hugging Face `JES0406/imv-sft-lora/grpo_final`.
- `/tools` usa por defecto Qwen3-1.7B sin adaptador, que es el mejor cerebro de herramientas
  según nuestra evaluación (`ARCA_TOOLS_BRAIN=base`).
- `/rag` no necesita configuración: usa el corpus de `rag/corpus/` y crea el índice la
  primera vez que se le llama.

Cómo exponer la API para la corrección está en [`api/README.md`](api/README.md).

**Reproducir los resultados:** necesita una GPU; nosotros usamos una partición de la DGX.

```bash
make rlm-from-zero    # fase 1: datos, destilación, SFT, GRPO, evaluación y curvas (~12 h)
uv run --extra train python -m tool_use.compare --brain base \
    --out reports/phase2_base.json   # fase 2: con y sin herramientas (~10 min)
uv run --extra train --extra rag python -m rag.evaluate generation   # fase 3: respuestas (~10 min)
uv run --extra train --extra rag --extra agent python -m agent.evaluate --brains base rlm thinking   # fase 4 (~30 min)
```

## Equipo

- Javier Escobar Serrano
- Javier Ahumada
- Marcos Garrido
