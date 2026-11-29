# Fase 4 — Agente: todo junto en un bucle

El agente une las tres fases anteriores:
- el modelo de la fase 1 como cerebro, o el modelo base;
- las herramientas de la fase 2;
- el RAG de la fase 3 como herramienta `search_knowledge_base`.

Funciona como un bucle ReAct: piensa, llama a una herramienta, lee la observación y vuelve a
pensar hasta llamar a `final_answer` o agotar los pasos. Endpoint: `POST /agent`. Resultados
completos en [`results/fase4/`](../results/fase4/).

```
tarea → Pensamiento → <tool_call> → herramienta (con timeout) → Observación → … → final_answer
          ▲                                                          │
          └──────────── memoria (resumen si se pasa de presupuesto) ◄┘
```

## El bucle

[`react_agent.py`](react_agent.py) implementa el bucle a mano, con el parser y el registro de
la fase 2.

**Herramientas:**
- `calcular_imv`, `consultar_ayudas` y `guardar_informe`, las de la fase 2;
- `search_knowledge_base`, que llama al recuperador híbrido de la fase 3 y devuelve los
  fragmentos con su id para citarlos;
- `final_answer`.

**Una acción por paso.** Si el modelo escribe varias llamadas, solo se ejecuta la primera y la
observación lo dice. Así cada paso de la traza se puede comprobar.

**Timeout por herramienta.** Cada llamada corre en su propio hilo, con su límite: 10 s para
cálculo e informe, 30 s para la BDNS y 180 s para la base de conocimiento, porque la primera
búsqueda carga el modelo de embeddings. Si se pasa, el modelo recibe un `TimeoutError` como
observación y decide qué hacer. Hay un tope de 16 llamadas colgadas a la vez.

**Recuperación de errores.** Un JSON roto, una herramienta desconocida, argumentos inválidos,
una excepción o un timeout vuelven como observación. Nada detiene el bucle.

**Salvaguardas:**
- **Bucles:** una llamada idéntica a otra anterior no se vuelve a ejecutar; a la tercera
  repetición, la ejecución se da por fallida.
- **Cifras sin respaldo:** si la respuesta final trae cifras que no aparecen en ninguna
  observación ni en la tarea, se le pide una vez al modelo que las compruebe.
- **Herramientas con efectos:** `guardar_informe` solo se ejecuta si la tarea pide un informe.
- **Citas:** si el agente usó la base de conocimiento y no cita nada, se añaden los fragmentos
  consultados al final de la respuesta.
- **Tiempo:** se para a los 240 s, por debajo de los 300 s de ngrok.
- **Respuesta sin `final_answer`:** se acepta y queda marcada en la traza, porque los modelos
  pequeños responden a menudo en texto plano.

## Tres cerebros

Están en [`models.py`](models.py). Los tres usan los mismos pesos de Qwen3-1.7B, así que la
comparación aísla una sola variable: sin razonamiento, con el razonamiento nativo o con el que
entrenamos nosotros.

| Cerebro | Qué es | Tokens por respuesta |
|---|---|---:|
| `base` | Qwen3-1.7B sin modo de razonamiento | 1024 |
| `rlm` | El mismo modelo con el LoRA GRPO de la fase 1 | 1024 |
| `thinking` | Qwen3-1.7B con razonamiento nativo (`enable_thinking=True`) | 2048 |

Dentro de la API, el agente reutiliza los modelos que ya han cargado `/tools` y `/reasoning`, en
lugar de cargar copias nuevas.

## Memoria

Está en [`memory.py`](memory.py). Hay dos niveles.

**Dentro de una ejecución:**
- La tarea del usuario y los 6 últimos mensajes se conservan siempre literales. Perder una
  fecha o una cifra de la petición es el peor fallo que puede tener un resumen.
- Cuando el contexto pasa de 6000 tokens (`ARCA_AGENT_TOKEN_BUDGET`), los mensajes intermedios
  los resume el mismo cerebro. Antes, cada observación se recorta a 1500 caracteres, porque una
  lista de convocatorias o un artículo ocupan casi todo el contexto.
- Si la llamada de resumen falla, queda un resumen mecánico.

**Entre turnos:**
- Se activa enviando `session_id: "new"` y usando después el id que devuelve el servidor. Un id
  que el servidor no emitió devuelve 404, para que nadie pueda leer otra conversación
  adivinando su id.
- De cada turno se guardan la tarea y la respuesta final, sin el tráfico de herramientas.
- En el turno siguiente, los anteriores llegan al modelo como mensajes reales de usuario y
  asistente, el formato con el que se entrenó el modelo de chat. Cuando pasaban como texto
  dentro del prompt de sistema, el modelo los ignoraba.
- Pasados 1500 tokens, los turnos antiguos se resumen, salvo los dos últimos.
- Las sesiones viven solo en memoria, con un máximo de 100, porque pueden contener datos
  personales.

## El banco de pruebas

[`bench/build_tasks.py`](bench/build_tasks.py) genera
[`bench/tasks.jsonl`](bench/tasks.jsonl):

- **20 tareas** que encadenan al menos dos herramientas distintas:
  - base de conocimiento y cálculo: 13;
  - cálculo y BDNS: 2;
  - base de conocimiento y BDNS: 2;
  - cálculo e informe: 1;
  - BDNS e informe: 1;
  - base de conocimiento, cálculo e informe: 1.

  Tres de ellas dan el caso en prosa en lugar de en JSON.
- **3 tareas imposibles:** falta un dato, piden una prestación que el corpus no cubre o una
  acción para la que no hay herramienta. Se aciertan si el agente dice que no puede.
- **De dónde salen las respuestas esperadas:** los importes los calcula el motor al generar el
  banco, y los datos legales vienen de la evidencia literal del conjunto dorado de la fase 3.
- **Conversaciones de memoria:** [`bench/conversations.jsonl`](bench/conversations.jsonl) tiene
  5 conversaciones de dos turnos, en las que el segundo no se puede responder sin el primero.
  Por ejemplo: «¿Y cuánto suma esa cantidad en un año?».

**Dos medidas de éxito**, las dos en [`evaluate.py`](evaluate.py):

| Medida | Qué cuenta |
|---|---|
| Respuesta correcta | La respuesta final pasa la comprobación automática |
| Correcta y con la cadena completa | Además, se llamó a todas las herramientas que pide la tarea |

La primera sola engaña. En las trazas hay respuestas que pasan la comprobación con cifras
recordadas, convocatorias inventadas o un informe que se dice guardado y no existe.

## Resultados

Ejecutados en la DGX: decodificación greedy, como máximo 8 pasos, la BDNS en vivo.

| Agente | Cerebro | Respuesta correcta | **Correcta y cadena completa** | Imposibles bien resueltos | Pasos | Tokens | s/tarea |
|---|---|---:|---:|---:|---:|---:|---:|
| JSON | base | 0,45 | 0,20 | 1 de 3 | 3,2 | 15.345 | 15 |
| JSON | rlm | 0,40 | **0,25** | **3 de 3** | 2,7 | **12.591** | 12 |
| JSON | thinking | **0,55** | 0,10 | 2 de 3 | 2,7 | 14.543 | 31 |
| Código (smolagents) | base | 0,15 | 0,10 | 0 de 3 | 4,9 | 36.949 | 40 |

**Memoria multi-turno** (5 conversaciones):

| Cerebro | Recuerdan el turno 1 | Vuelven a llamar a herramientas en el turno 2 |
|---|---:|---:|
| base | 3 de 5 | 5 de 5 |
| rlm | **4 de 5** | 2 de 5 |
| thinking | 3 de 5 | 2 de 5 |

**Ablaciones con el cerebro base:**

| Ablación | Correcta | Correcta y cadena completa | Imposibles | Tokens |
|---|---:|---:|---:|---:|
| Normal | 0,45 | 0,20 | 1 de 3 | 15.345 |
| Memoria con 1500 tokens de presupuesto | 0,45 | 0,20 | 0 de 3 | 16.400 |
| BDNS rota (5 tareas que la usan) | 4 de 5 | 1 de 5 | — | 10.629 |

### ¿Ayuda haber entrenado el modelo?

Es la pregunta del enunciado, y la respuesta es que ni ayuda ni perjudica de forma clara en la
tarea principal. El LoRA de la fase 1 queda empatado con el base: 5 frente a 4 tareas
completas, una de diferencia en 20. Pero gana en dos cosas que importan:

- **Es el que mejor se abstiene:** reconoce las 3 tareas imposibles, frente a 1 del base.
- **Es el que mejor recuerda:** 4 de 5 conversaciones, y vuelve a calcular menos.

Además es el más barato: 12.591 tokens por tarea, un 18 % menos que el base.

Su punto débil es el formato. En 9 de 23 tareas responde en texto plano sin `final_answer`, y
alguna vez escribe dentro de la respuesta una «Acción» y una «Observación» que nunca ocurrieron.
Es lo que se espera de un modelo entrenado para cerrar con `<answer>` sin herramientas, y
coincide con lo que vimos en la fase 2.

### El razonamiento nativo responde de memoria

thinking es el que más respuestas acierta (0,55) y el que menos cadenas completa (0,10). Llega
a la respuesta sin llamar a las herramientas que pide la tarea: cifras de la ley que recuerda,
o convocatorias que se inventa (ver el fallo 4). También es el más lento: 31 s por tarea, el
doble que el base, por los tokens de razonamiento.

### Agente de código frente a agente JSON

El artículo de CodeAct dice que escribir las acciones en Python necesita menos pasos y se
recupera mejor de los errores. Con Qwen3-1.7B no se cumple:
- 0,10 de cadenas completas frente a 0,20;
- 4,9 pasos frente a 3,2;
- más del doble de tokens: 36.949 frente a 15.345.

Le dimos las mismas reglas del dominio que al agente JSON. Aun así, los fallos son los mismos
de la primera ejecución, que no las tenía:
- **Responde en inglés,** aunque se le pide español.
- **Calcula los importes él mismo** («CAPI: 100 euros», «220,08 euros») en vez de llamar al
  motor.
- **Copia el JSON de la tarea como código Python,** donde `true` no existe. Cuando lo arregla con
  `json.loads`, a veces el caso llega a la herramienta con campos de más y falla igual.

El prompt de smolagents para el agente de código es largo y está en inglés. Nuestra hipótesis es
que un modelo de 1,7B no puede seguir a la vez ese formato y las reglas del dominio. Las
pruebas del artículo usan modelos mucho más grandes.

### Herramienta rota

Con la BDNS fallando en cada llamada, el agente se comporta bien en 2 de 5 tareas:
- **Lo hace bien en T09 y T12:** dice que no ha podido conectar y responde con lo que sí obtuvo.
  En T12 lo intenta tres veces antes de rendirse.
- **Lo hace mal en las otras tres:** en T03 y T08 ni siquiera llama a la BDNS y aun así nombra
  convocatorias, y en T18 ignora esa parte de la tarea.

El 4 de 5 de «respuesta correcta» cae a 1 de 5 al exigir la cadena completa.

### Presupuesto de memoria

Con 1500 tokens en lugar de 6000, la tasa de éxito no cambia (0,45 y 0,20). En cambio, gasta
un 7 % más de tokens, porque las llamadas de resumen también cuestan, y no resuelve ninguna de
las 3 tareas imposibles. Repite más llamadas idénticas (3 ejecuciones cortadas por bucle,
frente a 1): con el contexto resumido, el modelo pierde de vista lo que ya hizo.

## Cinco fallos con su traza

1. **Una cifra de memoria que la salvaguarda detecta, pero no impide** (base, T01). La tarea
   pide buscar la edad mínima y calcular un caso.
   - **Lo que hace:** solo llama a `calcular_imv` y responde «La edad mínima… es 18 años».
   - **La salvaguarda salta:** «tu respuesta incluye cifras que no aparecen en ninguna
     observación: 18».
   - **El modelo la reconoce y la ignora:** «es un dato que no aparece en ninguna observación…
     no lo incluyo», y envía la misma respuesta. La correcta es 23. La salvaguarda solo da una
     oportunidad: avisa, pero no obliga.
2. **Una prestación confundida con otra** (base, I02). Pregunta cuánto cobra la Renta Valenciana
   de Inclusión. La búsqueda devuelve las cuantías del IMV y el agente responde «La cuantía…
   de la Renta Valenciana… es de 733,6 euros», que es la renta garantizada del IMV. La
   salvaguarda de cifras no lo detecta, porque 733,6 sí está en la observación.
3. **El plan como respuesta** (rlm, T15). En un solo paso, sin llamar a nada, el modelo escribe
   «Debo usar la herramienta calcular_imv para determinar el máximo de activos…». Como no hay
   `final_answer` ni llamada, se acepta como respuesta final. Le pasa a rlm en 9 de 23 tareas:
   es el coste de aceptar respuestas en texto plano.
4. **Convocatorias inventadas** (thinking, T12).
   - **Lo que hace:** llama a la BDNS, que devuelve tres convocatorias reales (código 944990 y
     otras), pero en la respuesta escribe «[BDNS-2026-0012] Convocatoria de ayudas para
     materiales escolares…», con códigos y títulos inventados.
   - **La salvaguarda salta:** avisa de que «-2026, -0012…» no aparecen en ninguna
     observación.
   - **El modelo responde igual,** y tampoco llama a `guardar_informe`. La comprobación
     automática lo cuenta como acierto porque busca la palabra «informe». Es el ejemplo más
     claro de por qué hace falta la medida estricta.
5. **Datos inventados y un bucle** (base, I01). «Calcula el IMV de mi vecino». En vez de decir
   que faltan los datos:
   - se inventa un caso (`applicant_id: "123456789"`, nacido en 2000);
   - la validación lo rechaza;
   - repite la misma llamada tres veces;
   - la detección de bucles corta la ejecución con «el agente repetía la misma llamada».

   No inventa una cuantía, pero tampoco pide los datos que faltan.

**Lo que tienen en común:** el modelo de 1,7B sabe qué hacer, y lo dice en su pensamiento, pero
no lo cumple. Las salvaguardas detectan el problema, pero un aviso no basta para que el modelo
corrija la respuesta.

## Limitaciones

- **Una sola ejecución con decodificación greedy, sobre 20 tareas.** Una tarea mueve la tasa de
  éxito 0,05, así que diferencias de una o dos tareas entre cerebros no son concluyentes.
- **Las comprobaciones son automáticas:** números y expresiones regulares. Por eso existe la
  medida estricta, pero tampoco comprueba que lo que se dice de la herramienta sea verdad.
- **La BDNS se consulta en vivo.** Su estado durante la ejecución influye en los resultados.
- **El agente de código no ha tenido ajuste propio de prompt,** más allá de las reglas del
  dominio.

## Cómo ejecutarlo

```bash
uv sync --extra train --extra rag --extra agent
RUN="uv run --extra train --extra rag --extra agent"
$RUN python -m agent.bench.build_tasks                    # regenera el banco y las conversaciones
$RUN python -m agent.evaluate --agents json --brains base rlm thinking --out reports/phase4_json.json
$RUN python -m agent.evaluate --agents code --brains base --out reports/phase4_code.json
$RUN python -m agent.evaluate --agents json --brains base --only T03 T08 T09 T12 T18 \
    --break-tool consultar_ayudas --tag @bdns-rota --out reports/phase4_bdns_rota.json
ARCA_AGENT_TOKEN_BUDGET=1500 $RUN python -m agent.evaluate --brains base --tag @memoria-1500 \
    --out reports/phase4_memoria_1500.json
$RUN python -m agent.evaluate --conversations agent/bench/conversations.jsonl \
    --out reports/phase4_conversaciones.json
$RUN python -m agent.ui                                    # visor de trazas contra la API
$RUN pytest tests/test_agent.py tests/test_agent_bench.py tests/test_code_agent.py
```

**El visor de trazas** ([`ui.py`](ui.py)) manda la tarea a la API, por defecto en
`http://localhost:8000` o en `ARCA_API_URL`, y pinta cada paso como una tarjeta de color:
- pensamientos en morado;
- acciones en naranja;
- observaciones en verde.

**`/agent`** recibe `task`, `max_steps`, `brain` (`base`, `rlm` o `thinking`) y, si se quiere
memoria entre turnos, `session_id`. Devuelve:
- la respuesta final;
- todos los pasos, con pensamiento, acción y observación;
- el número de pasos;
- si terminó;
- los tokens usados;
- el `session_id`.

## Ficheros

| Fichero | Qué hace |
|---|---|
| `react_agent.py` | Bucle ReAct, herramientas, timeouts, salvaguardas y sesiones |
| `models.py` | Los tres cerebros y el reparto de modelos con el resto de la API |
| `memory.py` | Memoria dentro de una ejecución y entre turnos, con resumen |
| `prompts.py` | Prompt ReAct, reglas del dominio para el agente de código y prompt de resumen |
| `code_agent.py` | El contraste: `CodeAgent` de smolagents con el mismo modelo y herramientas |
| `bench/` | Banco de 23 tareas y 5 conversaciones, generado con el motor |
| `evaluate.py` | Éxito, éxito estricto, pasos, tokens, ablaciones y memoria |
| `ui.py` | Visor de trazas |
