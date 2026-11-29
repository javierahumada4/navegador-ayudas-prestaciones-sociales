# Fase 3 — Conocimiento: preguntas sobre la normativa del IMV

El motor de la fase 1 calcula cuánto le corresponde a un hogar, pero no responde preguntas
como «¿cuánto tienen para contestarme?» o «¿puedo trabajar y seguir cobrando?». Para eso hay
que leer la normativa. Este RAG recupera los fragmentos relevantes de la ley y de la
Seguridad Social y responde citándolos.

Endpoint: `POST /rag`. Resultados completos en [`results/fase3/`](../results/fase3/).

```
pregunta → recuperación (BM25 + denso) → prompt con los fragmentos y sus ids
         → Qwen3-1.7B → comprobación de citas → respuesta con [ids] o «No lo sé»
```

## Corpus

Son 7 documentos con unos 606.000 caracteres, en [`corpus/`](corpus/). Sus licencias y la
procedencia de cada uno están en [`corpus/README.md`](corpus/README.md).

| Documento | Para qué está |
|---|---|
| Ley 19/2021 del IMV, texto consolidado | Norma principal, incluido el CAPI |
| RD 789/2022 | Compatibilidad del IMV con el trabajo (incentivo al empleo) |
| RD 635/2022 y RD 64/2022 | Consejo consultivo y Comisión de seguimiento |
| Orden ISM/1375/2021 | Registro de Mediadores Sociales |
| Página del IMV de la Seguridad Social | Requisitos y cuantías de 2026 |
| RDL 20/2020, **derogado** | Distractor a propósito: repite casi toda la ley, pero nunca cuenta como respuesta válida |

**Descarga reproducible.** [`fetch_corpus.py`](fetch_corpus.py) baja de la API de datos
abiertos del BOE la versión vigente de cada artículo. Escribe las tablas fila a fila y pega
los títulos de capítulo al artículo siguiente, para que ningún fragmento pierda su contexto.

**Registro.** `MANIFEST.json` guarda la fecha, el SHA-256 y la licencia de cada documento.

**El corpus está guardado en Git a propósito.** El BOE consolidado cambia con el tiempo, y con
él los ids de los fragmentos. Para reproducir los resultados hay que usar el corpus del
repositorio, sin volver a descargarlo.

## Troceado

[`chunking.py`](chunking.py) implementa dos estrategias:

- **Recursiva:** corta por párrafos, luego por frases, hasta un tamaño máximo y con
  solapamiento. Se escribe `recursive:<tamaño>:<solapamiento>`.
- **Semántica:** calcula el embedding de cada frase y corta donde la distancia coseno entre dos
  frases seguidas supera un umbral, o donde el fragmento superaría un tamaño máximo. Se escribe
  `semantic:<umbral>:<máximo>`.

**El umbral del troceado semántico.** El 0,25 que proponía la plantilla no sirve con este
corpus. Con Qwen3-Embedding, las distancias entre frases seguidas de estos textos legales
tienen una mediana de 0,57, así que con 0,25 casi cada frase quedaba sola. Para obtener
fragmentos de tamaño parecido a los del recursivo hay que subir el umbral a 0,65.

## Recuperación

[`retriever.py`](retriever.py) implementa tres recuperadores con la misma interfaz:

- **BM25:** palabras clave (`rank_bm25`).
- **Denso:** [Qwen3-Embedding-0.6B](embed.py) con una instrucción en la consulta: «Dada una
  pregunta sobre el ingreso mínimo vital, recupera el artículo de la norma que la responde».
  La elegimos con una ablación (ver los resultados). Los fragmentos se codifican sin
  instrucción. El almacén es una búsqueda exacta en NumPy guardada en
  `rag/index/`, que solo se reconstruye si cambia el corpus o el troceado.
  - Con unos 1.000 vectores, la búsqueda exacta es instantánea, así que un índice aproximado
    como Chroma solo añadiría complejidad.
- **Híbrido:** `λ·BM25 + (1−λ)·denso`. Antes de mezclar, las puntuaciones de cada lista se
  reescalan entre 0 y 1 sobre sus 20 mejores fragmentos.

## Respuesta con citas

[`generate.py`](generate.py) monta el prompt con los fragmentos recuperados, cada uno con su
id (`[ley-19-2021-0137]`), y Qwen3-1.7B responde sin modo de razonamiento y con
decodificación greedy. Después se comprueban las citas automáticamente:

1. **Citas inexistentes:** las citas a fragmentos que no se recuperaron se borran del texto.
2. **Reintento:** si la respuesta no es una abstención y no cita nada válido, se repite una vez
   con un recordatorio.
3. **Sin citas, sin respuesta:** si sigue sin citar nada, la respuesta pasa a ser «No lo sé».
4. **Umbral opcional de «no lo sé»:** si el coseno del mejor fragmento no llega a un mínimo, se
   responde «No lo sé» sin llamar al modelo. Está desactivado por defecto (ver la calibración
   más abajo).

## El conjunto dorado

[`gold/gold.jsonl`](gold/gold.jsonl) tiene 50 preguntas: 26 formales y 24 coloquiales, de
13 categorías.

- **Evidencia en lugar de ids.** Cada pregunta guarda una frase literal del corpus como
  evidencia, no un id de fragmento. [`gold.py`](gold.py) la traduce a fragmentos para cada
  troceado, así que el mismo conjunto sirve para el recursivo y el semántico.
- **Varias respuestas válidas.** 15 preguntas tienen más de una: la ley y la página de la
  Seguridad Social suelen decir lo mismo. Basta con recuperar una (`mode = any`). Las preguntas
  que necesitan dos fragmentos distintos usan `mode = all`.
- **Trampas a propósito:**
  - la ley dice 100 € de CAPI y la Seguridad Social 115 € para 2026 (g17 y g18);
  - la ley da el límite de patrimonio de 2020 y la Seguridad Social el de 2026 (g20);
  - dos órganos tienen normas casi idénticas, con 46 y 24 vocalías (g34 y g35).
- **Preguntas sin respuesta.** [`gold/unanswerable.jsonl`](gold/unanswerable.jsonl) tiene 8.
  Varias son del mismo dominio, como el subsidio por desempleo o las ayudas al alquiler para
  jóvenes.
- **Auditoría.** `python -m rag.gold audit` comprueba que cada evidencia aparece en algún
  fragmento.

**Cómo se hizo.** El conjunto lo redactó un agente de código leyendo el corpus, y lo revisó otro
agente de código. En la revisión:
- se corrigieron cuatro evidencias que no contenían la respuesta;
- se reescribieron como las haría un usuario diez preguntas que copiaban la ley;
- se añadió una pregunta sobre cómo se combinan IMV y CAPI.

El 29 de noviembre de 2026, Javier Ahumada, Javier Escobar y Marcos Garrido revisaron una a
una las 58 preguntas con tres criterios:
1. ¿la haría así un usuario?;
2. ¿la evidencia contiene la respuesta?;
3. ¿tiene una sola respuesta clara?

Validaron 56. En las otras dos, g09 y g11, la evidencia no contenía la respuesta, y se cambió:
- **g09** ahora incluye la consecuencia, que es la exclusión del IMV;
- **g11** ahora incluye la condición de vulnerabilidad sobrevenida durante el año.

El detalle está en `EXPERIMENTS.md`.

## Resultados

Todas las cifras son sobre las 50 preguntas del conjunto validado, con profundidad 20. Las ha
generado [`evaluate.py`](evaluate.py) en la DGX.

**Configuración final:**
- troceado recursivo 800/100;
- consulta con la instrucción jurídica en español;
- híbrido con λ = 0,2;
- sin umbral de «no lo sé»;
- los 5 mejores fragmentos.

### Troceado

Recall@5 / MRR con λ = 0,4:

| Troceado | Fragmentos | Media (car.) | BM25 | Denso | Híbrido |
|---|---:|---:|---|---|---|
| **Recursivo 800/100** | 1096 | 559 | 0,45 / 0,30 | **0,68 / 0,50** | **0,72 / 0,53** |
| Recursivo 1200/150 | 707 | 868 | 0,47 / 0,32 | 0,63 / 0,44 | 0,59 / 0,46 |
| Semántico 0,65 / 1000 | 1344 | 450 | 0,39 / 0,29 | 0,60 / 0,42 | 0,59 / 0,45 |

- **El recursivo 800/100 es el mejor con el denso y el híbrido.** Con validación cruzada, su MRR
  también es el mejor: 0,530 frente a 0,440 del 1200/150.
- **El semántico no gana a ninguno.** Nuestra hipótesis: el texto legal ya viene estructurado
  en artículos y apartados, y el recursivo, que corta por párrafos, aprovecha esa estructura
  sin coste. Agrupar por cercanía semántica mezcla apartados vecinos que hablan de cosas
  distintas.

### Instrucción de la consulta

Recuperador denso con el recursivo 800/100. Los fragmentos se codifican siempre igual; solo
cambia el texto que precede a la pregunta.

| Instrucción | R@1 | R@5 | MRR |
|---|---:|---:|---:|
| Ninguna | 0,36 | **0,74** | **0,519** |
| **Jurídica en español** («Dada una pregunta sobre el ingreso mínimo vital, recupera el artículo de la norma que la responde») | **0,38** | 0,68 | 0,500 |
| Genérica de búsqueda web, en inglés | 0,33 | 0,68 | 0,490 |
| «Given a user question, retrieve the passages…», la que usábamos antes | 0,29 | 0,70 | 0,462 |
| Jurídica en inglés | 0,26 | 0,66 | 0,439 |

- **Las dos instrucciones en inglés que hablan de la tarea son las peores.** La misma
  instrucción jurídica, escrita en el idioma del corpus, sube el MRR de 0,439 a 0,500.
- **Sin instrucción y con la jurídica en español quedan a una pregunta de distancia.** Elegimos
  la jurídica en español porque mantiene la consulta *instruction-aware*, que es como está
  pensado Qwen3-Embedding, y es la mejor en R@1.
- **La elección está inflada.** La instrucción se eligió con las mismas 50 preguntas con que se
  evalúa, sin validación cruzada.

### λ del híbrido

Recursivo 800/100 e instrucción en español. λ es el peso de BM25: λ = 0 es solo denso y λ = 1
es solo BM25.

| λ | R@1 | R@3 | R@5 | R@10 | MRR |
|---|---:|---:|---:|---:|---:|
| 0,0 | 0,39 | 0,62 | 0,68 | 0,76 | 0,510 |
| 0,1 | 0,37 | 0,64 | 0,68 | 0,76 | 0,511 |
| **0,2** | **0,43** | 0,64 | 0,70 | 0,78 | **0,557** |
| 0,3 | 0,41 | 0,64 | 0,68 | 0,78 | 0,535 |
| 0,4 | 0,39 | 0,64 | 0,72 | 0,78 | 0,531 |
| 0,5 | 0,35 | 0,64 | 0,70 | 0,78 | 0,506 |
| 0,7 | 0,24 | 0,41 | 0,55 | 0,72 | 0,384 |
| 1,0 | 0,20 | 0,31 | 0,45 | 0,52 | 0,298 |

- **Elegimos λ = 0,2, el mejor MRR.**
- **Cuánto se infla al elegir con las mismas preguntas:** con validación cruzada de 5
  particiones (λ elegido en 4 y medido en la quinta), el MRR es 0,530.
- **Un poco de BM25 ayuda, mucho estropea.** Entre 0,2 y 0,4 el híbrido mejora al denso sobre
  todo en el primer puesto. Nuestra hipótesis: BM25 desempata a favor del fragmento que repite
  los términos de la pregunta. A partir de 0,5 empeora claramente.

### Tokenizador de BM25

| Tokenizador | R@5 | MRR |
|---|---:|---:|
| **Minúsculas y `\w+`** | **0,45** | **0,299** |
| Sin acentos y sin palabras vacías | 0,40 | 0,286 |

**Quitar acentos y palabras vacías empeora,** así que mantenemos el tokenizador simple. Nuestra
hipótesis: en textos legales, palabras de la lista de vacías como «no», «sin» o «desde» cambian
el sentido, y sin ellas BM25 confunde una regla con su excepción.

### Preguntas formales frente a coloquiales

Recall@5 con la configuración final:

| Estilo | Preguntas | BM25 | Denso | Híbrido |
|---|---:|---:|---:|---:|
| Formal | 26 | 0,62 | 0,69 | 0,73 |
| Coloquial | 24 | **0,29** | 0,67 | 0,67 |

**BM25 solo funciona cuando la pregunta usa las palabras de la ley.** Lo confirma la revisión
del conjunto dorado: al reescribir diez preguntas como las haría un usuario, BM25 bajó de 0,51 a
0,43 de Recall@5, mientras que el denso apenas cambió (de 0,68 a 0,70).

### Umbral de «no lo sé»

La idea es comparar el coseno del mejor fragmento con un mínimo. Con la configuración final:

| | Mínimo | Percentil 10 | Mediana | Máximo |
|---|---:|---:|---:|---:|
| 50 preguntas con respuesta | 0,562 | 0,624 | 0,736 | |
| 8 preguntas sin respuesta | | | 0,699 | 0,732 |

**El coseno no separa los dos grupos,** porque las preguntas sin respuesta son del mismo dominio
y se parecen al corpus tanto como las que sí la tienen. El primer umbral que rechaza alguna
(0,58) rechaza 1 de 8 y pierde 1 de 50. **Lo dejamos desactivado:** la abstención la deciden el
modelo y la comprobación de citas.

### Respuestas

Configuración final, frente a la que usábamos antes de las ablaciones (instrucción en inglés y
λ = 0,1), con el mismo conjunto validado:

| Métrica | Final | Antes |
|---|---:|---:|
| El fragmento relevante está entre los recuperados | 0,70 | 0,70 |
| Responde, en lugar de abstenerse (50 con respuesta) | **0,82** | 0,78 |
| Cita un fragmento relevante | **0,56** | 0,48 |
| Cifras de la respuesta que aparecen en lo citado | **0,91** | 0,89 |
| Se abstiene en las 8 sin respuesta | 0,75 | **0,875** |
| Citas inventadas eliminadas | 0 | 1 |
| Reintentos / abstenciones forzadas | 2 / 0 | 3 / 1 |

- **La configuración final cita bien más a menudo:** de 24 respuestas a 28. Responde más,
  inventa menos citas y necesita menos reintentos.
- **A cambio, se abstiene una vez menos** con las preguntas que no tienen respuesta: falla 2
  de 8 en lugar de 1.

Comprobación automática de las citas: **ninguna cita de la respuesta final apunta a un
fragmento que no exista.** Las inventadas se eliminan antes de responder.

## Dónde falla

**Lo que más pesa es la recuperación.** De las 9 abstenciones en preguntas con respuesta, 7 son
correctas: el fragmento relevante no estaba entre los recuperados, así que abstenerse era lo
honesto. Las preguntas que el híbrido no encuentra entre los 5 primeros son sobre todo
coloquiales, o de procedimiento: g23 «¿Dónde tengo que pedir el IMV?», g24 «Pedí el IMV hace
meses y no me contestan…», g26, g44 y g46.

**Casos concretos:**

1. **Confunde dos normas casi iguales** (g34 y g35). Las vocalías de la Comisión de seguimiento
   y del Consejo consultivo están en dos reales decretos con texto casi idéntico, y ninguno
   aparece entre los 5 primeros. El sistema se abstiene en vez de inventar.
2. **Lee la tabla equivocada** (g20). Pregunta el límite de patrimonio de una persona sola en
   2026, y la respuesta es una fila copiada de la tabla de activos: «Un adulto solo | 52.819,20
   €». Lo correcto es 26.409,60 €. La métrica de cifras no lo detecta, porque el número sí está
   en el fragmento citado.
3. **Se abstiene teniendo la respuesta** (g02). Recupera el fragmento con la edad mínima de 23
   años, pero ante «Tengo 21 años, ¿puedo pedirlo?» responde «No lo sé». Pasa también en g41.
4. **Responde a preguntas fuera del corpus con fragmentos que no vienen al caso.**
   - Para «¿Qué requisitos exige la Renta Valenciana de Inclusión?» describe los requisitos del
     IMV.
   - Para las ayudas al alquiler de jóvenes copia filas de las tablas del CAPI.

   Son las 2 de las 8 preguntas sin respuesta en las que no se abstiene.
5. **Responde solo con citas** (g05, g16, g22 y g45). La respuesta es una lista de ids de
   fragmento, sin texto. Pasa en 3 o 4 preguntas en todas las configuraciones que hemos medido.
   La comprobación de citas no lo detecta porque las citas existen. Además, en g16 y g45 la cita
   es relevante, así que la métrica cuenta estas respuestas como buenas.

**La métrica de citas relevantes se equivoca en los dos sentidos:**
- **Puede quedarse corta:** una respuesta correcta que cita un fragmento equivalente, pero
  distinto del anotado, cuenta como fallo.
- **Puede pasarse:** cuenta como buena una respuesta que es solo una cita, sin texto (g16 y
  g45), y no ve si el número viene de la fila equivocada de una tabla (g20).

El 0,56 hay que leerlo como una aproximación.

## Cómo ejecutarlo

```bash
uv sync --extra train --extra rag
RUN="uv run --extra train --extra rag"
$RUN python -m rag.gold audit                       # cada evidencia aparece en el corpus
$RUN python -m rag.evaluate chunking --specs recursive:800:100 recursive:1200:150 semantic:0.65:1000
$RUN python -m rag.evaluate instructions            # ablación de la instrucción de la consulta
$RUN python -m rag.evaluate tokenizer               # ablación del tokenizador de BM25
$RUN python -m rag.evaluate lambda                  # barrido de λ con validación cruzada
$RUN python -m rag.evaluate calibrate               # coseno con y sin respuesta
$RUN python -m rag.evaluate failures                # qué preguntas falla cada recuperador
$RUN python -m rag.evaluate generation              # respuestas, citas y abstenciones (GPU)
$RUN pytest tests/test_rag_*.py                     # sin GPU
```

Todos los subcomandos usan por defecto la configuración elegida. Escriben una tabla en pantalla
y un JSON en `reports/`, o en `--reports-dir`.

**Configuración de la API.** `/rag` usa la misma configuración. Se puede cambiar sin tocar
código con `ARCA_RAG_CHUNKING`, `ARCA_RAG_LAMBDA`, `ARCA_RAG_MIN_SCORE` y `ARCA_RAG_MODEL`.

## Ficheros

| Fichero | Qué hace |
|---|---|
| `fetch_corpus.py`, `corpus/` | Descarga y snapshot del corpus, con manifiesto y licencias |
| `ingest.py` | Lee el corpus como documentos con id y fuente |
| `chunking.py` | Troceado recursivo y semántico |
| `embed.py` | Qwen3-Embedding con la instrucción jurídica en español en la consulta |
| `retriever.py` | BM25, denso con almacén NumPy e híbrido |
| `generate.py` | Pipeline detrás de `/rag`: recuperación, prompt, citas y abstención |
| `gold.py`, `gold/` | Conjunto dorado, auditoría y resolución de evidencias a fragmentos |
| `evaluate.py` | Recall@k, MRR, λ, calibración, fallos y evaluación de respuestas |
