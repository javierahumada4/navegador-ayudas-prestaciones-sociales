# EXPERIMENTS.md — cuaderno de experimentos

Una entrada por ejecución o decisión, de la más antigua a la más reciente. El detalle de cada
fase está en [`rlm/README.md`](rlm/README.md) y [`tool_use/README.md`](tool_use/README.md).

---

### 2026-11-10 · Fase 1 · Dataset generado con el motor

**Qué queríamos saber.** Si el generador produce un dataset equilibrado, sin fugas y con
etiquetas que el motor confirma.

**Qué hicimos.** Etapa `generate` de `python -m rlm.pipeline` con los valores por defecto y
semilla 42. Es la ejecución que se publica en `results/rlm_final/`:

- 800 casos de `train` y 200 de `test`, de diez familias con cuotas iguales;
- tres conjuntos fuera de distribución de 50 casos: CAPI sin IMV, dos condiciones en el
  umbral y otra redacción.

`rlm.validate_data` vuelve a calcular cada etiqueta con el motor.

**Qué pasó.** Las cinco particiones pasan la validación
([`dataset_validation.json`](results/rlm_final/reports/dataset_validation.json)):

- 80 casos por familia en `train` y 20 en `test`;
- ningún caso repetido entre conjuntos;
- ninguna respuesta dentro de su pregunta.

El 32 % de los casos de test tienen respuesta `0.00`.

**Qué concluimos.** Contestar siempre `0.00` acertaría un tercio del test. Por eso vigilamos
la tasa de ceros durante GRPO y en la evaluación.

---

### 2026-11-10 · Fase 1 · Destilación con Qwen3-4B

**Qué queríamos saber.** Cuántas trazas correctas consigue el profesor y en qué familias
falla.

**Qué hicimos.** Qwen3-4B en modo thinking, 8 muestras por problema de `train`, 1024 tokens
como máximo. Profesor y alumno reciben la hoja de reglas 2026 delante del enunciado. Se
conservan las trazas cuyo importe acepta `IMVAmountVerifier`. Tardó 4 h 36 min.

**Qué pasó.**

- **Se aceptan 1430 de 6400 trazas (22,3 %),** que cubren 420 problemas.
- **El 63 % de las generaciones llega al máximo de tokens.** 3971 trazas se rechazan por
  `<think>` sin cerrar y solo 868 por importe incorrecto.
- **La aceptación por familia va del 77 % (beneficiario individual) al 0,8 % (fallo por
  residencia, 5 de 640).**
- **El profesor razona en inglés,** aunque el prompt pide español.

([`distillation_validation.json`](results/rlm_final/reports/distillation_validation.json))

**Qué concluimos.**

- **El límite es la longitud, no la exactitud.** Con más tokens el profesor terminaría más
  trazas, pero la ejecución sería varias horas más larga.
- **No filtramos por idioma:** perderíamos trazas correctas.
- **Residencia apenas tendrá ejemplos.** Lo esperamos ver reflejado en la evaluación.

---

### 2026-11-10 · Fase 1 · SFT con LoRA

**Qué queríamos saber.** Si el alumno aprende el formato y a terminar dentro de 1024 tokens.

**Qué hicimos.** LoRA de rango 16 sobre Qwen3-1.7B:

- 2 épocas, tasa de aprendizaje 2e-4, lote efectivo de 8;
- contexto de 8192 tokens, por la hoja de reglas;
- hasta 2 trazas distintas por problema, preferiblemente cortas.

**Qué pasó.**

- **708 trazas sobre 418 problemas.** La cobertura es del 52 %, por debajo del 70 % que exige
  el pipeline en modo estricto. Lo ejecutamos en modo `warn`.
- **La pérdida baja de 0,50 a 0,23** y la exactitud por token sube de 0,85 a 0,92
  ([`sft_curves.png`](results/rlm_final/reports/sft_curves.png)).
- **Tardó 22 minutos.**

**Qué concluimos.** Seguimos con GRPO sobre este adaptador. La baja cobertura queda
registrada como limitación: es consecuencia directa de la tasa de aceptación de la
destilación.

---

### 2026-11-10 · Fase 1 · GRPO desde el adaptador SFT

**Qué queríamos saber.** Si las recompensas verificables mejoran la exactitud sobre SFT.

**Qué hicimos.** `GRPOTrainer` de TRL:

- 300 pasos de un problema cada uno, 4 generaciones;
- temperatura 0,6, tasa de aprendizaje 5e-6;
- `epsilon` 0,2 y `beta` 0;
- recompensas de formato (1,0), exactitud (2,0) y dominio (0,5), y el monitor
  `zero_answer_rate` con peso 0.

Tardó 2 h 48 min.

**Qué pasó** ([`grpo_curves.png`](results/rlm_final/reports/grpo_curves.png)):

| Curva | Evolución |
|---|---|
| Recompensa total | De ~1,1 a ~2,4 de media, muy ruidosa |
| Exactitud | De 0 a ~0,5 |
| Longitud | De ~870 a ~650 tokens |
| Truncadas | Del ~25 % al ~5 % |
| Grupos sin señal | Entre el 20 % y el 60 % |
| Fracción recortada | **0 en todos los pasos** |

**Qué concluimos.**

- **El recorte es 0 por construcción, no por un error.** TRL actualiza una sola vez por lote
  de generaciones (`num_iterations=1`), así que el ratio de políticas vale 1. Sin KL
  (`beta=0`), el algoritmo queda en un gradiente de política con la media del grupo como
  línea base. El recorte y el KL están implementados y probados en `rlm/grpo_step.py`.
- **Muchos grupos no tienen señal.** Con 4 generaciones, a menudo todas aciertan o todas
  fallan, y la ventaja es 0. Más generaciones por grupo darían señal en las familias
  difíciles.
- **La recompensa de dominio se satura hacia el paso 40.** Se solapa con la de formato.

---

### 2026-11-11 · Fase 1 · Evaluación de base, SFT y GRPO

**Qué queríamos saber.** El pass@1 de cada modelo en test y fuera de distribución.

**Qué hicimos.** `rlm.evaluate`: una muestra por problema, temperatura 0,6, 1024 tokens y el
mismo verificador. Base, SFT y GRPO sobre `test` y los tres conjuntos fuera de distribución.

**Qué pasó**
([`eval_test.md`](results/rlm_final/reports/eval_test.md) y `eval_ood*.md`):

| Modelo | Test | Truncadas | CAPI sin IMV | Umbrales | Redacción |
|---|---:|---:|---:|---:|---:|
| Base | 0,065 | 0,89 | 0,00 | 0,00 | 0,08 |
| SFT | 0,375 | 0,32 | 0,46 | 0,22 | 0,56 |
| GRPO | 0,490 | 0,08 | 0,50 | 0,30 | 0,54 |

- **GRPO convierte respuestas truncadas en terminadas:** de 64 a 16 truncadas, de 75 a 98
  aciertos.
- **Por familia,** va de 1,00 (beneficiario individual) a **0,00 en residencia en los tres
  modelos**.
- **GRPO contesta `0.00` el 14,5 % de las veces, frente al 32 % esperado.** Su error más
  frecuente después del importe equivocado es dar importe a quien no tiene derecho (31
  casos).

**Qué concluimos.**

- **No hay reward hacking hacia el cero.** El sesgo es el contrario.
- **Residencia es 0 porque el profesor no dio trazas** y GRPO no puede aprender sin aciertos
  en el grupo.
- **El modelo generaliza a la familia que no vio** (0,50 en CAPI sin IMV).
- **Los cinco fallos que analizamos son de lookup en tablas,** no de aritmética: renta por
  número de miembros, tramos del CAPI. Están en `rlm/README.md`.

---

### 2026-11-18 · Fase 2 · Con y sin herramientas, modelo base y LoRA GRPO

**Qué queríamos saber.** Cuánto aportan las herramientas y qué cerebro usar en `/tools`.

**Qué hicimos.** `tool_use.compare` sobre el banco de 40 casos:

- Qwen3-1.7B sin adaptador y con el LoRA GRPO de la fase 1;
- cada uno con herramientas (hasta 5 turnos) y sin ellas;
- decodificación greedy y la BDNS en vivo.

**Qué pasó**
([`phase2_base.json`](results/fase2/sin_definicion/phase2_base.json),
[`phase2_grpo.json`](results/fase2/sin_definicion/phase2_grpo.json)):

| Configuración | Éxito de principio a fin |
|---|---:|
| Base con herramientas | 0,675 |
| Base sin herramientas | 0,150 |
| GRPO con herramientas | 0,625 |
| GRPO sin herramientas | 0,125 |

- **La selección de herramienta es 0,95 en los dos cerebros.**
- **Con GRPO, los casos de varios pasos caen de 0,83 a 0,50.**

**Qué concluimos.**

- **Las herramientas son imprescindibles:** sin ellas el modelo inventa cuantías.
- **Para `/tools` usamos el modelo base.** El LoRA de la fase 1 arrastra el formato
  `<answer>`, da un solo número y se salta pasos.

---

### 2026-11-19 · Fase 3 · Corpus de la normativa del IMV

**Qué queríamos saber.** Qué documentos hacen falta para responder lo que el motor de la fase 1
no cubre: plazos, obligaciones, compatibilidad con el trabajo y sanciones.

**Qué hicimos.** `rag/fetch_corpus.py` descarga de la API de datos abiertos del BOE la versión
vigente de la Ley 19/2021, de tres reales decretos y de una orden ministerial. Además baja la
página del IMV de la Seguridad Social, con las cuantías de 2026. Como distractor, añadimos el
RDL 20/2020, que está derogado.

**Qué pasó.**
- **Tamaño:** 7 documentos y unos 606.000 caracteres.
- **El BOE consolidado ya incluía reformas de 2026.** Por eso guardamos el corpus en Git, con
  fecha y SHA-256 en `MANIFEST.json`: si se vuelve a descargar, cambian los textos y los ids de
  fragmento.
- **La página de la Seguridad Social traía mucho ruido** (menús, cookies). Nos quedamos solo
  con el contenido principal.

**Qué concluimos.** La ley y la página de la Seguridad Social dicen muchas cosas con palabras
distintas. Eso da fragmentos igual de válidos, que hay que anotar en el conjunto dorado.

---

### 2026-11-20 · Fase 3 · Umbral del troceado semántico

**Qué queríamos saber.** Si el umbral de 0,25 que propone la plantilla sirve para este corpus.

**Qué hicimos.** Medimos la distancia coseno entre frases seguidas con Qwen3-Embedding-0.6B,
sobre unos 3.000 pares de frases.

**Qué pasó.**
- **Los percentiles 5, 25, 50, 75 y 95 de la distancia son 0,22, 0,43, 0,57, 0,69 y 0,80.**
- **Con 0,25 salen 2.800 fragmentos de 215 caracteres de media,** casi una frase cada uno.
- **Con 0,65 salen unos 1.150 fragmentos de unos 530 caracteres,** un tamaño parecido al del
  recursivo 800/100.

**Qué concluimos.** Usamos 0,65 para comparar el troceado semántico con el recursivo en
igualdad de condiciones.

---

### 2026-11-24 · Fase 3 · Primer ajuste de λ y del umbral de «no lo sé»

**Qué queríamos saber.** Qué λ del híbrido y qué umbral de abstención elegir, con el primer
conjunto dorado.

**Qué hicimos.**
- `rag.evaluate lambda` en los troceados recursivos 800/100 y 1200/150, con validación cruzada
  de 5 particiones.
- `rag.evaluate calibrate` en el mejor de los dos.

**Qué pasó.**
- **Ganaron el recursivo 1200/150 y λ = 0,4:** Recall@5 0,70 y MRR 0,51. Con validación
  cruzada, el MRR era 0,47.
- **Umbral elegido: 0,54.**

**Qué concluimos.** Fijamos esos valores, pero solo en un fichero de entorno, no en el código.
Más tarde vimos que el conjunto dorado favorecía a BM25 (entrada del 2026-11-28), así que el
ajuste se repitió.

---

### 2026-11-28 · Fase 2 · Revisión de las métricas

**Qué queríamos saber.** Si los 13 fallos del modelo base eran todos del modelo.

**Qué hicimos.** Revisamos cada fallo a mano.

- **4 eran del evaluador:**
  - dos búsquedas en la BDNS penalizadas por una preposición en `tema`;
  - dos aclaraciones correctas que no usaban ningún verbo de la lista.
- **Un caso del banco (P2-008) tenía en la referencia un dato que la consulta no da.**

Corregimos las tres cosas y escribimos `tool_use.rescore`, que recalcula las métricas sobre
las salidas guardadas sin volver a ejecutar el modelo. Con las métricas anteriores, reproduce
exactamente las cuatro tablas originales.

**Qué pasó**
([`phase2_rescored.json`](results/fase2/sin_definicion/phase2_rescored.json)):

- **Éxito de principio a fin:** el base pasa de 0,675 a 0,775 y el GRPO de 0,625 a 0,700.
- **Sin herramientas no cambia nada.**
- **Una versión intermedia de la lista de verbos aceptaba «proporcionado».** Daba por buena
  una respuesta que no preguntaba nada y se inventaba un «Impuesto sobre el Móvil». La
  restringimos a las formas de petición.

**Qué concluimos.** Quedan 9 fallos y todos son del modelo:

- alucina definiciones cuando no hay herramienta;
- a veces se salta el motor;
- se inventa un umbral en un informe;
- ante un error de validación pide ayuda en lugar de corregirse.

---

### 2026-11-28 · Fase 2 · Definición de IMV y CAPI en el prompt

**Qué queríamos saber.** Cómo evitar que el modelo invente qué significan IMV y CAPI. Lo hace
en los dos casos conceptuales del banco: «Ingreso Mensual de Vida», «Cálculo de Apoyos para
la Vida y la Independencia».

**Qué hicimos.** Añadimos al prompt de sistema de `tool_use/executor.py` una definición de
una línea de cada prestación. Repetimos `tool_use.compare` en la DGX con los dos cerebros,
con las métricas corregidas.

**Qué pasó**
([`phase2_base.json`](results/fase2/phase2_base.json),
[`phase2_grpo.json`](results/fase2/phase2_grpo.json)):

| | Sin definición | Con definición |
|---|---:|---:|
| Base, éxito de principio a fin | 0,775 | 0,750 |
| Base, hechos conceptuales | 0 / 2 | 2 / 2 |
| GRPO, éxito de principio a fin | 0,700 | 0,650 |
| GRPO, hechos conceptuales | 0 / 2 | 2 / 2 |

- **P2-036 y P2-037 pasan en los dos modelos.** El IMV se define bien.
- **En el base mejora además P2-014,** que ahora sí llama al motor.
- **Empeoran P2-009, P2-010, P2-024 y P2-034:**
  - no da el CAPI como 0,00 €;
  - no explica por qué no hay IMV;
  - deja una llamada sin cerrar;
  - intenta guardar el informe antes de buscar en la BDNS.
- **En GRPO mejoran 4 casos y empeoran 6.**
- **Sin herramientas no cambia nada.**

**Qué concluimos.**

- **La definición arregla el error que buscábamos,** que era sistemático.
- **Los casos que empeoran no son errores nuevos.** Repiten tipos de fallo que ya aparecían
  en otros casos: con decodificación greedy, cualquier cambio de prompt redistribuye los
  casos dudosos de un modelo de 1,7B.
- **Mantenemos el cambio y publicamos esta ejecución como la principal.** La anterior queda
  en [`results/fase2/sin_definicion/`](results/fase2/sin_definicion/).
- **Una diferencia de uno o dos casos entre configuraciones no es concluyente** con una sola
  ejecución.

---

### 2026-11-28 · Fase 2 · Prueba de la API: personas repetidas

**Qué queríamos saber.** Si `/reasoning` y `/tools` funcionan a través de la API con el
modelo real, en la DGX.

**Qué hicimos.** Arrancamos la API y lanzamos a mano:

- un caso de la propuesta a `/reasoning`;
- a `/tools`: una búsqueda en la BDNS, una pregunta conceptual y dos cálculos de una persona
  que vive sola, uno de ellos con petición de informe.

**Qué pasó.**

- **`/health` marca las fases 1 y 2 como `ready`.**
- **`/reasoning`** responde con formato válido y veredicto del verificador. Para este caso
  da un importe incorrecto, lo que encaja con su pass@1 de 0,49.
- **La búsqueda y la definición** funcionan.
- **Los dos cálculos fallan igual:** el modelo escribe a la persona dos veces en `persons`, la
  validación rechaza el caso por `duplicate person ids` y el modelo pide al usuario que lo
  corrija. Es el mismo fallo que P2-005 del banco.
- **El orquestador no guardó el informe** porque no había cálculo válido, y lo dijo.

**Qué concluimos.**

- **Es un error sistemático del modelo en el caso más básico del dominio.** Lo corregimos en
  el contrato: si una persona aparece repetida con datos idénticos, `IMVCase` se queda con una
  copia. El mismo id con datos distintos sigue siendo un error.
- **Repetida con el cambio, la llamada original de P2-005 da 383,60 €, el importe correcto.**
- **Repetimos `tool_use.compare` con los dos cerebros.** El único caso que cambia es P2-005:
  el modelo sigue repitiendo a la persona, pero ahora el cálculo se hace y la respuesta da los
  tres importes correctos.
  - **Base:** importes de 0,810 a 0,857 y explicación de 0,714 a 0,762.
  - **GRPO:** importes de 0,619 a 0,667 y explicación de 0,571 a 0,619.
  - **El éxito de principio a fin no cambia** (0,750 y 0,650): la métrica de argumentos
    compara la llamada tal como la escribe el modelo, que sigue llevando la persona repetida.
    Lo dejamos así a propósito: el error es del modelo, y lo que hemos arreglado es el
    resultado que recibe el usuario.

---

### 2026-11-28 · Fase 3 · Revisión del conjunto dorado

**Qué queríamos saber.** Si las 50 preguntas de `rag/gold/gold.jsonl` miden lo que dicen medir.
El conjunto lo redactó un agente de código leyendo el corpus, así que corríamos el riesgo de
que las preguntas copiaran la redacción de la ley (eso favorece a BM25) y de que alguna
evidencia no contuviera de verdad la respuesta.

**Qué hicimos.** Otro agente de código revisó pregunta por pregunta, con cuatro criterios:

1. la evidencia contiene la respuesta completa;
2. la pregunta está redactada como la haría un usuario;
3. la pregunta tiene una sola respuesta;
4. las etiquetas son correctas.

Para detectar las preguntas que calcaban la ley, se midió qué parte de las palabras de cada
pregunta aparece también en su evidencia. Cada evidencia nueva se copió literalmente del
corpus y se comprobó con `python -m rag.gold audit`.

**Qué cambió.**

- **Cuatro evidencias no contenían la respuesta:**
  - g15 no incluía el 22 %;
  - g28 y g36 eran solo la frase que introduce una lista («por las siguientes causas:», «los
    siguientes requisitos:»), sin la lista;
  - g47 preguntaba por renta y patrimonio y solo traía la renta.

  Ahora apuntan al texto que responde. g47 pasa a `mode = all`, con las dos líneas del anexo
  IV. La evidencia nueva de g36 aparece en la orden y en la ley, y las dos son igual de
  válidas.
- **Diez preguntas pasan a lenguaje de usuario:** g01, g02, g04, g23, g24, g26, g28, g44, g45 y
  g46. Por ejemplo, g04 decía «¿Puede una persona formar parte de dos unidades de convivencia a
  la vez?», que es casi la frase de la ley. Ahora dice «Paso temporadas en casa de mis padres y
  en la de mi pareja, ¿puedo estar incluido en las dos solicitudes?».
- **Una pregunta nueva sobre cómo se combinan IMV y CAPI,** que es lo que más preguntará un
  usuario: «nos dicen que por poco no nos toca el IMV, ¿podemos cobrar al menos la ayuda por los
  niños?». Sustituye a g39, que preguntaba la fecha de entrada en vigor de un real decreto.
- **Etiquetas:** g08 pasa a formal y g16, que define la unidad monoparental, pasa a la
  categoría de convivencia.
- **Proporción de preguntas coloquiales:** de 14 de 50 a 24 de 50.

**Qué pasó.** Las 50 preguntas siguen resolviéndose a fragmentos del corpus y los tests del RAG
pasan. Falta volver a medir Recall@k y MRR con el conjunto revisado. Además, como λ y el umbral
de «no lo sé» se eligieron con el conjunto anterior, conviene repetir también ese ajuste.

**Qué concluimos.** Esperamos que las cifras bajen algo, sobre todo las de BM25, porque las
preguntas reescritas ya no comparten vocabulario con la ley. Eso es lo que queríamos: el
conjunto anterior las inflaba. El equipo validó después el conjunto (entrada del 2026-11-29).

---

### 2026-11-28 · Fase 3 · Troceado, λ y umbral con el conjunto revisado

**Qué queríamos saber.** Si con el conjunto dorado revisado cambian el mejor troceado, λ y el
umbral.

**Qué hicimos.** Lanzamos en la DGX estos subcomandos de `rag.evaluate`:
- `chunking` con recursivo 800/100, recursivo 1200/150 y semántico 0,65/1000;
- `lambda` en los dos recursivos;
- `calibrate` en los dos recursivos;
- `failures`.

Resultados en [`results/fase3/`](results/fase3/).

**Qué pasó.**
- **Mejor troceado: recursivo 800/100.** Con el híbrido da Recall@5 0,70 y MRR 0,48; el
  1200/150 da 0,68 y 0,47, y el semántico 0,67 y 0,43. Con validación cruzada, el MRR del
  800/100 es 0,455 y el del 1200/150, 0,438.
- **λ: el mejor MRR es con λ = 0,1 (0,492).** Entre 0 y 0,4 cambia una o dos preguntas, y a
  partir de 0,5 empeora.
- **BM25 cae:** en el recursivo 800/100, solo BM25 pasa de 0,51 a 0,43 de Recall@5, y el denso
  de 0,68 a 0,70. Con preguntas coloquiales, BM25 se queda en 0,25.
- **El umbral no separa las preguntas:** las 8 sin respuesta tienen un coseno mediano de 0,68 y
  las 50 con respuesta, de 0,70.

**Qué concluimos.**
- **Fijamos en `rag/generate.py` el recursivo 800/100, λ = 0,1 y el umbral desactivado.** Ahora
  `rag/evaluate.py` toma esos mismos valores, para que la evaluación y la API no se desalineen.
- **BM25 casi no aporta con preguntas de usuario.** El conjunto anterior lo hacía parecer útil
  porque sus preguntas copiaban el vocabulario de la ley.
- **Un umbral de abstención basado en el coseno no funciona** cuando las preguntas sin
  respuesta son del mismo dominio que el corpus.

---

### 2026-11-28 · Fase 3 · Respuestas con citas

**Qué queríamos saber.** Cuántas respuestas citan un fragmento relevante, y si el sistema se
abstiene cuando debe.

**Qué hicimos.** `rag.evaluate generation` con la configuración elegida, comparada con la
anterior (1200/150, λ = 0,4 y umbral 0,54). Qwen3-1.7B, decodificación greedy, los 5 mejores
fragmentos.

**Qué pasó.**
- **Responde en el 78 % de las preguntas con respuesta,** frente al 74 % de la configuración
  anterior.
- **Cita un fragmento relevante en el 48 %,** frente al 46 %.
- **El 89 % de las cifras de las respuestas aparece en lo citado.**
- **Se abstiene en 7 de las 8 preguntas sin respuesta.** La que falla es la de las ayudas al
  alquiler para jóvenes: responde citando los requisitos del CAPI.
- **De las 11 abstenciones en preguntas con respuesta, 7 están justificadas:** el fragmento
  relevante no se había recuperado.
- **Errores típicos:**
  - leer otra fila de una tabla (g20: 52.819,20 € en lugar de 26.409,60 €);
  - mezclar el límite de patrimonio con el de activos (g21);
  - abstenerse teniendo el fragmento (g02).

**Qué concluimos.**
- **El cuello de botella es la recuperación,** sobre todo con preguntas coloquiales y de
  procedimiento, más que la generación.
- **La métrica de citas relevantes es un mínimo.** En g05 y g45 la respuesta es correcta y cita
  un fragmento que dice lo mismo con otras palabras, pero no es el anotado.
- **Quedan pendientes las ablaciones** de la instrucción de la consulta y del tokenizador de
  BM25. Se hicieron el 2026-11-29.

---

### 2026-11-29 · Fase 3 · Validación del conjunto dorado por el equipo

**Qué queríamos saber.** Si las preguntas y sus evidencias aguantan la lectura de una persona.
Hasta ahora solo las habían escrito y revisado agentes de código.

**Qué hicimos.** Javier Ahumada, Javier Escobar y Marcos Garrido revisaron una a una las 50
preguntas con respuesta y las 8 sin respuesta, con una hoja de revisión. En cada una
comprobaron tres cosas:
1. que un usuario la haría así;
2. que la evidencia contiene la respuesta;
3. que tiene una sola respuesta clara.

**Qué pasó.** Validaron 56 de 58 y no quitaron ninguna. En g09 y g11, la evidencia no
contenía la respuesta:
- **g09** preguntaba qué pasa si un miembro administra una sociedad, pero la evidencia solo
  describía la condición. Ahora incluye la consecuencia, «quedarán excluidos del acceso al
  ingreso mínimo vital», tanto en la ley como en la página de la Seguridad Social.
- **g11** preguntaba si se puede pedir el IMV cuando el año anterior se ganaba demasiado, pero
  la evidencia solo daba el plazo de solicitud. Ahora incluye la condición: «Cuando no se reúna
  el requisito de vulnerabilidad económica en el ejercicio anterior».

`rag.gold audit` sigue resolviendo las 50 preguntas a fragmentos.

**Qué concluimos.** El conjunto queda validado por el equipo. Como cambian dos evidencias, hay
que repetir en la DGX las medidas de recuperación (troceado, λ y fallos). Aprovechamos esa
ejecución para lanzar las ablaciones de la instrucción de la consulta y del tokenizador de
BM25.

---

### 2026-11-29 · Fase 3 · Ablaciones de instrucción y tokenizador, y configuración final

**Qué queríamos saber.** Si la instrucción de la consulta y la tokenización de BM25 que traíamos
por defecto eran las adecuadas.

**Qué hicimos.** Repetimos todas las medidas con el conjunto validado y lanzamos dos
ablaciones:
- `rag.evaluate instructions`: recuperador denso con cinco instrucciones de consulta, sin
  tocar los fragmentos;
- `rag.evaluate tokenizer`: BM25 con dos tokenizaciones.

**Qué pasó.**
- **Instrucción** (MRR del denso):
  - sin instrucción, 0,519;
  - jurídica en español, 0,500, la mejor en R@1 (0,38);
  - genérica, 0,490;
  - la que usábamos, en inglés, 0,462;
  - jurídica en inglés, 0,439.
- **Tokenizador:** quitar acentos y palabras vacías empeora BM25 (Recall@5 de 0,45 a 0,40).
- **λ con la instrucción en español:** el mejor pasa a ser 0,2, con MRR 0,557 (0,530 con
  validación cruzada) frente al 0,494 de antes.
- **Respuestas, comparadas con la configuración anterior:**

  | Métrica | Antes | Ahora |
  |---|---:|---:|
  | Responde | 78 % | 82 % |
  | Cita un fragmento relevante | 48 % | 56 % |
  | Cifras respaldadas por lo citado | 89 % | 91 % |
  | Se abstiene sin respuesta | 7 de 8 | 6 de 8 |

**Qué concluimos.**
- **Configuración final:**
  - instrucción jurídica en español;
  - λ = 0,2;
  - troceado recursivo 800/100;
  - tokenizador simple de BM25;
  - umbral de «no lo sé» desactivado.
- **Sobre la instrucción:** la jurídica en español queda a una pregunta de no usar instrucción.
  La preferimos porque mantiene la consulta *instruction-aware*. Las instrucciones en inglés
  son las peores con un corpus en español. Las dos elecciones, instrucción y λ, se hicieron con
  las mismas 50 preguntas con que se evalúa: las cifras son optimistas.
- **Un fallo nuevo de la generación:** en 3 o 4 preguntas, en todas las configuraciones, la
  respuesta es solo una lista de citas, sin texto. La comprobación de citas no lo detecta. Una
  salvaguarda que lo trate como una respuesta vacía sería el siguiente paso.

---

### 2026-11-29 · Fase 4 · Banco del agente con los tres cerebros

**Qué queríamos saber.** Qué cerebro resuelve mejor tareas que encadenan herramientas y a qué
coste. En particular, si ayuda haber entrenado el modelo en la fase 1.

**Qué hicimos.** `agent.evaluate` con el agente JSON sobre las 20 tareas encadenadas y las 3
imposibles: decodificación greedy, como máximo 8 pasos y la BDNS en vivo. Los tres cerebros
usan los pesos de Qwen3-1.7B:
- `base`, sin razonamiento;
- `rlm`, con el LoRA GRPO de la fase 1;
- `thinking`, con el razonamiento nativo.

Antes de medir, quitamos `consultar_boe`: el texto de la ley ya lo cubre la base de
conocimiento. Las 4 tareas que la usaban se reescribieron para combinar la base de conocimiento
con el motor o con la BDNS.

**Qué pasó.**

| Cerebro | Respuesta correcta | Correcta y cadena completa | Imposibles | Pasos | Tokens | s/tarea |
|---|---:|---:|---:|---:|---:|---:|
| base | 0,45 | 0,20 | 1 de 3 | 3,2 | 15.345 | 15 |
| rlm | 0,40 | 0,25 | 3 de 3 | 2,7 | 12.591 | 12 |
| thinking | 0,55 | 0,10 | 2 de 3 | 2,7 | 14.543 | 31 |

- **La comprobación automática se dejaba engañar.** Al revisar las trazas vimos respuestas que
  la pasaban sin haber hecho la cadena: convocatorias inventadas, una cifra de la ley
  recordada, un informe que se decía guardado y no existía. Por eso añadimos la medida
  «correcta y cadena completa», que exige además haber llamado a todas las herramientas de la
  tarea. Se recalcula con las respuestas ya guardadas.

**Qué concluimos.**
- **thinking acierta más respuestas, pero responde de memoria:** es el que menos cadenas
  completa.
- **El LoRA de la fase 1 empata con el base en la tarea principal** (5 frente a 4 de 20), pero
  es el único que resuelve las 3 imposibles y el más barato.
- **Al LoRA le cuesta el formato:** en 9 de 23 tareas responde en texto plano sin
  `final_answer`, y alguna vez escribe dentro de la respuesta acciones que nunca ejecutó. Es
  lo esperable en un modelo entrenado para cerrar con `<answer>` sin herramientas.

---

### 2026-11-29 · Fase 4 · Memoria multi-turno

**Qué queríamos saber.** Por qué en una prueba anterior a través de la API ninguna de las dos
conversaciones recordaba el turno anterior.

**Qué hicimos.**
- **Leímos las trazas de esa prueba.** En una conversación, el segundo turno volvió a calcular
  y chocó con el fallo de las personas repetidas, ya corregido en `calcular_imv`. En la otra,
  el modelo tenía el dato y no lo usó.
- **Cambiamos cómo llegan los turnos anteriores:** antes iban como texto dentro del prompt de
  sistema y ahora llegan como mensajes reales de usuario y asistente. Además, el prompt pide
  reutilizar una respuesta anterior en lugar de recalcularla.
- **Creamos 5 conversaciones de dos turnos** (`agent/bench/conversations.jsonl`), en las que el
  segundo turno no se puede responder sin el primero.

**Qué pasó.**
- **Recuerdan el primer turno:** base 3 de 5, rlm 4 de 5 y thinking 3 de 5.
- **El base vuelve a llamar a herramientas en el segundo turno en las 5 conversaciones;** rlm y
  thinking, solo en 2.
- **Tuvimos que endurecer una comprobación.** En C05, el LoRA decía que hacían falta 12 meses
  de convivencia y pasaba porque solo se buscaba un «no». Ahora exige también los seis meses.

**Qué concluimos.** La memoria entre turnos funciona. Lo que falla es el razonamiento sobre el
dato recordado, por ejemplo calcular cuántos años faltan para los 23.

---

### 2026-11-29 · Fase 4 · Agente de código frente a agente JSON

**Qué queríamos saber.** Si se cumple lo que dice el artículo de CodeAct: que escribir las
acciones en Python necesita menos pasos y se recupera mejor de los errores.

**Qué hicimos.** Ejecutamos el banco con el `CodeAgent` de smolagents: el mismo cerebro base,
las mismas herramientas y los mismos timeouts.
- **Primera ejecución:** usaba el prompt de smolagents, en inglés y sin las reglas del dominio.
- **Segunda ejecución:** le dimos las mismas reglas que al agente JSON, adaptadas a Python.

**Qué pasó.**

| | Primera ejecución | Con las reglas del dominio |
|---|---:|---:|
| Respuestas correctas | 0,10 | 0,15 |
| Correctas y con la cadena completa | 0,00 | 0,10 |
| Pasos | 4,0 | 4,9 |
| Tokens | 24.119 | 36.949 |

En las dos ejecuciones los fallos son los mismos:
- responde en inglés;
- calcula los importes por su cuenta en lugar de llamar al motor;
- copia el JSON de la tarea como código Python, donde `true` no existe.

**Qué concluimos.** Con un modelo de 1,7B no se cumple lo de CodeAct. El agente JSON completa el
doble de cadenas con menos pasos y menos de la mitad de tokens.

---

### 2026-11-29 · Fase 4 · Ablaciones: BDNS rota y presupuesto de memoria

**Qué queríamos saber.**
- Qué hace el agente cuando una herramienta falla siempre.
- Qué pasa si el presupuesto de memoria es mucho menor.

**Qué hicimos.** Con el cerebro base:
- **BDNS rota:** `consultar_ayudas` falla en todas las llamadas, en las 5 tareas que la usan.
- **Memoria reducida:** `ARCA_AGENT_TOKEN_BUDGET` = 1500 en lugar de 6000.

**Qué pasó.**
- **BDNS rota:** 4 de 5 respuestas pasan la comprobación, pero solo 1 de 5 tiene la cadena
  completa.
  - En T09 y T12, el agente dice que no ha podido conectar y responde con lo que sí obtuvo.
  - En T03 y T08 nombra convocatorias sin haber llamado a la BDNS.
- **Memoria de 1500 tokens:**
  - el éxito no cambia (0,45 y 0,20);
  - gasta un 7 % más de tokens, por las llamadas de resumen;
  - repite más llamadas idénticas (3 ejecuciones cortadas por bucle, frente a 1);
  - no resuelve ninguna de las 3 tareas imposibles.

**Qué concluimos.**
- **Ante una herramienta rota, el agente a veces lo reconoce y a veces inventa.** La salvaguarda
  de cifras no detecta títulos de convocatoria inventados.
- **Recortar la memoria no ahorra tokens:** resumir cuesta más de lo que se ahorra.
