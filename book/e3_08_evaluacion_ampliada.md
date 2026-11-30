# Evaluación ampliada y robustez

El capítulo de validación respondió si PADRE-TCN supera a la familia en el panel del IDEAM. Este capítulo amplía la
mirada: cómo le va en tres conjuntos de datos de otra naturaleza (condición 4 de R3), y cómo se comporta frente a los
benchmarks en los estudios del cuadro 5 del enunciado: sensibilidad a los hiperparámetros, estabilidad entre semillas,
perturbaciones, cambio de distribución, calibración e incertidumbre, eficiencia y análisis de errores. Las cifras salen
de `src/adicionales_e3.py` (`resultados/e3/adicionales/analisis.json`) y `src/evaluacion_ampliada.py`
(`resultados/e3/ampliada.json`), y las tablas se generan con `src/tablas_e3.py`.

## Conjuntos de datos adicionales

Los tres conjuntos se eligieron el 21 de noviembre, antes de entrenar ningún modelo en ellos y antes del tag del
protocolo, con su fuente, licencia, versión y huella SHA-256 (`experiments/conjuntos_adicionales.md`). Cada uno difiere
del panel del IDEAM en al menos dos ejes:

| Conjunto | Tarea a 24 h | En qué difiere del panel del IDEAM |
|---|---|---|
| ETTh1 {cite}`zhou2021` | Temperatura del aceite de un transformador | Otro dominio (eléctrico), una sola serie, no estacionaria, sin estructura espacial |
| SDWPF (KDD Cup 2022) | Potencia activa de 134 turbinas (kW) | Otra variable (potencia, acotada por la curva de la turbina), un solo parque muy denso, 245 días |
| NOAA ISD-Lite, Kansas | Velocidad del viento (m/s) | Clima continental y llano, otra red, otro país |

**Protocolo.** El mismo del panel, adaptado a cada conjunto: ventana de 168 h, horizonte de 24 h, partición
cronológica con embargo, escalado con el entrenamiento y 10 semillas. Por cómputo, y declarado antes de entrenar, se
usan 2 orígenes de prueba por conjunto, 10 de las 34 estaciones de Kansas (elegidas al azar con semilla 11) y la
configuración elegida en el E2 para cada modelo, sin reajustar ninguno (tampoco PADRE-TCN).

**Desviaciones declaradas.**
* **Informer y STGCN con 3 semillas** en SDWPF y NOAA, por su costo en Colab (unos 50 y 43 minutos por corrida). El
  de Informer se decidió el 23-nov, antes del tag; el de STGCN, el 26-nov, después del tag y antes de ver sus
  resultados. Sus medias se reportan con el número de corridas que tienen.
* **Chronos y Moirai, en su versión sin entrenar (cero disparos).** Su versión con cabezal necesita calcular los
  embeddings de cada conjunto y no cabía en el presupuesto, así que en estos conjuntos se usan sus pesos oficiales sin
  ajuste (`src/preentrenados.py`, mismas ventanas que los demás modelos). Se corrieron el 29-nov, después del tag y
  después de ver los resultados de los otros modelos, pero con la regla de análisis ya fijada; Moirai en Colab (T4) y
  Chronos en el PC (RTX 4060 Ti, lotes de 32 porque con 256 se quedó sin memoria en la T4). Son deterministas en el
  sentido del protocolo: una corrida por origen (`src/cero_adicionales.py`). Así la familia de 12 rivales queda
  completa en los tres conjuntos.
* **DLinear corregido** para desescalar su salida, como en el artículo original (23-nov, antes del tag).

### Resultados por conjunto

```{include} tablas/e3_adicionales_resumen.md
```

*RMSE medio de los 2 orígenes de prueba, en las unidades de cada conjunto. Los contrastes usan t pareado y Wilcoxon
sobre las corridas pareadas por origen y semilla, con Holm sobre los 12 rivales de cada conjunto; un contraste es
significativo si los dos p ajustados son menores que 0.05.*

```{include} tablas/e3_adicionales_contrastes.md
```

**Lectura.**

* **ETTh1: PADRE-TCN queda 5.º de 13.** Supera con significancia a 5 rivales (la TCN, KAN, STGCN, Informer y gradient
  boosting), por un 17 % a un 39 %; frente al Transformer es 19 % mejor, pero solo una de las dos pruebas rechaza. La razón es que la serie no es estacionaria (su nivel cae de `15.9` en el entrenamiento a `2.3`
  en la prueba) y PADRE-TCN se ancla a los valores recientes de la ventana: su error es igual al de la persistencia
  (`2.063` frente a `2.062`). Los modelos que predicen el valor absoluto arrastran el nivel del entrenamiento. Solo
  Ridge, que trabaja sobre rezagos, lo supera con significancia. Chronos (4.º) y Moirai (6.º) sin entrenar quedan
  a menos de 1.5 % de PADRE-TCN, sin diferencia significativa: también predicen a partir de la ventana reciente.
* **SDWPF: PADRE-TCN queda 11.º de 13.** En potencia de turbinas, GRU, Informer, KAN y Ridge son entre un 7 % y un 14 %
  mejores, con significancia; PADRE-TCN solo supera con significancia a PatchTST y a Chronos sin entrenar (el último). La potencia está acotada por la curva de la turbina, y la corrección aditiva sobre los días
  anteriores es un mal supuesto cuando la turbina está saturada o detenida.
* **NOAA Kansas: PADRE-TCN queda 8.º de 13.** Es el caso más parecido al panel principal (viento horario) y el
  resultado también se parece: todos los modelos quedan a menos de 5 % entre sí, y la TCN, GRU, Ridge y gradient
  boosting son entre un 1 % y un 2.4 % mejores que PADRE-TCN. Chronos y Moirai sin entrenar son los últimos: PADRE-TCN
  los supera por un 15 % y un 8 %, con significancia.

### Prueba entre conjuntos

```{include} tablas/e3_friedman.md
```

*Rangos de los 13 modelos (PADRE-TCN, el Top 10, Ridge y gradient boosting) en los 4 conjuntos: el panel del IDEAM y
los tres adicionales. Chronos y Moirai entran con cabezal en el panel y sin entrenar en los adicionales. No se promedian métricas de escalas distintas: cada conjunto aporta solo
rangos.*

La prueba de Friedman con la corrección de Iman–Davenport no rechaza que todos los modelos tengan el mismo rango medio
(p = `0.44`). Con 4 conjuntos y 13 modelos la potencia es baja, como advierte el enunciado: para que dos modelos fueran
distintos según Nemenyi harían falta `9.12` rangos de diferencia, y la mayor diferencia observada es de `8.25` (Ridge
frente a Chronos). Por eso
la conclusión se apoya también en la consistencia por conjunto: **ningún modelo gana en todos**. Ridge tiene el mejor
rango medio y gana en dos conjuntos, pero queda 3.º en el panel del IDEAM; el Transformer es el mejor en el panel y
6.º o peor en los otros tres.

### Condición 4 de R3

La condición exige que PADRE-TCN sea mejor que todos los rivales en al menos 2 de los 3 conjuntos y que no sea
significativamente peor que ninguno en ninguno. **No se cumple**: no es el mejor en ningún conjunto, y es
significativamente peor que Ridge en ETTh1 y que 4 rivales en SDWPF y en NOAA. **Si se retirara el conjunto más
desfavorable (SDWPF), la conclusión no cambiaría**, porque NOAA y ETTh1 ya la incumplen.

## Sensibilidad a los hiperparámetros

Todos los modelos probaron las mismas 20 configuraciones de (tasa de aprendizaje, decaimiento, lote) en el ajuste
previo, en el origen de validación 2024-10. El rango del RMSE de validación entre esas 20 configuraciones mide cuánto
depende cada modelo de acertar con los hiperparámetros.

```{include} tablas/e3_sensibilidad.md
```

**PADRE-TCN es el modelo menos sensible a los hiperparámetros**: su RMSE varía solo `0.006` m/s entre las 20
configuraciones, menos que la TCN (`0.007`), unas seis veces menos que el Transformer (`0.035`) y muy lejos de
Informer y DLinear, que con la peor configuración casi duplican y casi triplican su error. Todas las configuraciones de PADRE-TCN quedan
a menos de δ de la mejor, así que **conserva su desempeño en toda la región explorada**. Una explicación plausible es
que el ancla 1 (la persistencia) le da un punto de partida razonable desde el inicio del entrenamiento.

## Estabilidad entre semillas

```{figure} figuras/e3_semillas.png
:name: fig-semillas
:width: 100%

RMSE de prueba de cada una de las 10 semillas (media de los 4 orígenes de 2025) para los modelos entrenados de la
familia y PADRE-TCN. Cada punto es una semilla; la caja va del primer al tercer cuartil y la línea es la mediana. La
banda sombreada es ±δ alrededor de la media de PADRE-TCN. Chronos y Moirai se omiten porque su escala (0.90 y 1.04 m/s)
aplastaría el resto.
```

```{include} tablas/e3_estabilidad.md
```

La {numref}`fig-semillas` muestra la conclusión del capítulo de validación de otra forma: los 9 modelos entrenados
caben dentro de la banda de ±δ alrededor de PADRE-TCN. PADRE-TCN es de los modelos más estables entre semillas, con un
coeficiente de variación de `0.14` %; solo DLinear y PatchTST, con muchos menos grados de libertad, varían menos. La
prueba de Friedman entre semillas, con los orígenes como bloques, no rechaza en ningún modelo: ninguna semilla es
sistemáticamente mejor que otra, así que la variación entre semillas es ruido de la optimización y no un efecto de la
inicialización.

## Perturbaciones controladas

Aplicamos a la entrada las mismas tres perturbaciones del E2, con tres severidades cada una, sobre todas las ventanas
de prueba del origen 2025-10-01 y con 3 semillas por modelo.

```{include} tablas/e3_perturbaciones.md
```

*RMSE medio de las 3 semillas y aumento relativo frente a la entrada sin perturbar. Los valores del Transformer y la TCN
son los del E2 (`resultados/e2/f2a/gpu_resultados.json`); los de PADRE-TCN, de `src/interpretabilidad_padre.py`.*

PADRE-TCN se degrada como los benchmarks: ante horas faltantes y quiebres de nivel queda en general entre la TCN y
el Transformer (algo peor que ambos solo con el quiebre más leve). Ante ruido fuerte (σ = 0.5) es el que más se degrada (`+8` %
frente a `+4` y `+5` %): el ruido afecta directamente a los objetivos de las anclas, que el modelo toma tal cual de la
ventana. Un quiebre de nivel de 2 desviaciones triplica el error en los tres modelos; ninguno es robusto a ese tipo de
cambio.

## Cambio de distribución

Hay dos evidencias de cambio de distribución fuera de toda decisión de diseño: los conjuntos adicionales (otro
dominio, otro clima) y los cuatro trimestres de 2025, que el diseño nunca vio.

```{include} tablas/e3_trimestres.md
```

El error de todos los modelos cambia mucho entre trimestres (de `0.81` a `0.61` m/s en PADRE-TCN), porque el régimen
de vientos cambia con la época del año. La diferencia entre PADRE-TCN y el Transformer se mantiene entre
`0.003` y `0.010` m/s en los cuatro (la mayor, en el primer trimestre): no hay un trimestre en el que el modelo se degrade de forma particular. **La
cobertura del intervalo al 90 % se mantiene entre `0.881` y `0.913`** aunque el régimen cambie, porque el intervalo
conformal se calibra con los otros trimestres y se escala con la dispersión de cada ventana. En los conjuntos
adicionales, en cambio, el modelo no se adapta: el supuesto de corregir aditivamente sobre los días anteriores
funciona en el viento, pero no en la potencia saturada de SDWPF.

## Calibración e incertidumbre

Los resultados principales están en el capítulo de validación (H2): con el mismo método de intervalo para todos,
PADRE-TCN tiene el menor *interval score* de Winkler de la familia (`2.991` frente a `3.153` del mejor rival), una regla
de puntuación propia para intervalos {cite}`gneiting2007`, con cobertura `0.898` e intervalos más estrechos. Además:

* **Cobertura por subgrupo.** Por trimestre, entre `0.881` y `0.913` (tabla anterior). Con viento fuerte (≥ 6 m/s), la
  cobertura baja a `0.74`: el intervalo es simétrico alrededor de un pronóstico que subestima esos casos.
* **Calibración del pronóstico puntual.** Mincer–Zarnowitz no rechaza a = 0 y b = 1 en el agregado (p = `0.92`), mejor
  que la TCN (p = `0.17`).
* **Limitación de la predicción conformal.** El método supone intercambiabilidad, que los datos temporales no
  cumplen del todo. Lo mitigamos calibrando con orígenes distintos del evaluado y verificando la cobertura por
  trimestre; la cobertura condicional con viento fuerte muestra que la garantía es marginal, no condicional.
* No calculamos el CRPS de PADRE-TCN: el modelo da un intervalo, no una distribución completa.

**Calibración antes y después de la recalibración** (`src/calibracion_e3.py`, análisis posterior a la confirmación). Para
cada ventana construimos una distribución predictiva de dos maneras. *Antes* de recalibrar, una normal centrada en el
pronóstico con el normalizador del intervalo usado tal cual como desviación (PADRE-TCN: `√(disp² + std24²)`; rivales:
`std24`). *Después*, la recalibración conformal del protocolo, con la distribución empírica de los residuos
normalizados de los otros tres trimestres. Medimos, sobre las 215 286 ventanas de prueba y en promedio de las 10
semillas: el ECE de regresión {cite}`kuleshov2018` (la diferencia media entre la frecuencia observada y la nominal en los
niveles 5 %, 10 %, …, 95 %), la cobertura del intervalo al 90 %, el Brier del evento «viento ≥ 6 m/s» y la pendiente y
el intercepto de calibración de ese evento (regresión logística de la ocurrencia sobre el logit de la probabilidad;
calibración perfecta: intercepto 0 y pendiente 1).

```{include} tablas/e3_calibracion.md
```

* **Antes de recalibrar, ningún modelo está calibrado.** Los rivales cubren de más (`0.925`–`0.928` al 90 %, ECE
  `0.045`–`0.049`) y PADRE-TCN todavía más (`0.972`, ECE `0.084`): su normalizador, que suma la dispersión entre
  anclas, sobrestima la incertidumbre si se usa sin escalar. Chronos y Moirai cubren de menos.
* **La recalibración conformal corrige la calibración marginal de todos:** el ECE baja a `0.001`–`0.006` y la cobertura
  queda en `0.896`–`0.901`. PADRE-TCN queda entre los mejor calibrados (ECE `0.0013`).
* **El evento de viento fuerte sigue mal calibrado en todos.** La pendiente después de recalibrar es `1.09`–`1.15` en los
  modelos entrenados desde cero (`1.10` en PADRE-TCN) y el intercepto, positivo: las probabilidades de viento fuerte
  son algo extremas y bajas a la vez. El Brier casi no cambia con la recalibración (`0.0105` en PADRE-TCN, el menor de
  la familia junto con PatchTST); la recalibración ajusta la escala del intervalo, no la cola. Es coherente con la
  cobertura de `0.74` con viento fuerte y con la subestimación compartida.

## Eficiencia y frontera de Pareto

El costo de cada modelo (parámetros, FLOPs y latencia en la misma CPU) está en la tabla de equidad del capítulo de
validación. Con esos valores y el desempeño, buscamos los modelos **no dominados**: aquellos para los que ningún otro
es a la vez más barato y mejor.

* **Latencia en CPU frente al Winkler:** la frontera la forman **DLinear, KAN y PADRE-TCN**. PADRE-TCN es el único con
  el mejor Winkler, y para mejorarlo no hace falta pagar más que con la TCN o el Transformer: su latencia es de `175` µs
  por ventana con lote 1 024, frente a `189` de la TCN y `770` del Transformer.
* **FLOPs frente al RMSE:** la frontera la forman el Transformer, la TCN, KAN, DLinear y PatchTST. PADRE-TCN queda
  apenas fuera: tiene el costo de la TCN (`33.0` frente a `32.9` MFLOPs) con un RMSE `0.003` m/s mayor.

Chronos y Moirai se excluyen de la frontera porque solo se mide su cabezal; su modelo base congelado cuesta órdenes de
magnitud más.

**Memoria, tiempo de entrenamiento y energía.** La memoria pico de la GPU en inferencia con lote de 1 024 ventanas
(`src/costo_inferencia.py --gpu --e3`, RTX 4060 Ti, pesos aleatorios) es de `233` MB para PADRE-TCN, igual que la
TCN (`233`), frente a `305` del Transformer, `819` de la GRU, `1 894` de la LSTM, `3 611` del Informer y `3 778` de
STGCN; los modelos lineales y los cabezales de los preentrenados están por debajo de `15` MB
(`resultados/e3/costo_cuda.csv`). El tiempo de entrenamiento por corrida está en la tabla maestra (PADRE-TCN: `139`–`200` s
de media por origen, frente a `150`–`233` s de la TCN), y el consumo energético estimado, en el capítulo de
reproducibilidad.

## Análisis de errores

**Por régimen de viento.** El pronóstico medio de las 10 semillas, por rango de la velocidad observada:

```{include} tablas/e3_regimenes.md
```

Los tres modelos neuronales se comportan casi igual en todos los regímenes: sobreestiman levemente el viento flojo
(`+0.19` m/s por debajo de 2 m/s) y subestiman cada vez más el fuerte (`−1.21` m/s por encima de 6 m/s). **Con viento
fuerte, la persistencia tiene menos error que los tres modelos** (`1.629` frente a `1.64`–`1.67` m/s) y mucho menos
sesgo (`−0.78`). Es la limitación del paper guía que el diseño intentó corregir y no corrigió: el error cuadrático
empuja el pronóstico hacia la media, y la combinación convexa de las anclas no lo saca de ahí (Proposición 2).

**Errores compartidos.**

```{include} tablas/e3_errores.md
```

Los residuos de PADRE-TCN están correlacionados en `0.99` con los de la TCN y el Transformer, y el 90 % de sus peores
ventanas son también las peores de esos modelos. Los modelos fallan en los mismos casos: los cambios bruscos de
régimen que ninguna variable de entrada anticipa. Es la misma evidencia del techo de desempeño del E2 vista desde los
errores: con estas entradas, los modelos extraen la misma información y comparten los mismos puntos ciegos. La
persistencia comparte menos (correlación `0.81`), porque falla de otra manera.

## Reducción del tamaño de muestra

Reentrenamos PADRE-TCN (diseño V6, hiperparámetros congelados) y la TCN del E2 (el benchmark del que parte, de tamaño
comparable) en el último origen de prueba (2025-10-01) con el 10 %, el 25 % y el 50 % de las ventanas de ajuste
(submuestra aleatoria fija), semillas 1000–1002; el 100 % sale de las corridas confirmatorias y finales con las mismas
semillas (`src/curva_muestra_e3.py`, `resultados/e3/curva_muestra.csv`; análisis posterior a la confirmación).

```{include} tablas/e3_curva_muestra.md
```

*RMSE de prueba de ese trimestre (media ± DE de 3 semillas); no es comparable con el promedio de los cuatro trimestres
de 2025 de otras tablas.*

**Los dos modelos son robustos a la reducción de la muestra.** Con solo el 10 % de las ventanas (54 271), el RMSE
sube `0.0035` m/s en PADRE-TCN y `0.0043` en la TCN, menos de un cuarto de δ. PADRE-TCN pierde un poco menos con el
10 % y un poco más con el 25 % y el 50 %; las diferencias entre los dos modelos son de milésimas, del orden de la
variación entre semillas. Es coherente con el techo de desempeño: con estas entradas, unas decenas de miles de ventanas
ya bastan para aprender lo que la historia de la estación permite predecir. El tiempo y los FLOPs al variar el tamaño
de la entrada están en el capítulo de diseño.
