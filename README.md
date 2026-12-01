# Detección de cambios en escenas mediante profundidad monocular

Aplicación de escritorio en Python que detecta cambios entre dos fotografías RGB de un
mismo espacio interior, tomadas en momentos distintos ("antes" y "después") con una cámara
convencional (webcam o teléfono). No requiere sensores de profundidad dedicados (LiDAR,
RGB-D): la geometría de la escena se infiere con un modelo de visión basado en transformers.

## Descripción técnica

El sistema ejecuta un pipeline de seis etapas:

1. **Captura**: carga de imágenes desde disco o captura desde una cámara RGB conectada, con
   validación de formato, resolución, canales e iluminación.
2. **Estimación de profundidad**: un mapa de profundidad **métrica** (en metros) por imagen
   con [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2), variante
   *Metric Indoor*, ejecutado con PyTorch en GPU (CUDA) o, si no hay GPU, en CPU.
3. **Alineación espacial**: homografía entre ambas vistas (SIFT + razón de Lowe + RANSAC) que
   lleva la imagen y el mapa de profundidad "después" al plano de la imagen "antes", con una
   máscara de la zona que ambas comparten.
4. **Segmentación semántica**: clase de cada píxel con SegFormer (ADE20K), usada para nombrar
   en español los objetos que cambiaron.
5. **Comparación y metrología 3D**: diferencia de profundidad con normalización de escala,
   umbral de 5 cm y verificación por apariencia; retroproyección pinhole con los intrínsecos
   `fx, fy, cx, cy` de la cámara que tomó la foto (calibración, EXIF o estimación; ver
   [Parámetros de la cámara](#parámetros-de-la-cámara)); clasificación en *retirado*,
   *desplazamiento* (con la distancia 3D en centímetros) o *aparición*.
6. **Reporte**: lista estructurada de objetos y la imagen con los cambios resaltados.

Todo el procesamiento es local; ninguna imagen se envía a servicios externos.

### Arquitectura

Arquitectura en capas con paquetes independientes. Solo la capa de orquestación invoca a los
servicios, de modo que cada modelo puede sustituirse sin modificar los demás módulos.

| Paquete | Responsabilidad |
|---|---|
| `config/` | Configuración tipada e inmutable (Pydantic): criterios de imagen, cámara, modelo, perfil calibrado opcional `fx, fy, cx, cy` y estimación de la cámara. |
| `models/` | Estructuras de datos del dominio (`ImageData`, `DepthMap`, `ValidationReport`, `AcquiredImage`, `AlignmentResult`, `SegmentationMask`, `ChangedObject`, `ComparisonReport`), historial de la sesión (`SessionHistory`) y jerarquía de excepciones. Caché local de pesos en `models/weights/`. |
| `services/capture/` | Fuentes de imagen (`ImageSource`, implementada por `FileImageLoader` y `CameraCapture`) y `ImageAcquisitionService`, que entrega imágenes ya validadas; `ExampleCatalog` lee los ejemplos precargados de `data/samples/pares/examples.json`. |
| `services/inference/` | `BaseDepthEstimator` (contrato común), `DepthAnythingV2Estimator`, `DeviceManager` (GPU/CPU), cargador de modelos de Hugging Face y `DepthLatencyBenchmark`. |
| `services/alignment/` | `SpatialAlignmentService`: puntos de interés, emparejamiento, homografía RANSAC y deformación de imagen, profundidad y máscara de solapamiento. |
| `services/segmentation/` | `BaseSegmenter` (contrato común), `SegFormerSegmenter` (GPU/CPU), la fábrica `create_segmenter`, cargador de modelos de Hugging Face y `RegionLabeler`, que nombra en español la región de un cambio. |
| `services/comparison/` | `SpatialComparisonService`: diferencia de profundidad, regiones de cambio, retroproyección 3D y clasificación. |
| `controllers/` | `PipelineController`: orquestación de extremo a extremo (fachada única para la interfaz). |
| `utils/` | `ImageValidator`, estadísticas fotométricas, geometría pinhole, parámetros de cámara por foto (`camera_model`), calibración con tablero (`camera_calibration`), coloreado de mapas de profundidad, dibujo de los cambios y generador de escenas sintéticas. |
| `ui/` | Interfaz gráfica de escritorio (PySide6): ventana principal (`MainWindow`), hilo de análisis (`PipelineWorker`), pantalla de resultado (`ReportWidget`) con exportación, historial de la sesión (`HistoryDialog`), manual de usuario (`ManualDialog`), y paneles y diálogo de selección de imágenes. Solo usa el `PipelineController` y los modelos de dominio. |
| `scripts/` | Utilidades de línea de comandos: medición de latencia de la profundidad y del análisis completo (CPU y GPU), evidencia de los requisitos de rendimiento y portabilidad (`measure_requirements`) y calibración de la cámara. |
| `tests/` | Pruebas unitarias y de integración con `pytest`. |
| `data/samples/` | Fotos de ejemplo y de prueba, organizadas en `pares/` (escenas sintéticas, los pares `ejemplo_*` de los ejemplos precargados, los pares reales de validación y la foto de exterior `no_interior_01.png` para probar el rechazo de exteriores, y fotos reales con poca luz `noluz*`), `series/` (series de desplazamiento conocido: `pos`, `cajas`, `lateral`, `profundidad` y, en una misma escena, `peq`, `med` y `gra` con tres tamaños de caja, repetidas como `graB`, `medB` y `peqB` con la distancia medida con cinta), `orientacion_caja/` (la misma caja de frente y con giro), `escenas/` (escenas estáticas con referencias medidas, como `todas.jpg` y `vacioB.jpg`), `tablero/` (fotos de calibración) y `salidas/` (muestras de salida). Todas las fotos de prueba se versionan; los resultados anotados y las fotos de exterior de origen (`exteriores/`) no, ni las imágenes de ventanales de la web (ver [data/samples/README.md](data/samples/README.md)). |

Patrones aplicados:

- **Estrategia**: `BaseDepthEstimator` define `estimate(image) -> DepthMap`; cualquier modelo
  de profundidad se integra implementando `_predict`, `load` y `unload`. Del mismo modo,
  `BaseSegmenter` define `segment(image) -> SegmentationMask` y un modelo de segmentación se
  integra implementando `_predict`, `_class_names`, `load` y `unload`.
- **Método plantilla**: `estimate` y `segment` validan la entrada, cargan el modelo de forma
  perezosa, miden el tiempo, verifican la resolución de salida y traducen fallos de ejecución
  (p. ej. memoria de GPU insuficiente) a `DepthEstimationError` o `SegmentationError`.
- **Fábrica**: `create_depth_estimator` y `create_segmenter` son el único lugar que nombra la
  clase concreta de cada modelo. `PipelineController` depende solo de `BaseDepthEstimator`,
  `BaseSegmenter` y esas fábricas, así que cambiar un modelo por una versión más reciente no
  obliga a modificar el orquestador.
- **Adaptador**: `DepthAnythingV2Estimator` y `SegFormerSegmenter` adaptan el procesador y el
  modelo de Hugging Face a la interfaz uniforme del estimador y del segmentador.
- **Inyección de dependencias**: el dispositivo de video, el selector de hardware, los
  cargadores de modelos y cada servicio del pipeline son reemplazables, lo que permite probar
  cada módulo sin hardware ni descargas.
- **Fachada**: `PipelineController` expone `analyze_files(antes, después)` y
  `analyze(antes, después)`, y oculta el orden de las etapas y la vida de los modelos.
- **Observador**: ambos métodos aceptan un `progress` opcional que recibe la clave de cada etapa
  de `STAGES` al comenzar; `PipelineWorker` lo reemite como señal de Qt para la barra de progreso.

## Estado actual

**Versión 1.0.0 (2026-11-30): flujo completo, interfaz de escritorio, verificación de escena interior y
evidencia de pruebas y rendimiento.**

| Componente | Estado |
|---|---|
| Estructura modular, configuración, modelos de dominio | Completado |
| Carga desde disco (rutas con caracteres no ASCII, orientación EXIF, archivos dañados o truncados) | Completado |
| Captura desde cámara RGB (verificada con webcam física) | Completado |
| Validación: formato, resolución mínima 640x480, RGB de 8 bits, advertencia de baja iluminación | Completado |
| Diálogo gráfico de selección de imágenes "Antes" / "Después" con vista previa y estado | Completado |
| Estimación de profundidad métrica con Depth Anything V2 (GPU con precisión mixta / CPU) | Completado, verificada en GPU NVIDIA |
| Alineación espacial por homografía (SIFT u ORB, FLANN o fuerza bruta, RANSAC) | Completado |
| Comparación de profundidad, clasificación y metrología 3D (distancia en cm) | Completado |
| Segmentación semántica con SegFormer-B4 (ADE20K) y etiquetas en español | Completado, verificada en GPU NVIDIA |
| Fotos reales, par 1 (1920x1080, caja desplazada sobre una cama) | Verificada: 1 desplazamiento, "caja", 69.1 cm (sin medición a mano) |
| Fotos reales, par 2 (taza desplazada, caja movida 5.6 cm, cubo retirado) | Verificada: los 3 cambios, sin falsos positivos; caja medida en 6.79 cm frente a 5.6 cm medidos a mano (error de +1.19 cm, +21.3 %) |
| `PipelineController` y `ComparisonReport` con imagen anotada | Completado |
| Fotos reales, par 3 (caja girada y movida, taza colocada encima de la caja) | Verificada: 2 desplazamientos separados (caja 52.24 cm, taza 95.88 cm, nombrada "objeto no identificado"; sin medición a mano) |
| Ventana principal: análisis en segundo plano con progreso, reporte por objeto, zoom, fotos originales junto al resultado (RI-003), exportación (PNG + TXT/JSON) y guardado de la imagen | Completado |
| Verificación de escena interior (RF-012) con la segmentación | Completado: juzga las dos fotos originales completas, no la vista alineada. Con el modelo real (`tests/test_indoor_real_integration.py`), la foto de exterior versionada `data/samples/pares/no_interior_01.png` se rechaza con 99.5 % de exterior tanto como "Antes" como "Después", y se aceptan la escena sintética y el par `ejemplo_01` |
| Parámetros de cámara por foto: perfil calibrado, distancia focal EXIF o estimación por campo de visión | Completado |
| Calibración con tablero de ajedrez o de tres tonos (`scripts/calibrate_camera.py`, informe con controles de calidad con `--informe`) | Herramienta completa y verificada con tableros sintéticos. Con las 26 fotos de `data/samples/tablero` la webcam no pasó los controles (error de reproyección de 2.18 px en calibración y 1.98 px en validación, con un máximo de 1 px; sin esquinas del tablero en las esquinas del encuadre): no hay perfil calibrado y se usa la estimación por campo de visión |
| Análisis completo en CPU (RF-010) | Medido ([docs/evidencia/rendimiento.md](docs/evidencia/rendimiento.md)): 7.72-9.15 s por par sintético de 640x480 y 11.68-11.95 s por par real de 1920x1080 (un solo análisis por par) con los modelos cargados, con aviso al usuario; mismos cambios que en GPU |
| Historial de comparaciones de la sesión (RF-014) | Completado: lista de los análisis de la sesión, del más reciente al más antiguo, con el reporte de cada uno (en memoria, máximo 20) |
| Manual de usuario integrado (RIS-001 y RIS-003): pautas para tomar las fotos, requisitos de las imágenes, lectura del resultado y avisos frecuentes | Completado |
| Ejemplos precargados (RIS-002): escenas de prueba y fotos reales sin metadatos, en Archivo > Cargar ejemplo | Completado |
| Mensajes e interfaz sin términos técnicos (RNF-001): avisos, textos de la ventana y nombre de la cámara ("Cámara N") | Completado; lo verifican `tests/test_user_messages.py` y `tests/test_ui_texts.py` |
| Pruebas | Sin integración: 520 pasan y 54 se omiten. Con `RUN_INTEGRATION=1`: 561 pasan y 13 se omiten (AKAZE, requiere `opencv-contrib-python`, y los 6 pares de `lateral` y `profundidad` en dos archivos de prueba, con su motivo en `data/samples/real_pairs.json`) |

### Rendimiento medido

Variante *Small*, imagen 640x480, `python -m scripts.benchmark_depth` (medido el 2026-10-29,
commit `1415b4c`; solo profundidad, no la afecta RF-012):

| Hardware | Precisión | Inferencia estable por imagen | Profundidad por par | Carga del modelo |
|---|---|---|---|---|
| NVIDIA GeForce RTX 3070 (8 GB) | float16 (mixta) | 0.024 s | 0.048 s | 5.6-7.4 s |
| NVIDIA GeForce RTX 3070 (8 GB) | float32 | 0.039 s | 0.078 s | 5.6 s |
| CPU | float32 | 0.86 s | 1.72 s | 5.8 s |

La primera inferencia tras cargar el modelo tarda más (~0.7 s en GPU) por la inicialización de
CUDA. La carga del modelo es el costo dominante, por lo que conviene mantenerlo en memoria
entre análisis. En float16 la diferencia con float32 en CPU tiene una mediana menor al 2 %.

Las cifras del análisis completo salen de la evidencia vigente,
[docs/evidencia/rendimiento.md](docs/evidencia/rendimiento.md) (`python -m scripts.measure_requirements`,
corrida sobre el commit `305f284`), que es la fuente única de estas mediciones. Cada análisis
segmenta la foto "Antes", la vista "Después" alineada y, para la verificación de escena interior,
la foto "Después" original.

Análisis completo de un par con `PipelineController` en la RTX 3070, con los modelos ya
cargados:

| Resolución | Pares | Análisis por par | Profundidad | Alineación | Segmentación | Comparación | Total |
|---|---|---|---|---|---|---|---|
| 640x480 | 3 escenas sintéticas | media de 10 | 0.05 s | 0.06 s | 0.22-0.23 s | 0.01-0.03 s | 0.34-0.38 s |
| 1920x1080 | 3 pares reales | media de 3 | 0.08 s | 0.26-0.29 s | 0.26-0.30 s | 0.16-0.29 s | 0.84-0.90 s |

El primer análisis del proceso, que incluye la carga de ambos modelos, tardó 12.94 s (10.56 s de
carga). PyTorch reservó como máximo 871 MiB en la GPU; según `nvidia-smi`, la memoria usada subió
1551 MiB sobre el reposo.

Análisis completo en CPU frente a GPU (el primer análisis del proceso incluye la carga):

| Par | Hardware | Primer análisis (carga) | Con modelos en memoria | Profundidad | Segmentación |
|---|---|---|---|---|---|
| Sintético 640x480 (desplazamiento) | CPU | 16.59 s (6.84 s) | 8.02 s (media de 3) | 1.92 s | 5.94 s |
| Sintético 640x480 (desplazamiento) | RTX 3070 | 12.94 s (10.56 s) | 0.38 s (media de 10) | 0.05 s | 0.23 s |
| Real 1920x1080 (par 2) | CPU | — | 11.95 s (un solo análisis) | 2.96 s | 7.85 s |
| Real 1920x1080 (par 2) | RTX 3070 | — | 0.86 s (media de 3) | 0.08 s | 0.26 s |

En CPU la segmentación (SegFormer-B4) es la etapa más lenta. Ambos dispositivos detectan los
mismos cambios; las distancias difieren en 0.03-0.24 cm por la precisión mixta de la GPU (56.94 cm
en GPU y 56.91 cm en CPU para la caja desplazada de la escena sintética). La carga de los modelos depende del disco: con
los pesos ya en la caché del sistema bajó a 1.7 s en GPU (medido antes de la verificación de
interior (RF-012), commit `051e3a4`); en la primera ejecución tras encender el equipo puede tardar
varios segundos más.

## Requisitos de las imágenes de entrada

| Criterio | Valor | Efecto si no se cumple |
|---|---|---|
| Formato | `.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`, `.tiff`, `.webp` | Se rechaza |
| Resolución mínima | 640x480 (cualquier orientación) | Se rechaza |
| Color | RGB, 8 bits por canal (RGBA y paleta se convierten a RGB) | Se rechaza |
| Iluminación | Luminancia media >= 40 (escala 0-255) | Se procesa con advertencia |
| Escena interior | Como máximo 25 % de la foto con clases de exterior (cielo, árbol, césped, tierra, montaña, mar, edificio...) según la segmentación | El análisis se detiene antes de la comparación e indica qué foto reemplazar |

La comprobación de escena interior (RF-012) usa la segmentación de SegFormer, así que ocurre
durante el análisis, no al cargar la foto. Se juzgan las dos fotos originales completas, tal como
se tomaron, y no la vista "Después" alineada: una alineación errónea entre fotos sin relación
podría deformar un exterior hasta que pareciera una habitación. Las plantas no cuentan como
exterior, porque las macetas son comunes dentro de una habitación. Se configura con
`segmentation.check_indoor_scene` y `segmentation.max_outdoor_percent`, y no se aplica si la
segmentación está desactivada.

Para obtener resultados confiables, tome ambas fotografías desde la misma posición y con la
misma orientación de cámara, con iluminación similar.

Estos requisitos y las pautas para tomar las fotos también están en el manual de la aplicación
(menú Ayuda > Manual de usuario, F1).

## Instalación

Requiere Python 3.10 o superior (verificado con 3.13).

```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

### Aceleración por GPU (opcional)

En Windows, `pip` instala por defecto la versión de PyTorch solo para CPU. Con una GPU NVIDIA
cuyo controlador soporte CUDA 13.0 o superior (verifíquelo con `nvidia-smi`), instale además:

```bash
pip install -r requirements-cuda.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# Debe imprimir: True NVIDIA GeForce ...
```

Para controladores más antiguos, use el comando que indica el selector de
<https://pytorch.org/get-started/locally/> para su versión de CUDA.

Sin GPU la aplicación funciona igual en CPU y avisa que el proceso puede tardar más.

### Pesos del modelo

La primera ejecución descarga en `models/weights/` los pesos del modelo de profundidad (unos
95 MB para la variante *Small*) y los de SegFormer-B4
(`nvidia/segformer-b4-finetuned-ade-512-512`, unos 490 MB); los tamaños son aproximados, según la
caché local. La aplicación busca siempre primero esos archivos locales, sin conectarse a la red:
si ya están guardados, ninguna ejecución vuelve a acceder a internet. Solo si faltan, y solo con
`local_files_only=False` (el valor por defecto), los descarga una vez. Con
`local_files_only=True` nunca se accede a la red y, si faltan, se informa que los archivos del
modelo deben estar en el equipo. Para poder funcionar sin conexión, mientras carga los modelos la
aplicación desactiva la consulta automática que `transformers` hace en internet sobre la
conversión de pesos antiguos (`.bin`) al formato safetensors (variable
`DISABLE_SAFETENSORS_CONVERSION`; si ya está definida, se respeta su valor).

Los pesos no se incluyen en el repositorio. Revise la licencia de cada checkpoint antes de un uso
comercial:

- Depth Anything V2: en el repositorio de origen, la variante *Small* figura con Apache-2.0 y las
  variantes *Base* y *Large* con CC-BY-NC-4.0. Las fichas de Hugging Face de las variantes métricas
  para interiores (`Depth-Anything-V2-Metric-Indoor-*-hf`) no declaran licencia.
- SegFormer-B4 (`nvidia/segformer-b4-finetuned-ade-512-512`): NVIDIA Source Code License del
  repositorio de origen. Su sección 3.3 limita el uso a investigación o evaluación no comercial, y su
  sección 3.1 exige incluir una copia de la licencia al redistribuir.

## Aplicación de escritorio

```bash
python -m ui                     # con la configuración por defecto
python -m ui settings.json       # con un archivo de configuración
```

La ventana principal guía el análisis en tres pasos:

1. **Elija las dos fotos.** Un panel "Antes" y otro "Después" (detallados abajo). Las
   advertencias de las fotos, como la de baja luz, aparecen en un aviso amarillo.
2. **Analizar diferencias.** El análisis corre en un hilo de fondo (`ui/pipeline_worker.py`),
   así que la ventana no se congela; una barra muestra la etapa en curso. Si falla, la
   ventana vuelve al paso 1 con un aviso rojo y conserva las fotos para reintentar.
3. **Resultado.** A la izquierda, la imagen con los cambios marcados (rueda del ratón para
   acercar o alejar, arrastrar para moverse) y, debajo, las dos fotos originales ("Antes" y
   "Después") en miniatura. A la derecha, un aviso verde si no hubo cambios
   o una tarjeta por objeto (tipo de cambio, categoría, distancia en cm y una explicación),
   las advertencias en amarillo y los tiempos. **Exportar reporte...** guarda la imagen en PNG
   y un resumen en texto (`.txt`) o JSON (`.json`) con el mismo nombre. **Guardar imagen...**
   (también en el menú Archivo, Ctrl+S) guarda solo la imagen con los cambios marcados, en PNG
   y a su resolución original, sin importar el zoom en pantalla.

El menú y la barra de herramientas ofrecen **Nuevo análisis**, **Cargar fotos...** (una foto
llena el siguiente panel vacío; dos fotos se toman como "Antes" y "Después"), **Capturar de
cámara**, **Exportar...**, **Historial...** (Ctrl+H), **Manual de usuario** (F1) y **Acerca
de**. Los modelos se cargan en el primer análisis y se reutilizan en los siguientes; se liberan
al cerrar la ventana.

**Manual de usuario** (menú Ayuda o F1, disponible también durante un análisis) explica cómo
usar la aplicación, cómo tomar las dos fotos para que se puedan comparar (cámara fija, mismo
encuadre, iluminación parecida), los requisitos de las imágenes, cómo leer el resultado y qué
hacer ante cada aviso. Sus cifras se leen de la configuración con la que corre la aplicación.

**Historial...** abre la lista de los análisis de la sesión activa, del más reciente al más
antiguo, y muestra el reporte completo del que se elija, que también se puede exportar desde
ahí. Solo guarda los análisis que terminaron con un resultado, conserva como máximo los 20
últimos y se pierde al cerrar la aplicación, porque reside en memoria. No está disponible
mientras se analiza un par.

### Ejemplos precargados

**Archivo > Cargar ejemplo** carga con un clic un par de fotos "Antes" y "Después" en los paneles,
sin buscar archivos; el análisis se inicia, como siempre, con "Analizar diferencias". Sirve para
demostrar y verificar la aplicación sin fotos propias. Los ejemplos se declaran en
[data/samples/pares/examples.json](data/samples/pares/examples.json) y hoy son:

- **Escenas de prueba** generadas por computadora (640x480): una caja desplazada, una caja
  retirada y la misma habitación con poca luz (muestra el aviso de baja iluminación).
- **Fotos reales** de un espacio interior tomadas por el autor del proyecto (tres pares de
  1920x1080, `ejemplo_01_a.jpg` a `ejemplo_03_b.jpg`), versionadas sin metadatos: se les quitaron
  los datos EXIF, incluida la ubicación GPS que traían los originales.

Para agregar un par, copie las dos fotos en `data/samples/pares/` y agregue una entrada al manifiesto
con `id` (único), `title`, `description`, `before` y `after` (solo el nombre del archivo, `.png`,
`.jpg` o `.jpeg`). Quite antes los metadatos de las fotos, no incluya personas ni datos personales
y no use nombres que empiecen por `real_` (ese prefijo lo reservan las pruebas para los pares de
validación). Las entradas inválidas se omiten sin impedir que la aplicación arranque.

Los análisis necesitan los pesos de los modelos en la caché local (`models/weights/`): si no
están, se descargan una vez en el primer análisis; después la demostración funciona sin conexión.

### Paneles de selección de imágenes

Cada panel permite **Cargar archivo...** o **Capturar** desde la cámara indicada en el selector
"Cámara". Cada imagen se valida al cargarla y muestra su miniatura con un estado:

| Estado | Significado | ¿Permite continuar? |
|---|---|---|
| VÁLIDA | Cumple todos los criterios | Sí |
| ADVERTENCIA LUZ | Imagen poco iluminada; el resultado puede no ser confiable | Sí |
| ERROR RESOLUCIÓN | Menor que 640x480 | No |
| ERROR COLOR | No es RGB de 8 bits (p. ej. escala de grises) | No |
| ERROR FORMATO / ERROR ARCHIVO | Extensión no admitida, archivo dañado o inexistente | No |
| ERROR CÁMARA | La cámara no está disponible o no entregó imagen | No |
| NO ES INTERIOR | El análisis la rechazó porque muestra una escena de exterior (se asigna al analizar, no al cargar) | No, hasta reemplazarla |

VÁLIDA y ADVERTENCIA LUZ solo indican que la foto cumple los requisitos técnicos (formato, color,
resolución e iluminación); el panel lo aclara, y avisa que la comprobación de interior ocurre al
analizar.

"Analizar diferencias" se habilita cuando ambas imágenes son utilizables. Los mismos paneles
forman `ImageSelectionDialog`, un diálogo independiente con el botón "Continuar".

Si una computadora tiene varias cámaras (por ejemplo, una cámara infrarroja o virtual además de
la webcam), la numeración depende del sistema operativo. Pruebe con 0, 1, 2... o fije el valor en
`capture.camera_index` del archivo de configuración.

## Pruebas

```bash
# Pruebas unitarias (rápidas, sin red, GPU ni cámara; la interfaz se prueba sin ventana)
pytest

# Pruebas de integración con el modelo real (usan los pesos guardados; solo descargan si faltan)
RUN_INTEGRATION=1 pytest -m integration -v -s           # bash
$env:RUN_INTEGRATION=1; pytest -m integration -v -s     # PowerShell
```

Las pruebas de integración cargan primero los pesos guardados en `models/weights/` y solo los
descargan si faltan y el ajuste `local_files_only` lo permite. La prueba de escenas interiores con
los modelos reales ([tests/test_indoor_real_integration.py](tests/test_indoor_real_integration.py))
y la de carga sin conexión ([tests/test_model_loading_local_first.py](tests/test_model_loading_local_first.py),
que bloquea la red) corren siempre sin red.

Las pruebas de integración del pipeline ([tests/test_pipeline_integration.py](tests/test_pipeline_integration.py))
ejecutan el análisis completo con los modelos reales sobre los pares de muestra (caja movida,
retirada, sin cambios y con poca luz) y verifican que los tres pasos con PyTorch corren en la GPU.

Las pruebas de integración de hardware ([tests/test_hardware_integration.py](tests/test_hardware_integration.py))
verifican que la inferencia corre en la GPU, miden la latencia, comparan float16 en GPU con
float32 en CPU, capturan desde la webcam y calculan el mapa de profundidad coloreado de la escena
sintética `scene_before.png`.

Ninguna prueba modifica el repositorio: las imágenes que generan van al directorio temporal de
pytest ([tests/sample_outputs.py](tests/sample_outputs.py)). Solo con `UPDATE_SAMPLES=1` se
regeneran las dos muestras versionadas, `data/samples/salidas/comparison_output_sample.png` y
`data/samples/salidas/depth_output_sample.png`. Las pruebas que no encuentran su hardware o sus datos se
omiten:

- **Fotos reales**: los tres pares de validación (`real_before.jpg`/`real_after.jpg`,
  `real_before_2.jpg`/`real_after_2.jpg` y `real_before_3.jpg`/`real_after_3.jpg`) están
  versionados en `data/samples/pares/`, sin datos de ubicación GPS. Para agregar otro par del mismo
  espacio, cópielo como `data/samples/pares/real_before<sufijo>.jpg` y
  `data/samples/pares/real_after<sufijo>.jpg` (cualquier formato admitido). Cada par se prueba por
  separado y su resultado anotado se guarda como `real_comparison_output<sufijo>.png` en el
  directorio temporal de pytest (nunca en el repositorio; `.gitignore` excluye esos resultados). El resultado esperado de cada par
  puede declararse en `data/samples/real_pairs.json` (ver [tests/real_pairs.py](tests/real_pairs.py)).
- **Webcam**: se prueban los índices 0-3; para fijar uno, defina `CAMERA_INDEX`
  (`$env:CAMERA_INDEX=1` en PowerShell).

### Medición de latencia

```bash
python -m scripts.benchmark_depth                          # GPU si está disponible
python -m scripts.benchmark_depth --device cpu             # forzar CPU
python -m scripts.benchmark_depth --full-precision         # GPU en float32
python -m scripts.benchmark_depth --variant base --repetitions 20 --image ruta/a/foto.jpg

# Análisis completo (profundidad, alineación, segmentación y comparación)
python -m scripts.benchmark_pipeline                       # CPU y GPU, pares de muestra
python -m scripts.benchmark_pipeline --devices cpu --repetitions 5
python -m scripts.benchmark_pipeline --pair antes.jpg despues.jpg
```

### Mediciones de rendimiento

La evidencia de los requisitos de rendimiento y portabilidad (RR-001, RR-002, RF-009, RF-010 y
RA-002) se genera con un solo comando:

```bash
python -m scripts.measure_requirements                  # GPU y CPU (unos 3 minutos)
python -m scripts.measure_requirements --device cuda    # solo uno de los dos
```

Mide cada dispositivo en un proceso nuevo (el primer análisis incluye la carga de los modelos),
simula un equipo sin tarjeta gráfica ocultando la GPU al proceso de CPU, registra el uso de la GPU
con `nvidia-smi` frente a su consumo en reposo y no usa la red (los pesos deben estar en
`models/weights/`). Escribe [docs/evidencia/rendimiento.md](docs/evidencia/rendimiento.md) y
`rendimiento.json`, con el resultado de cada requisito, el entorno y los tiempos por etapa.

## Uso programático

```python
from config import load_settings
from services.capture import ImageAcquisitionService
from services.inference import create_depth_estimator

settings = load_settings()                      # o load_settings("settings.json")
acquisition = ImageAcquisitionService()

before = acquisition.from_file("data/samples/pares/scene_before.png")
for warning in before.warnings:
    print("Advertencia:", warning)

with create_depth_estimator(settings.depth) as estimator:
    if estimator.compute_device.notice:
        print(estimator.compute_device.notice)
    depth = estimator.estimate(before.image)

print(depth.shape, f"{depth.min_depth:.2f}-{depth.max_depth:.2f} m")
```

Análisis completo de un par:

```python
from PIL import Image

from controllers import PipelineController

with PipelineController(settings) as pipeline:
    report = pipeline.analyze_files("data/samples/pares/scene_before.png",
                                    "data/samples/pares/scene_after_moved.png")

for warning in report.warnings:
    print("Advertencia:", warning)
for obj in report.objects:
    print(obj.object_id, obj.summary, obj.position_before, obj.position_after)
Image.fromarray(report.annotated_image).save("resultado.png")
```

Los cambios se clasifican así:

| Tipo | Criterio | Datos reportados |
|---|---|---|
| `DESPLAZAMIENTO` | Una región que se alejó (lugar que quedó libre) y una que se acercó (nuevo lugar) con colores similares | Posición 3D antes y después, vector `(dX, dY, dZ)` y distancia en cm |
| `RETIRADO / DESAPARICIÓN` | Región que se alejó sin contraparte: ahora se ve el fondo | Posición 3D anterior |
| `APARICIÓN` | Región que se acercó sin contraparte: un objeto nuevo | Posición 3D actual |

Un píxel cuenta como cambio solo si su profundidad varió al menos 5 cm **y** su color también
cambió. La segunda condición es necesaria porque el modelo monocular estima cada foto por
separado y desplaza unos centímetros superficies que no cambiaron; el color de esas superficies,
en cambio, se mantiene. Los cambios globales de brillo se compensan antes de comparar colores.

Reglas adicionales, ajustadas con fotos reales:

- **Fusión**: una región sin pareja que toca la huella de otro objeto y se le parece en color se
  integra a ese objeto.
- **Zonas persistentes**: un retiro o una aparición se descarta si la segmentación ve lo mismo
  en esa zona en ambas fotos (misma clase de objeto, o el 85 % de los píxeles con la misma
  clase). Al retirar un objeto, el modelo de profundidad a veces estima unos centímetros más
  cerca la superficie que queda descubierta; sin esta regla, aparecería un objeto inexistente.
  Esas zonas tampoco se ofrecen como pareja de otro objeto en los pasos siguientes.
- **Objetos juntos**: si dos objetos terminan uno sobre otro o lado a lado (una taza sobre una
  caja), forman una sola región. Esa región se divide por color: se retroproyecta sobre ella el
  histograma de cada lugar que quedó libre y cada píxel se asigna al objeto que mejor lo explica.
  Lo mismo se hace en sentido inverso con dos objetos que estaban juntos y se separan.
- **Objetos que giran**: un lugar libre y una región nueva sin pareja que la segmentación
  reconoce como la misma clase de objeto, y de tamaño comparable, se emparejan como un
  desplazamiento aunque sus colores no coincidan (el objeto muestra otras caras).
- **Seguimiento del objeto**: la distancia de un desplazamiento se mide emparejando puntos SIFT
  del propio objeto entre ambas fotos alineadas y tomando la mediana de su movimiento 3D. Cuando
  un objeto se mueve menos que su propio tamaño, las zonas que cambian son franjas en sus bordes
  y la distancia entre ellas mediría el ancho del objeto, no su movimiento. Si menos de 5 puntos
  siguen al objeto, se usan los centroides de las regiones.
- **Nombre**: cada objeto se nombra con la vista ("antes" o "después") en la que la segmentación
  lo reconoce con mayor cobertura, entre las vistas en las que el modelo está seguro de esa clase
  (confianza media de al menos 0.76, `segmentation.min_label_confidence`, medida con los pares
  reales). Si no está seguro en ninguna, el objeto aparece como «objeto no identificado» en lugar
  de un nombre equivocado. Esta regla solo cambia el nombre mostrado: el tipo de cambio, la
  distancia y el número de objetos no dependen de ella.
- **Reproducibilidad**: la alineación usa una semilla fija (`alignment.random_seed`), de modo que
  el mismo par produce siempre el mismo resultado.

Si las fotos no comparten suficientes puntos para alinearlas, el análisis continúa sin alinear
(suponiendo cámara fija) y lo indica en `report.warnings`; con
`alignment.fallback_to_identity = false` se lanza `AlignmentError`.

### Configuración

Todos los parámetros tienen valores por defecto. Un archivo JSON puede sobrescribir solo los
necesarios:

```json
{
  "depth": { "variant": "base", "device": "cuda", "half_precision": true },
  "camera": { "fx": 1450.0, "fy": 1450.0, "cx": 960.0, "cy": 540.0,
              "reference_width": 1920, "reference_height": 1080 },
  "camera_estimation": { "use_exif": true, "horizontal_fov_deg": 63.3 },
  "capture": { "camera_index": 1 },
  "alignment": { "detector": "sift", "matcher": "flann", "ratio_test": 0.75,
                 "ransac_reprojection_threshold": 3.0, "min_inliers": 10 },
  "comparison": { "change_threshold_m": 0.05, "appearance_gating": true },
  "segmentation": { "enabled": true, "min_label_coverage": 0.25 }
}
```

El detector `akaze` requiere `opencv-contrib-python`: desde OpenCV 5, AKAZE se distribuye en
los módulos adicionales. SIFT (por defecto) y ORB vienen incluidos en `opencv-python`.

### Parámetros de la cámara

La distancia en centímetros usa la distancia focal (`fx`, `fy`) y el centro óptico (`cx`, `cy`)
de la cámara que tomó la foto "antes". Como dependen de la cámara, la resolución y el zoom, el
sistema elige para cada foto la fuente más precisa disponible
([utils/camera_model.py](utils/camera_model.py)):

1. **Perfil calibrado** (`camera` en la configuración), si la foto tiene la misma proporción
   (por ejemplo 16:9) que la calibración; se reescala a la resolución de la foto.
2. **Distancia focal EXIF**: la equivalente a 35 mm que guardan los celulares y las cámaras
   digitales (`fx = f35 · diagonal_px / 43.27`), con píxeles cuadrados y el centro de la imagen.
3. **Estimación por campo de visión** (`camera_estimation.horizontal_fov_deg`, 63.3° por
   defecto, típico de webcams y celulares) para fotos sin datos, como las capturas de la webcam.

El reporte indica qué fuente se usó (`report.intrinsics_source`, `report.focal_length_px`), y la
pantalla de resultado y los archivos exportados lo explican en lenguaje sencillo. La
profundidad no depende de estos parámetros (el modelo la entrega en metros); influyen en el
movimiento lateral y vertical del objeto.

Para calibrar una cámara con un tablero de ajedrez:

1. Imprima un tablero de 10 x 7 cuadros (9 x 6 esquinas internas), péguelo en algo plano y mida
   con regla el lado de un cuadro.
2. Tome entre 15 y 20 fotos con la misma cámara, resolución y zoom que usará en los análisis,
   con el tablero completo en distintos ángulos, distancias y posiciones (incluidos los bordes).
   Con la webcam, el propio script puede tomarlas: cada Enter guarda una foto.
3. Calibre y guarde el perfil en un archivo de configuración:

```bash
python -m scripts.calibrate_camera fotos_tablero --capture 15 --camera 0   # opcional: tomar las fotos
python -m scripts.calibrate_camera fotos_tablero --square-mm 25 --output settings.json
python -m ui settings.json
```

El script informa el error de calibración (menos de 0.5 px es bueno) y las fotos en las que no
encontró el tablero. El perfil se aplica a todas las fotos con su misma proporción, así que
calibre la cámara con la que realmente toma las fotos que analiza.

Para una calibración con controles de calidad, el script tiene un informe completo:

```bash
python -m scripts.calibrate_camera data/samples/tablero --informe informe --square-mm 24 --patron tres_tonos     --perfil config/camera_profiles/webcam_1920x1080.json
```

Acepta un tablero de ajedrez (prueba tamaños de esquinas si no se dan `--columns` y `--rows`) o uno
de tres tonos (`--patron tres_tonos`: cuadros oscuros sobre una cuadrícula gris clara y blanca, cuya
malla se detecta sola). Reserva para validar una de cada cuatro fotos válidas (la 4.ª, la 8.ª...),
compara los modelos de distorsión (ninguna, k1, k1 y k2, k1 k2 y k3) y elige el más simple que no
empeora el error en las fotos reservadas, mide la estabilidad dejando una foto fuera, la coherencia
entre las 9 primeras fotos y las demás, la cobertura del encuadre y la focal de cada foto, y aplica
controles fijos: al menos 20 fotos, error de reproyección de 1 px como máximo (2 px por foto), el
mismo límite en las fotos reservadas, focal estable dentro del 3 % y esquinas del tablero en las
esquinas y los bordes del encuadre. Escribe las imágenes con las esquinas detectadas y un gráfico de
residuos en la carpeta del informe; el perfil (`--perfil`) es un archivo de configuración con la
sección `camera` y los detalles bajo `perfil`, y solo se usa si se elige explícitamente.

Con las 26 fotos de `data/samples/tablero` (2026-11-29) la webcam de las series no pasó los controles:
el error de reproyección es de 2.2 px y faltan esquinas en las esquinas izquierdas del encuadre; el
tablero no es plano o no es regular a nivel de 1 mm. La focal medida (unos 1537 px, 64° horizontales)
coincide dentro del 1.5 % con la estimación por campo de visión que usa el sistema (1557.4 px), no
con los 90° de la ficha de la cámara, así que el factor empírico de la distancia no se explica por la
focal. Hace falta un tablero impreso, rígido y asimétrico (o un ChArUco) para una calibración válida.

### Corrección empírica de la distancia

`comparison.distance_scale_correction` (1.104 por defecto) multiplica el desplazamiento medido
(distancia y componentes dX, dY, dZ; las posiciones no cambian). Es un factor empírico, calibrado
el 2026-11-29 con 29 pares de las series `pos` y `cajas` de `data/samples/series`, tomadas con
una cámara sin calibrar (intrínsecos estimados); no es transferible a otra cámara y debe
sustituirse por una calibración real. `1.0` lo desactiva. Se recalcula con:

```bash
python -m scripts.calibrate_distance_scale --report informe.txt --json informe.json
```

El script lee los pares con distancia de referencia de `data/samples/real_pairs.json`, agrupados
por conjunto, mide siempre sin corregir, valida cada conjunto con el factor de los demás y solo
recomienda aplicar el factor si mejora en todos sin sacar ningún par del margen del 15 %; nunca
cambia la configuración. Con el factor, las series de cajas grandes (`pos`, `cajas`) quedan
dentro del 15 %; las de una caja pequeña (`lateral`, `profundidad`) no, porque la componente en
profundidad (dZ) del objeto pequeño sale muy sobrestimada, también cuando se mueve de lado. Esa
limitación sigue abierta: `comparison.suppress_noisy_dz` (activo por defecto) pone dZ en cero solo
cuando los puntos seguidos no coinciden en él (la mediana de dZ por punto es menor que su rango
intercuartílico), y el dZ de la caja pequeña es coherente entre puntos, así que se conserva.

### Limitaciones de la distancia

Cifras medidas el 2026-11-30 con la configuración vigente (variante pequeña de Depth Anything V2,
`distance_scale_correction` = 1.104 y `suppress_noisy_dz` activo); entre paréntesis, las de antes de
`suppress_noisy_dz` (2026-11-29). Son cifras en muestra. Los archivos citados están en las carpetas
de trabajo hermanas del repositorio, no en él.

- `pos` y `cajas` (29 pares con referencia): 29 de 29 dentro del 15 % y MAPE de 3.95 % (antes, 29 de
  29 y 3.6 %). El factor 1.104 se calibró con esos mismos conjuntos, así que no es una validación
  independiente (`../adopcion_d43_20261130/INFORME.md`; `../regresion_large_20261129/INFORME.md`,
  configuración A).
- Series B (`data/samples/series/graB`, `medB` y `peqB`), con la cara frontal de la caja a 190 cm
  medidos con cinta: caja grande, 3 de 3 dentro del 15 % y MAPE de 4.5 % (antes, 22.7 %); caja
  mediana, 2 de sus 3 pares se miden, 1 dentro del 15 % y MAPE de 17.2 % (antes, 22.6 %); la caja
  pequeña no se detecta (`../adopcion_d43_20261130/INFORME.md`; `../series_B_20261129/INFORME.md`).
- `suppress_noisy_dz` (regla D43) pone dZ en cero cuando la mediana de dZ por punto seguido es menor
  que su rango intercuartílico. Se desarrolló viendo las series B, así que esas series no la validan.
  Se adoptó sin cumplir la regla de candidata del experimento: no cambia ninguna detección, mantiene
  `pos` y `cajas` en 29 de 29 y mejora la caja grande de B, pero la caja mediana de B sigue fuera del
  15 % (`medB2` a `medB3`, +20.2 %) por la escala de la profundidad, no por dZ
  (`../d43_20261130/INFORME.md`).
- Tamaño mínimo, con áreas medidas a mano en las fotos (rectángulo de la silueta visible del objeto,
  sin sombra, en px de una imagen de 1920x1080): la caja pequeña, de 4784 a 5280 px (de 0.231 % a 0.255 % de la
  imagen) en `peq` y `peqB`, no se detectó (0 de 6 pares consecutivos y 0 de 12 con los pares de
  robustez). Entre 8120 y 22680 px se detectaron 40 de 43 objetos, y por
  encima de 22680 px, 29 de 29. Los 3 fallos intermedios no se explican por el tamaño, porque la misma
  caja se detectó en otros pares de su serie: `otro3` a `otro4` se informó como retiro, `medB1` a
  `medB2` como retiro de «póster» y `med1` a `med2` sin ningún cambio. La misma caja pequeña se detectó
  a 8120-10557 px en `lateral` y `profundidad`, con errores de distancia de 28.4 % a 188.9 % (con
  `suppress_noisy_dz` activo). El menor objeto con la distancia dentro del 15 % midió 18954 px (la caja
  mediana en `pos`), y por encima de ese tamaño también hubo pares fuera del 15 %. El tamaño y la
  escena variaron a la vez (la caja pequeña se detectó sobre un mueble oscuro y más cerca, y no sobre
  la colcha azul y más lejos), así que el límite es un intervalo observado, no un umbral. No se
  evaluaron objetos entre 5280 y 8120 px (`../tamano_minimo_20261130/INFORME.md` y `objetos.csv`).
- Clase del objeto: a las cajas mediana y grande de las series se les asignó el nombre «caja» en 3 de
  sus 40 detecciones (el resto, «objeto no identificado» u otros nombres), y la taza de los pares
  reales no se nombró «taza» ni «vaso» en ninguno de sus 6 análisis
  (4 sin contar los ejemplos `ejemplo_*`, que son las mismas fotos) (`../tamano_minimo_20261130/objetos.csv`).
- Por tamaño, con todos los pares con referencia que se informan como un solo desplazamiento
  (consecutivos y no consecutivos): caja mediana (`pos`, `med`, `medB`), 26 de 29 dentro del 15 %,
  MAPE de 5.24 %, y «dentro del 15 % o ±2.1 cm» cubre 27 de 29 (90 %); caja grande (`cajas`, `gra`,
  `graB`), 16 de 19, MAPE de 9.38 %, y «dentro del 15 % o ±3.2 cm» cubre 18 de 19. `pos` y `cajas` son
  los conjuntos de calibración del factor y las series B ya se habían visto
  (`../margen_error_20261130/pares.csv`, configuración D; `../adopcion_d43_20261130/cifras_tamano.json`).
- La escala absoluta de la profundidad del modelo cambia con la escena: en las 13 fotos de las series
  B, la razón entre la profundidad del modelo y la distancia medida en la cinta, lejos de la caja, va
  de 0.83 a 0.96 (`../diag_escala_20261129/INFORME.md`).
- La variante Large y un esquema híbrido (la variante pequeña detecta y Large mide) mejoraron las
  series B y no se adoptaron. Large cambia 8 de los 56 análisis protegidos
  (`../regresion_large_20261129/INFORME.md`). El híbrido no cambia ninguno, pero no detecta el
  desplazamiento de `medB1` a `medB2` (`../hibrido_20261129/INFORME.md`). La ficha de Hugging Face de
  la variante métrica de Large no declara licencia (`../diag_escala_20261129/INFORME.md`).

### Franjas de borde

Un retiro o una aparición delgada y alargada que la foto nombra como la superficie que la rodea
(el borde de una cama o de un ropero visto en un lugar un poco distinto) no es un objeto y se
descarta (`comparison.drop_surface_bands`, con `surface_band_max_width` y
`surface_band_min_elongation`). Con `comparison.surface_band_unidentified_inside` (activo por
defecto) también se descarta la franja tan delgada que su propia clase no alcanza para nombrarla,
cuando su clase dominante es la de la superficie que la rodea; un objeto delgado de otra clase se
sigue informando.

## Estructura del proyecto

```
|-- config/              Configuración y parámetros (Pydantic)
|-- models/              Estructuras de datos del dominio y caché de pesos
|-- services/
|   |-- capture/         Carga desde disco y captura desde cámara
|   |-- inference/       Estimación de profundidad (Depth Anything V2) y selección de hardware
|   |-- alignment/       Homografía RANSAC y deformación de perspectiva
|   |-- segmentation/    Segmentación semántica (SegFormer) y nombres de objetos
|   `-- comparison/      Diferencia de profundidad, metrología 3D y clasificación
|-- controllers/         Orquestación del pipeline (PipelineController)
|-- utils/               Validación de imágenes, visualización y utilidades numéricas
|-- ui/                  Interfaz gráfica (ventana principal, resultado y selección de imágenes)
|-- scripts/             Medición de latencia (profundidad y análisis completo), evidencia de
|                        rendimiento (measure_requirements) y calibración
|-- tests/               Pruebas con pytest
|-- data/samples/        Fotos de ejemplo y de prueba (pares/ con noluz* de poca luz real, series/,
|                        orientacion_caja/ de la caja de frente y con giro, escenas/, tablero/) y salidas de muestra
|-- docs/evidencia/      Evidencia de rendimiento y portabilidad (rendimiento.md y .json)
|-- Documents/           Documentos del proyecto en PDF (avances, diseño, requerimientos, plan, manual)
|-- pyproject.toml       Configuración de pytest
|-- requirements.txt
`-- requirements-cuda.txt  PyTorch con soporte CUDA (opcional)
```

## Próximos pasos

1. **Escena interior**: calibración del umbral del 25 % con casos límite (balcones, patios
   techados y aberturas sin vidrio; ya se probaron 4 ventanales de la web, que el umbral no rechazó).
2. **Validación con más fotos reales**: calibrar con el tablero la cámara que toma las fotos,
   y más pares (objetos retirados, varios cambios, cámara en mano) con distancias medidas con
   cinta, para cuantificar el error de cada fuente de parámetros.
3. **Captura desde la cámara en segundo plano**: hoy se ejecuta en el hilo de la interfaz y la
   ventana puede pausarse mientras la cámara se estabiliza.
