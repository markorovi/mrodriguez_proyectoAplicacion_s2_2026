# Imágenes de ejemplo y de prueba

Todas las fotos de prueba están versionadas para que las pruebas funcionen en cualquier equipo,
también las que se agreguen después, con cualquier nombre, extensión o subcarpeta. Solo se
excluyen (`.gitignore`) los resultados anotados `real_comparison_output*`, las fotos de exterior
de origen (`exteriores/`) y las imágenes de ventanales tomadas de la web (`ventanal*.jpg`, sin fuente
ni licencia registradas), que no son fotos de prueba: no use esos prefijos ni esa carpeta para una
foto de prueba. Las fotos reales conservan su EXIF original, que no contiene ubicación GPS, salvo
los ejemplos `ejemplo_*` y `no_interior_01.png`, versionados sin metadatos.

```
data/samples/
  README.md          este inventario
  real_pairs.json    manifiesto de los pares reales y de los conjuntos de calibración
  pares/             pares antes/después sueltos y ejemplos de la aplicación (examples.json), y fotos reales con poca luz (`noluz*`)
  series/            series de desplazamiento conocido
    pos/  cajas/  lateral/  profundidad/  peq/  med/  gra/  graB/  medB/  peqB/
  orientacion_caja/  la misma caja de frente y con un poco de giro (6 fotos, ensayo de orientación)
  escenas/           escenas estáticas con referencias medidas (una sola foto, sin par)
  tablero/           fotos de calibración de la cámara (tablero1.jpg a tablero26.jpg)
  salidas/           muestras de salida versionadas y resultados anotados (ignorados)
  exteriores/        fotos de exterior de origen; no son de prueba (ignoradas)
  sin_clasificar/    fotos que no encajan con claridad en una categoría (hoy ninguna: no existe)
```

Los nombres de archivo no se cambian al moverlos. Las carpetas están en `config/paths.py`
(`PAIRS_DIR`, `SERIES_DIR`, `SCENES_DIR`, `OUTPUTS_DIR`) y las rutas de `real_pairs.json` son relativas a esta
carpeta.

## Cámara

Todas las fotos reales de `pares/` y de `series/` son de 1920x1080 y, salvo las `noluz*`, de la misma
cámara, sin parámetros en el EXIF. De las `noluz*` no está documentada la cámara (su EXIF no trae el
modelo). El análisis usa los intrínsecos estimados (fx = fy = 1557.4 px). El factor
empírico `distance_scale_correction` se calibró con esta cámara (ver
`scripts/calibrate_distance_scale.py`).

## `pares/`

| Archivo | Contenido |
|---|---|
| `scene_before.png`, `scene_after_moved.png`, `scene_after_removed.png`, `scene_low_light.png` | Escenas sintéticas de 640x480 (`utils/synthetic_scene.py`, semilla 7): una caja roja, la misma caja desplazada, retirada, y la escena con un 12 % de brillo (aviso de baja iluminación). |
| `ejemplo_01_a.jpg` a `ejemplo_03_b.jpg` | Tres pares de fotos reales de un espacio interior, copias sin metadatos (sin EXIF ni GPS); `_a` es "antes" y `_b` "después". |
| `examples.json` | Manifiesto de **Archivo > Cargar ejemplo**: las tres escenas sintéticas y los tres pares `ejemplo_*` (solo nombres de archivo de esta carpeta). |
| `real_before*.jpg` / `real_after*.jpg` | Tres pares de validación (`real`, `real_2`, `real_3`). Su resultado esperado está en `real_pairs.json`; `real_2` tiene además 5.6 cm medidos a mano y no entra en la calibración. |
| `no_interior_01.png` | Foto de exterior de prueba (936x622, sin metadatos): caso negativo de la comprobación de escena interior (RF-012), usada como "antes" y como "después" en `tests/test_indoor_real_integration.py`. No es un ejemplo de la aplicación. Está aquí, y no en `exteriores/`, porque es una foto de prueba. |

Los nombres `ejemplo_*` no empiezan por `real_` a propósito: las pruebas tratan los pares
`real_before*` / `real_after*` (en cualquier subcarpeta) como fotos de validación. Para agregar otro
par real, cópielo aquí como `real_before<sufijo>.<ext>` y `real_after<sufijo>.<ext>`; el mismo nombre
repetido con otra extensión o en otra subcarpeta es ambiguo y no se empareja.

## `series/`

Cada serie es una cámara fija y una caja que se mueve entre fotos consecutivas. La dirección es la
que declaró quien tomó las fotos (`direction` en `real_pairs.json`).

| Carpeta | Fotos | Movimiento (dirección, paso) | Pares con referencia en `real_pairs.json` | Conjunto de calibración (`set`, `direction`) |
|---|---|---|---|---|
| `pos/` | `pos1.jpg` a `pos7.jpg` (7) | no declarada; 19.8 cm por paso (ancho de la caja más el espaciador) | serie: los 21 pares `i < j`, 19.8 x (j - i) cm | `pos`, `no_declarada` |
| `cajas/` | `caja1.jpg` a `caja9.jpg` (9) | no declarada; 14 cm por paso | 8 consecutivos (`caja1_caja2` a `caja8_caja9`), 14 cm, probados con tolerancia del 15 % | `cajas`, `no_declarada` |
| `lateral/` | `lateral1.jpg` a `lateral4.jpg` (4) | lateral, paralela a la cámara; 10 cm por paso; la misma caja que en `profundidad/` | 3 consecutivos (`lateral1_lateral2` a `lateral3_lateral4`), 10 cm; los no consecutivos (20 y 30 cm) solo como robustez, fuera de la calibración | `lateral`, `lateral` |
| `profundidad/` | `otro1.jpg` a `otro4.jpg` (4) | en profundidad, acercándose o alejándose de la cámara; 10 cm por paso (sentido no precisado) | 3 consecutivos (`otro1_otro2` a `otro3_otro4`), 10 cm, hoy omitidos en las pruebas (`skip`, con su motivo) | `profundidad`, `profundidad`; antes se llamaba `otros` |

Las series `peq/`, `med/` y `gra/` se tomaron en la misma escena (la de `cajas/`), con la cámara fija
y, según quien las tomó, a la misma distancia cámara-caja (no medida con cinta), moviendo cada caja de
lado, en línea recta y sin rotar, 10 cm por paso. Separan el efecto del tamaño de la caja del de la
escena:

| Carpeta | Fotos | Caja (largo x alto x grosor) | Pares con referencia en `real_pairs.json` | Conjunto |
|---|---|---|---|---|
| `peq/` | `peq1.jpg` a `peq4.jpg` (4) | 6.7 x 10.7 x 3.7 cm (la de `lateral/` y `profundidad/`) | serie: 3 consecutivos, 10 cm | `peq`, `lateral` |
| `med/` | `med1.jpg` a `med4.jpg` (4) | 14.4 x 20.6 x 13.7 cm (la de `pos/`) | serie: 3 consecutivos, 10 cm | `med`, `lateral` |
| `gra/` | `gra1.jpg` a `gra4.jpg` (4) | 25.5 x 49.5 x 22.5 cm (la de `cajas/`) | serie: 3 consecutivos, 10 cm | `gra`, `lateral` |

Largo es lo que se ve de izquierda a derecha en el frente, alto de abajo hacia arriba y grosor de
adelante hacia atrás. En estas tres series los pares no consecutivos (20 y 30 cm) no se registran: solo
se informan como robustez y nunca entran en la calibración.

Las series `graB/`, `medB/` y `peqB/` repiten las tres cajas con distancia medida con cinta, en una
escena nueva (cama con colcha azul y pared detrás) y con la cámara fija, sin tocar zoom ni enfoque. Una
cinta de papel con marcas cada 10 cm, paralela al plano de la cámara, queda a 200 cm de la cámara en
cada extremo y a 190 cm en el punto medio. La esquina frontal izquierda de la caja se apoya en las
marcas de 40, 50, 60 y 70 cm (fotos 1 a 4), con la cara frontal sobre el borde de atrás de la cinta;
la pared queda a unos 95 cm detrás de la cara frontal (96 cm en la marca de 40 y 94 cm en la de 70).
La escena sin caja es `escenas/vacioB.jpg`.

| Carpeta | Fotos | Caja (largo x alto x grosor) | Pares con referencia en `real_pairs.json` | Conjunto |
|---|---|---|---|---|
| `graB/` | `graB1.jpg` a `graB4.jpg` (4) | 25.5 x 49.5 x 22.5 cm (la de `gra/`) | serie: 3 consecutivos, 10 cm | `graB`, `lateral` |
| `medB/` | `medB1.jpg` a `medB4.jpg` (4) | 14.4 x 20.6 x 13.7 cm (la de `med/`) | serie: 3 consecutivos, 10 cm | `medB`, `lateral` |
| `peqB/` | `peqB1.jpg` a `peqB4.jpg` (4) | 6.7 x 10.7 x 3.7 cm (la de `peq/`) | serie: 3 consecutivos, 10 cm | `peqB`, `lateral` |

Cada serie B registra además `reference_z_cm` (190, la distancia de la cara frontal según la cinta) y
`wall_gap_cm` (95). Como en `peq/`, `med/` y `gra/`, los pares no consecutivos no se registran.

Los pares no consecutivos de una serie usan las mismas fotos que los consecutivos: no son
mediciones independientes. En `profundidad/` solo valen como referencia si la caja se movió siempre
en el mismo sentido, lo que no está precisado.

## `escenas/`

| Archivo | Contenido |
|---|---|
| `todas.jpg` | Las tres cajas de `peq/`, `med/` y `gra/` en una sola foto, en la misma escena y separadas entre sí por 10 cm. La distancia de la caja central, desde su punto más alto y más cercano hasta la cámara, es de 185 cm (cinta, a lo largo del rayo). Registrada en `real_pairs.json` como `todas` (escena estática, sin par). Sirve para usar las cajas como regla de la profundidad y de la focal. |
| `vacioB.jpg` | La escena de `graB/`, `medB/` y `peqB/` sin caja, con la misma cámara fija: la cinta con marcas cada 10 cm (200 cm de la cámara en los extremos, 190 cm en el punto medio) y la pared a unos 95 cm detrás de la cinta. Registrada en `real_pairs.json` como `vacioB` (escena estática, sin par). Sirve de fondo sin caja y de referencia de profundidad conocida (cinta y pared). |

## `tablero/`

26 fotos de 1920x1080 (`tablero1.jpg` a `tablero26.jpg`) de la misma webcam que las series,
tomadas en dos tandas (las 9 primeras y luego las demás), moviendo la cámara frente a un tablero de
tres tonos (cuadros oscuros sobre una cuadrícula gris clara y blanca) de casillas de 2.4 cm: 6 x 4
cuadros oscuros, 96 esquinas. Se usan con `python -m scripts.calibrate_camera data/samples/tablero
--informe CARPETA --square-mm 24 --patron tres_tonos`. No son pares ni series: el descubrimiento de
pares y series no las toma. La calibración de 2026-11-29 no pasó los controles de calidad (error de
reproyección de 2.2 px, que una homografía por foto tampoco baja de 1.9 px: el tablero no es plano o
no es regular a nivel de 1 mm; y faltan esquinas del tablero en las esquinas izquierdas del encuadre),
así que no se generó un perfil de cámara.

## `salidas/`

| Archivo | Contenido |
|---|---|
| `depth_output_sample.png` | Mapa de profundidad coloreado (cerca = claro) de `pares/scene_before.png`, calculado en GPU por las pruebas de integración de hardware. Siempre sale de la escena sintética. |
| `comparison_output_sample.png` | Resultado del análisis completo de `pares/scene_before.png` contra `pares/scene_after_moved.png`, generado por las pruebas de integración del pipeline. |
| `real_comparison_output*.png` | Resultados anotados de pares reales: no se versionan (`.gitignore`). |

Las pruebas no modifican estos archivos: guardan sus imágenes en el directorio temporal de pytest
(ver `tests/sample_outputs.py`). Para regenerar las dos muestras versionadas, ejecute la
integración con `UPDATE_SAMPLES=1`, por ejemplo:

```powershell
$env:RUN_INTEGRATION=1; $env:UPDATE_SAMPLES=1
pytest tests/test_hardware_integration.py -k depth_output_sample
```

## `real_pairs.json`

El resultado esperado de cada par se declara por su nombre; todos los campos son opcionales:

```json
{
  "real_2": {
    "changes": ["DESPLAZAMIENTO"],
    "label": "silla",
    "distance_cm": 45.0,
    "distance_label": "silla",
    "distance_tolerance": 0.3
  }
}
```

`changes` son los tipos de cambio esperados (`DESPLAZAMIENTO`, `RETIRADO / DESAPARICIÓN`,
`APARICIÓN`), `label` el nombre del objeto principal y `distance_cm` la distancia medida con cinta,
que se compara con una tolerancia relativa (30 % por defecto) contra el objeto desplazado llamado
`distance_label` (o el desplazado más grande si se omite).

Un par también puede nombrar sus fotos con `before` y `after`, rutas relativas a esta carpeta con su
extensión (por ejemplo `series/cajas/caja1.jpg`). Los pares que sirven para calibrar la escala de la
distancia declaran además `set` (el conjunto) y `direction` (`lateral`, `profundidad` o
`no_declarada`, igual en todo el conjunto); una serie como `pos1` ... `pos7` se declara una sola vez
con `series` (prefijo, `folder`, cantidad de fotos y paso en cm) y solo alimenta la calibración. Un
par registrado que todavía no cumple su resultado esperado lleva `skip` con el motivo: las pruebas
lo omiten y lo informan, sin relajar su tolerancia. Ver `tests/real_pairs.py`.

Para regenerar las escenas sintéticas:

```python
from PIL import Image
from utils.synthetic_scene import SceneObject, SyntheticSceneBuilder

builder = SyntheticSceneBuilder(640, 480, seed=7)
Image.fromarray(builder.render([SceneObject(center_x=0.35)])).save("data/samples/pares/scene_before.png")
```

## Fotos agregadas el 2026-11-30

`pares/noluz*` y `orientacion_caja/` se versionan. Los `ventanal*.jpg` son imágenes de la web, sin fuente ni licencia registradas, y `.gitignore` los excluye. Ninguna prueba ni ningún registro de `real_pairs.json` las usa. «NO DOCUMENTADO» indica un dato que no se declaró ni se midió.

| Archivos | Contenido |
|---|---|
| `pares/noluz1.jpg` a `pares/noluz4.jpg` | Fotos reales con poca luz, de 1920x1080. EXIF con la fecha (2026-11-30, 16:34:20 a 16:34:32) y el programa (`Software`: Windows 11); sin ISO, exposición, apertura, focal ni modelo; el bloque GPS no tiene coordenadas. Luminancia media de 14.34 a 15.15 (`utils/image_statistics.mean_luminance`); el validador las acepta con el aviso de poca iluminación. Según quien las tomó, la caja se movió entre todas las fotos (6 desplazamientos entre los pares 1-2, 1-3, 1-4, 2-3, 2-4 y 3-4); distancias: NO DOCUMENTADO. |
| `data/samples/ventanal1.jpg` a `data/samples/ventanal4.jpg` | Interiores con ventanales, para la verificación de escena interior (RF-012). Tamaños de 1024x755, 800x450, 1920x1281 y 1036x1036; sin EXIF. Luminancia media de 120.8, 107.61, 161.51 y 152.43. El validador acepta 1, 3 y 4; rechaza `ventanal2.jpg` (800x450, por debajo de 640x480). Imágenes de la web, sin fuente ni licencia registradas; no se versionan. |
| `orientacion_caja/defrente1.jpg` a `defrente3.jpg`, `orientacion_caja/girada1.jpg` a `girada3.jpg` | La misma caja, completamente de frente (`defrente*`) y con un poco de giro (`girada*`), que además se mueve entre fotos de un mismo grupo, según quien las tomó. 1920x1080. Distancias del movimiento: NO DOCUMENTADO. |
