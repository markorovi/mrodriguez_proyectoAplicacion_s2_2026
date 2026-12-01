# Registro de cambios

## 1.0.0 (2026-11-30)

Primera entrega completa de la aplicación de detección de diferencias en escena usando estimación de fondo
monocular.

### Qué hace

Compara dos fotografías del mismo espacio interior, tomadas en momentos distintos, e informa qué objetos
se retiraron, cuáles se desplazaron (con la distancia en centímetros) y cuáles aparecieron. Usa Depth Anything V2
Metric Indoor Small para la profundidad métrica y SegFormer-B4 (ADE20K) para nombrar los objetos. Todo el
procesamiento ocurre en el equipo.

### Resultados medidos

Son cifras en muestra, sin validación independiente:
- Cajas mediana y grande (series pos, cajas, med, gra, graB y medB): 42 de 48 pares dentro del 15 %, MAPE 6.88 %.
- Series pos y cajas, con las que se calibró el factor de distancia 1.104: 29 de 29 dentro del 15 %, MAPE 3.95 %.
- Pares consecutivos de cajas mediana y grande no usados en la calibración: 7 de 9 dentro del 15 %, MAPE 9.98 %.
- Caja pequeña: errores de distancia de 28.4 % a 188.9 %.
- Par real 2: 6.79 cm frente a 5.6 cm medidos a mano (+21.3 %).
- Detección en 95 análisis: 81 de 98 objetos esperados, con 5 falsos positivos.

### Pruebas

574 pruebas recolectadas. Sin integración, 520 pasan y 54 se omiten; con los modelos reales
(`RUN_INTEGRATION=1`), 561 pasan y 13 se omiten.

### Licencias de terceros

Los pesos no se incluyen en el repositorio, y su uso está sujeto a las licencias de los modelos:
- Depth Anything V2: en el repositorio de origen, la variante Small figura con Apache-2.0 y las variantes Base y
  Large con CC-BY-NC-4.0. Las fichas de las variantes métricas no declaran licencia.
- SegFormer-B4: NVIDIA Source Code License. Su sección 3.3 limita el uso a investigación o evaluación no comercial,
  y su sección 3.1 exige incluir una copia de la licencia al redistribuir.

### Limitaciones conocidas

- **Poca luz:** con 4 fotos reales con poca luz (luminancia media de 14.34 a 15.15), la alineación se logró en 1 de
  10 análisis y no se detectó ninguno de los 6 desplazamientos.
  - La cifra sale de la medición del 2026-11-30 con las fotos `data/samples/pares/noluz1.jpg` a `noluz4.jpg`.
  - Que hubo 6 desplazamientos lo declara el autor.
- **Tamaño mínimo:** objetos con un área de 4784 a 5280 px (de 0.231 % a 0.255 % de una foto de 1920x1080) no
  detectados, en 0 de 6 pares consecutivos y 0 de 12 con los pares de robustez. No se evaluaron objetos con un área
  entre 5280 y 8120 px.
- **Nombre de los objetos:** el nombre «caja» es correcto en 3 de 40 detecciones de cajas mediana y grande.
- **Escala de la profundidad:** varía por escena. El error con signo medio va de -6.80 % (graB) a +14.16 % (medB).
- **Arranque en frío:** el primer análisis, que incluye la carga de los modelos, tardó 12.94 s en la RTX 3070
  (límite de 15 s del requisito de rendimiento, medido sobre el commit 305f284). Tras reiniciar el equipo se
  midieron 25.31 s en una medición local no versionada. No hay precarga de modelos.
- **Cámara:** no hay perfil de calibración. La distancia usa una focal estimada (1557.4 px) y el factor 1.104 se
  calibró con una sola cámara, por lo que debe recalcularse para otra.
