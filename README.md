# LAZ2MODEL 2.11.0

## Actualización del visor web (31-12-2026)

- Corregido el importmap de loaders.gl: la aplicación ya no solicita `@loaders.gl/core@5.0.0-beta.4/api?bundle`, ruta que devolvía 404. El core se resuelve desde `@loaders.gl/core`.
- El decodificador LAS/LAZ se carga de forma diferida, para que un fallo de ese módulo/CDN no impida usar los controles del visor, importar GLB o exportar PLY/GLB.
- La exportación GLB puede optimizar albedo, ORM y normales a WebP con calidades distintas, eliminando los bytes PNG/JPEG sustituidos y compactando los `bufferViews`. Solo mantiene la versión optimizada cuando el tamaño final realmente se reduce.
- WebP sin fallback usa la extensión glTF requerida `EXT_texture_webp`: mejora el tamaño del archivo, pero necesita un visor compatible. Se puede desactivar en PBR para obtener un GLB clásico con PNG/JPEG.
- Resolución PBR y textura web predeterminada reducida a 512 px para evitar generar mapas innecesariamente grandes; se puede aumentar a 1024/2048 desde la interfaz.
- Añadidas pruebas unitarias de análisis, reescritura y compactación de GLB.

Validación web: 12 pruebas Node aprobadas. La importación real con el CDN se debe confirmar en GitHub Pages tras publicar, ya que el entorno de construcción no ejecuta un navegador conectado a `esm.sh`.


Convierte nubes LAS/LAZ en modelos 3D locales compuestos **solo por mallas trianguladas**. Genera un GLB con las capas por clasificación y un PLY por capa. No incorpora los puntos originales como una geometría de nube.

La versión 2.9 completa las fases de reconstrucción topológicamente consciente y QA de teselas. `adaptive` puede recuperar caras interiores no degeneradas que los filtros de soporte rechazan en zonas interiores, mientras que `grid` interpola los huecos raster interiores conservando sin extrapolar las zonas ausentes conectadas al borde. La variación de altura ya no provoca que se eliminen caras grid válidas. Las dos rutas registran topología, aplican una política explícita para el margen de borde de la tesela y mantienen la superficie exterior abierta: no crean paredes laterales ni fondo. Incluye una utilidad de comparación de perfiles de altura entre teselas vecinas. Se mantienen las texturas WebP de hasta 4096×4096 píxeles y las optimizaciones de rendimiento previas.

## Rendimiento en 2.5.0

La versión 2.5 prioriza el tiempo de ejecución sin cambiar la geometría producida por la ruta matemática anterior:

1. **Kernels numéricos compilados con Numba.** Los ajustes locales de planos y color se compilan una vez y usan caché (`cache=True`, `nogil=True`). Si Numba no se puede importar o compilar en una plataforma, se utiliza la implementación NumPy de reserva. La primera llamada puede incluir la compilación; las siguientes se benefician de la caché.
2. **Filtro de clases antes de materializar atributos.** Cuando las clases pedidas representan menos del 90% de un bloque, el lector filtra por clasificación antes de convertir XYZ a `float64` y antes de construir RGB/NIR. Los recuentos por clase y el total de puntos siguen refiriéndose a todo el archivo. Así, `--mesh-classes 2` no necesita crear arrays geométricos de todas las clases no solicitadas.
3. **Lectura de atributos bajo demanda.** Solo se decodifican/materializan RGB, intensidad, NIR y número de retorno cuando el modo de color los usa. Se evita crear arrays temporales inútiles para los modos altura/clasificación.
4. **Menos consultas de soporte y menos pasadas.** La consulta KD-tree de soporte se restringe a las caras que ya fallaron los filtros geométricos baratos. Las consultas pequeñas usan un solo worker para evitar el coste de crear un grupo de hilos en cada nodo del árbol.
5. **Escritura rápida por clase.** Si un bloque contiene una única clasificación seleccionada, los campos se copian directamente al spool binario sin crear máscaras booleanas y cinco arrays temporales por bloque.
6. **Telemetría por fase.** `metadata.json` registra backend numérico y tiempo de lectura/descompresión/agrupación, mallado, PLY, GLB y duración total. Esto permite saber si el coste está en la lectura LAZ, el mallado o la exportación.

### Benchmark sintético reproducible

En esta máquina se comparó la implementación NumPy de 2.3.0 con 2.5.0 acelerado por Numba en tres nubes sintéticas de 19.600 puntos. Las mediciones excluyen la compilación JIT, utilizan medianas y produjeron exactamente los mismos hashes para vértices, caras y colores en cada caso:

| Caso | 2.3.0 NumPy | 2.5.0 Numba | Aceleración |
|---|---:|---:|---:|
| Plano | 0,063 s | 0,020 s | 3,2× |
| Superficie curva | 0,919 s | 0,358 s | 2,6× |
| Superficie rugosa | 0,895 s | 0,413 s | 2,2× |

Son benchmarks de **mallado sintético**, no de lectura de un LAZ real; la ganancia completa depende de la compresión, los puntos por clase y la cantidad de caras finales. El benchmark se incluye en `benchmarks/bench_adaptive.py`:

```bash
python benchmarks/bench_adaptive.py --nside 140 --case curved --repeat 3 --compare-backends
```

La opción `--compare-backends` muestra el tiempo de NumPy y Numba en el mismo entorno y comprueba los hashes de salida. No incluye lectura LAZ ni exportación.

Para medir la ruta de lectura/materialización en tu propio archivo, usa `benchmarks/bench_reader.py` (alterna los modos para reducir el sesgo de caché, comprueba los histogramas de clasificación y no genera una malla):

```powershell
python benchmarks/bench_reader.py "C:\datos\nube.laz" --classes 2 --color-by rgb --chunk-size 2000000 --repeat 3
```

En una prueba adicional con un LAS sintético sin compresión de 500.000 puntos, al solicitar solo la clase 2 (200.164 puntos) la mediana de la fase de lectura/materialización pasó de 0,03497 s a 0,02982 s (1,17×) y materializó el 40,0% de las coordenadas. El histograma completo de clases fue idéntico. Esta microprueba no mide descompresión LAZ, mallado ni escritura de archivos; para esos tiempos, consulta `metadata.json` tras una conversión real.

## ¿Qué método conviene?

`grid` puede seguir dando mejores resultados en nubes regulares o terreno mayoritariamente plano, sobre todo cuando se busca una superficie continua y un recuento de caras muy predecible. `adaptive` es útil cuando se busca una triangulación irregular guiada por forma, picos, bordes y densidad variable. **No existe un ganador universal**; compara ambos en tu dataset con las métricas de `metadata.json` antes de fijar la opción de producción.

- Usa `--method grid --resolution 2` o `3` para una superficie de terreno regular y compacta.
- Usa `--method adaptive` para conservar puntos observados, refinar curvaturas o cambios de forma localmente y evitar una resolución XY única.

## Cambios de `adaptive` en 2.3.0

1. **Menos agujeros de un solo triángulo.** Las siete sondas iniciales ya no se tratan como una prueba binaria inflexible. Las caras largas se inspeccionan además con una retícula baricéntrica cuya separación depende del espaciado local de la nube. El algoritmo comprueba el soporte del interior y de cada arista, para no retirar una cara completa por una única sonda anómala ni tender una cara larga a través de un vacío real.
2. **Reintento por cobertura.** Si la validación detecta puntos originales que quedan fuera de las caras retenidas, el siguiente intento reduce el umbral espacial de detección de huecos para que el árbol incorpore más puntos de soporte. La versión anterior podía repetir los mismos parámetros cuando fallaba solo la cobertura.
3. **Cierre seguro de los temporales en Windows.** Cada archivo binario de clase usa una memoria mapeada que se cierra explícitamente en un bloque `finally`, incluso si SciPy o el simplificador lanzan una excepción. Así, la limpieza no debería ocultar el error original con `WinError 32`.
4. **`--validation-samples 0` ahora sí desactiva la validación empírica.** Antes el valor cero caía por error en la rama que revisaba todos los puntos y podía aumentar mucho el tiempo de proceso. Los informes indican que la comprobación está desactivada, en lugar de mostrar una cobertura 0% como si fuera un resultado medido.

El criterio de soporte de `adaptive` puede descartar triángulos durante la reconstrucción inicial. La fase 1 añadió métricas antes/después; la fase 2 también recupera caras interiores no degeneradas rechazadas únicamente por soporte, y el método `grid` interpola huecos interiores del raster. Las cadenas abiertas o muescas conectadas al perímetro exterior siguen sin cerrarse para evitar extrapolación y paneles.

## Cambios de `adaptive` en 2.2.0

1. **Primero evalúa geometría; después decide dividir.** Cada nodo se ajusta a un plano y se mide su residuo vertical antes de considerar el número de puntos. Las zonas suaves grandes pueden colapsar a puntos de soporte; las zonas que exceden la tolerancia se subdividen.
2. **El criterio RGB es espacial.** Con `--preserve-color-detail`, se mide el residuo frente a un gradiente local de color. Un gradiente suave ya no provoca subdivisiones solo por tener colores claros y oscuros. El detalle de color está desactivado como criterio de subdivisión por defecto, pero la malla sigue teniendo colores por vértice.
3. **Detección multiescala de huecos durante la reconstrucción.** Se sondean nodos suaves con puntos de consulta contra un KD-tree de la nube original. Los nodos con una región interior sin soporte se refinan. En 2.9.0, los huecos interiores detectados y seguros se interpolan, y las caras interiores no degeneradas descartadas por soporte pueden restaurarse; el borde exterior sigue protegido.
4. **Preservación de picos y pendientes.** La ruta adaptativa ya no elimina una cara solo porque sus vértices cubran más de 3 m en Z. Ese filtro quitaba también picos y pendientes verdaderos. Los huecos grandes se controlan mediante soporte espacial y no por diferencia de altura absoluta.
5. **Presupuesto de vértices.** Si la selección excede el presupuesto, el proceso relaja la tolerancia interna solo hasta el error configurado; tras varios reintentos, puede reducir las subdivisiones por color. Si no puede respetar el presupuesto, lo comunica en lugar de ocultar el exceso.
6. **Diagnóstico cuantitativo.** El informe por clase contiene vértices, triángulos, error máximo/P95 muestreado, cobertura, número de subdivisiones geométricas/de soporte/color y caras rechazadas.

## Reconstrucción topológica y bordes de tesela en 2.9.0

La fase común de diagnóstico y reparación se ejecuta después de construir/simplificar la capa y antes de escribir PLY, generar UV/texturas o exportar el GLB. No todos los huecos se originan en el reparador final: la metadata ahora registra el estado de la topología antes y después y las reglas aplicadas en la fase de reconstrucción.

- **`adaptive`:** separa las caras descartadas por degeneración o salto geométrico de las rechazadas por pruebas heurísticas de soporte. Las caras no degeneradas rechazadas únicamente por soporte, rodeadas por una región de datos y alejadas del casco convexo exterior, pueden restaurarse como interpolación 2.5D. Las caras adyacentes al casco convexo no se fuerzan a recuperar porque podrían cubrir un vacío real o extrapolar más allá de la extensión observada.
- **`grid`:** identifica huecos interiores del raster y estima Z mediante interpolación a lo largo de filas y columnas. En un plano, el método recupera el plano de origen; las celdas que siguen conectadas al exterior del raster se dejan vacías. Las celdas con variación de altura no se eliminan por esa sola razón: la altura solo impide una coarsening/simplificación agresiva.
- **Borde de tesela:** la política usa la extensión XY de la cabecera del archivo fuente más un margen. Un bucle que corre a lo largo de esta banda se trata como borde y se deja abierto. No se crean paredes laterales, base ni paneles verticales. El margen automático depende del método/resolución y está limitado a una fracción de la anchura del tile.
- **Casos geométricos inseguros:** un borde abierto, no-manifold o cóncavo que no pueda triangularse sin cruzar la concavidad no se tapa a ciegas; se registra en las métricas para revisión.

En `metadata.json`, cada capa guarda `topology_before_repair`, `topology_after_repair`, `hole_repair` y `tile_edge_policy`. Entre otras medidas se incluyen aristas de borde, vértices próximos a cada lado original del tile, saltos de altura de borde, bucles interpolados, caras restauradas por soporte y el margen efectivo. Rellenar una zona interior sin puntos es una interpolación, no una recuperación de elevaciones observadas. El modelo continúa siendo una superficie 2.5D abierta, no una malla sólida ni una reconstrucción de fachadas.

### Control del margen del borde

`--tile-edge-margin` especifica, en metros, la banda próxima al límite original del tile que se debe dejar abierta cuando un contorno sigue dicho borde. Por defecto es automático. Un valor `0` solo protege el borde exacto; márgenes grandes dejan más superficie abierta cerca del borde y conviene usarlos con cuidado.

```powershell
python -m laz2model convert nube.laz -o resultado --method adaptive --mesh-classes 2 --tile-edge-margin 1.5
```

### Comprobación de dos teselas vecinas

Tras exportar ambas mallas a PLY, `benchmarks/compare_tile_seams.py` compara los perfiles de Z en los lados compartidos. El script no modifica mallas ni las suelda: es una herramienta QA para saber si los bordes se solapan y cuánto difieren sus cotas.

```powershell
python benchmarks/compare_tile_seams.py oeste.ply este.ply --side-a east --side-b west `
  --bounds-a 676000 4618000 677000 4619000 --bounds-b 677000 4618000 678000 4619000 `
  --edge-tolerance 1 --max-z-difference 0.25 --json-out seam.json
```

Pasa los límites tomados de la cabecera/metadata de cada LAZ. El comando usa códigos de salida distintos si el perfil no se puede comparar o si supera el umbral vertical. Una diferencia de altura en la fuente no se corrige automáticamente: debe distinguirse de un panel artificial o de un problema de alineación.

## Texturas de hasta 4096 px

`--texture-size` acepta valores de `16` a `4096`; el valor predeterminado sigue siendo `1024`. Se conserva el aspecto de la capa, así que la dimensión más larga llega al máximo elegido. La conversión de acumulaciones RGB a la imagen se hace por bloques y el relleno de texeles vacíos por filas para limitar temporales. Una textura cuadrada 4096×4096 aún requiere más memoria que 1024×1024, aunque el procesamiento evita varias copias completas de arrays; la codificación final sigue siendo WebP embebido dentro del GLB.

## Salidas

- `model.glb`: escena 3D con primitivas trianguladas, sin geometrías de nube de puntos.
- `classes/class_XX_nombre_mesh.ply`: malla independiente por clasificación LAS.
- `metadata.json`: CRS, configuración, clasificación, tolerancias, recuento de vértices/caras y métricas de validación.
- `report.txt`: resumen legible de la conversión.

Al reutilizar un directorio antiguo se eliminan PLY de puntos y productos heredados para no confundirlos con las mallas actuales.

## Requisitos e instalación

- Python 3.10 o posterior.
- `numpy`, `scipy`, `numba` y `laspy[lazrs]`.
- No requiere PDAL, CloudCompare, Blender, servicios en la nube ni una GUI.
- Numba utiliza caché local para reutilizar las kernels compiladas. Si está deshabilitado o falla la compilación, el programa puede recurrir a NumPy, aunque será más lento.
- Para LAZ comprimido, instala las dependencias con una conexión a PyPI disponible.

### Windows

```bat
run.bat inspect "C:\datos\nube.laz"
run.bat convert "C:\datos\nube.laz" -o "C:\datos\resultado" --method adaptive --max-error-percent 5
```

Comparación con grid a 2 m:

```bat
run.bat convert "C:\datos\nube.laz" -o "C:\datos\resultado_grid_2m" --method grid --resolution 2
```

### Linux / macOS

```bash
./run.sh inspect /datos/nube.laz
./run.sh convert /datos/nube.laz -o /datos/resultado --method adaptive --max-error-percent 5
./run.sh convert /datos/nube.laz -o /datos/resultado_grid_2m --method grid --resolution 2
```

### Instalación desde Python

```bash
python -m pip install -r requirements.txt
python -m laz2model inspect nube.laz
python -m laz2model convert nube.laz -o resultado --method adaptive
```

## Texturas RGB WebP y UV (2.6.0)

Cuando el formato LAS/LAZ tiene canales RGB y se usa `--color-by rgb`, cada capa clasificada obtiene su propia textura WebP. La imagen se construye con el RGB de los **puntos originales de esa clasificación**, promediando los puntos que caen en el mismo texel y rellenando texeles vacíos por el vecino observado más cercano. Eso mejora el aspecto del modelo aunque la malla simplificada tenga pocas caras.

La textura mantiene la relación de aspecto XY y su dimensión mayor no supera 1024 px por defecto (configurable hasta 4096 px). Se guarda como `textures/class_XX_nombre.webp` y los mismos bytes se **incrustan dentro de `model.glb`** mediante la extensión `EXT_texture_webp`. El GLB no depende del archivo WebP externo para renderizar. Cada vértice de la capa recibe UV por proyección plana XY usando los límites espaciales de los puntos fuente de esa clase; en glTF, (0,0) está en la esquina superior izquierda, por lo que V aumenta hacia el sur.

Se genera una textura por clase deliberadamente: si suelo y cubierta de edificio se solapan en XY, sus colores no se mezclan. Las mallas PLY siguen conservando color por vértice, mientras que los materiales del GLB usan la textura (sin `COLOR_0`, para evitar multiplicar la textura por los colores de vértice). El GLB usa `EXT_texture_webp` como extensión requerida, sin fallback PNG/JPEG, para evitar duplicar las imágenes y mantener el archivo compacto; usa una aplicación glTF que soporte esa extensión. Véanse la [especificación Khronos de EXT_texture_webp](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Vendor/EXT_texture_webp/README.md) y la [especificación glTF sobre origen UV](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html).

### Texturas PBR del GLB (2.11.0)

Cuando la textura RGB está habilitada, cada capa también genera y embebe dos mapas de datos en `model.glb` además del albedo:

- **ORM** (`*_orm.webp`): mapa empaquetado con R = ambient occlusion, G = roughness y B = metalness. Se asigna a `occlusionTexture` y `metallicRoughnessTexture` según glTF 2.0.
- **Normal map** (`*_normal.webp`): mapa RGB de normales tangentes derivado del gradiente de altura rasterizado desde los puntos originales y alineado con los mismos UV XY.

Los mapas de datos se guardan en WebP lossless para evitar artefactos de compresión que alteren sus canales. Como LAS/LAZ no contiene valores medidos de metalness o roughness, metalness se inicializa a 0 y roughness a 0.86. El AO es una aproximación de cavidades basada en depresiones del campo de altura, no un cálculo físico de oclusión por rayos; el normal map también representa la superficie de altura XY, no un atlas de fachadas verticales. Los sidecars se guardan en `textures/` y sus rutas/canales se registran en `metadata.json`; las tres texturas se incrustan en el GLB.

| Opción | Por defecto | Efecto |
|---|---:|---|
| `--texture-size` | `1024` | Dimensión máxima (16–4096 px); se conserva el aspecto de la capa. |
| `--texture-quality` | `78` | Calidad WebP de 1 a 100; valores menores reducen tamaño y detalle. |
| `--no-texture` | desactivado | Desactiva texturas y mantiene el color por vértice en el GLB. |

Ejemplo con una textura de hasta 4096 px y compresión WebP 78:

```powershell
python -m laz2model convert nube.laz -o resultado --method adaptive --color-by rgb --texture-size 4096 --texture-quality 78
```

La textura es una ortoproyección XY de una superficie 2.5D por clasificación, no un atlas UV de fachadas verticales. Los texeles vacíos se rellenan por proximidad visual; los huecos geométricos se reparan aparte, después de la reconstrucción, y no dependen de la textura.

## Opciones principales

| Opción | Por defecto | Efecto |
|---|---:|---|
| `--method` | `adaptive` | `adaptive` usa selección geométrica + Delaunay; `grid` genera superficies raster por clasificación. |
| `--resolution` | `1 m` | Resolución XY solo para `grid`. Prueba 2–3 m si buscas menos caras en terreno grande y regular. |
| `--mesh-classes` | `2,3,4,5,6,9,11,17` | Clases LAS a modelar o `all`. |
| `--max-error-percent` | `5` | Tolerancia de ajuste como porcentaje del rango Z de cada capa. La verificación final es empírica sobre una muestra. |
| `--class-error-percent` | vacío | Sobrescribe tolerancia por clase; p. ej. `2:1,6:0`. |
| `--max-adaptive-points` | `250000` | Presupuesto de vértices candidatos por clase para `adaptive`. |
| `--adaptive-max-leaf-points` | `2048` | Los nodos mayores usan un patrón de sondas de soporte más denso; **no** fuerza dividir planos lisos. |
| `--adaptive-min-leaf-points` | `24` | Tamaño mínimo de un nodo antes de retener los datos cuando la geometría no se ajusta al plano. |
| `--preserve-color-detail` | desactivado | Activa subdivisión por bordes/textura RGB-NIR intensos; puede aumentar caras. |
| `--color-split-threshold` | `40` | Residuo P95 de color espacial que activa subdivisión, si se ha solicitado preservación de color. |
| `--max-edge-factor` | `5` | Escala local empleada en soporte de caras y detección de huecos adaptativos. |
| `--max-edge-height` | `3 m` | Solo limita cuánto se pueden coarsen/simplificar celdas `grid`; no borra celdas de altura variable. |
| `--tile-edge-margin` | automático | Banda en metros para clasificar contornos próximos al límite fuente como borde exterior abierto; `0` protege solo el límite exacto. |
| `--interpolate-distance` | `1.5 m` | Parámetro legado conservado por compatibilidad; los huecos interiores `grid` se interpolan independientemente de este valor y nunca se extrapola el exterior del raster. |
| `--validation-samples` | `20000` | Puntos originales comparados con la malla final por clase; `0` desactiva la comprobación. |
| `--chunk-size` | `1000000` | Puntos leídos por bloque. |
| `--texture-size` | `1024` | Dimensión máxima del WebP RGB por capa (no excede 4096). |
| `--texture-quality` | `78` | Calidad de compresión WebP (1–100). |
| `--no-texture` | desactivado | Usa colores por vértice en vez de textura en el GLB. |

## Ejemplos

Malla adaptativa de geometría, priorizando bajo número de caras:

```bash
python -m laz2model convert nube.laz -o resultado --method adaptive --max-error-percent 5
```

Preservar bordes de color además de la forma:

```bash
python -m laz2model convert nube.laz -o resultado_color --method adaptive --preserve-color-detail --color-split-threshold 40
```

Suelo detallado y edificios sin simplificar:

```bash
python -m laz2model convert nube.laz -o resultado_suelo_edificios \
  --mesh-classes 2,6 --max-error-percent 5 --class-error-percent "2:1,6:0"
```

Terreno mayoritariamente plano, superficie regular a 2 m:

```bash
python -m laz2model convert nube.laz -o resultado_grid_2m --method grid --resolution 2
```

Todas las clasificaciones, coloreadas por clase:

```bash
python -m laz2model convert nube.laz -o resultado_todas --mesh-classes all --color-by classification
```

## Precisiones y limitaciones

- El modelo sigue siendo **2.5D por clasificación** (`z=f(x,y)`), no un sólido watertight. No representa fachadas verticales ni dos superficies superpuestas con distintas alturas en el mismo XY.
- La tolerancia porcentual se basa en el rango Z de la capa. `metadata.json` informa del máximo y P95 medidos en puntos de validación, pero no es una garantía matemática sobre cada punto no muestreado.
- La reconstrucción conserva controles de soporte y trata las zonas interiores distintas de los límites de tesela. Los huecos interiores seguros se interpolan; los contornos abiertos o que siguen la banda exterior permanecen abiertos. No se generan paredes verticales ni fondo para crear un sólido cerrado.
- Un punto aislado extremo puede ser ruido o un pico real. El programa lo conserva si afecta a la selección geométrica; inspecciona el resultado por clasificación para decidirlo.
- Si `grid` produce menos caras y mejor continuidad en tu conjunto de datos, no conviene forzar `adaptive`; documenta la resolución grid elegida y compara el error con los datos fuente.

## Pruebas

```bash
python -m pip install -r requirements.txt
python -m pip install pytest
python -m pytest -q
```

La suite actual contiene 58 pruebas y cubre LAS sintético sin compresión, clases separadas, GLB solo con triángulos, interpolación de huecos interiores, preservación de límites exteriores, terreno inclinado, soporte Delaunay, perfiles de altura entre teselas, texturas hasta 4096 px, superficies curvas y presupuestos de vértices. `benchmarks/compare_tile_seams.py` permite comparar PLY exportados de dos tiles reales.

## Licencia

MIT. El procesamiento es local; no se suben las nubes a ningún servicio.

## Filtro de faldones en el perímetro (2.10.0)

Tras construir cada malla y antes de reparar huecos, LAZ2MODEL examina las caras dentro de una banda próxima al perímetro de la tesela. Calcula una normal de referencia mediante la media ponderada por área de las caras interiores predominantemente orientadas hacia arriba y elimina solo las caras de esa banda cuya normal se desvía al menos el ángulo configurado respecto a dicha referencia. Así se buscan caras cuyo plano es casi perpendicular al plano medio de la superficie, típicas de faldones de borde. Las caras inclinadas interiores no se filtran por esta regla.

- `--edge-faldon-angle 75`: umbral angular en grados; se filtran caras con desviación mayor o igual aproximadamente a ese umbral. Debe estar entre 0 y 90 grados.
- `--edge-faldon-band 2.5`: anchura explícita de la banda en metros. Por defecto es automática: como mínimo la banda de borde calculada y 2 m en `adaptive`, o dos resoluciones en `grid`.
- `--no-edge-faldon-filter`: desactiva el filtro si la tesela contiene paredes o acantilados reales que deben conservarse.
- Los recuentos, la normal de referencia y el umbral efectivo se registran en `metadata.json` por clasificación como `edge_faldon_filter` y `tile_edge_policy`.

Ejemplo: `python -m laz2model convert entrada.laz -o salida --edge-faldon-angle 75 --edge-faldon-band 2.5`. El filtro es deliberadamente local al perímetro: no debe interpretarse como una eliminación general de paredes o taludes reales en el interior. En terrenos con acantilados o muros legítimos que llegan al borde, conviene inspeccionar la malla y ajustar el ángulo o la anchura.

## Interfaz web (GitHub Pages)

El repositorio incluye `web/`, una interfaz estática en español para visualizar varios GLB/GLTF, importar LAS/LAZ en el navegador, reconstruir superficies 2.5D por clasificación, aplicar mapas PBR y exportar mallas seleccionadas a GLB/PLY. Los parámetros avanzados de la CLI se pueden guardar como perfil JSON y comando Python.

### Publicación automática

1. Crea un repositorio vacío en GitHub y descomprime el ZIP del proyecto en tu equipo.
2. Desde la carpeta raíz, ejecuta `git init`, `git branch -M main`, `git add .`, `git commit -m "Añade LAZ2MODEL Studio"`, `git remote add origin https://github.com/USUARIO/REPOSITORIO.git` y `git push -u origin main`.
3. En **Settings → Pages**, configura **Source: GitHub Actions**.
4. Cada push a `main` comprueba sintaxis JavaScript, pruebas web y tests Python antes de desplegar `web/`.

La guía completa está en [`web/README-WEB.md`](web/README-WEB.md).

**Nota:** GitHub Pages no ejecuta el backend Python. La reconstrucción del navegador es una aproximación 2.5D ligera y la decodificación LAS/LAZ usa el nuevo parser beta de loaders.gl 5.0.0-beta.4, que documenta soporte LAS 1.4; por ser beta, conviene validar cada formato de punto y códec en archivos representativos. Para el pipeline completo, usa el comando Python que genera la interfaz. Los archivos de usuario se procesan localmente y no se suben al servidor.
