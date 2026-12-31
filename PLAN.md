# Plan de trabajo en tres fases: topología, bordes y validación

## Fase 1 — Auditoría de pipeline y correcciones seguras (completada en 2.8.0)

- Añadir métricas de topología antes y después del reparador por clasificación.
- Registrar bordes, vértices en la envolvente XY, saltos de altura, rechazos de soporte y parámetros grid.
- Proteger el perímetro exterior y evitar rellenos inseguros en polígonos cóncavos.
- Crear regresiones para agujeros cerrados, muescas exteriores y cierres artificiales.

## Fase 2 — Reconstrucción topológicamente consciente (implementada en 2.9.0)

- **`adaptive`:** separar degeneración/saltos geométricos de rechazos heurísticos de soporte. Las caras Delaunay no degeneradas rechazadas solo por el soporte, que estén en una región interior y no toquen el casco convexo de la nube, pueden recuperarse como interpolación desde puntos seleccionados. Las caras junto al casco convexo se mantienen abiertas para no extrapolar ni tapar vacíos exteriores.
- **`grid`:** separar los huecos interiores del raster de las celdas vacías conectadas con el exterior. Todos los vacíos interiores se interpolan mediante perfiles por filas/columnas; las zonas exteriores al dominio raster quedan vacías. Si la superficie es un plano, la interpolación recupera el plano de prueba con error numérico inferior a la tolerancia del test.
- **Alturas:** las diferencias locales de Z ya no provocan eliminación de caras grid completas. Se evita el coarsening excesivo donde el relieve varía, conservando las celdas válidas para evitar agujeros inducidos por un filtro de altura.
- **Bordes de tile:** el pipeline calcula los límites originales XY desde la cabecera LAZ/LAS y define un margen automático (ajustable con `--tile-edge-margin`). Bucles que siguen la banda de borde se dejan abiertos. No se crean paredes laterales, tapa ni fondo; no se extrapola más allá del footprint observado.
- **Rellenador final seguro:** rellena ciclos interiores cerrados y simples; no usa un abanico de emergencia para polígonos cóncavos cuando puede cruzar la concavidad. Contornos abiertos, no-manifold o inseguros se reportan, no se inventan.

Criterios de aceptación sintéticos: hueco raster interior rellenado con interpolación, celdas exteriores no rellenadas, ciclos cercanos al borde del tile sin tapa, cambios bruscos de altura conservados y cero paredes laterales/fondo creados por el pipeline.

## Fase 3 — Validación, métricas y entrega (implementada con datos sintéticos en 2.9.0; LAZ real pendiente)

- Ampliar métricas por clase antes/después: aristas de borde, perfiles de los cuatro lados del tile, saltos Z y número de ciclos rellenados o caras restauradas.
- Añadir `benchmarks/compare_tile_seams.py` para leer PLY binarios exportados, comparar perfiles Z de lados contiguos, calcular diferencia máxima/P95/media y devolver códigos de salida por discrepancia.
- Ejecutar la suite regresiva, el pipeline LAS sin compresión en ambos métodos, inspección de CLI y prueba de extracción limpia del ZIP.
- Incluir umbrales de diferencia de altura opcionales en la herramienta QA, para que dos teselas se puedan comparar objetivamente sin que el script las modifique ni las fusione.

La validación de conversión completa del LAZ comprimido real sigue pendiente en este entorno porque `laspy/lazrs` no está instalado y no se puede descargar desde PyPI. Por ello, la fase 3 queda validada en los casos sintéticos y en el pipeline LAS sin compresión, pero la comprobación visual y las métricas con dos tiles reales deben ejecutarse donde se disponga del decodificador LAZ.

## Política de huecos y límites

La solución distingue tres casos:

1. **Hueco interior acotado y seguro:** se rellena interpolando a partir del borde o se restauran caras interiores de una triangulación ya definida.
2. **Ausencia de datos conectada al contorno exterior o alineada con la banda de borde:** permanece abierta. Es preferible no inventar una pared o una gran superficie extrapolada que deformaría la unión con la tesela vecina.
3. **Cadena abierta/no-manifold o contorno cóncavo inseguro:** se registra, pero no se tapa automáticamente si no existe una triangulación segura.

El modelo es una superficie 2.5D por clasificación, `z=f(x,y)`. Los huecos rellenados son estimaciones, no medidas recuperadas, y no resuelven fachadas verticales ni superficies superpuestas en el mismo XY.

## Ejemplos de ejecución

```powershell
python -m laz2model convert tile_a.laz -o tile_a_out --method grid --resolution 1 --tile-edge-margin 1.5
python -m laz2model convert tile_b.laz -o tile_b_out --method adaptive --tile-edge-margin 1.5
python benchmarks/compare_tile_seams.py tile_a_out/classes/class_02_ground_mesh.ply tile_b_out/classes/class_02_ground_mesh.ply --side-a east --side-b west --bounds-a XMIN_A YMIN_A XMAX_A YMAX_A --bounds-b XMIN_B YMIN_B XMAX_B YMAX_B --edge-tolerance 1 --max-z-difference 0.25 --json-out seam.json
```

`XMIN_*`, etc. son marcadores que deben sustituirse por límites reales del LAS/LAZ original. La herramienta QA no modifica los modelos.

---

# Plan técnico — LAZ2MODEL 2.5.0

## Objetivo

Convertir una nube LAS/LAZ clasificada en capas de malla 3D con pocas caras, preservando la geometría observada, los atributos de color y las separaciones por clasificación. El GLB final contiene exclusivamente triángulos; los puntos originales solo se usan para la reconstrucción y la validación.

## Diagnóstico de la versión 2.1

Los resultados de uso real revelaron tres defectos estructurales:

1. Cada nodo con más de `adaptive_max_leaf_points` se dividía **antes** de comprobar si era plano. Las hojas generaban sus propios vértices de contorno y ese exceso de particiones se acumulaba en zonas lisas.
2. El rango RGB P95–P05 confundía una variación gradual de color con un borde de alta frecuencia, forzando subdivisiones innecesarias.
3. El filtro `max Z - min Z <= max_edge_height` rechazaba triángulos que cubrían picos o pendientes reales, no solo discontinuidades inválidas.

Además, el filtro de soporte podía dejar abiertos huecos pequeños aun cuando una interpolación local resultaba razonable.

## Diseño de la versión 2.2

### 1. Selección de puntos geométrica primero

Cada nodo se ajusta a un plano local normalizado y se calcula su error vertical máximo. Solo se subdivide si el residuo supera la tolerancia configurada, existe detalle de color solicitado o la prueba multiescala detecta un área interna sin soporte. La cantidad de puntos controla la resolución de diagnóstico de soporte, pero ya no provoca por sí misma la división de una superficie lisa.

Las regiones suaves se representan mediante el contorno geométrico y los extremos de altura/residuo. Para nodos enormes se usan puntos extremos direccionales para evitar un casco convexo gigantesco. Las regiones cuyo error sigue siendo alto en el tamaño mínimo conservan los puntos observados.

### 2. Ajuste de color espacial

Si se activa `--preserve-color-detail`, se ajusta un gradiente de color a XY y se calcula el P95 del residuo. Se refina donde el color no queda explicado por una variación suave, no donde solo haya diferencia entre máximos y mínimos. Por defecto el color queda asignado a los vértices elegidos, pero no aumenta por sí solo el número de vértices.

### 3. Soporte y huecos

Un KD-tree contiene las coordenadas XY originales de cada clasificación. Los nodos suaves grandes se sondean a distintas escalas contra ese árbol; si una región interior carece de puntos próximos, el nodo se divide para representar mejor sus bordes. En triangulación, cada cara se comprueba por longitud, radio circunscrito y soporte original. La versión 2.3 añadió sondas baricéntricas adaptativas para caras largas, ya que las siete muestras iniciales podían saltarse una ausencia de datos que recorría una arista larga. El muestreo denso verifica el interior y cada arista por separado: una cara no se elimina por una única muestra anómala, pero una interrupción de soporte a lo largo de un lado sí puede mantener abierto un vacío grande.

Las sondas no forman una rejilla de reconstrucción, y la malla final continúa siendo una triangulación de representantes observados.

### 4. Picos y pendientes

`adaptive` ya no rechaza caras usando una diferencia Z absoluta entre vértices: ese criterio quitaba picos legítimos y caras de laderas. Los vacíos se gestionan por soporte espacial, no por una altura fija. El método `grid` mantiene su tratamiento de saltos locales y sigue disponible para conjuntos regulares.

### 5. Presupuesto y error

Si la selección supera `--max-adaptive-points`, se eleva la tolerancia interna en reintentos, sin pasar la tolerancia de usuario. Tras varios reintentos también se suaviza el criterio de subdivisión de color. Cuando no puede respetarse el presupuesto, el proceso falla explícitamente. La validación mide cobertura, error vertical máximo y P95 en una muestra determinista de la fuente. En 2.3, si falla solo la cobertura, se reduce el tamaño permitido de las zonas suaves en el siguiente intento; antes se repetían los mismos parámetros. `--validation-samples 0` desactiva de verdad la comprobación empírica.

### 6. Manejo de temporales en Windows

La lectura de cada clase se hace desde un `class_XXX.bin` temporal mapeado con `numpy.memmap`. La memoria mapeada ahora pertenece a una función pequeña que la cierra en `finally` tanto en el camino de éxito como si falla la triangulación, el presupuesto de vértices o la escritura. De esta forma la limpieza del directorio temporal no debería ocultar el error de malla original con `WinError 32`.

### 7. Comparación de métodos

`grid` rasteriza cada clasificación a una resolución fija y simplifica parches conformes dentro del límite de error; ofrece continuidad y recuento de caras predecible. `adaptive` evita una resolución XY global y puede concentrar vértices en la forma. En superficies regulares/planas, `grid` puede seguir ser más eficiente o producir una continuidad preferida. No se afirma que un método sea ganador universal; ambos se mantienen para pruebas lado a lado.

## Optimización de rendimiento en 2.5.0

El perfil cProfile de una superficie sintética rugosa de 32.400 puntos atribuyó aproximadamente el 78% del tiempo medido a triangulación/filtros, alrededor del 14% a selección adaptativa y el resto a consultas/compactación. Por ello, la mejora se centró primero en acelerar el trabajo numérico repetido y reducir arrays y consultas innecesarias, sin reemplazar la topología de malla ni suavizar datos.

- **Kernels de plano y color con Numba:** dos pasadas numéricas de ajuste de mínimos cuadrados se compilan con caché. El kernel calcula la misma fórmula centrada y normalizada; la implementación NumPy permanece como fallback.
- **Filtrado temprano por clasificación:** el lector calcula el histograma del bloque original y, si el subconjunto pedido representa menos del 90% de sus puntos, filtra las clases antes de escalar XYZ, construir RGB/NIR o extraer retornos. Los metadatos conservan recuentos de la fuente completa.
- **Atributos a demanda:** el pipeline especifica qué atributos requiere el modo de color. `height`/`classification` ya no hacen copias RGB, NIR, intensidad o retornos que no se utilizan.
- **Fast path de spool por clase:** cuando todas las entradas de un bloque pertenecen a la misma clase seleccionada, escribe sus columnas directamente al registro temporal. Evita la máscara de clase y las copias temporales que generaba el camino genérico.
- **Filtros por etapas:** solo se interroga el KD-tree sobre triángulos que rechazan los criterios baratos de longitud/radio/área; se evita muestrear caras que ya son válidas.
- **Menos overhead por nodo:** consultas KD-tree pequeñas no lanzan workers en paralelo, las coordenadas locales solo se construyen si se necesitan y el presupuesto evita reintentos idénticos.
- **Telemetría:** la metadata del flujo adaptativo registra tiempos de lectura/descompresión, mallado, exportación PLY/GLB y backend numérico.

El benchmark incluído `benchmarks/bench_adaptive.py` permite comparar backend NumPy/Numba con calentamiento JIT previo y hashes SHA-256 de vértices, caras y colores. Para el entorno de desarrollo, las medianas de 19.600 puntos mostraron aceleraciones 2,2–3,2× respecto al paquete 2.3.0 de referencia, sin diferencias de hash en los tres casos probados. Son mediciones sintéticas de mallado, no una promesa de factor idéntico al convertir cualquier LAZ.

## Arquitectura local

- Python 3.10+
- NumPy para los arrays y el procesamiento por bloques
- SciPy `cKDTree` para soporte espacial y `Delaunay` para triangulación
- `laspy[lazrs]` para LAZ comprimido; lector interno para cabecera y LAS sin comprimir
- Exportadores propios GLB y PLY sin dependencia de software 3D externo
- Archivos temporales por clasificación para mantener el flujo de lectura en bloques

## Pruebas necesarias

1. Plano denso: una región plana de muchos puntos debe colapsar sin fragmentación por cantidad.
2. Curvatura y picos: más vértices donde el residuo excede tolerancia; el vértice máximo debe pertenecer a una cara.
3. RGB: un gradiente suave no debe forzar subdivisiones; un borde de color sí cuando el usuario lo activa.
4. Huecos y soporte (histórico de 2.5): se filtra soporte espacial durante la reconstrucción; en 2.9 la recuperación de caras interiores, la interpolación grid y el reparador final usan además los límites originales de la tesela.
5. Temporales: el mmap debe quedar cerrado si el mesher lanza una excepción para permitir la eliminación del archivo en Windows.
6. Validación desactivada: `--validation-samples 0` no debe examinar accidentalmente todos los puntos.
7. Discontinuidades: no unir clases LAS; no introducir nube de puntos en GLB.
8. Presupuesto: no superar silenciosamente el máximo de vértices.
9. Pipeline: GLB/PLY válidos, clasificación y tolerancias registradas.

## Límite del modelo

La triangulación por clase es una superficie 2.5D `z=f(x,y)`. No reconstruye paredes verticales ni varias superficies a la misma coordenada XY. La tolerancia medida es relativa al rango Z de la clase y la validación de resultado usa una muestra, por lo que las métricas son empíricas.


## 2.6.0 — Texturizado RGB de malla de baja densidad

La geometría simplificada puede tener pocos vértices para mantener la forma con pocas caras; por eso el GLB ya no depende de la interpolación de `COLOR_0` para representar los detalles RGB. Cada clasificación con RGB fuente se rasteriza por separado a un mapa ortográfico XY: los RGB originales se agregan por texel, los texeles sin observaciones se rellenan con el color observado más cercano y se codifica como WebP con calidad configurable. La dimensión mayor está limitada a 1024 px por defecto y admite hasta 4096 px.

Los UV se calculan con los límites XY de la misma nube fuente usada para rasterizar: `u=(x-x_min)/(x_max-x_min)` y `v=(y_max-y)/(y_max-y_min)`, con 0.5 para dimensiones degeneradas y recorte a [0,1] en vértices de mallas grid que sobrepasan el bbox por un borde de celda. La convención coincide con glTF, donde (0,0) es la esquina superior izquierda.

El escritor GLB añade cada WebP como un `bufferView` alineado en el BIN, declara `mimeType=image/webp`, y referencia la imagen mediante `EXT_texture_webp`. Al no adjuntar un fallback PNG/JPEG, la extensión queda tanto en `extensionsUsed` como en `extensionsRequired`, evitando duplicar la textura en el archivo final. Los materiales texturizados usan `TEXCOORD_0` y omiten `COLOR_0` para que la muestra de textura no se multiplique por el RGB de vértice.

La textura se genera una vez por clasificación para que superficies coincidentes (por ejemplo suelo y tejado) no compartan un atlas ambiguo. En `adaptive` se reutiliza el spool que ya guarda XYZ/RGB originales; en `grid` se escribe un spool temporal compacto de los puntos seleccionados para evitar usar los colores agregados a la rejilla, y se elimina después de incrustar las texturas. Las imágenes `.webp` auxiliares se guardan bajo `textures/` para inspección, pero el GLB incluye sus propios bytes y no depende de esas rutas.


## Corrección adicional: faldones por normales de cara (implementada en 2.10.0)

1. Estimar una normal de referencia de la superficie usando las caras interiores no sospechosas, orientadas hacia arriba y ponderadas por área.
2. Definir una banda de borde desde la extensión XY de la tesela; la anchura puede fijarse con `--edge-faldon-band` o calcularse automáticamente.
3. Dentro de esa banda, eliminar caras cuya normal esté desviada al menos `--edge-faldon-angle` grados respecto a la normal de referencia (75° por defecto). La comparación usa el valor absoluto del producto escalar para no depender del winding de las caras.
4. Registrar las caras candidatas/eliminadas y la normal estimada en `metadata.json`; después ejecutar los diagnósticos topológicos y la reparación de huecos interiores.
5. Validar con una superficie plana, una cara casi perpendicular al borde, un talud interior pronunciado y datos reales. Las pruebas sintéticas verifican los tres primeros casos; la validación con LAZ real debe ejecutarse en el entorno que disponga del decodificador LAZ.

**Limitación deliberada:** una pared o acantilado real que toque el perímetro y tenga una normal casi perpendicular a la superficie media también puede ser eliminado. En ese caso debe reducirse la anchura de la banda, aumentar el ángulo umbral o desactivar el filtro con `--no-edge-faldon-filter`.
