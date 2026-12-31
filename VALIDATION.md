# Validación LAZ2MODEL Studio — hotfix web (31-12-2026)

## Resultados

- `npm --prefix web run check`: aprobado; comprobada sintaxis de `app.js`, `mesh-core.js` y `glb-optimizer.js`.
- `npm --prefix web test`: **12/12 pruebas aprobadas**, incluyendo parseo/escritura GLB, reemplazo de texturas, `EXT_texture_webp` requerido, compactación del bloque BIN y referencias estables a `bufferViews`.
- `python -m pytest -q`: **58/58 pruebas aprobadas**.
- La suite web también comprueba que la importación de loaders.gl sea diferida y que el importmap no use la ruta antigua `@loaders.gl/core@5.0.0-beta.4/api?bundle`.

## Límites de la validación

El entorno de construcción no ejecuta un navegador conectado al CDN, así que no he podido probar una importación real LAS/LAZ desde `esm.sh` ni medir con un modelo del usuario la proporción exacta de ahorro WebP. La optimización GLB se prueba con contenedores sintéticos y una función de codificación WebP sustituida por datos de prueba. En producción, el tamaño depende de las texturas de origen y del soporte del navegador para `canvas.toBlob('image/webp')`.

Los GLB optimizados incluyen `EXT_texture_webp` en `extensionsUsed` y `extensionsRequired`, sin fallback PNG/JPEG; esto es válido para glTF y reduce el duplicado de imágenes, pero exige un visor compatible. La interfaz permite desactivar la optimización para priorizar interoperabilidad.


---

# Validación — LAZ2MODEL 2.9.0

## Resultado de fases 2 y 3

- **58 pruebas automatizadas aprobadas** en el árbol de trabajo (`python -m pytest -q`). Se debe repetir la suite después de extraer el ZIP final antes de la entrega.
- Compilación con `python -m compileall -q laz2model benchmarks tests` y comprobación de la ayuda de CLI.
- Pipeline LAS sintético sin compresión ejecutado en ambos métodos (`adaptive` y `grid`), con métricas de reparación/topología por clase y archivos PLY/GLB.
- La prueba de grid crea un vacío interior 5×5 en un plano inclinando; la interpolación por fila/columna recupera las alturas con error inferior a 1e-5 y no deja celdas fuera del dominio rellenadas.
- La prueba de borde crea un ciclo cerca del footprint original, pero dentro del bbox de la malla; el margen fuente lo clasifica como borde exterior y no añade caras.
- La prueba de regresión para adaptación/grid comprueba que la reparación informa límites fuente, margen efectivo y que no se genera una base o paredes.
- La utilidad `benchmarks/compare_tile_seams.py` se prueba con dos PLY sintéticos cuyas cotas difieren 0,75 m; con un máximo permitido de 0,5 m devuelve el código de salida 2 y conserva las estadísticas en JSON.
- Otros tests cubren recuperación de caras interiores no degeneradas filtradas por soporte en Delaunay, preservación de la frontera convexa, WebP/UV, texturas hasta 4096 px y consistencia del formato GLB/PLY.

## Inspección del LAZ de ejemplo y límite de ejecución real

Se pudo inspeccionar la cabecera del archivo comprimido `PNOA_2023_ARA_676-4619_H30_NPC02.laz`: LAS 1.4, formato de punto 8, 10.140.059 puntos, escala de 1 mm, extensión aproximada X=676000..676999.999, Y=4618000..4618999.999 y Z=236,091..300,653 m, CRS ETRS89 / UTM zona 30N (EPSG:25830).

El entorno de validación no contiene `laspy/lazrs` y no dispone de acceso a PyPI para instalar el decoder LAZ. Por ello, no se ejecutó una conversión completa del archivo comprimido real ni una comprobación visual de sus teselas. La validación presente corresponde al pipeline LAS sintético sin compresión, mallas geométricas construidas directamente y la herramienta de QA de seams. La evaluación en una pareja de LAZ reales queda pendiente en una instalación local que pueda descomprimir ambos archivos.

## Interpretación y límites

La reparación apunta a los huecos interiores acotados, mientras que las cadenas abiertas y la ausencia de datos que se conecta con el contorno de la tesela se dejan abiertos deliberadamente para no inventar paneles ni extrapolar más allá del tile. El relleno interior interpola elevaciones; no reconstruye mediciones que no existen. `compare_tile_seams.py` evalúa discrepancias de perfiles, pero no ajusta alturas, suelda vértices ni altera mallas. Un salto de Z puede ser un artefacto de reconstrucción o una diferencia real entre las mediciones de origen.

La superficie reconstruida sigue siendo 2.5D por clasificación. Fachadas verticales, puentes con varios niveles XY y superficies superpuestas necesitan otro tipo de reconstrucción.

---

# Informe de validación — LAZ2MODEL 2.6.0

## Resultado histórico de la optimización 2.5.0

Ejecutado desde el directorio del proyecto:

```text
python -m compileall -q laz2model
PYTHONPATH=. python -m pytest -q
34 passed
```

También se ejecutó `python -m compileall -q laz2model`, se verificó la ayuda de CLI y se generaron de nuevo los artefactos de prueba. El GLB sintético se abre como glTF 2.0 y contiene únicamente primitivas trianguladas (`mode=4`). Los PLY de clase se leen como mallas.

## Validación de rendimiento (2.5.0)

Se midió el mallador sobre nubes sintéticas cuadradas de 140 × 140 (19.600 puntos), con la misma tolerancia, hoja mínima/máxima y presupuesto. El modo 2.3.0 (NumPy) se comparó con 2.5.0 (Numba/JIT); los hashes de `vertices`, `faces` y `colors` coincidieron exactamente en los tres casos.

| Caso | 2.3.0 NumPy (mediana) | 2.5.0 Numba (mediana) | Aceleración | Resultado |
|---|---:|---:|---:|---|
| Plano | 0,06335 s | 0,01994 s | 3,18× | 4 vértices / 2 caras |
| Curva | 0,91855 s | 0,35842 s | 2,56× | 7.367 vértices / 14.453 caras |
| Rugosa | 0,89527 s | 0,41305 s | 2,17× | 19.600 vértices / 38.642 caras |

La compilación inicial se excluyó de la medición del mallador y sucede una sola vez por firma del kernel; Numba almacena sus binarios en la caché local cuando la plataforma lo permite. El benchmark es sintético y solo mide mallado, no lectura LAZ ni escritura PLY/GLB. Un script reproducible está en `benchmarks/bench_adaptive.py`; puede ejecutar `--compare-backends` para comparar el backend NumPy de reserva con Numba en la máquina del usuario y confirmar hashes idénticos en el conjunto sintético generado.

Como control de escala, una prueba adicional de 62.500 puntos (250×250), con Numba ya caliente, midió 1,459 s en una superficie curva (20.778 vértices/41.063 caras) y 1,775 s en una superficie rugosa (62.500 vértices/124.002 caras). Es solo tiempo de construir y filtrar la malla, sin LAZ, escritura ni GLB; el número de vértices retenidos explica buena parte de la diferencia.

El lector de LAS añade pruebas para filtrado temprano de clases: en un bloque con clases 2 y 6, se materializan solo las coordenadas/atributos de la clase solicitada, mientras el total de puntos y el histograma de clases conservan todos los retornos de origen. Se verifican también los flags que omiten RGB/NIR/intensidad/retornos no usados.

### Microbenchmark del lector y filtrado temprano

En un LAS sintético sin compresión con 500.000 puntos y clases 2/6 distribuidas en 200.164/299.836 registros, `benchmarks/bench_reader.py` comparó tres mediciones por modo después de calentar ambos caminos y alternar el orden. Para `--classes 2 --color-by rgb --chunk-size 200000`, la mediana pasó de **0,034967 s** (materializar todos los atributos y puntos) a **0,029817 s** (filtrado por clase antes de escalar/materializar), un factor de **1,173×**. El modo optimizado materializó 200.164 puntos, pero reportó exactamente el mismo histograma completo. La medición excluye mallado, spool, descompresión LAZ y exportación; sus resultados son de referencia para la fase de lector, no una proyección directa del tiempo total.

Además, se añadió una comprobación de igualdad elemento a elemento para XYZ, clasificación, intensidad, RGB, NIR y número de retorno: filtrar temprano mantiene los valores y el orden exactos de los puntos seleccionados.

## Casos relevantes para el incidente reportado

- **Hueco de un solo triángulo / sonda aislada:** la prueba unitaria simula una sonda gruesa no soportada, seguida de una malla de sondas baricéntricas densas y soportadas. La cara se conserva; una única muestra anómala no debe crear una perforación.
- **Vacío de datos grande:** un hueco sintético de 7×7 permanece abierto. La prueba también confirma que un hueco pequeño de 3×3 se puede rellenar según el umbral de interpolación configurado.
- **Soporte en caras largas:** las caras cuyo tamaño es grande respecto al espaciado local reciben un muestreo baricéntrico adaptativo. Se comprueba cada arista por separado además de la cobertura global e interior.
- **Cierre del archivo temporal:** una prueba provoca deliberadamente una excepción dentro del mesher y verifica que el handle de `numpy.memmap` esté cerrado antes de borrar `class_002.bin`. En Windows esto evita que el `WinError 32` al limpiar temporales oculte el error original.
- **`--validation-samples 0`:** ahora produce `sample_count=0` y marca la cobertura como no evaluada (`null`), sin comprobar accidentalmente toda la nube.
- **Reintento por cobertura:** la estrategia reduce el tamaño permitido de los parches suaves en el siguiente intento cuando la validación detecta puntos originales sin cara, en lugar de repetir el mismo parámetro.

## Regresiones cubiertas

La suite incluye LAS sintético sin compresión, clases separadas, GLB solo con triángulos, plano denso, gradiente RGB suave, borde RGB, superficie curva, pico de altura, huecos pequeños/grandes, selección de clases, tolerancias por clase, presupuesto de vértices, salida PLY/GLB y limpieza del mmap en una excepción.

## Qué significa el cambio del filtro

En las versiones previas, el resultado dependía de siete muestras fijas por triángulo y se rechazaba una cara si no pasaba el criterio rígido de soporte. En superficies de muestreo irregular, una sola sonda podía eliminar una cara completa. El nuevo procedimiento usa esas siete sondas como prueba inicial y, en caras largas, añade una malla baricéntrica con un paso similar al espaciado de los datos. La cara se mantiene solo si el soporte del interior y de cada arista es suficientemente consistente. Es un criterio heurístico contra falsos agujeros; no es una demostración matemática de topología para todos los patrones LiDAR.

## Error WinError 32

La ruta anterior mantenía vivo el `numpy.memmap` al entrar en la limpieza del directorio temporal si el procesado de la clase lanzaba una excepción. Windows no siempre permite borrar un archivo mientras sigue mapeado y la limpieza podía reemplazar el error real por:

```text
[WinError 32] El proceso no tiene acceso al archivo porque está siendo utilizado por otro proceso
```

Ahora el mmap se cierra explícitamente en `finally`. Si hay otro problema (por ejemplo, el presupuesto de vértices es insuficiente), se debe mostrar el mensaje original y no el error secundario de limpieza. La prueba comprueba el cierre del handle, aunque no sustituye una ejecución en el Windows del usuario.

## Archivo LAZ real

Este contenedor no tiene instalados `laspy/lazrs` y no ha podido acceder a PyPI. Por ello no se ha ejecutado aquí una conversión completa del LAZ comprimido adjunto ni del archivo local `PNOA_2023_ARA_664-4614_H30_NPC02.laz` que aparece en el mensaje del usuario. La validación de esta entrega es de código, pruebas geométricas sintéticas y pipeline LAS sin compresión; no afirma que el resultado adaptativo de la nube real haya quedado visualmente perfecto.

Para confirmar en el ordenador del usuario, ejecutar primero con validación activada:

```powershell
.venv\Scripts\python.exe -m laz2model convert "C:\Users\juanl\Downloads\LIDAR map\PNOA_2023_ARA_664-4614_H30_NPC02.laz" -o "C:\Users\juanl\Downloads\LIDAR map\modelo_3d_adaptive_23" --method adaptive --mesh-classes 2 --max-error-percent 1 --max-adaptive-points 25000 --adaptive-max-leaf-points 8192 --validation-samples 20000 --color-by rgb --chunk-size 2000000
```

Si vuelve a fallar, el error que se muestre ahora debería ser la causa real. Revisar `metadata.json` (`filter_rejections`, `validation.coverage_percent`, `faces_after_filter`, `adaptive_splits`) y el informe por clase. Para producción, mantener `grid` como alternativa si conserva mejor continuidad y precisión en esa nube.


## Validación de texturas WebP y UV — 2.6.0

- Suite de regresión actual: **40 pruebas aprobadas** (`python -m pytest -q`). También pasa `python -m compileall -q laz2model tests benchmarks` y se verificó la ayuda de CLI para `--texture-size`, `--texture-quality` y `--no-texture`.
- Se agregó una prueba de orientación que coloca cuatro colores diferentes en los extremos norte-oeste, norte-este, sur-oeste y sur-este; comprueba que la textura y los UV coinciden y que no se invierte verticalmente la imagen.
- Suite de regresión previa: 39 pruebas aprobadas en la primera iteración de esta entrega; la prueba de orientación elevó el total a 40.
- El test de extremo a extremo lee directamente las cabeceras GLB, extrae cada `bufferView` de imagen del chunk BIN y compara byte por byte con el archivo `.webp` sidecar.
- Pillow vuelve a abrir las texturas y confirma formato WebP, dimensiones acotadas por `--texture-size` y color promedio esperado para RGB sintético.
- Cada primitiva texturizada contiene `TEXCOORD_0` de tipo `VEC2` y no `COLOR_0`; las UV son finitas, están en [0,1] y coinciden con la proyección XY respecto al bbox de puntos originales.
- Se validó el mismo flujo para `adaptive` y `grid`; no quedan directorios temporales de textura después de una conversión correcta. Repetir con `texture_enabled=False` elimina texturas viejas y vuelve a material por vértice.
- Prueba manual adicional: el GLB con dos imágenes embebidas fue cargado como escena por Trimesh; ambas geometrías expusieron visuales de textura con UV de forma `(N,2)` y la imagen se decodificó como WebP.

Estas son pruebas sintéticas. No se ha procesado el LAZ real adjunto en este contenedor, de modo que aún no hay una medición de tamaño visual/calidad sobre el archivo PNOA original.


## Texturas PBR 2.11.0

- Confirmado: cada clase texturizada incrusta albedo, ORM y normal map WebP en el GLB.
- Confirmado: el material referencia albedo mediante `baseColorTexture`, ORM mediante `metallicRoughnessTexture` y `occlusionTexture`, y normal map mediante `normalTexture`.
- Confirmado: los sidecars WebP se escriben y sus rutas aparecen en metadata.
- ORM usa canales R=AO aproximada, G=roughness 0.86, B=metalness 0; el normal map se deriva del campo de altura de puntos originales.
- `PYTHONPATH=. python -m pytest -q`: 58 passed.
