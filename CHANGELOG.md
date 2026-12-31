## Web 1.0.4 — orientación de textura y edición de mallas (31-12-2026)

- Corrige la orientación vertical de las CanvasTexture del modo web: la convención UV V-up se alinea ahora con las filas del canvas cuyo origen está arriba a la izquierda. Afecta al albedo generado, ORM y normal maps.
- Añade edición por malla de nombre, visibilidad, posición, rotación, escala, color, rugosidad, metalicidad, opacidad, tamaño de punto, wireframe, sombreado plano y doble cara, cuando el material admite la propiedad.
- Añade inversión UV por ejes U/V para modelos importados con una convención de textura diferente; clona geometría compartida antes de editar UV y guarda la base para que el ajuste sea reversible.
- Añade enfocar malla, aislamiento reversible, restablecimiento de transformación/material, recálculo de normales y eliminación de una malla solo de la escena.
- Añade tamaños de encuadre al inspector y pruebas unitarias de la transformación de coordenadas UV.
- Suite de regresión web incluye pruebas de inversión UV y de la convención de CanvasTexture.

# Changelog

## Web hotfix 1.0.3 — decodificador LAS integrado en el build (31-12-2026)

- Sustituye las importaciones runtime desde `esm.sh` por dependencias npm versionadas y empaquetadas localmente con Vite.
- Añade una compilación multipágina para `index.html` y `documentation.html`, con `base: './'` para funcionar tanto en dominios personalizados como en rutas de repositorio de GitHub Pages.
- Publica `web/dist/` desde GitHub Actions; el workflow instala dependencias, ejecuta tests y compila antes del deploy.
- Preprecarga el parser LAS/LAZ de loaders.gl al importar una nube y mejora el diagnóstico si falta un chunk del build desplegado.
- Mantiene la carga diferida del decodificador: los fallos al importar LAS/LAZ no bloquean la funcionalidad de GLB.

## Web hotfix — importación de módulos y GLB compacto (31-12-2026)

- Corrige la ruta CDN `@loaders.gl/core@5.0.0-beta.4/api?bundle` que respondía 404; usa la entrada raíz del paquete documentada por loaders.gl.
- Carga el decodificador LAS/LAZ bajo demanda y muestra errores en la acción de importación sin bloquear el resto del visor.
- Añade `web/glb-optimizer.js`: re-codifica texturas albedo/ORM/normales a WebP con calidad por rol, sustituye los bytes originales en sus `bufferViews` y los recompone de forma alineada para reducir el GLB sin guardar una copia PNG/JPEG.
- Usa `EXT_texture_webp` como extensión requerida sin fallback redundante y solo conserva la optimización si el archivo final es más pequeño.
- Reduce el tamaño PBR y textura web predeterminado a 512 px y añade presets de compresión equilibrada, compacta y alta calidad.
- Añade pruebas de round-trip y de optimización GLB. Suite web actual: 12 pruebas aprobadas.


## 2.11.0 — Texturas PBR embebidas en GLB

- Mantiene la textura albedo WebP RGB y añade un mapa ORM WebP lossless por clase (R=ambient occlusion aproximada, G=roughness, B=metalness).
- Añade un normal map tangente WebP lossless generado a partir del gradiente del campo de altura rasterizado desde los puntos originales.
- Incrusta las tres imágenes en `model.glb` y conecta `baseColorTexture`, `metallicRoughnessTexture`, `occlusionTexture` y `normalTexture` en el material glTF.
- Exporta sidecars de los tres mapas en `textures/` y registra canales, método y rutas en `metadata.json`.
- Documenta las limitaciones: roughness/metalness no se miden en LAS/LAZ; AO es aproximado y los mapas usan proyección plana XY.
- Suite de regresión: 58 pruebas aprobadas.


## 2.10.0 — Filtro geométrico de faldones en el borde

- Añadido `remove_edge_faldon_faces`: detecta caras dentro de una banda de borde cuya normal se desvía al menos el ángulo configurado respecto a la normal media ponderada de las caras de superficie.
- El filtro se ejecuta en `adaptive` y `grid` después de crear la malla y antes de diagnosticar/reparar huecos. Solo actúa en la banda del perímetro para no eliminar taludes interiores.
- Nuevas opciones `--edge-faldon-angle`, `--edge-faldon-band` y `--no-edge-faldon-filter`; metadatos por clasificación incluyen recuentos, normal de referencia y parámetros efectivos.
- Añadidas pruebas sintéticas para eliminar una cara casi perpendicular en el borde, preservar una cara abrupta interior y no alterar una superficie plana.

## 2.9.0 — Fases 2 y 3: reconstrucción consciente del dominio y QA de teselas

- En `adaptive`, recupera caras Delaunay no degeneradas rechazadas solo por criterios de soporte en regiones interiores aptas para interpolación; las caras cerca del casco convexo exterior se dejan sin recuperar.
- En `grid`, identifica huecos interiores y los interpola por filas/columnas; las celdas vacías conectadas con el exterior del raster permanecen vacías, evitando extrapolar el contorno de la tesela.
- Evita eliminar cuadriláteros válidos solo porque tengan una gran variación de altura; limita la simplificación/coarsening en zonas de relieve más fuerte.
- Añade política de borde basada en límites XY del archivo fuente y `--tile-edge-margin`; los bordes exteriores quedan abiertos y no se crean paneles laterales ni fondo.
- Amplía las métricas de topología para medir perfiles en los cuatro bordes, vértices cercanos al contorno fuente, saltos de altura y resultado del reparador por clasificación.
- Añade `benchmarks/compare_tile_seams.py`, que compara perfiles de Z de dos PLY vecinos con tolerancia coordenada y un umbral opcional de discrepancia.
- Suite de regresión: 56 pruebas aprobadas en el entorno de desarrollo y pipeline sintético. No se ha ejecutado una conversión completa del LAZ comprimido real porque `laspy/lazrs` no están instalados en este entorno.


## 2.8.0 — Fase 1: auditoría topológica y bordes seguros

- Añadidas métricas de topología antes/después del reparador por clasificación.
- Los informes registran aristas de borde, vértices de borde, puntos sobre la envolvente XY y saltos de altura en aristas.
- El relleno evita ciclos que tocan la envolvente XY de la tesela, para no cerrar accidentalmente los bordes.
- Eliminado el fallback de triangulación en abanico para polígonos cóncavos no resueltos; se informa del caso en vez de inventar una superficie potencialmente incorrecta.
- Añadidas regresiones para muescas abiertas en borde y agujeros interiores cerrados.

## 2.7.0 — Reparación topológica y texturas 4096

- Añade una etapa de reparación topológica compartida por `adaptive` y `grid`, ejecutada antes de exportar PLY, generar UV/texturas y exportar el GLB.
- Rellena bucles interiores cerrados con triangulación de contorno; conserva el perímetro exterior para que la malla siga siendo una superficie abierta y no un sólido inventado.
- Los triángulos añadidos heredan el color a partir del contorno cuando se crea un vértice central; las texturas se reproyectan después e incluyen todos los vértices nuevos.
- Registra `hole_repair` por capa: bucles detectados/rellenados, triángulos y vértices añadidos, y número de triangulaciones de último recurso.
- Amplía `--texture-size` de un máximo de 1024 a 4096 px, manteniendo 1024 como valor predeterminado.
- Convierte los acumulados RGB por bloques y rellena texeles vacíos fila a fila para evitar varias copias enormes en una textura 4096×4096.
- Añade pruebas de hueco triangular, hueco rectangular, hueco cóncavo, clases desconectadas, clase suelo sin punto interior y aceptación de textura 4096.

## 2.6.0 — Texturas RGB WebP y UV



- Genera una textura RGB WebP por clasificación desde los puntos originales de esa capa; la mayor dimensión es configurable hasta 1024 px y usa compresión WebP con calidad configurable.
- Añade UV `TEXCOORD_0` por proyección plana XY, derivados de la misma extensión espacial usada para rasterizar la textura (UV glTF con origen superior izquierdo).
- Incrusta las imágenes como bufferViews dentro de `model.glb` usando `EXT_texture_webp` requerida, sin dependencias de imágenes externas ni fallback duplicado.
- Los materiales GLB texturizados omiten `COLOR_0` para evitar multiplicar la textura por los colores por vértice; los PLY conservan atributos de color por vértice.
- Soporta ambos métodos de reconstrucción (`adaptive` y `grid`), con temporales por clase, metadatos de dimensiones/tamaño/ocupación UV y reporte del tiempo de generación de texturas.
- Añade `--texture-size`, `--texture-quality` y `--no-texture`; los resultados antiguos `.webp` se limpian al repetir una conversión.
- Suite de 40 pruebas aprobadas, incluida extracción de las imágenes WebP directamente del BIN de GLB, validación de UV frente a XY, prueba de color RGB y ejecución del método grid.


## 2.5.0

- Compila los kernels calientes de ajuste de plano y color con Numba JIT y caché; NumPy sigue disponible como fallback de compatibilidad.
- Filtra clases seleccionadas antes de escalar XYZ y materializar RGB/NIR, evitando grandes arrays de clases que no se van a modelar. Los contadores del informe siguen describiendo el archivo completo.
- Añade un fast path de spool cuando un bloque pertenece a una única clase: evita máscaras booleanas y arrays temporales al preparar los registros binarios.
- El lector y pipeline solo extraen RGB, NIR, intensidad y números de retorno cuando el modo de color los necesita.
- El muestreo de soporte espacial se ejecuta solo sobre caras que rechazan los filtros geométricos baratos; además se conservan consultas seriales para nodos pequeños y se reducen asignaciones intermedias.
- Registra tiempos por fase en `metadata.json` para distinguir lectura/descompresión, mallado, PLY y GLB.
- Añade `benchmarks/bench_adaptive.py` para comparar NumPy/Numba, reportar hashes y reproducir los microbenchmarks; `benchmarks/bench_reader.py` mide el beneficio de filtrar clases/atributos temprano en un LAS/LAZ propio.
- En un LAS sintético de 500.000 puntos, la lectura/materialización de un 40% de puntos pasó de 0,03497 s a 0,02982 s (1,17×), con histograma completo idéntico; esta cifra no incluye mallado ni LAZ comprimido.
- En 19.600 puntos sintéticos la implementación 2.5.0 midió 2,17–3,18× más rápida que la base 2.3.0 y produjo hashes idénticos de vértices, caras y colores en planos, curvas y superficies rugosas.
- Añade regresiones para lectura con filtro temprano de clases, atributos opcionales y métricas de rendimiento.
- Suite completa: 34 pruebas aprobadas.

## 2.3.0

- Evita agujeros de un solo triángulo en superficies continuas usando sondas baricéntricas adaptativas para caras largas, con soporte separado para el interior y cada arista.
- Las caras largas solo se conservan cuando las sondas densas están respaldadas por la nube original; la prueba mantiene abierto el vacío sintético grande y rellena solo el pequeño.
- La validación de cobertura ahora reduce el umbral espacial en reintentos siguientes en vez de repetir idénticos parámetros.
- `--validation-samples 0` desactiva realmente la validación empírica y los informes lo identifican sin reportar falsamente una cobertura de 0%.
- El procesamiento por clase cierra explícitamente la memoria mapeada en un `finally`, evitando que `WinError 32` oculte una excepción original al eliminar temporales en Windows.
- Añade pruebas para soporte tolerante a una sonda aislada, preservación de vacíos grandes, semántica de validación desactivada y cierre del mmap ante errores.
- Suite completa: 28 pruebas aprobadas.

## 2.2.0

- La subdivisión evalúa primero el residuo geométrico; un nodo plano no se divide solo por contener más puntos que el antiguo umbral de hoja.
- Sustituye el rango RGB P95–P05 por residuo frente a gradiente espacial para detectar detalle de color real. `--preserve-color-detail` pasa a ser opt-in.
- Añade sondas multiescala de soporte en nodos suaves para detectar huecos grandes antes de colapsarlos; los huecos pequeños pueden interpolarse, los grandes permanecen abiertos.
- Elimina el filtro adaptativo de salto Z absoluto que podía quitar picos y pendientes observados. El soporte espacial sigue filtrando caras que cruzan vacíos.
- El presupuesto de vértices relaja la tolerancia interna solo hasta la tolerancia configurada y reporta reintentos.
- Añade tests de gradiente RGB, preservación de pico y diferencias entre huecos pequeños y grandes.
- Conserva `--method grid`, que puede ser preferible para terrenos regulares; la documentación recomienda comparar ambos con métricas por clase.

## 2.1.0

- El método adaptativo pasa a ser el método predeterminado; el método de rejilla se mantiene como alternativa de compatibilidad.
- Selección de puntos por árbol k-d, ajuste de plano local, contraste RGB/intensidad y representación de extremos geométricos.
- Soporte de triángulos medido contra la nube original completa de cada clase, no solo contra los vértices simplificados.
- Siete sondas espaciales por triángulo para evitar cerrar huecos grandes mientras se conservan caras extensas en zonas densamente observadas y suaves.
- Métricas ampliadas de validación, cobertura, reducción de caras y caras no soportadas.
