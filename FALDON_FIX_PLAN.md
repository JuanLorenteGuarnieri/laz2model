# Plan e implementación: eliminar faldones por orientación de caras

## Objetivo
Eliminar caras de la franja perimetral cuyo plano es casi perpendicular al plano medio de la superficie, porque son candidatas a formar faldones artificiales. No se pretende rellenar huecos ni eliminar todos los triángulos inclinados: el criterio es angular y está limitado a la banda exterior.

## Diagnóstico del código
Las versiones previas dejaban abiertos ciertos ciclos de borde durante la reparación de huecos, pero no filtraban las caras ya trianguladas. Por eso un triángulo con una normal casi horizontal podía sobrevivir a la reconstrucción y formar un faldón aunque no se generasen paredes laterales explícitas.

## Solución implementada en 2.10.0
1. Después de crear la malla, calcular normales unitarias y áreas de todas las caras.
2. Identificar caras de borde si cualquiera de sus vértices está dentro de la banda XY respecto a los límites de la tesela fuente.
3. Estimar la normal media de referencia a partir de caras interiores no sospechosas, predominantemente orientadas hacia arriba y ponderadas por área. Si hay muy pocas caras interiores, usar las caras válidas ascendentes disponibles.
4. Comparar la normal de cada cara de borde con la referencia mediante el valor absoluto del producto escalar, por lo que la decisión no depende del sentido de winding. Eliminar las caras de borde cuya desviación angular alcanza el umbral (75° por defecto).
5. Ejecutar a continuación las métricas topológicas y la reparación de huecos interiores. Registrar caras candidatas/eliminadas, normal de referencia y parámetros efectivos en `metadata.json`.
6. Aplicar el mismo procedimiento a `adaptive` y `grid`.

## Parámetros
- `--edge-faldon-angle 75`: umbral de desviación angular en grados, estrictamente entre 0 y 90.
- `--edge-faldon-band 2.5`: anchura explícita en metros. Por defecto es automática: como mínimo la banda perimetral calculada y 2 m en `adaptive`, o dos resoluciones en `grid`.
- `--no-edge-faldon-filter`: desactiva el filtro.

## Pruebas ejecutadas
- Cara de borde con normal casi perpendicular eliminada.
- Cara igualmente abrupta en el interior conservada.
- Superficie plana conservada sin cambios.
- Suite de regresión: 58 pruebas aprobadas.
- Ayuda de CLI, compilación y extracción limpia validadas.

## Riesgos y límites
Una pared, acantilado o talud real que llegue al borde puede cumplir el mismo criterio angular y ser eliminado. En ese caso, reducir `--edge-faldon-band`, ajustar `--edge-faldon-angle` o usar `--no-edge-faldon-filter`. La media normal representa una orientación dominante global, por lo que en terreno muy montañoso puede no representar todas las orientaciones locales. El siguiente paso recomendado es validar el resultado en la tesela LAZ real y ajustar los parámetros observando el informe `edge_faldon_filter` de cada clase.
