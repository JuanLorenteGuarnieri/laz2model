# LAZ2MODEL Studio Web

Aplicación estática en español para visualizar varios modelos 3D, decodificar LAS/LAZ en el navegador, reconstruir superficies 2.5D ligeras, aplicar mapas PBR y exportar las mallas seleccionadas a GLB o PLY.

## Edición de mallas y texturas

En el inspector de la escena puedes cambiar la transformación local (posición, rotación y escala), nombre, visibilidad, color, rugosidad, metalicidad, opacidad y opciones de representación. También puedes enfocar/aislar una malla, recalcular normales, restaurar su transformación o material, eliminarla de la escena y corregir la orientación de textura invirtiendo U o V. Estos cambios afectan a la escena del navegador y se incorporan a las exportaciones posteriores; no modifican el archivo fuente.

Las texturas generadas desde LAS/LAZ usan una convención UV con V ascendente hacia el norte y raster de canvas con origen arriba a la izquierda; se aplica el volteo vertical de la textura al subirla a WebGL para mantener la textura alineada con la geometría.

## Publicación automática en GitHub Pages

1. Crea un repositorio en GitHub. Para evitar conflictos con el primer push, es más sencillo crearlo vacío (sin README, licencia ni `.gitignore` automáticos).
2. Descomprime el ZIP en una carpeta local y abre una terminal en esa carpeta. Verifica que ves `.github/`, `web/`, `laz2model/` y `pyproject.toml`.
3. Inicializa y publica el repositorio (sustituye la URL por la de tu repositorio):

   ```bash
   git init
   git branch -M main
   git add .
   git commit -m "Añade LAZ2MODEL Studio y despliegue web"
   git remote add origin https://github.com/USUARIO/REPOSITORIO.git
   git push -u origin main
   ```

4. En GitHub entra en **Settings → Pages → Build and deployment → Source** y selecciona **GitHub Actions**.
5. Cada push a `main` ejecutará las comprobaciones y, si pasan, compilará la web y desplegará `web/dist/`. También puedes iniciar el workflow **Validate and deploy LAZ2MODEL Studio to GitHub Pages** desde la pestaña **Actions**.
6. Al terminar el trabajo `deploy`, GitHub mostrará la URL publicada en el entorno `github-pages`. Para un repositorio normal suele ser `https://USUARIO.github.io/REPOSITORIO/`; para el repositorio especial de usuario, `https://USUARIO.github.io/`.

El workflow instala las dependencias de `web/package.json`, ejecuta comprobaciones de sintaxis JavaScript, pruebas geométricas/GLB Node y la suite Python, y finalmente compila el sitio con Vite. Publica `web/dist/`, no los archivos fuente. El bundle incluye Three.js, loaders.gl, el decodificador LAS/LAZ y sus chunks, de modo que la carga del parser no depende de la disponibilidad o resolución de un CDN de módulos. El sitio debe servirse desde HTTP/HTTPS; abrir `index.html` con `file://` no es el modo recomendado.

El decodificador LAS/LAZ se importa de forma diferida desde los módulos npm empaquetados en la compilación, para que su inicialización no bloquee el arranque del visor GLB. Antes de leer una nube se precarga el parser de LAS. Si falla la importación de algún chunk local, el mensaje indica comprobar que la última publicación de GitHub Pages incluyó todos los archivos de `dist/`.

## Funciones

- Importar varios archivos `.las`, `.laz`, `.glb` o `.gltf` en la misma escena. Para un `.gltf` con recursos externos, selecciona también las imágenes y archivos `.bin` usados por ese modelo.
- Navegar por la escena, orbitar, hacer zoom, encuadrar todos los modelos, alternar sólido/malla de alambre, inspeccionar recuentos, activar/desactivar la visibilidad y eliminar modelos de la escena.
- Seleccionar mallas de forma individual o múltiple y exportar a un solo `.glb` o un `.ply` por malla.
- Generar superficies por clasificación desde una nube LAS/LAZ, con métodos `adaptive` (Delaunay) y `grid`, configuración de resolución, clases, colores, presupuesto de puntos y filtro perimetral anti-faldones.
- Generar texturas de albedo, ORM (R=AO, G=roughness, B=metalness) y normales para las superficies que crea el motor web.
- Para un GLB importado que ya tiene albedo, generar y aplicar ORM/normal maps en las mallas seleccionadas, preservando la textura de color existente.
- Exportar captura PNG, PLY, GLB y perfil JSON/comando de la CLI Python.
- Optimización de texturas en el GLB: re-codifica albedo, ORM y normal como WebP con calidades separadas, elimina la copia PNG/JPEG sustituida, recompone los `bufferViews` y usa `EXT_texture_webp` sin fallback redundante. La optimización se aplica solo si reduce el tamaño final del archivo. El modo WebP compacto requiere visores glTF que soporten esa extensión; desactívalo en la pestaña PBR para exportar conservando PNG/JPEG.

## Privacidad

Los archivos de modelo se leen y procesan en memoria en el navegador; la aplicación no los envía a un servidor de LAZ2MODEL. Las dependencias JavaScript se empaquetan durante el build y se sirven desde el mismo sitio. La tipografía web puede solicitarse a Google Fonts. El visor no requiere cuentas, API keys ni backend.

## Límite importante del motor web

GitHub Pages solo sirve ficheros estáticos. El procesador web es una reconstrucción 2.5D ligera en JavaScript y **no** es equivalente al pipeline Python, que utiliza NumPy, SciPy y Numba. LAZ/LAS se decodifica mediante LASLoader de `@loaders.gl/pointclouds` fijado en `5.0.0-beta.4`, cuya implementación nueva documenta soporte LAS 1.4; al ser una versión beta, la compatibilidad real sigue dependiendo del formato de punto y del códec del archivo. Para conversiones rigurosas o nubes grandes usa el comando Python exportado desde la pestaña **Generar**, en un equipo donde esté instalado LAZ2MODEL y `laspy[lazrs]`.

Los mapas PBR creados a partir de geometría son aproximaciones: metalness y roughness no son medidas presentes en el LiDAR, el AO no es ray tracing y los normales no inventan detalle que no exista en la superficie. En las mallas importadas, la calidad de la proyección UV depende del UV existente o de la proyección planar automática.

## Uso local

Con Node.js 22 o superior, instala las dependencias y usa el servidor de desarrollo de Vite:

```bash
cd web
npm install
npm run dev
```

Para validar exactamente los archivos estáticos de producción:

```bash
npm run build
npm run preview
```

El build genera `web/dist/`, que es la carpeta publicada en GitHub Pages. Ya no se necesita descargar módulos JavaScript desde un CDN en tiempo de ejecución.

## Pruebas

```bash
npm --prefix web run check
npm --prefix web test
```

Las pruebas actuales cubren geometría pura del navegador, incluyendo filtrado de faldones, reducción XY y triangulación de rejilla. No sustituyen pruebas visuales con tus teselas reales en el navegador destino.
