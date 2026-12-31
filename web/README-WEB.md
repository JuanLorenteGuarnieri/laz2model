# LAZ2MODEL Studio Web

Aplicación estática en español para visualizar varios modelos 3D, decodificar LAS/LAZ en el navegador, reconstruir superficies 2.5D ligeras, aplicar mapas PBR y exportar las mallas seleccionadas a GLB o PLY.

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
5. Cada push a `main` ejecutará las comprobaciones y, si pasan, desplegará `web/`. También puedes iniciar el workflow **Validate and deploy LAZ2MODEL Studio to GitHub Pages** desde la pestaña **Actions**.
6. Al terminar el trabajo `deploy`, GitHub mostrará la URL publicada en el entorno `github-pages`. Para un repositorio normal suele ser `https://USUARIO.github.io/REPOSITORIO/`; para el repositorio especial de usuario, `https://USUARIO.github.io/`.

El workflow ejecuta comprobaciones de sintaxis JavaScript, pruebas geométricas/GLB Node y la suite de pruebas Python antes de publicar `web/`. No necesita un paso de build ni instalar dependencias NPM: el navegador carga Three.js y loaders.gl como módulos ES desde `esm.sh`. El sitio debe servirse desde HTTP/HTTPS; abrir `index.html` con `file://` no es el modo recomendado.

El decodificador LAS se importa de forma diferida al seleccionar un LAS/LAZ. De esa manera, un error del CDN del decodificador no impide que se abra la interfaz ni que se importen/editen/exporten GLB. El paquete core se importa desde la raíz `@loaders.gl/core` (no desde la ruta `/api` que fallaba con 404 en la combinación de CDN/versionado anterior). El HTML versiona `app.js` y `styles.css` con un query string para evitar que el navegador reuse un módulo antiguo inmediatamente tras el despliegue.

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

Los archivos de modelo se leen y procesan en memoria en el navegador; la aplicación no los envía a un servidor de LAZ2MODEL. Las librerías de terceros sí se descargan desde `esm.sh` cuando se abre el sitio. El visor no requiere cuentas, API keys ni backend.

## Límite importante del motor web

GitHub Pages solo sirve ficheros estáticos. El procesador web es una reconstrucción 2.5D ligera en JavaScript y **no** es equivalente al pipeline Python, que utiliza NumPy, SciPy y Numba. LAZ/LAS se decodifica mediante LASLoader de `@loaders.gl/pointclouds` fijado en `5.0.0-beta.4`, cuya implementación nueva documenta soporte LAS 1.4; al ser una versión beta, la compatibilidad real sigue dependiendo del formato de punto y del códec del archivo. Para conversiones rigurosas o nubes grandes usa el comando Python exportado desde la pestaña **Generar**, en un equipo donde esté instalado LAZ2MODEL y `laspy[lazrs]`.

Los mapas PBR creados a partir de geometría son aproximaciones: metalness y roughness no son medidas presentes en el LiDAR, el AO no es ray tracing y los normales no inventan detalle que no exista en la superficie. En las mallas importadas, la calidad de la proyección UV depende del UV existente o de la proyección planar automática.

## Uso local

Con Python:

```bash
python -m http.server 8000 --directory web
```

Después abre `http://localhost:8000`. Hace falta acceso a internet para descargar los módulos CDN en el primer uso.

## Pruebas

```bash
npm --prefix web run check
npm --prefix web test
```

Las pruebas actuales cubren geometría pura del navegador, incluyendo filtrado de faldones, reducción XY y triangulación de rejilla. No sustituyen pruebas visuales con tus teselas reales en el navegador destino.
