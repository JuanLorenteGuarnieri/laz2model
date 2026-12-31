import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
import path from 'node:path';

const here = path.dirname(fileURLToPath(import.meta.url));
const webDir = path.resolve(here, '..');
const rootDir = path.resolve(webDir, '..');
async function textFile(pathname) { return readFile(pathname, 'utf8'); }

 test('all app.js DOM references exist and index IDs are unique', async () => {
  const html = await textFile(path.join(webDir, 'index.html'));
  const js = await textFile(path.join(webDir, 'app.js'));
  const ids = [...html.matchAll(/\bid="([^"]+)"/g)].map(match => match[1]);
  const unique = new Set(ids);
  assert.equal(unique.size, ids.length, 'duplicate id= attributes make UI state ambiguous');
  const idSet = new Set(ids);
  const refs = [...js.matchAll(/\$\('([^']+)'\)/g)].map(match => match[1]);
  const missing = [...new Set(refs)].filter(id => !idSet.has(id));
  assert.deepEqual(missing, [], `app.js references missing DOM IDs: ${missing.join(', ')}`);
});

test('GitHub Pages workflow builds the site and publishes web/dist', async () => {
  const workflow = await textFile(path.join(rootDir, '.github', 'workflows', 'pages.yml'));
  assert.match(workflow, /branches:\s*\n\s*- main/);
  assert.match(workflow, /npm install --prefix web/);
  assert.match(workflow, /npm --prefix web run check/);
  assert.match(workflow, /npm --prefix web test/);
  assert.match(workflow, /npm --prefix web run build/);
  assert.match(workflow, /path: web\/dist/);
  assert.match(workflow, /actions\/deploy-pages@v4/);
});

test('the LAS decoder and viewer dependencies are built into local assets, not fetched as runtime modules', async () => {
  const html = await textFile(path.join(webDir, 'index.html'));
  const app = await textFile(path.join(webDir, 'app.js'));
  const pkg = JSON.parse(await textFile(path.join(webDir, 'package.json')));
  const config = await textFile(path.join(webDir, 'vite.config.js'));
  assert.doesNotMatch(html, /type=["']importmap["']/i);
  assert.doesNotMatch(html, /esm\.sh\/@loaders\.gl|pointclouds@5\.0\.0-beta\.4\/las/);
  assert.match(html, /<script type="module" src="\.\/app\.js"><\/script>/);
  assert.match(app, /import\('@loaders\.gl\/core'\)/);
  assert.match(app, /import\('@loaders\.gl\/pointclouds\/las'\)/);
  assert.match(app, /LASLoader\.preload/);
  assert.doesNotMatch(app, /desde el CDN/);
  assert.equal(pkg.dependencies['@loaders.gl/core'], '5.0.0-beta.4');
  assert.equal(pkg.dependencies['@loaders.gl/pointclouds'], '5.0.0-beta.4');
  assert.equal(pkg.dependencies.three, '0.180.0');
  assert.equal(pkg.devDependencies.vite, '8.4.6');
  assert.match(pkg.scripts.build, /vite build/);
  assert.match(config, /base: '\.\/'/);
  assert.match(config, /documentation\.html/);
  assert.match(config, /dist/);
  const documentation = await textFile(path.join(webDir, 'documentation.html'));
  assert.match(documentation, /web\/dist\//);
  assert.doesNotMatch(documentation, /error del CDN/);
  await textFile(path.join(webDir, 'public', '.nojekyll'));
  await textFile(path.join(webDir, 'public', 'README-WEB.md'));
});

test('application and guide load the shared visual system and symbol assets', async () => {
  const html = await textFile(path.join(webDir, 'index.html'));
  const docs = await textFile(path.join(webDir, 'documentation.html'));
  assert.match(html, /href="\.\/visual-theme\.css"/);
  assert.match(docs, /href="\.\/visual-theme\.css"/);
  assert.match(html, /assets\/brand-symbol\.svg/);
  assert.match(docs, /assets\/brand-symbol\.svg/);
  assert.match(await textFile(path.join(webDir, 'visual-theme.css')), /#05070D/);
  assert.match(await textFile(path.join(webDir, 'visual-theme.css')), /#9DB4EC/);
  await textFile(path.join(webDir, 'assets', 'brand-symbol.svg'));
});


test('canvas textures use the matching V-up convention for generated terrain textures', async () => {
  const app = await textFile(path.join(webDir, 'app.js'));
  const utils = await textFile(path.join(webDir, 'mesh-edit-utils.js'));
  assert.match(app, /texture\.flipY\s*=\s*GENERATED_CANVAS_TEXTURE_FLIP_Y/);
  assert.match(utils, /GENERATED_CANVAS_TEXTURE_FLIP_Y\s*=\s*true/);
  assert.match(app, /y=Math\.max\(0,Math\.min\(h-1,Math\.round\(\(1-v\)\*\(h-1\)\)\)\)/);
});

test('mesh inspector exposes transform, material, UV correction, and safe scene actions', async () => {
  const app = await textFile(path.join(webDir, 'app.js'));
  const css = await textFile(path.join(webDir, 'visual-theme.css'));
  const docs = await textFile(path.join(webDir, 'documentation.html'));
  for (const token of ["inspectorTransformFields('Posición', 'position'", "inspectorTransformFields('Rotación', 'rotation'", "inspectorTransformFields('Escala', 'scale'", 'material.color', 'material.roughness', 'material.metalness', 'uv.flipU', 'uv.flipV', 'reset-transform', 'reset-material', 'recompute-normals', 'isolate', 'remove']) {
    assert.ok(app.includes(token), `missing inspector capability: ${token}`);
  }
  assert.match(app, /confirm\(`¿Eliminar/);
  assert.match(app, /state\.isolationSnapshot/);
  assert.match(css, /\.inspector-editor/);
  assert.match(docs, /Invertir U \/ horizontal/);
  assert.match(docs, /posición, rotación y escala locales/);
});
