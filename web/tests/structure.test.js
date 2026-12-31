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

test('GitHub Pages workflow deploys the static web folder and runs its tests', async () => {
  const workflow = await textFile(path.join(rootDir, '.github', 'workflows', 'pages.yml'));
  assert.match(workflow, /branches:\s*\n\s*- main/);
  assert.match(workflow, /npm --prefix web test/);
  assert.match(workflow, /python -m pytest -q/);
  assert.match(workflow, /path: web/);
  assert.match(workflow, /actions\/deploy-pages@v4/);
});

test('static app pins its CDN module versions and publishes a documentation page', async () => {
  const html = await textFile(path.join(webDir, 'index.html'));
  assert.match(html, /three@0\.180\.0/);
  const importMapMatch = html.match(/<script type=\"importmap\">([\s\S]*?)<\/script>/);
  assert.ok(importMapMatch, 'an importmap is required');
  const importMap = JSON.parse(importMapMatch[1]);
  assert.equal(importMap.imports['@loaders.gl/core'], 'https://esm.sh/@loaders.gl/core@5.0.0-beta.4?bundle');
  assert.equal(importMap.imports['@loaders.gl/pointclouds/las'], 'https://esm.sh/@loaders.gl/pointclouds@5.0.0-beta.4/las?bundle');
  assert.doesNotMatch(html, /core@5\.0\.0-beta\.4\/api\?bundle/);
  assert.match(html, /pointclouds@5\.0\.0-beta\.4/);
  assert.match(await textFile(path.join(webDir, 'app.js')), /loadLasDependencies/);
  assert.match(html, /href="\.\/documentation\.html"/);
  await textFile(path.join(webDir, 'documentation.html'));
  await textFile(path.join(webDir, '.nojekyll'));
});


test('application and guide load the shared visual system and symbol assets', async () => {
  const html = await textFile(path.join(webDir, 'index.html'));
  const docs = await textFile(path.join(webDir, 'documentation.html'));
  assert.match(html, /visual-theme\.css\?v=1\.0\.2/);
  assert.match(docs, /visual-theme\.css\?v=1\.0\.2/);
  assert.match(html, /assets\/brand-symbol\.svg/);
  assert.match(docs, /assets\/brand-symbol\.svg/);
  assert.match(await textFile(path.join(webDir, 'visual-theme.css')), /#05070D/);
  assert.match(await textFile(path.join(webDir, 'visual-theme.css')), /#9DB4EC/);
  await textFile(path.join(webDir, 'assets', 'brand-symbol.svg'));
});
