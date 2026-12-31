import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { GLTFExporter } from 'three/addons/exporters/GLTFExporter.js';
import { optimizeGlbTexturesToWebP } from './glb-optimizer.js';
import Delaunator from 'delaunator';
import { filterSurfaceTriangles, thinPointsByXY, buildGridTriangles } from './mesh-core.js';
import { flipUvArray, GENERATED_CANVAS_TEXTURE_FLIP_Y } from './mesh-edit-utils.js';

const $ = (id) => document.getElementById(id);
const state = {
  models: [], nextModelId: 1, nextMeshId: 1, activeMeshId: null, sourceCloud: null,
  geoAnchor: null, wireframe: false, lastImportedFiles: [], busy: false,
  pointColorMode: 'rgb', raycaster: new THREE.Raycaster(), pointer: new THREE.Vector2(),
  isolationSnapshot: null, isolatedMeshId: null,
  pbrSettings: {roughness: 0.86, metalness: 0, ao: 0.7, normalScale: 1, mapSize: 512},
};

const renderer = new THREE.WebGLRenderer({antialias: true, alpha: false, preserveDrawingBuffer: true});
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.12;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.domElement.setAttribute('aria-label', 'Visor interactivo de modelos 3D');
$('viewport').appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color('#0b1119');
const camera = new THREE.PerspectiveCamera(42, 1, 0.01, 1e9);
camera.position.set(45, 50, 60);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.07;
controls.screenSpacePanning = true;
controls.target.set(0, 0, 0);
controls.minDistance = 0.05;
controls.maxDistance = 1e8;

scene.add(new THREE.HemisphereLight(0xd7e9ff, 0x192331, 2.0));
const keyLight = new THREE.DirectionalLight(0xffffff, 3.0);
keyLight.position.set(70, 110, 30);
keyLight.castShadow = true;
scene.add(keyLight);
const fillLight = new THREE.DirectionalLight(0x84b9ee, 1.0);
fillLight.position.set(-80, 40, -60);
scene.add(fillLight);
const ambient = new THREE.AmbientLight(0xffffff, 0.35);
scene.add(ambient);
const grid = new THREE.GridHelper(100, 50, 0x2d455b, 0x1b2b3b);
grid.position.y = -0.02;
grid.material.transparent = true;
grid.material.opacity = 0.48;
scene.add(grid);

const loadingManager = new THREE.LoadingManager();
const gltfLoader = new GLTFLoader(loadingManager);
const gltfExporter = new GLTFExporter();
const rendererClock = new THREE.Clock();
const renderSize = new THREE.Vector2();
let resizeObserver;

function resizeRenderer() {
  const rect = $('viewport').getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  renderer.setSize(rect.width, rect.height, false);
  camera.aspect = rect.width / rect.height;
  camera.updateProjectionMatrix();
}
if (window.ResizeObserver) {
  resizeObserver = new ResizeObserver(resizeRenderer);
  resizeObserver.observe($('viewport'));
} else window.addEventListener('resize', resizeRenderer);
resizeRenderer();

function animate() {
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene, camera);
}
animate();

// ---------- Application state / scene tree ----------
function escapeHTML(value) {
  return String(value ?? '').replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
}
function prettyBytes(bytes) {
  if (!Number.isFinite(bytes)) return '—';
  if (bytes < 1024) return `${bytes} B`;
  const units = ['KB','MB','GB','TB']; let n = bytes / 1024, i = 0;
  while (n >= 1024 && i < units.length - 1) { n /= 1024; i++; }
  return `${n.toFixed(n >= 100 ? 0 : n >= 10 ? 1 : 2)} ${units[i]}`;
}
function toast(message, type = 'success', timeout = 4200) {
  const node = document.createElement('div');
  node.className = `toast ${type}`;
  node.textContent = message;
  $('toast-region').appendChild(node);
  setTimeout(() => node.remove(), timeout);
}
function setStatus(message, kind = 'ready') {
  $('app-status').textContent = message;
  const light = $('app-status-light');
  light.className = `status-light${kind === 'busy' ? ' busy' : kind === 'error' ? ' error' : ''}`;
}
function setProgress(percent, message) {
  $('generate-progress').hidden = false;
  $('progress-bar').style.width = `${Math.max(0, Math.min(100, percent))}%`;
  $('progress-percent').textContent = `${Math.round(percent)}%`;
  $('progress-message').textContent = message;
}
function endProgress() { $('generate-progress').hidden = true; }
function selectedMeshRecords({exportableOnly = false} = {}) {
  const result = [];
  for (const model of state.models) for (const meta of model.meshes) {
    if (meta.selected && (!exportableOnly || meta.exportable)) result.push(meta);
  }
  return result;
}
function allMeshRecords() { return state.models.flatMap(model => model.meshes); }
function countObjectTriangles(object) {
  if (!object?.isMesh || !object.geometry?.attributes?.position) return 0;
  const geom = object.geometry;
  const n = geom.index ? geom.index.count : geom.attributes.position.count;
  return Math.floor(n / 3);
}
function countObjectVertices(object) {
  return object?.geometry?.attributes?.position?.count ?? 0;
}
function disposeTexture(texture) {
  if (texture?.isTexture) texture.dispose();
}
function releaseObject(root, allResources = false) {
  const geometries = new Set(), materialsToDispose = new Set(), texturesToDispose = new Set();
  root.traverse?.(obj => {
    if (obj.geometry && (allResources || obj.userData?.ownedGeometry)) geometries.add(obj.geometry);
    const materials = Array.isArray(obj.material) ? obj.material : obj.material ? [obj.material] : [];
    for (const material of materials) {
      if (!material) continue;
      if (allResources || material.userData?.laz2modelOwned) materialsToDispose.add(material);
      for (const value of Object.values(material)) {
        if (value?.isTexture && (allResources || value.userData?.laz2modelOwned)) texturesToDispose.add(value);
      }
    }
  });
  for (const texture of texturesToDispose) texture.dispose();
  for (const material of materialsToDispose) material.dispose();
  for (const geometry of geometries) geometry.dispose();
}
function addModelRecord(root, info = {}) {
  const model = {
    id: state.nextModelId++, name: info.name || 'Modelo', kind: info.kind || 'GLB', size: info.size ?? null,
    group: root, sourceInfo: info.sourceInfo || null, georef: info.georef || null,
    meshes: [], visible: true, collapsed: false, color: info.color || ['#80baf1','#7bc6ac','#d4ad72','#cda4ed','#e88b9b'][(state.nextModelId - 2) % 5],
    objectURLs: info.objectURLs || [],
  };
  root.userData.laz2modelId = model.id;
  root.name = root.name || model.name;
  root.traverse(obj => {
    if (!(obj.isMesh || obj.isPoints || obj.isLine || obj.isLineSegments)) return;
    const isMesh = !!obj.isMesh;
    const meta = {
      id: state.nextMeshId++, modelId: model.id, object: obj, name: obj.name || (isMesh ? `Malla ${model.meshes.length + 1}` : 'Nube de puntos'),
      selected: isMesh && !!info.selectMeshes, visible: obj.visible !== false, modelVisible: info.visible !== false,
      exportable: isMesh && countObjectTriangles(obj) > 0,
      pbrOriginalMaterial: null, generatedTextures: [], wireframeMaterials: null, pbrApplied: false,
      sourcePointColors: null, classification: obj.userData?.classification ?? null,
      originalTransform: {position: obj.position.toArray(), rotation: obj.rotation.toArray(), scale: obj.scale.toArray()},
      originalMaterial: cloneMaterialValue(obj.material), uvBaseline: null, uvFlipU: false, uvFlipV: false,
    };
    obj.userData.laz2modelMeshId = meta.id;
    if (!obj.name) obj.name = meta.name;
    model.meshes.push(meta);
  });
  scene.add(root);
  state.models.push(model);
  if (!state.activeMeshId && model.meshes.length) state.activeMeshId = model.meshes[0].id;
  refreshUI();
  return model;
}
function getMeshMeta(id) {
  const numeric = Number(id);
  return allMeshRecords().find(meta => meta.id === numeric) || null;
}
function getModel(id) { return state.models.find(model => model.id === Number(id)) || null; }
function removeModel(id) {
  const model = getModel(id);
  if (!model) return;
  const removedIds = new Set(model.meshes.map(meta => meta.id));
  scene.remove(model.group);
  releaseObject(model.group, true);
  state.models = state.models.filter(item => item.id !== model.id);
  if (state.sourceCloud?.pointModelId === model.id) {
    state.sourceCloud = null;
    $('source-name').textContent = 'Ninguna nube cargada';
    $('source-meta').textContent = 'Importa un archivo LAS o LAZ para empezar';
    $('generate-status').textContent = 'Importa una nube LAS/LAZ para generar una superficie.';
  }
  if (removedIds.has(state.activeMeshId)) state.activeMeshId = allMeshRecords()[0]?.id ?? null;
  if (!state.models.length) {
    $('viewport-empty').style.display = '';
    $('viewport-coordinates').textContent = 'LOCAL · WEBGL';
    state.geoAnchor = null;
  }
  refreshUI();
  toast(`Modelo eliminado: ${model.name}`, 'success');
  if (state.models.length) frameObject();
}
function setActiveMesh(meta) {
  if (!meta) return;
  state.activeMeshId = meta.id;
  refreshOutliner();
  updateInspector(meta);
  updateSceneStats();
}
function toggleModelVisibility(model, visible) {
  if (state.isolationSnapshot) { state.isolationSnapshot = null; state.isolatedMeshId = null; }
  model.visible = visible;
  model.group.visible = visible;
  for (const meta of model.meshes) { meta.visible = meta.object.visible; meta.modelVisible = visible; }
  refreshUI();
}
function toggleMeshVisibility(meta, visible) {
  if (state.isolationSnapshot) { state.isolationSnapshot = null; state.isolatedMeshId = null; }
  meta.visible = visible;
  meta.object.visible = visible;
  refreshOutliner();
  updateSceneStats();
  if (state.activeMeshId === meta.id) updateInspector(meta);
}
function toggleMeshSelection(meta, selected) {
  meta.selected = selected && meta.exportable;
  refreshOutliner();
  updateSceneStats();
  if (state.activeMeshId === meta.id) updateInspector(meta);
}
function refreshUI() {
  refreshOutliner();
  refreshRecentFiles();
  updateSceneStats();
  const hasSource = !!state.sourceCloud;
  $('btn-generate').disabled = !hasSource || state.busy;
  $('btn-export-glb').disabled = selectedMeshRecords({exportableOnly:true}).length === 0 || state.busy;
  $('btn-export-ply').disabled = selectedMeshRecords({exportableOnly:true}).length === 0 || state.busy;
  $('btn-apply-pbr').disabled = selectedMeshRecords({exportableOnly:true}).length === 0 || state.busy;
  if (state.activeMeshId) updateInspector(getMeshMeta(state.activeMeshId)); else updateInspector(null);
}
function refreshOutliner() {
  $('summary-models').textContent = state.models.length;
  const allMeshes = allMeshRecords().filter(m => m.exportable).length;
  $('summary-meshes').textContent = allMeshes;
  $('summary-selected').textContent = selectedMeshRecords({exportableOnly:true}).length;
  if (!state.models.length) {
    $('model-list').innerHTML = '<div class="empty-state"><span class="empty-glyph">▱</span><strong>Escena vacía</strong><span>Los modelos y las clases aparecerán aquí.</span></div>';
    return;
  }
  $('model-list').innerHTML = state.models.map(model => {
    const canExport = model.meshes.some(meta => meta.exportable);
    const meshLines = model.meshes.map(meta => {
      const active = meta.id === state.activeMeshId ? ' active' : '';
      const type = meta.object.isPoints ? '•' : meta.object.isLine ? '⌁' : '◇';
      return `<div class="mesh-row${active}" data-mesh-row="${meta.id}">
        <span class="mesh-kind">${type}</span>
        <span class="mesh-name" data-activate-mesh="${meta.id}" title="${escapeHTML(meta.name)}">${escapeHTML(meta.name)}</span>
        <button class="mesh-eye" data-mesh-eye="${meta.id}" aria-label="${meta.visible ? 'Ocultar' : 'Mostrar'} ${escapeHTML(meta.name)}" title="${meta.visible ? 'Ocultar' : 'Mostrar'}"><svg viewBox="0 0 24 24">${meta.visible ? '<path d="M2 12s3.5-6 10-6 10 6 10 6-3.5 6-10 6S2 12 2 12Z"/><circle cx="12" cy="12" r="2.5"/>' : '<path d="m3 3 18 18M10.6 6.1A11 11 0 0 1 12 6c6.5 0 10 6 10 6a17 17 0 0 1-3.2 3.7M6.2 6.8C3.5 8.3 2 12 2 12s3.5 6 10 6c1 0 2-.2 2.9-.5"/>'}</svg></button>
        <input type="checkbox" aria-label="Seleccionar ${escapeHTML(meta.name)} para exportar" title="Exportar esta malla" data-mesh-select="${meta.id}" ${meta.selected ? 'checked' : ''} ${meta.exportable ? '' : 'disabled'} />
      </div>`;
    }).join('');
    return `<article class="model-card${model.collapsed ? ' collapsed' : ''}${model.meshes.some(m => m.id === state.activeMeshId) ? ' active' : ''}" data-model-card="${model.id}">
      <div class="model-card-head">
        <span class="model-color" style="background:${model.color}"></span>
        <button class="visibility-button" data-model-eye="${model.id}" aria-label="${model.visible ? 'Ocultar' : 'Mostrar'} ${escapeHTML(model.name)}" title="${model.visible ? 'Ocultar modelo' : 'Mostrar modelo'}"><svg viewBox="0 0 24 24">${model.visible ? '<path d="M2 12s3.5-6 10-6 10 6 10 6-3.5 6-10 6S2 12 2 12Z"/><circle cx="12" cy="12" r="2.5"/>' : '<path d="m3 3 18 18M10.6 6.1A11 11 0 0 1 12 6c6.5 0 10 6 10 6a17 17 0 0 1-3.2 3.7M6.2 6.8C3.5 8.3 2 12 2 12s3.5 6 10 6c1 0 2-.2 2.9-.5"/>'}</svg></button>
        <div class="model-label" data-activate-model="${model.id}"><strong title="${escapeHTML(model.name)}">${escapeHTML(model.name)}</strong><small>${escapeHTML(model.kind)} · ${canExport ? model.meshes.filter(m=>m.exportable).length + ' mallas' : model.meshes.length + ' objeto(s)'}</small></div>
        <button class="model-remove" data-remove-model="${model.id}" aria-label="Eliminar ${escapeHTML(model.name)}" title="Eliminar modelo"><svg viewBox="0 0 24 24"><path d="M4 7h16M9 7V4h6v3m3 0-1 13H7L6 7m4 4v5m4-5v5"/></svg></button>
        <button class="model-collapse" data-collapse="${model.id}" aria-label="${model.collapsed ? 'Expandir' : 'Contraer'}"><svg viewBox="0 0 24 24"><path d="m6 9 6 6 6-6"/></svg></button>
      </div><div class="mesh-children">${meshLines || '<div class="empty-state compact">Sin primitivas 3D</div>'}</div>
    </article>`;
  }).join('');

  $('model-list').querySelectorAll('[data-mesh-select]').forEach(input => input.addEventListener('change', event => toggleMeshSelection(getMeshMeta(event.currentTarget.dataset.meshSelect), event.currentTarget.checked)));
  $('model-list').querySelectorAll('[data-mesh-eye]').forEach(button => button.addEventListener('click', () => { const meta = getMeshMeta(button.dataset.meshEye); if (meta) toggleMeshVisibility(meta, !meta.visible); }));
  $('model-list').querySelectorAll('[data-activate-mesh]').forEach(node => node.addEventListener('click', () => { const meta = getMeshMeta(node.dataset.activateMesh); if (meta) setActiveMesh(meta); }));
  $('model-list').querySelectorAll('[data-model-eye]').forEach(button => button.addEventListener('click', () => { const model = getModel(button.dataset.modelEye); if (model) toggleModelVisibility(model, !model.visible); }));
  $('model-list').querySelectorAll('[data-collapse]').forEach(button => button.addEventListener('click', () => { const model = getModel(button.dataset.collapse); if (model) { model.collapsed = !model.collapsed; refreshOutliner(); } }));
  $('model-list').querySelectorAll('[data-remove-model]').forEach(button => button.addEventListener('click', event => { event.stopPropagation(); removeModel(button.dataset.removeModel); }));
  $('model-list').querySelectorAll('[data-activate-model]').forEach(node => node.addEventListener('click', () => {
    const model = getModel(node.dataset.activateModel); const first = model?.meshes.find(m=>m.exportable) || model?.meshes[0]; if (first) setActiveMesh(first);
  }));
}
function refreshRecentFiles() {
  $('asset-count').textContent = `${state.models.length} modelo${state.models.length === 1 ? '' : 's'}`;
  if (!state.models.length) {
    $('recent-files').innerHTML = '<div class="empty-state compact"><span class="empty-glyph">◇</span><span>Los modelos importados aparecerán aquí.</span></div>';
    return;
  }
  $('recent-files').innerHTML = state.models.slice(-6).reverse().map(model => {
    const tag = model.kind.toUpperCase().slice(0,4);
    return `<div class="recent-item"><span class="file-icon">${escapeHTML(tag)}</span><div class="recent-meta"><strong>${escapeHTML(model.name)}</strong><small>${model.size ? prettyBytes(model.size) + ' · ' : ''}${model.meshes.length} objeto(s)</small></div><span class="local-dot" style="width:5px;height:5px;box-shadow:none;background:${model.visible?'#73d0a2':'#637184'}"></span></div>`;
  }).join('');
}
function updateSceneStats() {
  const exportables = selectedMeshRecords({exportableOnly:true});
  $('btn-export-glb').disabled = exportables.length === 0 || state.busy;
  $('btn-export-ply').disabled = exportables.length === 0 || state.busy;
  $('btn-apply-pbr').disabled = exportables.length === 0 || state.busy;
  const all = allMeshRecords();
  const visible = all.filter(meta => meta.object.visible && meta.modelVisible !== false);
  const vertices = visible.reduce((n,meta)=>n+countObjectVertices(meta.object),0);
  const triangles = visible.reduce((n,meta)=>n+countObjectTriangles(meta.object),0);
  $('hud-vertices').textContent = `${vertices.toLocaleString('es-ES')} vértices`;
  $('hud-triangles').textContent = `${triangles.toLocaleString('es-ES')} triángulos`;
  $('hud-model-name').textContent = state.activeMeshId ? (getMeshMeta(state.activeMeshId)?.name || 'Modelo') : (state.models.at(-1)?.name || 'Sin modelo');
}
function inspectorNumber(value, fallback = 0, precision = 3) {
  const n = Number(value);
  return Number.isFinite(n) ? n.toFixed(precision) : Number(fallback).toFixed(precision);
}
function inspectorField(label, key, value, {type = 'number', step = '0.01', min = null, max = null, checked = false, suffix = ''} = {}) {
  const attrs = [
    `type="${type}"`, `data-mesh-edit="${key}"`, `aria-label="${escapeHTML(label)}"`,
    type === 'checkbox' ? (checked ? 'checked' : '') : `value="${escapeHTML(value)}"`,
    type === 'number' || type === 'range' ? `step="${step}"` : '',
    min == null ? '' : `min="${min}"`, max == null ? '' : `max="${max}"`,
  ].filter(Boolean).join(' ');
  if (type === 'checkbox') return `<label class="inspector-check"><input ${attrs}><span>${escapeHTML(label)}</span></label>`;
  return `<label class="inspector-field"><span>${escapeHTML(label)}</span><span class="inspector-input-wrap"><input ${attrs}>${type === 'range' ? `<output data-mesh-output-for="${escapeHTML(key)}">${escapeHTML(value)}</output>` : ''}${suffix ? `<em>${escapeHTML(suffix)}</em>` : ''}</span></label>`;
}
function inspectorTransformFields(label, key, values, rotation = false) {
  return `<fieldset class="inspector-transform"><legend>${escapeHTML(label)}</legend><div class="inspector-axis-grid">${['x','y','z'].map((axis,i)=>inspectorField(axis.toUpperCase(), `${key}.${axis}`, inspectorNumber(rotation ? THREE.MathUtils.radToDeg(values[i]) : values[i], i === 0 || !rotation ? 0 : 0), {step: rotation ? '1' : '0.01'})).join('')}</div></fieldset>`;
}
function updateInspector(meta) {
  $('inspector-type').textContent = meta ? (meta.object.isPoints ? 'POINTS' : meta.object.isLine ? 'LINES' : 'MESH') : '—';
  $('inspector-empty').hidden = !!meta;
  $('inspector-data').hidden = !meta;
  if (!meta) { $('inspector-data').innerHTML = ''; return; }
  const object = meta.object;
  const model = getModel(meta.modelId);
  const position = object.geometry?.attributes?.position;
  const triangles = countObjectTriangles(object);
  const mats = Array.isArray(object.material) ? object.material : object.material ? [object.material] : [];
  const material = mats[0] || null;
  const textures = mats.reduce((count,m)=>count+['map','normalMap','roughnessMap','metalnessMap','aoMap'].filter(k=>m[k]).length,0);
  const cls = meta.classification == null ? '—' : meta.classification;
  const bounds = object.geometry ? new THREE.Box3().setFromObject(object) : new THREE.Box3();
  const size = bounds.isEmpty() ? new THREE.Vector3() : bounds.getSize(new THREE.Vector3());
  const rows = [
    ['Tipo', meta.object.isPoints ? 'Nube puntos' : meta.object.isLine ? 'Líneas' : 'Triángulos'],
    ['Vértices', (position?.count ?? 0).toLocaleString('es-ES')],
    ['Triángulos', triangles.toLocaleString('es-ES')],
    ['Materiales', mats.length],
    ['Mapas PBR', textures],
    ['Dimensiones', `${size.x.toFixed(2)} × ${size.y.toFixed(2)} × ${size.z.toFixed(2)}`],
    ['Clase LAS', cls],
    ['Origen', model?.kind || '—'],
    ['Exportable', meta.exportable ? 'Sí' : 'No'],
  ];
  const color = material?.color?.getHexString ? `#${material.color.getHexString()}` : '#ffffff';
  const isMesh = !!object.isMesh;
  const pos = object.position, rot = object.rotation, scale = object.scale;
  const rotationValues = [rot.x, rot.y, rot.z];
  const standardMaterial = mats.find(m => m?.isMeshStandardMaterial || m?.isMeshPhysicalMaterial) || material;
  const editable = `
    <div class="inspector-editor">
      <section class="inspector-section">
        <div class="inspector-section-title">Objeto</div>
        ${inspectorField('Nombre', 'name', meta.name, {type:'text'})}
        ${inspectorField('Visible en escena', 'visible', '', {type:'checkbox',checked:object.visible})}
      </section>
      <section class="inspector-section">
        <div class="inspector-section-title">Transformación local</div>
        ${inspectorTransformFields('Posición', 'position', [pos.x,pos.y,pos.z])}
        ${inspectorTransformFields('Rotación', 'rotation', rotationValues, true)}
        ${inspectorTransformFields('Escala', 'scale', [scale.x,scale.y,scale.z])}
        <div class="inspector-button-row"><button type="button" class="inspector-action" data-mesh-action="reset-transform">Restablecer</button><button type="button" class="inspector-action" data-mesh-action="focus">Enfocar</button></div>
      </section>
      <section class="inspector-section">
        <div class="inspector-section-title">Material</div>
        ${inspectorField('Color base', 'material.color', color, {type:'color'})}
        ${isMesh && standardMaterial && 'roughness' in standardMaterial ? inspectorField('Rugosidad', 'material.roughness', inspectorNumber(standardMaterial.roughness, .86, 2), {type:'range',step:'0.01',min:0,max:1}) : ''}
        ${isMesh && standardMaterial && 'metalness' in standardMaterial ? inspectorField('Metalicidad', 'material.metalness', inspectorNumber(standardMaterial.metalness, 0, 2), {type:'range',step:'0.01',min:0,max:1}) : ''}
        ${inspectorField('Opacidad', 'material.opacity', inspectorNumber(material?.opacity ?? 1, 1, 2), {type:'range',step:'0.01',min:0,max:1})}
        ${isMesh ? `<div class="inspector-check-grid">${inspectorField('Wireframe', 'material.wireframe', '', {type:'checkbox',checked:mats.some(m=>m?.wireframe)})}${inspectorField('Sombreado plano', 'material.flatShading', '', {type:'checkbox',checked:mats.some(m=>m?.flatShading)})}${inspectorField('Doble cara', 'material.doubleSide', '', {type:'checkbox',checked:mats.some(m=>m?.side===THREE.DoubleSide)})}</div>` : (object.isPoints && material && 'size' in material ? inspectorField('Tamaño de punto', 'material.size', inspectorNumber(material.size, 1, 2), {type:'range',step:'0.1',min:0.1,max:20}) : '')}
        <div class="inspector-button-row"><button type="button" class="inspector-action" data-mesh-action="reset-material">Restablecer material</button></div>
      </section>
      ${isMesh ? `<section class="inspector-section">
        <div class="inspector-section-title">Coordenadas UV</div>
        <p class="inspector-help">Si una textura aparece invertida, cambia el eje UV. El ajuste afecta a todos los mapas de esta malla.</p>
        <div class="inspector-check-grid">${inspectorField('Invertir U / horizontal', 'uv.flipU', '', {type:'checkbox',checked:meta.uvFlipU})}${inspectorField('Invertir V / vertical', 'uv.flipV', '', {type:'checkbox',checked:meta.uvFlipV})}</div>
      </section>
      <section class="inspector-section">
        <div class="inspector-section-title">Geometría</div>
        <div class="inspector-button-row"><button type="button" class="inspector-action" data-mesh-action="recompute-normals">Recalcular normales</button><button type="button" class="inspector-action" data-mesh-action="isolate">Aislar malla</button></div>
      </section>` : ''}
      <section class="inspector-section inspector-danger-zone">
        <div class="inspector-button-row"><button type="button" class="inspector-action" data-mesh-action="remove">Eliminar malla</button></div>
      </section>
    </div>`;
  $('inspector-data').innerHTML = `<div class="inspector-metrics">${rows.map(([label,value])=>`<div class="property-chip"><span>${escapeHTML(label)}</span><strong>${escapeHTML(value)}</strong></div>`).join('')}</div>${editable}`;
  $('inspector-data').hidden = false;
  $('inspector-empty').hidden = true;
}

function ensureUniqueMeshGeometry(meta) {
  const object = meta?.object;
  if (!object?.geometry) throw new Error('La malla seleccionada no tiene geometría editable.');
  const geometry = object.geometry;
  const shared = allMeshRecords().some(other => other.id !== meta.id && other.object.geometry === geometry);
  if (shared) {
    object.geometry = geometry.clone();
    object.userData.ownedGeometry = true;
  }
  return object.geometry;
}
function snapshotMeshUVs(meta) {
  const geometry = ensureUniqueMeshGeometry(meta);
  ensureUV(geometry);
  const attributes = {};
  for (const key of ['uv', 'uv1', 'uv2']) {
    const attribute = geometry.getAttribute(key);
    if (attribute?.array?.length) attributes[key] = attribute.array.slice();
  }
  meta.uvBaseline = attributes;
}
function applyMeshUvFlips(meta, invertU, invertV) {
  if (!meta?.object?.isMesh) return;
  const geometry = ensureUniqueMeshGeometry(meta);
  ensureUV(geometry);
  if (!meta.uvBaseline) snapshotMeshUVs(meta);
  for (const key of ['uv', 'uv1', 'uv2']) {
    const attribute = geometry.getAttribute(key);
    const baseline = meta.uvBaseline?.[key];
    if (!attribute || !baseline) continue;
    attribute.array.set(flipUvArray(baseline, invertU, invertV));
    attribute.needsUpdate = true;
  }
  meta.uvFlipU = !!invertU;
  meta.uvFlipV = !!invertV;
  geometry.computeBoundingSphere();
  geometry.computeBoundingBox();
  geometry.attributes.uv.needsUpdate = true;
  meta.object.updateMatrixWorld(true);
}
function applyInspectorEdit(meta, input) {
  if (!meta || !input?.dataset?.meshEdit) return;
  const object = meta.object;
  const key = input.dataset.meshEdit;
  if (state.wireframe && key.startsWith('material.')) setWireframe(false);
  const checked = input.type === 'checkbox' ? input.checked : null;
  const number = Number(input.value);
  if (key === 'name') {
    const name = input.value.trim().slice(0, 160) || `Malla ${meta.id}`;
    meta.name = name;
    object.name = name;
  } else if (key === 'visible') {
    object.visible = checked;
    meta.visible = checked;
  } else if (/^(position|rotation|scale)\.[xyz]$/.test(key)) {
    const [group, axis] = key.split('.');
    if (!Number.isFinite(number)) return;
    object.matrixAutoUpdate = true;
    object[group][axis] = group === 'rotation' ? THREE.MathUtils.degToRad(number) : number;
  } else if (key === 'material.color') {
    for (const material of (Array.isArray(object.material) ? object.material : [object.material])) if (material?.color) material.color.set(input.value);
  } else if (key === 'material.roughness' || key === 'material.metalness' || key === 'material.opacity' || key === 'material.size') {
    if (!Number.isFinite(number)) return;
    const property = key.split('.')[1];
    for (const material of (Array.isArray(object.material) ? object.material : [object.material])) {
      if (material && property in material) {
        material[property] = number;
        if (property === 'opacity') {
          const materialIndex = (Array.isArray(object.material) ? object.material : [object.material]).indexOf(material);
          const original = Array.isArray(meta.originalMaterial) ? meta.originalMaterial[materialIndex] : meta.originalMaterial;
          material.transparent = number < 0.999 || !!original?.transparent;
        }
        material.needsUpdate = true;
      }
    }
  } else if (key === 'material.wireframe' || key === 'material.flatShading' || key === 'material.doubleSide') {
    for (const material of (Array.isArray(object.material) ? object.material : [object.material])) {
      if (!material) continue;
      if (key === 'material.wireframe' && 'wireframe' in material) material.wireframe = checked;
      if (key === 'material.flatShading' && 'flatShading' in material) material.flatShading = checked;
      if (key === 'material.doubleSide') material.side = checked ? THREE.DoubleSide : THREE.FrontSide;
      material.needsUpdate = true;
    }
  } else if (key === 'uv.flipU' || key === 'uv.flipV') {
    const invertU = $('inspector-data').querySelector('[data-mesh-edit="uv.flipU"]')?.checked ?? meta.uvFlipU;
    const invertV = $('inspector-data').querySelector('[data-mesh-edit="uv.flipV"]')?.checked ?? meta.uvFlipV;
    applyMeshUvFlips(meta, invertU, invertV);
  }
  object.updateMatrixWorld(true);
  const output = $('inspector-data').querySelector(`[data-mesh-output-for="${CSS.escape(key)}"]`);
  if (output) output.value = output.textContent = input.value;
  updateSceneStats();
}
function resetMeshTransform(meta) {
  if (!meta?.originalTransform) return;
  const t = meta.originalTransform, object = meta.object;
  object.matrixAutoUpdate = true;
  object.position.fromArray(t.position);
  object.rotation.fromArray(t.rotation);
  object.scale.fromArray(t.scale);
  object.updateMatrix(); object.updateMatrixWorld(true);
  updateInspector(meta); updateSceneStats();
  toast('Transformación restablecida.', 'success');
}
function resetMeshMaterial(meta) {
  if (!meta) return;
  if (state.wireframe) setWireframe(false);
  for (const texture of meta.generatedTextures || []) disposeTexture(texture);
  meta.generatedTextures = [];
  meta.object.material = cloneMaterialValue(meta.originalMaterial);
  meta.pbrOriginalMaterial = cloneMaterialValue(meta.originalMaterial);
  meta.pbrApplied = false;
  meta.wireframeMaterials = null;
  updateInspector(meta); updateSceneStats();
  toast('Material original restaurado.', 'success');
}
function recomputeMeshNormals(meta) {
  if (!meta?.object?.isMesh || !meta.object.geometry?.attributes?.position) return;
  try {
    const geometry = ensureUniqueMeshGeometry(meta);
    geometry.computeVertexNormals();
    if (geometry.attributes.normal) geometry.attributes.normal.needsUpdate = true;
    geometry.computeBoundingSphere();
    geometry.computeBoundingBox();
    updateInspector(meta); updateSceneStats();
    toast('Normales recalculadas.', 'success');
  } catch (error) { toast(`No se pudieron recalcular las normales: ${error.message}`, 'error'); }
}
function restoreSceneIsolation() {
  const snapshot = state.isolationSnapshot;
  if (!snapshot) return;
  for (const saved of snapshot.models) {
    saved.model.visible = saved.groupVisible;
    saved.model.group.visible = saved.groupVisible;
    for (const item of saved.meshes) {
      item.meta.object.visible = item.objectVisible;
      item.meta.visible = item.metaVisible;
      item.meta.modelVisible = item.modelVisible;
    }
  }
  state.isolationSnapshot = null; state.isolatedMeshId = null;
  refreshUI(); toast('Visibilidad original de la escena restaurada.', 'success');
}
function isolateActiveMesh(meta) {
  if (!meta) return;
  if (state.isolationSnapshot && state.isolatedMeshId === meta.id) { restoreSceneIsolation(); return; }
  if (!state.isolationSnapshot) {
    state.isolationSnapshot = {models: state.models.map(model => ({
      model, groupVisible: model.group.visible,
      meshes: model.meshes.map(item => ({meta:item, objectVisible:item.object.visible, metaVisible:item.visible, modelVisible:item.modelVisible})),
    }))};
  }
  for (const model of state.models) model.group.visible = true;
  for (const item of allMeshRecords()) {
    item.object.visible = item.id === meta.id;
    item.visible = item.id === meta.id;
    item.modelVisible = true;
  }
  state.isolatedMeshId = meta.id;
  refreshUI();
  toast(`Malla aislada: ${meta.name}. Pulsa “Aislar malla” otra vez para restaurar la escena.`, 'success');
}
function removeMeshRecord(meta) {
  if (!meta) return;
  if (!window.confirm(`¿Eliminar “${meta.name}” de la escena? El archivo original no se modifica.`)) return;
  if (state.wireframe) setWireframe(false);
  const model = getModel(meta.modelId), object = meta.object;
  const otherRecords = allMeshRecords().filter(item => item.id !== meta.id);
  const geometry = object.geometry;
  const otherGeometries = new Set(otherRecords.map(item => item.object.geometry));
  const materials = [...new Set((Array.isArray(object.material) ? object.material : [object.material]).filter(Boolean))];
  const otherMaterials = new Set(otherRecords.flatMap(item => Array.isArray(item.object.material) ? item.object.material : [item.object.material]).filter(Boolean));
  const otherTextures = new Set();
  for (const material of otherMaterials) for (const value of Object.values(material)) if (value?.isTexture) otherTextures.add(value);
  for (const material of materials) {
    if (otherMaterials.has(material)) continue;
    for (const value of Object.values(material)) if (value?.isTexture && !otherTextures.has(value)) value.dispose();
    material.dispose();
  }
  for (const texture of meta.generatedTextures || []) if (!otherTextures.has(texture)) texture.dispose();
  if (geometry && !otherGeometries.has(geometry)) geometry.dispose();
  object.parent?.remove(object);
  if (model) model.meshes = model.meshes.filter(item => item.id !== meta.id);
  if (state.isolationSnapshot) { state.isolationSnapshot = null; state.isolatedMeshId = null; }
  if (state.activeMeshId === meta.id) state.activeMeshId = otherRecords[0]?.id ?? null;
  if (model && model.meshes.length === 0) removeModel(model.id);
  else refreshUI();
  toast(`Malla eliminada de la escena: ${meta.name}`, 'success');
}
function handleInspectorAction(action) {
  const meta = getMeshMeta(state.activeMeshId);
  if (!meta) return;
  if (action === 'focus') frameObject(meta.object);
  else if (action === 'reset-transform') resetMeshTransform(meta);
  else if (action === 'reset-material') resetMeshMaterial(meta);
  else if (action === 'recompute-normals') recomputeMeshNormals(meta);
  else if (action === 'isolate') isolateActiveMesh(meta);
  else if (action === 'remove') removeMeshRecord(meta);
}

function refreshSelectionClassUI() {
  const count = selectedMeshRecords({exportableOnly:true}).length;
  $('pbr-status').textContent = count ? `${count} malla(s) seleccionada(s) para aplicar material.` : 'Selecciona una o varias mallas en el panel Escena.';
}

// ---------- Import LAS / LAZ ----------
function findAttribute(attributes, names) {
  if (!attributes) return null;
  const wanted = names.map(name => normalizeName(name));
  for (const [name, raw] of Object.entries(attributes)) {
    if (wanted.includes(normalizeName(name))) {
      if (raw?.value && ArrayBuffer.isView(raw.value)) return {name, values: raw.value, size: raw.size || 1, count: raw.count || raw.value.length / (raw.size || 1)};
      if (ArrayBuffer.isView(raw)) return {name, values: raw, size: 1, count: raw.length};
    }
  }
  return null;
}
function normalizeName(name) { return String(name).replace(/[^a-z0-9]/gi,'').toLowerCase(); }
function getAccessorValue(parsed, names) {
  const attr = findAttribute(parsed?.attributes, names);
  if (attr) return attr;
  for (const name of names) {
    const raw = parsed?.[name] ?? parsed?.attributes?.[name];
    if (raw?.value && ArrayBuffer.isView(raw.value)) return {name, values: raw.value, size: raw.size || 1, count: raw.count || raw.value.length / (raw.size || 1)};
    if (ArrayBuffer.isView(raw)) return {name, values: raw, size: 1, count: raw.length};
  }
  return null;
}
function normalizeColorChannel(v, sourceArray) {
  const max = sourceArray instanceof Uint16Array ? 65535 : sourceArray instanceof Int16Array ? 32767 : 255;
  if (!Number.isFinite(v)) return 180;
  if (v >= 0 && v <= 1 && (sourceArray instanceof Float32Array || sourceArray instanceof Float64Array)) return Math.round(v * 255);
  if (max > 255 && v > 255) return Math.round(v / 257);
  return Math.max(0, Math.min(255, Math.round(v)));
}
function classificationColor(cls) {
  const palette = ['#7ab6ea','#d8b27a','#7fcbab','#d8909a','#b99de7','#9baab8','#e5cd71','#73c6d6'];
  const index = Math.abs(Number(cls) || 0) % palette.length;
  const hex = palette[index].slice(1);
  return [0, 2, 4].map(offset => Number.parseInt(hex.slice(offset, offset + 2), 16));
}
function sourceColorAt(point, mode, bounds) {
  if (mode === 'rgb' && point.color) return point.color;
  if (mode === 'classification') return classificationColor(point.classification ?? 0);
  if (mode === 'intensity') {
    const value = Math.max(0, Math.min(1, (point.intensity || 0) / Math.max(1, bounds?.maxIntensity ?? 65535)));
    const ramp = colorRamp(value);
    return ramp;
  }
  if (mode === 'nir') {
    const value = Math.max(0, Math.min(1, (point.nir || 0) / Math.max(1, bounds?.maxNir ?? 65535)));
    return [Math.round(30+225*value),Math.round(45+150*value),Math.round(230*(1-value)+25)];
  }
  const z = point.z;
  const range = Math.max(1e-8, (bounds?.maxZ ?? z) - (bounds?.minZ ?? z));
  return colorRamp((z-(bounds?.minZ ?? z))/range);
}
let lasDependenciesPromise = null;
async function loadLasDependencies() {
  // Vite bundles these dependencies and their parser chunks into the site itself.
  // Keep the import lazy so a LAS decoder problem never prevents the GLB viewer from starting.
  if (!lasDependenciesPromise) {
    lasDependenciesPromise = (async () => {
      const [core, las] = await Promise.all([
        import('@loaders.gl/core'),
        import('@loaders.gl/pointclouds/las'),
      ]);
      if (typeof core.parse !== 'function' || !las.LASLoader) {
        throw new Error('El paquete integrado no ha expuesto parse/LASLoader.');
      }
      // Explicit preload resolves the package's parser entry point before parsing the file.
      if (typeof las.LASLoader.preload === 'function') await las.LASLoader.preload();
      return {parse: core.parse, LASLoader: las.LASLoader};
    })().catch(error => {
      lasDependenciesPromise = null;
      const detail = error instanceof Error ? error.message : String(error);
      throw new Error(`No se pudo inicializar el decodificador LAS/LAZ integrado. Recarga la página; si persiste, comprueba que GitHub Pages haya publicado todos los archivos de la última compilación. Detalle: ${detail}`, {cause: error});
    });
  }
  return lasDependenciesPromise;
}

function colorRamp(t) {
  const stops = [[24,60,106],[33,132,152],[120,183,112],[226,196,105],[190,92,70]];
  const scaled = Math.max(0,Math.min(0.999999,t))*(stops.length-1);
  const i=Math.floor(scaled), f=scaled-i;
  return stops[i].map((v,k)=>Math.round(v+(stops[i+1][k]-v)*f));
}
async function importLasFile(file) {
  if (state.busy) return;
  state.busy = true; setStatus(`Leyendo ${file.name}…`, 'busy');
  $('generate-status').textContent = 'Decodificando LAS/LAZ en el navegador…';
  $('btn-generate').disabled = true;
  try {
    if (file.size > 700 * 1024 * 1024) toast('El archivo supera 700 MB. Un navegador puede quedarse sin memoria al descomprimirlo.', 'warn', 7000);
    await new Promise(resolve => setTimeout(resolve, 25));
    const {parse, LASLoader} = await loadLasDependencies();
    const buffer = await file.arrayBuffer();
    const parsed = await parse(new Uint8Array(buffer), LASLoader, {
      las: {shape: 'mesh', fp64: true, colorDepth: 'auto', columns: ['POSITION','classification','COLOR_0','intensity','NIR']},
    });
    const posAttr = getAccessorValue(parsed, ['POSITION','positions','position']);
    if (!posAttr?.values || posAttr.size < 3) throw new Error('El decodificador no ha devuelto las coordenadas XYZ del archivo.');
    const pos = posAttr.values;
    const n = Math.floor(pos.length / 3);
    if (n < 3) throw new Error('La nube contiene menos de tres puntos.');
    const classAttr = getAccessorValue(parsed, ['classification','CLASSIFICATION','class']);
    const rgbAttr = getAccessorValue(parsed, ['COLOR_0','color','colors','rgb']);
    const intensityAttr = getAccessorValue(parsed, ['intensity','INTENSITY']);
    const nirAttr = getAccessorValue(parsed, ['NIR','nir','nearinfrared']);
    const sourceBounds = {minX:Infinity,minY:Infinity,minZ:Infinity,maxX:-Infinity,maxY:-Infinity,maxZ:-Infinity};
    for (let i=0;i<n;i++) {
      const x=Number(pos[i*3]), y=Number(pos[i*3+1]), z=Number(pos[i*3+2]);
      if (!Number.isFinite(x)||!Number.isFinite(y)||!Number.isFinite(z)) continue;
      sourceBounds.minX=Math.min(sourceBounds.minX,x); sourceBounds.maxX=Math.max(sourceBounds.maxX,x);
      sourceBounds.minY=Math.min(sourceBounds.minY,y); sourceBounds.maxY=Math.max(sourceBounds.maxY,y);
      sourceBounds.minZ=Math.min(sourceBounds.minZ,z); sourceBounds.maxZ=Math.max(sourceBounds.maxZ,z);
      if (i % 800000 === 0 && i) { $('generate-status').textContent = `Leyendo extensión espacial · ${Math.round(100*i/n)}%`; await new Promise(resolve=>setTimeout(resolve,0)); }
    }
    if (!Number.isFinite(sourceBounds.minX)) throw new Error('No se han encontrado coordenadas finitas.');
    if (!state.geoAnchor) state.geoAnchor = {x:sourceBounds.minX,y:sourceBounds.minY,z:sourceBounds.minZ};
    const area=Math.max(1, (sourceBounds.maxX-sourceBounds.minX)*(sourceBounds.maxY-sourceBounds.minY));
    const cellSize=Math.max(0.25, Math.sqrt(area/130000));
    const bins = new Map();
    const hasColor = !!rgbAttr && rgbAttr.size >= 3;
    const classCounts = new Map();
    const maxIntensity = Math.max(1, intensityAttr ? maxArray(intensityAttr.values) : 65535);
    const maxNir = Math.max(1, nirAttr ? maxArray(nirAttr.values) : 65535);
    sourceBounds.maxIntensity = maxIntensity;
    sourceBounds.maxNir = maxNir;
    for (let i=0;i<n;i++) {
      const x=Number(pos[i*3]),y=Number(pos[i*3+1]),z=Number(pos[i*3+2]);
      if (!Number.isFinite(x)||!Number.isFinite(y)||!Number.isFinite(z)) continue;
      const cls = classAttr && i < classAttr.values.length ? Number(classAttr.values[i]) : 2;
      const color = hasColor ? [0,1,2].map(k=>normalizeColorChannel(rgbAttr.values[i*rgbAttr.size+k],rgbAttr.values)) : null;
      const intensity = intensityAttr && i < intensityAttr.values.length ? Number(intensityAttr.values[i]) : 0;
      const nir = nirAttr && i < nirAttr.values.length ? Number(nirAttr.values[i]) : 0;
      const key=`${cls}:${Math.floor((x-sourceBounds.minX)/cellSize)}:${Math.floor((y-sourceBounds.minY)/cellSize)}`;
      let b=bins.get(key);
      if (!b) { b={x:0,y:0,z:0,count:0,classification:cls,color:color?[0,0,0]:null,intensity:0,nir:0}; bins.set(key,b); }
      const c=b.count; b.x+=x; b.y+=y; b.z+=z; b.count++;
      if (color) for (let k=0;k<3;k++) b.color[k]+=color[k];
      b.intensity+=intensity; b.nir+=nir;
      classCounts.set(cls,(classCounts.get(cls)||0)+1);
      if (i % 250000 === 0 && i) {
        $('generate-status').textContent = `Muestreando puntos · ${Math.round(100*i/n)}%`;
        await new Promise(resolve=>setTimeout(resolve,0));
      }
    }
    let sourcePoints = [...bins.values()].map(b=>({
      x:b.x/b.count,y:b.y/b.count,z:b.z/b.count,classification:b.classification,
      color:b.color?b.color.map(v=>Math.round(v/b.count)):null,
      intensity:b.intensity/b.count,nir:b.nir/b.count,
    }));
    const observedClasses=[...new Set(sourcePoints.map(p=>p.classification))].sort((a,b)=>a-b);
    const maxCloudPoints=450000;
    if (sourcePoints.length > maxCloudPoints) {
      const stride=sourcePoints.length/maxCloudPoints, reduced=[];
      for(let i=0;i<maxCloudPoints;i++) reduced.push(sourcePoints[Math.floor(i*stride)]);
      sourcePoints=reduced;
    }
    const byClass = new Map();
    for (const point of sourcePoints) {
      if (!byClass.has(point.classification)) byClass.set(point.classification,[]);
      byClass.get(point.classification).push(point);
    }
    const previewPoints=sourcePoints.length > 200000 ? thinPointsByXY(sourcePoints,Math.max(cellSize,Math.sqrt(area/180000)),180000) : sourcePoints;
    const pointGeometry = new THREE.BufferGeometry();
    const pointPositions = new Float32Array(previewPoints.length*3);
    const pointColors = new Float32Array(previewPoints.length*3);
    const firstClass=observedClasses[0] ?? 2;
    for (let i=0;i<previewPoints.length;i++) {
      const p=previewPoints[i];
      pointPositions[i*3]=p.x-state.geoAnchor.x;
      pointPositions[i*3+1]=p.z-state.geoAnchor.z;
      pointPositions[i*3+2]=-(p.y-state.geoAnchor.y);
      const c=sourceColorAt(p,hasColor?'rgb':'classification',sourceBounds);
      pointColors[i*3]=c[0]/255; pointColors[i*3+1]=c[1]/255; pointColors[i*3+2]=c[2]/255;
    }
    pointGeometry.setAttribute('position',new THREE.BufferAttribute(pointPositions,3));
    pointGeometry.setAttribute('color',new THREE.BufferAttribute(pointColors,3));
    pointGeometry.computeBoundingSphere();
    const span=Math.max(sourceBounds.maxX-sourceBounds.minX,sourceBounds.maxY-sourceBounds.minY,sourceBounds.maxZ-sourceBounds.minZ,1);
    const pointsMaterial=new THREE.PointsMaterial({size:Math.max(span/1800,0.015),sizeAttenuation:true,vertexColors:true,transparent:true,opacity:0.85,depthWrite:false});
    const pointCloudObject=new THREE.Points(pointGeometry,pointsMaterial);
    pointCloudObject.name=`${file.name} · puntos`;
    pointCloudObject.userData.ownedGeometry=true;
    const pointGroup=new THREE.Group(); pointGroup.name=`${file.name} · nube de puntos`; pointGroup.add(pointCloudObject);
    const model=addModelRecord(pointGroup,{name:file.name,kind:'LAS/LAZ · puntos',size:file.size,sourceInfo:{pointCount:n, sampledPoints:sourcePoints.length, classes:observedClasses, bounds:sourceBounds},selectMeshes:false});
    // Point clouds are for reference; prevent accidental GLB export selection.
    for (const meta of model.meshes) { meta.exportable=false; meta.selected=false; meta.classification=null; }
    state.sourceCloud={file,fileName:file.name,pointCount:n,sourcePoints,byClass,observedClasses,hasColor,bounds:sourceBounds,maxIntensity,maxNir,cellSize,pointModelId:model.id,parsedHeader:parsed?.header||parsed?.loaderData?.metadata||null};
    state.pointColorMode=hasColor?'rgb':'classification';
    $('source-name').textContent=file.name;
    $('source-meta').textContent=`${n.toLocaleString('es-ES')} puntos · ${observedClasses.length} clases · ${prettyBytes(file.size)}`;
    $('mesh-classes').value=observedClasses.includes(2) ? '2,3,4,5,6,9,11,17'.split(',').map(Number).filter(x=>observedClasses.includes(x)).join(',') || 'all' : 'all';
    $('color-by').value=hasColor?'rgb':'classification';
    $('generate-status').textContent=`Nube preparada: ${sourcePoints.length.toLocaleString('es-ES')} puntos representativos disponibles para la reconstrucción web.`;
    $('viewport-empty').style.display='none';
    $('viewport-coordinates').textContent=`CRS LOCAL · ${observedClasses.length} CLASES`;
    $('btn-generate').disabled=false;
    state.lastImportedFiles.push({name:file.name,size:file.size,type:'LAS/LAZ'});
    frameObject(pointGroup);
    setStatus(`Nube importada · ${n.toLocaleString('es-ES')} puntos`,'ready');
    toast(`Nube importada: ${n.toLocaleString('es-ES')} puntos, ${observedClasses.length} clases detectadas.`,'success',5000);
    refreshUI();
  } catch (error) {
    console.error(error);
    $('generate-status').textContent=`No se pudo importar la nube: ${error.message}`;
    setStatus('Error al importar LAS/LAZ','error');
    toast(`No se pudo leer ${file.name}: ${error.message}`,'error',8000);
  } finally {
    state.busy=false; $('btn-generate').disabled=!state.sourceCloud; endProgress(); refreshUI();
  }
}
function maxArray(values) {
  let max=0; const step=Math.max(1,Math.floor(values.length/100000));
  for(let i=0;i<values.length;i+=step) if(Number.isFinite(values[i])) max=Math.max(max,values[i]);
  return max;
}

// ---------- GLB / GLTF import ----------
function parseGlbJson(buffer) {
  try {
    const view=new DataView(buffer);
    if(view.byteLength<20 || view.getUint32(0,true)!==0x46546c67) return null;
    let offset=12;
    const length=view.getUint32(offset,true); const type=view.getUint32(offset+4,true); offset+=8;
    if(type!==0x4e4f534a || length>view.byteLength-offset) return null;
    const text=new TextDecoder().decode(new Uint8Array(buffer,offset,length)).replace(/[\u0000\u0020]+$/,'');
    return JSON.parse(text);
  } catch { return null; }
}
async function importGLTFFiles(files) {
  const fileList=[...files];
  const gltfFiles=fileList.filter(f=>/\.(glb|gltf)$/i.test(f.name));
  if(!gltfFiles.length) return;
  for(const file of gltfFiles) {
    if(state.busy) return;
    state.busy=true; setStatus(`Abriendo ${file.name}…`,'busy');
    try {
      const urlMap=new Map();
      for(const resource of fileList) {
        const normalized=resource.name.toLowerCase();
        if(!urlMap.has(normalized)) urlMap.set(normalized,URL.createObjectURL(resource));
      }
      const manager=new THREE.LoadingManager();
      manager.setURLModifier(url=>{
        let clean=decodeURIComponent(String(url)).split(/[?#]/)[0];
        const base=clean.split('/').pop().toLowerCase();
        return urlMap.get(base) || url;
      });
      const loader=new GLTFLoader(manager);
      const buffer=await file.arrayBuffer();
      const gltf=await new Promise((resolve,reject)=>loader.parse(buffer,'',resolve,reject));
      const json=file.name.toLowerCase().endsWith('.glb')?parseGlbJson(buffer):gltf.parser?.json;
      let georef=null;
      const extras=json?.asset?.extras;
      const sceneExtras=json?.scenes?.[json?.scene ?? 0]?.extras;
      const origin=extras?.coordinateOrigin || extras?.metadata?.glb_local_origin || sceneExtras?.coordinateOrigin || null;
      const generator=String(json?.asset?.generator||'').toLowerCase();
      const sceneGenerator=String(sceneExtras?.generator||'').toLowerCase();
      const generatedByPython=generator.includes('laz2model') && !!extras?.coordinateOrigin;
      const generatedByWeb=sceneGenerator.includes('laz2model studio web') && !!sceneExtras?.coordinateOrigin;
      if(generatedByPython || generatedByWeb) {
        if(!state.geoAnchor) state.geoAnchor={x:Number(origin.x)||0,y:Number(origin.y)||0,z:Number(origin.z)||0};
        const offsetX=(Number(origin.x)||0)-state.geoAnchor.x;
        const offsetY=(Number(origin.y)||0)-state.geoAnchor.y;
        const offsetZ=(Number(origin.z)||0)-state.geoAnchor.z;
        if(generatedByPython) {
          gltf.scene.rotation.x=-Math.PI/2; // Python GLB vertices use LAS Z-up; transform to glTF/Three Y-up.
          gltf.scene.position.set(offsetX,offsetZ,-offsetY);
        } else {
          // Browser-exported GLB already has Y-up/world transforms baked into its mesh nodes.
          gltf.scene.position.set(offsetX,offsetZ,-offsetY);
        }
        georef={origin:{x:Number(origin.x)||0,y:Number(origin.y)||0,z:Number(origin.z)||0},coordinateSystem:generatedByPython?'LAS Z-up transformed to glTF Y-up':'glTF Y-up with source coordinate origin in scene extras'};
      }
      gltf.scene.name=file.name;
      gltf.scene.traverse(obj=>{
        if(obj.isMesh) {
          obj.castShadow=true; obj.receiveShadow=true;
          if(obj.geometry && !obj.geometry.attributes.normal) obj.geometry.computeVertexNormals();
          obj.userData.originalMaterial = cloneMaterialValue(obj.material);
        }
      });
      const model=addModelRecord(gltf.scene,{name:file.name,kind:'GLB/GLTF',size:file.size,georef,selectMeshes:true});
      model.objectURLs=[...urlMap.values()];
      for(const meta of model.meshes) {
        if(meta.exportable) {
          meta.pbrOriginalMaterial=cloneMaterialValue(meta.object.material);
          meta.selected=true;
        }
      }
      // URLs can be revoked after GLTFLoader has resolved its image decodes; blob-backed images remain usable in the texture objects.
      for(const url of urlMap.values()) URL.revokeObjectURL(url);
      state.lastImportedFiles.push({name:file.name,size:file.size,type:'GLB/GLTF'});
      $('viewport-empty').style.display='none';
      frameObject(model.group);
      setStatus(`Modelo importado · ${file.name}`,'ready');
      toast(`Modelo 3D importado: ${file.name}`,'success');
    } catch(error) {
      console.error(error);
      toast(`Error al abrir ${file.name}: ${error.message}`,'error',8000);
      setStatus('Error al importar GLB/GLTF','error');
    } finally { state.busy=false; refreshUI(); }
  }
}
function cloneMaterialValue(material) {
  if(Array.isArray(material)) return material.map(m=>m?.clone?.()||m);
  return material?.clone?.()||material;
}
async function importFiles(fileList) {
  const files=[...fileList].filter(Boolean);
  if(!files.length || state.busy) return;
  const lasFiles=files.filter(f=>/\.(las|laz)$/i.test(f.name));
  const gltfFiles=files.filter(f=>/\.(glb|gltf)$/i.test(f.name));
  const extraFiles=files.filter(f=>/\.(bin|png|jpe?g|webp)$/i.test(f.name));
  if(!lasFiles.length&&!gltfFiles.length) {
    toast('Selecciona archivos LAS, LAZ, GLB o GLTF. Para GLTF externo, añade también BIN y texturas.','warn');
    return;
  }
  if(gltfFiles.length) await importGLTFFiles([...gltfFiles,...extraFiles]);
  for(const file of lasFiles) await importLasFile(file);
}

// ---------- Texture baking helpers ----------
function canvasTexture(canvas, colorTexture=false) {
  const texture=new THREE.CanvasTexture(canvas);
  texture.flipY=GENERATED_CANVAS_TEXTURE_FLIP_Y; // Canvas top-left pixels must align with terrain UV V.
  texture.wrapS=THREE.ClampToEdgeWrapping; texture.wrapT=THREE.ClampToEdgeWrapping;
  texture.magFilter=THREE.LinearFilter; texture.minFilter=THREE.LinearMipmapLinearFilter;
  texture.generateMipmaps=true;
  texture.colorSpace=colorTexture?THREE.SRGBColorSpace:THREE.NoColorSpace;
  texture.userData.laz2modelOwned=true;
  texture.needsUpdate=true;
  return texture;
}
function canvasFromImageData(width,height,data) {
  const canvas=document.createElement('canvas');canvas.width=width;canvas.height=height;
  const ctx=canvas.getContext('2d',{willReadFrequently:true});
  const image=ctx.createImageData(width,height);image.data.set(data);ctx.putImageData(image,0,0);
  return canvas;
}
function boundsForPoints(points) {
  const b={minX:Infinity,minY:Infinity,minZ:Infinity,maxX:-Infinity,maxY:-Infinity,maxZ:-Infinity};
  for(const p of points){b.minX=Math.min(b.minX,p.x);b.maxX=Math.max(b.maxX,p.x);b.minY=Math.min(b.minY,p.y);b.maxY=Math.max(b.maxY,p.y);b.minZ=Math.min(b.minZ,p.z);b.maxZ=Math.max(b.maxZ,p.z);}
  if(!Number.isFinite(b.minX)) return {minX:0,maxX:1,minY:0,maxY:1,minZ:0,maxZ:1};
  return b;
}
function rasterSize(bounds, maxSize) {
  const dx=Math.max(1e-6,bounds.maxX-bounds.minX),dy=Math.max(1e-6,bounds.maxY-bounds.minY);
  const longest=Math.max(dx,dy); const w=Math.max(16,Math.round(maxSize*dx/longest)); const h=Math.max(16,Math.round(maxSize*dy/longest));
  return {w,h};
}
function generateTerrainCanvases(points,bounds,maxSize,settings,colorMode='rgb') {
  const {w,h}=rasterSize(bounds,maxSize); const length=w*h;
  const heightSums=new Float32Array(length), colorSums=new Float32Array(length*3), counts=new Uint32Array(length);
  const globalBounds=state.sourceCloud?.bounds||bounds;
  for(const p of points){
    const u=(p.x-bounds.minX)/Math.max(1e-8,bounds.maxX-bounds.minX);
    const v=(p.y-bounds.minY)/Math.max(1e-8,bounds.maxY-bounds.minY);
    const x=Math.max(0,Math.min(w-1,Math.round(u*(w-1))));
    const y=Math.max(0,Math.min(h-1,Math.round((1-v)*(h-1))));
    const idx=y*w+x; counts[idx]++; heightSums[idx]+=p.z;
    const c=sourceColorAt(p,colorMode,globalBounds);
    colorSums[idx*3]+=c[0];colorSums[idx*3+1]+=c[1];colorSums[idx*3+2]+=c[2];
  }
  const heights=new Float32Array(length); const colors=new Uint8ClampedArray(length*3); const filled=new Uint8Array(length); const queue=new Int32Array(length); let tail=0;
  let seeds=0;
  for(let i=0;i<length;i++) if(counts[i]){
    const inv=1/counts[i];heights[i]=heightSums[i]*inv;
    for(let k=0;k<3;k++) colors[i*3+k]=Math.round(colorSums[i*3+k]*inv);
    filled[i]=1;queue[tail++]=i;seeds++;
  }
  if(!seeds){heights.fill(0);for(let i=0;i<length;i++){colors[i*3]=130;colors[i*3+1]=150;colors[i*3+2]=175;filled[i]=1;}}
  else {
    // Multi-source flood fill propagates the nearest observed texel without quadratic nearest-neighbour searches.
    let head=0;
    while(head<tail){
      const idx=queue[head++],x=idx%w,y=Math.floor(idx/w);
      const neighbors=[];if(x>0)neighbors.push(idx-1);if(x+1<w)neighbors.push(idx+1);if(y>0)neighbors.push(idx-w);if(y+1<h)neighbors.push(idx+w);
      for(const ni of neighbors) if(!filled[ni]){
        filled[ni]=1;heights[ni]=heights[idx];colors[ni*3]=colors[idx*3];colors[ni*3+1]=colors[idx*3+1];colors[ni*3+2]=colors[idx*3+2];queue[tail++]=ni;
      }
    }
  }
  const albedoData=new Uint8ClampedArray(length*4), ormData=new Uint8ClampedArray(length*4), normalData=new Uint8ClampedArray(length*4);
  const dx=Math.max(1e-6,(bounds.maxX-bounds.minX)/Math.max(1,w-1));
  const dy=Math.max(1e-6,(bounds.maxY-bounds.minY)/Math.max(1,h-1));
  const rough=Math.max(0,Math.min(1,settings.roughness))*255;
  const metal=Math.max(0,Math.min(1,settings.metalness))*255;
  const aoStrength=Math.max(0,Math.min(1,settings.ao));
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){
    const i=y*w+x, j=i*4, ci=i*3;
    albedoData[j]=colors[ci];albedoData[j+1]=colors[ci+1];albedoData[j+2]=colors[ci+2];albedoData[j+3]=255;
    const left=heights[y*w+Math.max(0,x-1)],right=heights[y*w+Math.min(w-1,x+1)];
    const top=heights[Math.max(0,y-1)*w+x],bottom=heights[Math.min(h-1,y+1)*w+x];
    const dzdx=(right-left)/(x===0||x===w-1?dx:2*dx);
    // Image rows go down, while source Y goes north/up.
    const dzdy=(top-bottom)/(y===0||y===h-1?dy:2*dy);
    let nx=-dzdx,ny=-dzdy,nz=1;const norm=Math.hypot(nx,ny,nz)||1;nx/=norm;ny/=norm;nz/=norm;
    normalData[j]=Math.round((nx*0.5+0.5)*255);normalData[j+1]=Math.round((ny*0.5+0.5)*255);normalData[j+2]=Math.round((nz*0.5+0.5)*255);normalData[j+3]=255;
    const neighborMean=(left+right+top+bottom)*0.25;
    const depression=Math.max(0,neighborMean-heights[i]);
    const ao=Math.max(0,Math.min(1,1-depression*0.035*aoStrength));
    ormData[j]=Math.round(ao*255);ormData[j+1]=Math.round(rough);ormData[j+2]=Math.round(metal);ormData[j+3]=255;
  }
  return {albedo:canvasFromImageData(w,h,albedoData),orm:canvasFromImageData(w,h,ormData),normal:canvasFromImageData(w,h,normalData),heightField:{width:w,height:h,values:heights,bounds:{...bounds}}};
}
function ensureUV(geometry) {
  if(geometry.attributes.uv) {
    if(!geometry.attributes.uv2 && geometry.attributes.uv1) geometry.setAttribute('uv2',geometry.attributes.uv1.clone());
    else if(!geometry.attributes.uv2) geometry.setAttribute('uv2',geometry.attributes.uv.clone());
    return;
  }
  const pos=geometry.attributes.position;if(!pos)return;
  geometry.computeBoundingBox();const b=geometry.boundingBox;
  const sx=Math.max(1e-8,b.max.x-b.min.x),sz=Math.max(1e-8,b.max.z-b.min.z),sy=Math.max(1e-8,b.max.y-b.min.y);
  const uv=new Float32Array(pos.count*2);
  for(let i=0;i<pos.count;i++){
    const x=pos.getX(i),y=pos.getY(i),z=pos.getZ(i);
    uv[i*2]=(x-b.min.x)/sx;
    uv[i*2+1]=Math.abs(sz)>Math.abs(sy)?(z-b.min.z)/sz:(y-b.min.y)/sy;
  }
  geometry.setAttribute('uv',new THREE.BufferAttribute(uv,2));
  geometry.setAttribute('uv2',new THREE.BufferAttribute(uv.slice(),2));
}
function bakeGeometryNormalCanvas(geometry,size) {
  ensureUV(geometry);
  if(!geometry.attributes.normal) geometry.computeVertexNormals();
  const canvas=document.createElement('canvas');canvas.width=size;canvas.height=size;
  const ctx=canvas.getContext('2d');ctx.fillStyle='rgb(128,128,255)';ctx.fillRect(0,0,size,size);
  const pos=geometry.attributes.position,uv=geometry.attributes.uv,normals=geometry.attributes.normal;
  const idx=geometry.index?.array;const triCount=idx?Math.floor(idx.length/3):Math.floor(pos.count/3);
  for(let face=0;face<triCount;face++){
    const ids=idx?[idx[face*3],idx[face*3+1],idx[face*3+2]]:[face*3,face*3+1,face*3+2];
    const P=ids.map(i=>new THREE.Vector3(pos.getX(i),pos.getY(i),pos.getZ(i)));
    const U=ids.map(i=>new THREE.Vector2(uv.getX(i),uv.getY(i)));
    const e1=P[1].clone().sub(P[0]),e2=P[2].clone().sub(P[0]);
    const faceNormal=e1.clone().cross(e2).normalize();
    const normal=new THREE.Vector3().add(new THREE.Vector3(normals.getX(ids[0]),normals.getY(ids[0]),normals.getZ(ids[0])))
      .add(new THREE.Vector3(normals.getX(ids[1]),normals.getY(ids[1]),normals.getZ(ids[1])))
      .add(new THREE.Vector3(normals.getX(ids[2]),normals.getY(ids[2]),normals.getZ(ids[2]))).normalize();
    const du1=U[1].x-U[0].x,dv1=U[1].y-U[0].y,du2=U[2].x-U[0].x,dv2=U[2].y-U[0].y;
    const denom=du1*dv2-du2*dv1;
    let tangent;
    if(Math.abs(denom)>1e-10) tangent=e1.clone().multiplyScalar(dv2).addScaledVector(e2,-dv1).multiplyScalar(1/denom);
    else tangent=new THREE.Vector3(1,0,0);
    tangent.addScaledVector(normal,-tangent.dot(normal)).normalize();
    if(tangent.lengthSq()<1e-8) tangent.set(1,0,0);
    const bitangent=new THREE.Vector3().crossVectors(normal,tangent).normalize();
    if(denom<0)bitangent.negate();
    const nx=faceNormal.dot(tangent),ny=faceNormal.dot(bitangent),nz=faceNormal.dot(normal);
    const len=Math.hypot(nx,ny,nz)||1;
    const color=[nx/len,ny/len,nz/len].map(v=>Math.round((v*.5+.5)*255));
    ctx.fillStyle=`rgb(${color[0]},${color[1]},${color[2]})`;
    ctx.beginPath();
    for(let j=0;j<3;j++){const x=U[j].x*size,y=(1-U[j].y)*size;j===0?ctx.moveTo(x,y):ctx.lineTo(x,y);}
    ctx.closePath();ctx.fill();
  }
  return canvas;
}
function bakeGeometryOrmCanvas(geometry,size,settings) {
  ensureUV(geometry);
  const canvas=document.createElement('canvas');canvas.width=size;canvas.height=size;
  const ctx=canvas.getContext('2d');ctx.fillStyle=`rgb(255,${Math.round(settings.roughness*255)},${Math.round(settings.metalness*255)})`;ctx.fillRect(0,0,size,size);
  const pos=geometry.attributes.position,uv=geometry.attributes.uv,idx=geometry.index?.array;
  const normal=geometry.attributes.normal||null;const triCount=idx?Math.floor(idx.length/3):Math.floor(pos.count/3);
  for(let face=0;face<triCount;face++){
    const ids=idx?[idx[face*3],idx[face*3+1],idx[face*3+2]]:[face*3,face*3+1,face*3+2];
    const p0=new THREE.Vector3(pos.getX(ids[0]),pos.getY(ids[0]),pos.getZ(ids[0]));
    const p1=new THREE.Vector3(pos.getX(ids[1]),pos.getY(ids[1]),pos.getZ(ids[1]));
    const p2=new THREE.Vector3(pos.getX(ids[2]),pos.getY(ids[2]),pos.getZ(ids[2]));
    const fn=p1.sub(p0).cross(p2.sub(p0)).normalize();
    // A restrained orientation-based cavity proxy for geometry-only meshes; not ray-traced AO.
    const cavity=Math.max(0,1-Math.abs(fn.y));
    const ao=Math.round((1-settings.ao*cavity*.28)*255);
    ctx.fillStyle=`rgb(${ao},${Math.round(settings.roughness*255)},${Math.round(settings.metalness*255)})`;
    ctx.beginPath();for(let j=0;j<3;j++){const u=uv.getX(ids[j])*size,v=(1-uv.getY(ids[j]))*size;j===0?ctx.moveTo(u,v):ctx.lineTo(u,v);}ctx.closePath();ctx.fill();
  }
  return canvas;
}
function materialWithPbrMaps(oldMaterial, ormTexture, normalTexture, settings) {
  const material=oldMaterial?.clone?.() || new THREE.MeshStandardMaterial({color:0xffffff});
  if(!material.isMeshStandardMaterial && !material.isMeshPhysicalMaterial) {
    const baseColor=material.color?.clone?.() || new THREE.Color(0xffffff);
    const converted=new THREE.MeshStandardMaterial({color:baseColor,map:material.map||null,transparent:!!material.transparent,opacity:material.opacity??1,side:material.side??THREE.FrontSide});
    if(material.normalMap) converted.normalMap=material.normalMap;
    return materialWithPbrMaps(converted,ormTexture,normalTexture,settings);
  }
  material.roughness=1;material.metalness=1;
  material.roughnessMap=ormTexture;material.metalnessMap=ormTexture;material.aoMap=ormTexture;
  material.aoMapIntensity=settings.ao;
  material.normalMap=normalTexture;
  material.normalScale.set(settings.normalScale,settings.normalScale);
  material.side=THREE.DoubleSide;material.needsUpdate=true;
  material.userData.laz2modelPbr=true;
  return material;
}
function textureForCanvas(canvas,color=false) {return canvasTexture(canvas,color);}

// ---------- LAZ reconstruction ----------
function parseClassSelection(raw, available) {
  const val=String(raw||'all').trim().toLowerCase();
  if(!val||val==='all'||val==='todas')return available;
  const ids=val.split(/[\s,;]+/).filter(Boolean).map(Number).filter(Number.isInteger);
  return [...new Set(ids)].filter(id=>available.includes(id));
}
function geometryForSurface(points,faces,bounds,anchor) {
  const geom=new THREE.BufferGeometry();
  const positions=new Float32Array(points.length*3),uvs=new Float32Array(points.length*2),plyColors=new Uint8Array(points.length*3);
  const dx=Math.max(1e-8,bounds.maxX-bounds.minX),dy=Math.max(1e-8,bounds.maxY-bounds.minY);
  for(let i=0;i<points.length;i++){
    const p=points[i];positions[i*3]=p.x-anchor.x;positions[i*3+1]=p.z-anchor.z;positions[i*3+2]=-(p.y-anchor.y);
    uvs[i*2]=(p.x-bounds.minX)/dx;uvs[i*2+1]=(p.y-bounds.minY)/dy;
    const c=p.color||classificationColor(p.classification??0);plyColors[i*3]=c[0];plyColors[i*3+1]=c[1];plyColors[i*3+2]=c[2];
  }
  const indices=new Uint32Array(faces.length*3);
  for(let i=0;i<faces.length;i++){indices[i*3]=faces[i][0];indices[i*3+1]=faces[i][1];indices[i*3+2]=faces[i][2];}
  geom.setAttribute('position',new THREE.BufferAttribute(positions,3));
  geom.setAttribute('uv',new THREE.BufferAttribute(uvs,2));
  geom.setAttribute('uv2',new THREE.BufferAttribute(uvs.slice(),2));
  geom.setIndex(new THREE.BufferAttribute(indices,1));
  geom.computeVertexNormals();geom.computeBoundingBox();geom.computeBoundingSphere();
  return {geometry:geom,plyColors};
}
function getBoundsForClass(points) {return boundsForPoints(points);}
async function generateModelsFromLas() {
  if(!state.sourceCloud||state.busy)return;
  const cloud=state.sourceCloud;
  const cfg=readParams();
  const selectedClasses=parseClassSelection(cfg.meshClasses,cloud.observedClasses);
  if(!selectedClasses.length){toast('No hay clases seleccionadas disponibles en esta nube.','warn');return;}
  state.busy=true;setStatus('Generando mallas…','busy');$('btn-generate').disabled=true;$('generate-status').textContent='Preparando triangulación…';
  try {
    const group=new THREE.Group();group.name=`${cloud.fileName} · mallas`;
    const reports=[];let totalFaces=0;
    for(let index=0;index<selectedClasses.length;index++){
      const cls=selectedClasses[index];let classPoints=cloud.byClass.get(cls)||[];
      if(classPoints.length<3){reports.push({classification:cls,status:'skipped',reason:'Menos de 3 puntos'});continue;}
      setProgress(index/selectedClasses.length*90,`Clase ${cls} · preparando puntos`);
      await new Promise(resolve=>setTimeout(resolve,0));
      const clsBounds=getBoundsForClass(classPoints);
      const area=Math.max(1,(clsBounds.maxX-clsBounds.minX)*(clsBounds.maxY-clsBounds.minY));
      const cap=cfg.maxAdaptivePoints;
      const budgetSpacing=Math.sqrt(area/Math.max(3,cap));
      const spacing=cfg.method==='grid'?Math.max(cfg.resolution,budgetSpacing):Math.max(cfg.resolution*0.35,budgetSpacing*0.8);
      let reduced=thinPointsByXY(classPoints,spacing,cap);
      if(reduced.length<3){reports.push({classification:cls,status:'skipped',reason:'Insuficientes puntos tras muestreo'});continue;}
      let meshPoints,triangles;
      let effectiveResolution=Math.max(cfg.resolution,spacing);
      if(cfg.method==='grid'){
        const result=buildGridTriangles(reduced,effectiveResolution);meshPoints=result.points;triangles=result.triangles;
      } else {
        const delaunay=Delaunator.from(reduced,p=>p.x,p=>p.y);
        meshPoints=reduced;triangles=[];
        for(let i=0;i<delaunay.triangles.length;i+=3) triangles.push([delaunay.triangles[i],delaunay.triangles[i+1],delaunay.triangles[i+2]]);
      }
      const filter=filterSurfaceTriangles(meshPoints,triangles,{resolution:effectiveResolution,maxEdgeFactor:cfg.maxEdgeFactor,maxEdgeHeight:cfg.maxBrowserHeightJump,edgeFaldonFilter:cfg.edgeFaldonFilter,edgeFaldonAngle:cfg.edgeFaldonAngle,edgeFaldonBand:cfg.edgeFaldonBand,tileEdgeMargin:cfg.tileEdgeMargin},cloud.bounds);
      if(filter.triangles.length===0){reports.push({classification:cls,status:'skipped',reason:'Todos los triángulos se descartaron por límites/soporte',filter:filter.stats});continue;}
      const {geometry,plyColors}=geometryForSurface(meshPoints,filter.triangles,clsBounds,state.geoAnchor||{x:0,y:0,z:0});
      const tSize=Number(cfg.browserTextureSize)||1024;
      const canvases=cfg.noTexture?null:generateTerrainCanvases(classPoints,clsBounds,tSize,state.pbrSettings,cfg.colorBy);
      let material;
      if(canvases){
        const albedo=textureForCanvas(canvases.albedo,true),orm=textureForCanvas(canvases.orm,false),normal=textureForCanvas(canvases.normal,false);
        material=new THREE.MeshStandardMaterial({name:`Clase ${cls} PBR`,map:albedo,aoMap:orm,roughnessMap:orm,metalnessMap:orm,normalMap:normal,metalness:1,roughness:1,aoMapIntensity:state.pbrSettings.ao,normalScale:new THREE.Vector2(state.pbrSettings.normalScale,state.pbrSettings.normalScale),side:THREE.DoubleSide});
        material.userData.laz2modelOwned=true;
      } else material=new THREE.MeshStandardMaterial({name:`Clase ${cls}`,color:new THREE.Color().setRGB(...classificationColor(cls).map(v=>v/255)),roughness:state.pbrSettings.roughness,metalness:state.pbrSettings.metalness,side:THREE.DoubleSide});
      const mesh=new THREE.Mesh(geometry,material);mesh.name=`class_${String(cls).padStart(2,'0')} · ${className(cls)}`;mesh.castShadow=true;mesh.receiveShadow=true;
      mesh.userData.ownedGeometry=true;mesh.userData.classification=cls;mesh.userData.plyColors=plyColors;
      mesh.userData.reconstruction={filter:filter.stats,method:cfg.method,spacing,sourcePoints:classPoints.length,meshPoints:meshPoints.length,faces:filter.triangles.length};
      mesh.userData.pbrCanvases=canvases;
      group.add(mesh);totalFaces+=filter.triangles.length;
      reports.push({classification:cls,status:'ok',sourcePoints:classPoints.length,meshPoints:meshPoints.length,faces:filter.triangles.length,spacing,effectiveResolution,filter:filter.stats});
      setProgress((index+1)/selectedClasses.length*90,`Clase ${cls} · ${filter.triangles.length.toLocaleString('es-ES')} caras`);
    }
    if(!group.children.length)throw new Error('No se pudieron generar triángulos. Prueba otras clases, una resolución mayor o un factor máximo de arista más alto.');
    // The full output is a separate model, leaving the original point cloud available as reference.
    const model=addModelRecord(group,{name:`${cloud.fileName.replace(/\.(las|laz)$/i,'')} · mallas`,kind:`LAZ → ${cfg.method}`,size:null,selectMeshes:true,sourceInfo:{parameters:cfg,reports}});
    model.sourceInfo.reports=reports;
    for(const meta of model.meshes){
      meta.exportable=true;meta.selected=true;meta.classification=meta.object.userData.classification;
      const child=meta.object;
      // Preserve exact vertex/color ordering from the generated geometry (especially grid mode).
      meta.plyColors=child.userData.plyColors || null;
      const report=child.userData.reconstruction;
      meta.pbrOriginalMaterial=cloneMaterialValue(child.material);
      meta.pbrApplied=true;
      meta.reconstruction=child.userData.reconstruction;
    }
    state.activeMeshId=model.meshes[0]?.id||state.activeMeshId;
    setProgress(100,'Malla generada');$('generate-status').textContent=`Generación terminada: ${model.meshes.length} capas, ${totalFaces.toLocaleString('es-ES')} triángulos.`;
    $('viewport-empty').style.display='none';
    frameObject(model.group);
    toast(`Modelo generado: ${model.meshes.length} capas y ${totalFaces.toLocaleString('es-ES')} triángulos.`,'success',5500);
    setStatus(`Malla generada · ${totalFaces.toLocaleString('es-ES')} triángulos`,'ready');
  }catch(error){
    console.error(error);$('generate-status').textContent=`No se pudo generar la malla: ${error.message}`;toast(`Error de reconstrucción: ${error.message}`,'error',8000);setStatus('Error de generación','error');
  }finally{state.busy=false;endProgress();refreshUI();}
}
function className(cls) {
  const names={0:'sin clasificar',1:'no clasificado',2:'suelo',3:'vegetación baja',4:'vegetación media',5:'vegetación alta',6:'edificio',7:'punto bajo',9:'agua',11:'superficie vial',17:'puente'};
  return names[cls]||`clase ${cls}`;
}
function readParams() {
  const val=(id)=>$(id).value;
  const num=(id, fallback)=>{const n=Number(val(id));return Number.isFinite(n)?n:fallback;};
  const optionalNum=(id)=>val(id).trim()===''?null:num(id,null);
  return {
    method:val('method'),resolution:Math.max(.05,num('resolution',1)),maxAdaptivePoints:Math.max(1000,Math.floor(num('max-adaptive-points',150000))),
    meshClasses:val('mesh-classes').trim()||'all',colorBy:val('color-by'),maxEdgeFactor:Math.max(1,num('max-edge-factor',5)),
    tileEdgeMargin:optionalNum('tile-edge-margin'),edgeFaldonFilter:$('edge-faldon-filter').checked,
    edgeFaldonAngle:Math.max(15,Math.min(89,num('edge-faldon-angle',75))),edgeFaldonBand:optionalNum('edge-faldon-band'),
    maxBrowserHeightJump:Math.max(0,num('browser-max-height-jump',0)),maxEdgeHeight:Math.max(0,num('max-edge-height-cli',3)),
    browserTextureSize:Math.max(256,num('browser-texture-size',1024)),textureSize:Math.max(16,num('texture-size-cli',1024)),
    chunkSize:Math.max(10000,Math.floor(num('chunk-size',1000000))),interpolateDistance:Math.max(0,num('interpolate-distance',1.5)),
    maxErrorPercent:Math.max(0,num('max-error-percent',5)),classErrorPercent:val('class-error-percent').trim(),
    maxGridCells:Math.max(10000,Math.floor(num('max-grid-cells',3000000))),maxClassGridMb:Math.max(32,num('max-class-grid-mb',512)),
    adaptiveMaxLeafPoints:Math.max(8,Math.floor(num('adaptive-max-leaf-points',2048))),adaptiveMinLeafPoints:Math.max(4,Math.floor(num('adaptive-min-leaf-points',24))),
    preserveColorDetail:$('preserve-color-detail').checked,colorSplitThreshold:Math.max(0,num('color-split-threshold',40)),
    validationSamples:Math.max(0,Math.floor(num('validation-samples',20000))),textureQuality:Math.max(1,Math.min(100,num('texture-quality',78))),noTexture:$('no-texture').checked,
  };
}
function generateCliCommand(cfg, inputName = 'entrada.laz', output = 'resultado') {
  const q=(text)=>`"${String(text).replace(/"/g,'\\"')}"`;
  const args=['python -m laz2model convert',q(inputName),'-o',q(output),'--method',cfg.method,'--resolution',cfg.resolution,'--chunk-size',cfg.chunkSize,'--color-by',cfg.colorBy,'--mesh-classes',q(cfg.meshClasses||'all'),'--interpolate-distance',cfg.interpolateDistance,'--max-edge-height',cfg.maxEdgeHeight,'--max-error-percent',cfg.maxErrorPercent,'--max-grid-cells',cfg.maxGridCells,'--max-class-grid-mb',cfg.maxClassGridMb,'--max-edge-factor',cfg.maxEdgeFactor,'--max-adaptive-points',cfg.maxAdaptivePoints,'--adaptive-max-leaf-points',cfg.adaptiveMaxLeafPoints,'--adaptive-min-leaf-points',cfg.adaptiveMinLeafPoints,'--color-split-threshold',cfg.colorSplitThreshold,'--validation-samples',cfg.validationSamples,'--texture-size',cfg.textureSize,'--texture-quality',cfg.textureQuality,'--edge-faldon-angle',cfg.edgeFaldonAngle];
  if(cfg.classErrorPercent)args.push('--class-error-percent',q(cfg.classErrorPercent));
  if(cfg.tileEdgeMargin!=null)args.push('--tile-edge-margin',cfg.tileEdgeMargin);
  if(cfg.edgeFaldonBand!=null)args.push('--edge-faldon-band',cfg.edgeFaldonBand);
  if(cfg.preserveColorDetail)args.push('--preserve-color-detail');
  if(!cfg.edgeFaldonFilter)args.push('--no-edge-faldon-filter');
  if(cfg.noTexture)args.push('--no-texture');
  return args.join(' ');
}
function downloadBlob(blob,filename) {
  const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download=filename;document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),2000);
}
function downloadText(text,filename,mime='text/plain;charset=utf-8') {downloadBlob(new Blob([text],{type:mime}),filename);}
function exportProfile() {
  const cfg=readParams();
  const profile={application:'LAZ2MODEL Studio Web',version:1,created:new Date().toISOString(),browserEngine:{method:cfg.method,resolution:cfg.resolution,maxAdaptivePoints:cfg.maxAdaptivePoints,meshClasses:cfg.meshClasses,colorBy:cfg.colorBy,maxEdgeFactor:cfg.maxEdgeFactor,tileEdgeMargin:cfg.tileEdgeMargin,edgeFaldonFilter:cfg.edgeFaldonFilter,edgeFaldonAngle:cfg.edgeFaldonAngle,edgeFaldonBand:cfg.edgeFaldonBand,maxHeightJump:cfg.maxBrowserHeightJump,textureSize:cfg.browserTextureSize},pythonCLI:{...cfg,command:generateCliCommand(cfg,state.sourceCloud?.fileName||'entrada.laz')}};
  downloadText(JSON.stringify(profile,null,2),'laz2model-profile.json','application/json');
  downloadText(generateCliCommand(cfg,state.sourceCloud?.fileName||'entrada.laz'),'laz2model-command.txt');
  toast('Perfil JSON y comando CLI Python descargados.','success');
}

// ---------- PBR apply / reset ----------
function updatePbrStateFromControls() {
  state.pbrSettings={roughness:Number($('pbr-roughness').value),metalness:Number($('pbr-metalness').value),ao:Number($('pbr-ao').value),normalScale:Number($('pbr-normal-scale').value),mapSize:Number($('pbr-map-size').value)};
  $('roughness-value').textContent=state.pbrSettings.roughness.toFixed(2);$('metalness-value').textContent=state.pbrSettings.metalness.toFixed(2);$('ao-value').textContent=state.pbrSettings.ao.toFixed(2);
  const rough=state.pbrSettings.roughness,metal=state.pbrSettings.metalness;
  $('material-swatch').style.background=`radial-gradient(circle at 30% 23%,#f2f4f6,${rough<.3?'#dce4ec':'#909ca7'} 27%,${metal>.5?'#5c6873':'#4c5d6e'} 68%,#233241)`;
}
function applyPbrToSelection() {
  if(state.wireframe) setWireframe(false);
  const selected=selectedMeshRecords({exportableOnly:true});
  if(!selected.length){toast('Selecciona al menos una malla exportable.','warn');return;}
  updatePbrStateFromControls();const settings=state.pbrSettings;
  let count=0;
  for(const meta of selected){
    const object=meta.object,geometry=object.geometry;
    if(!geometry?.attributes?.position)continue;
    if(!meta.pbrOriginalMaterial)meta.pbrOriginalMaterial=cloneMaterialValue(object.material);
    ensureUV(geometry);
    const size=settings.mapSize;
    const normalCanvas=bakeGeometryNormalCanvas(geometry,size);
    const ormCanvas=bakeGeometryOrmCanvas(geometry,size,settings);
    const normal=textureForCanvas(normalCanvas,false),orm=textureForCanvas(ormCanvas,false);
    meta.generatedTextures.push(normal,orm);
    const base=Array.isArray(object.material)?object.material:[object.material];
    const updated=base.map(m=>materialWithPbrMaps(m,orm,normal,settings));
    object.material=Array.isArray(object.material)?updated:updated[0];
    meta.pbrApplied=true;count++;
  }
  $('pbr-status').textContent=`Mapas generados y aplicados a ${count} malla(s). El ORM se exportará empaquetado mediante el exportador glTF.`;
  toast(`Mapas PBR aplicados a ${count} malla(s).`,'success');refreshUI();
}
function resetPbrSelection() {
  if(state.wireframe) setWireframe(false);
  const selected=selectedMeshRecords({exportableOnly:true});let count=0;
  for(const meta of selected){
    if(meta.pbrOriginalMaterial){meta.object.material=cloneMaterialValue(meta.pbrOriginalMaterial);meta.pbrApplied=false;count++;}
    for(const texture of meta.generatedTextures||[])disposeTexture(texture);
    meta.generatedTextures=[];
  }
  $('pbr-status').textContent=`Material original restaurado en ${count} malla(s).`;
  toast('Material original restaurado en la selección.','success');refreshUI();
}

// ---------- Export GLB / PLY ----------
async function exportSelectedGlb() {
  const selected=selectedMeshRecords({exportableOnly:true});
  if(!selected.length){toast('Selecciona mallas para exportar.','warn');return;}
  state.busy=true;refreshUI();setStatus('Exportando GLB…','busy');
  try{
    const outputScene=new THREE.Scene();outputScene.name='LAZ2MODEL Studio selection';
    outputScene.userData={generator:'LAZ2MODEL Studio Web',selectedMeshes:selected.map(m=>m.name),coordinateSystem:'glTF Y-up'};
    if(state.geoAnchor) outputScene.userData.coordinateOrigin={x:state.geoAnchor.x,y:state.geoAnchor.y,z:state.geoAnchor.z};
    scene.updateMatrixWorld(true);
    for(const meta of selected){
      const obj=meta.object;const clone=obj.clone(false);
      clone.geometry=obj.geometry;
      const exportMaterial = state.wireframe && meta.wireframeMaterials ? meta.wireframeMaterials : obj.material;
      clone.material=cloneMaterialValue(exportMaterial);
      clone.matrix.copy(obj.matrixWorld);clone.matrixAutoUpdate=false;clone.visible=true;clone.name=obj.name||meta.name;
      if(clone.geometry.attributes.uv&&!clone.geometry.attributes.uv2)clone.geometry.setAttribute('uv2',clone.geometry.attributes.uv.clone());
      outputScene.add(clone);
    }
    outputScene.updateMatrixWorld(true);
    const result=await gltfExporter.parseAsync(outputScene,{binary:true,onlyVisible:false,maxTextureSize:4096,trs:false});
    let finalBuffer=result;
    let compressionNote='';
    if ($('glb-optimize-textures')?.checked) {
      const qualityPreset=$('glb-texture-quality')?.value || 'balanced';
      const qualities={
        compact:{albedo:0.82,orm:0.84,normal:0.95},
        balanced:{albedo:0.88,orm:0.92,normal:0.98},
        quality:{albedo:0.94,orm:0.96,normal:0.99},
      }[qualityPreset] || {albedo:0.88,orm:0.92,normal:0.98};
      try {
        const optimized=await optimizeGlbTexturesToWebP(result,{qualities});
        finalBuffer=optimized.buffer;
        if (optimized.convertedImages) {
          const saved=Math.max(0,result.byteLength-finalBuffer.byteLength);
          const percent=result.byteLength?100*saved/result.byteLength:0;
          compressionNote=` WebP: ${optimized.convertedImages} textura(s), ahorro ${prettyBytes(saved)} (${percent.toFixed(1)}%).`;
        } else {
          compressionNote=' No se encontraron texturas compatibles que redujeran el tamaño con WebP.';
        }
      } catch(optimizationError) {
        console.warn('Optimización WebP no aplicada; se conserva el GLB original.',optimizationError);
        compressionNote=` No se pudo optimizar WebP; se exporta sin comprimir adicionalmente (${optimizationError.message}).`;
      }
    }
    const blob=new Blob([finalBuffer],{type:'model/gltf-binary'});
    downloadBlob(blob,`laz2model-selection-${new Date().toISOString().slice(0,10)}.glb`);
    toast(`GLB exportado con ${selected.length} malla(s).${compressionNote}`,'success',8000);setStatus('GLB exportado','ready');
  }catch(error){console.error(error);toast(`Error al exportar GLB: ${error.message}`,'error',8000);setStatus('Error de exportación','error');}
  finally{state.busy=false;refreshUI();}
}
function exportSelectedPly() {
  const selected=selectedMeshRecords({exportableOnly:true});if(!selected.length){toast('Selecciona mallas para exportar.','warn');return;}
  scene.updateMatrixWorld(true);let exported=0;
  for(const meta of selected){
    try{
      const object=meta.object,geom=object.geometry,pos=geom.attributes.position;
      if(!pos)continue;
      const index=geom.index?.array||null;const triCount=index?Math.floor(index.length/3):Math.floor(pos.count/3);
      if(!triCount)continue;
      const header=`ply\nformat ascii 1.0\ncomment exported by LAZ2MODEL Studio\nelement vertex ${pos.count}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nelement face ${triCount}\nproperty list uchar uint vertex_indices\nend_header\n`;
      const lines=[header];
      const matrix=object.matrixWorld;const v=new THREE.Vector3();const cAttr=geom.attributes.color;const colorBytes=meta.plyColors;
      for(let i=0;i<pos.count;i++){
        v.set(pos.getX(i),pos.getY(i),pos.getZ(i)).applyMatrix4(matrix);
        let r=255,g=255,b=255;
        if(colorBytes&&i*3+2<colorBytes.length){r=colorBytes[i*3];g=colorBytes[i*3+1];b=colorBytes[i*3+2];}
        else if(cAttr){r=Math.round(cAttr.getX(i)*255);g=Math.round(cAttr.getY(i)*255);b=Math.round(cAttr.getZ(i)*255);}
        lines.push(`${v.x.toFixed(6)} ${v.y.toFixed(6)} ${v.z.toFixed(6)} ${r} ${g} ${b}\n`);
      }
      for(let i=0;i<triCount;i++){
        const a=index?index[i*3]:i*3,b=index?index[i*3+1]:i*3+1,c=index?index[i*3+2]:i*3+2;
        lines.push(`3 ${a} ${b} ${c}\n`);
      }
      const safe=meta.name.replace(/[^\w.-]+/g,'_').slice(0,90)||`mesh_${meta.id}`;
      downloadText(lines.join(''),`${safe}.ply`);exported++;
    }catch(error){console.error(error);toast(`No se pudo exportar ${meta.name}: ${error.message}`,'error');}
  }
  if(exported)toast(`Se han iniciado ${exported} descarga(s) PLY, una por malla.`,'success');
}

// ---------- Camera / view / pointer selection ----------
function frameObject(objectOrModel = null) {
  const box=new THREE.Box3();
  if(objectOrModel?.isObject3D) box.setFromObject(objectOrModel);
  else for(const model of state.models) if(model.visible) box.expandByObject(model.group);
  if(box.isEmpty()) {controls.target.set(0,0,0);camera.position.set(45,50,60);controls.update();return;}
  const center=box.getCenter(new THREE.Vector3());const size=box.getSize(new THREE.Vector3());
  const maxDim=Math.max(size.x,size.y,size.z,1e-3);const fov=camera.fov*Math.PI/180;
  let distance=maxDim/(2*Math.tan(fov/2))*1.6;distance=Math.max(distance,maxDim*0.9);
  controls.target.copy(center);camera.position.set(center.x+distance*.78,center.y+distance*.7,center.z+distance*.95);
  camera.near=Math.max(0.001,distance/10000);camera.far=Math.max(1000,distance*100);camera.updateProjectionMatrix();controls.update();
  const gridSpan=Math.max(maxDim*1.6,10);grid.scale.setScalar(gridSpan/100);grid.position.set(center.x,box.min.y-Math.max(.01,maxDim*.002),center.z);
}
function setWireframe(enabled) {
  state.wireframe=enabled;
  for(const meta of allMeshRecords()) {
    if(!meta.object.isMesh)continue;
    if(enabled){
      if(!meta.wireframeMaterials){
        meta.wireframeMaterials=meta.object.material;
        const materials=Array.isArray(meta.object.material)?meta.object.material:[meta.object.material];
        const clones=materials.map(m=>{const c=m.clone();c.wireframe=true;c.map=null;c.normalMap=null;c.roughnessMap=null;c.metalnessMap=null;c.aoMap=null;c.color.set('#a6d2fb');return c;});
        meta.object.material=Array.isArray(meta.wireframeMaterials)?clones:clones[0];
      }
    }else if(meta.wireframeMaterials){meta.object.material=meta.wireframeMaterials;meta.wireframeMaterials=null;}
  }
  $('btn-render-wire').classList.toggle('active',enabled);$('btn-render-solid').classList.toggle('active',!enabled);
}
function hitTestMesh(event) {
  const rect=renderer.domElement.getBoundingClientRect();state.pointer.x=((event.clientX-rect.left)/rect.width)*2-1;state.pointer.y=-((event.clientY-rect.top)/rect.height)*2+1;
  state.raycaster.setFromCamera(state.pointer,camera);
  const targets=allMeshRecords().filter(meta=>meta.exportable&&meta.object.visible).map(meta=>meta.object);
  const hits=state.raycaster.intersectObjects(targets,true);
  if(hits.length){let object=hits[0].object;while(object&&!object.userData.laz2modelMeshId)object=object.parent;const meta=object?getMeshMeta(object.userData.laz2modelMeshId):null;if(meta)setActiveMesh(meta);}
}
let pointerDown = null;
renderer.domElement.addEventListener('pointerdown',event=>{pointerDown={x:event.clientX,y:event.clientY,button:event.button};});
renderer.domElement.addEventListener('pointerup',event=>{if(pointerDown&&pointerDown.button===0&&Math.hypot(event.clientX-pointerDown.x,event.clientY-pointerDown.y)<4)hitTestMesh(event);pointerDown=null;});

// Inspector edits are delegated because the property panel is rebuilt when selection changes.
$('inspector-data').addEventListener('input', event => {
  const input = event.target.closest('[data-mesh-edit]');
  if (!input) return;
  applyInspectorEdit(getMeshMeta(state.activeMeshId), input);
});
$('inspector-data').addEventListener('change', event => {
  const input = event.target.closest('[data-mesh-edit]');
  if (input) {
    const meta = getMeshMeta(state.activeMeshId);
    applyInspectorEdit(meta, input);
    refreshOutliner(); updateSceneStats();
    if (meta) updateInspector(meta);
    return;
  }
  const button = event.target.closest('[data-mesh-action]');
  if (button) handleInspectorAction(button.dataset.meshAction);
});
$('inspector-data').addEventListener('click', event => {
  const button = event.target.closest('[data-mesh-action]');
  if (button) handleInspectorAction(button.dataset.meshAction);
});

// ---------- UI wiring ----------
function chooseFiles(accept) {
  const input=$('file-input');input.accept=accept;input.value='';input.click();
}
$('file-input').addEventListener('change',async event=>{const files=[...event.target.files];await importFiles(files);event.target.value='';});
$('btn-import-top').addEventListener('click',()=>chooseFiles('.las,.laz,.glb,.gltf,.bin,.png,.jpg,.jpeg,.webp'));
$('btn-import-empty').addEventListener('click',()=>chooseFiles('.las,.laz,.glb,.gltf,.bin,.png,.jpg,.jpeg,.webp'));
$('btn-import-las').addEventListener('click',()=>chooseFiles('.las,.laz'));
$('btn-import-glb').addEventListener('click',()=>chooseFiles('.glb,.gltf,.bin,.png,.jpg,.jpeg,.webp'));
$('btn-add-files').addEventListener('click',()=>chooseFiles('.las,.laz,.glb,.gltf,.bin,.png,.jpg,.jpeg,.webp'));
$('btn-change-source').addEventListener('click',()=>chooseFiles('.las,.laz'));
$('dropzone').addEventListener('click',()=>chooseFiles('.las,.laz,.glb,.gltf,.bin,.png,.jpg,.jpeg,.webp'));
$('btn-generate').addEventListener('click',generateModelsFromLas);
$('btn-export-profile').addEventListener('click',exportProfile);
$('btn-export-glb').addEventListener('click',exportSelectedGlb);
$('btn-export-ply').addEventListener('click',exportSelectedPly);
$('btn-apply-pbr').addEventListener('click',applyPbrToSelection);
$('btn-reset-pbr').addEventListener('click',resetPbrSelection);
$('btn-show-all').addEventListener('click',()=>{state.isolationSnapshot=null;state.isolatedMeshId=null;for(const model of state.models){model.group.visible=true;model.visible=true;for(const meta of model.meshes){meta.object.visible=true;meta.visible=true;meta.modelVisible=true;}}refreshUI();});
$('btn-hide-all').addEventListener('click',()=>{for(const model of state.models)toggleModelVisibility(model,false);});
$('btn-select-all').addEventListener('click',()=>{for(const meta of allMeshRecords())meta.selected=meta.exportable;refreshUI();});
$('btn-reset-camera').addEventListener('click',()=>frameObject());
$('btn-render-solid').addEventListener('click',()=>setWireframe(false));
$('btn-render-wire').addEventListener('click',()=>setWireframe(true));
$('btn-screenshot').addEventListener('click',()=>{renderer.render(scene,camera);renderer.domElement.toBlob(blob=>{if(blob)downloadBlob(blob,'laz2model-view.png');},'image/png');});
$('btn-help').addEventListener('click',()=>$('help-dialog').showModal());
$('btn-close-help').addEventListener('click',()=>$('help-dialog').close());
$('btn-got-it').addEventListener('click',()=>$('help-dialog').close());

document.querySelectorAll('.panel-tab').forEach(button=>button.addEventListener('click',()=>{
  document.querySelectorAll('.panel-tab').forEach(tab=>{const active=tab===button;tab.classList.toggle('active',active);tab.setAttribute('aria-selected',String(active));});
  document.querySelectorAll('.tab-content').forEach(panel=>{const active=panel.id===`tab-${button.dataset.tab}`;panel.classList.toggle('active',active);panel.hidden=!active;});
}));
for(const id of ['pbr-roughness','pbr-metalness','pbr-ao','pbr-normal-scale','pbr-map-size'])$(id).addEventListener('input',updatePbrStateFromControls);
updatePbrStateFromControls();

for(const ev of ['dragenter','dragover']){
  $('viewport-panel').addEventListener(ev,event=>{event.preventDefault();$('drag-overlay').classList.add('active');});
  $('dropzone').addEventListener(ev,event=>{event.preventDefault();$('dropzone').classList.add('drag-over');});
}
for(const ev of ['dragleave','drop']){
  $('viewport-panel').addEventListener(ev,event=>{event.preventDefault();if(ev==='drop')importFiles(event.dataTransfer.files);$('drag-overlay').classList.remove('active');});
  $('dropzone').addEventListener(ev,event=>{event.preventDefault();$('dropzone').classList.remove('drag-over');if(ev==='drop')importFiles(event.dataTransfer.files);});
}
window.addEventListener('dragover',event=>event.preventDefault());
window.addEventListener('drop',event=>{if(!event.target.closest('#viewport-panel')&&!event.target.closest('#dropzone')){event.preventDefault();importFiles(event.dataTransfer.files);}});

// Open import on a keyboard shortcut (Ctrl/Cmd+O) and frame all assets (F).
window.addEventListener('keydown',event=>{
  if((event.ctrlKey||event.metaKey)&&event.key.toLowerCase()==='o'){event.preventDefault();chooseFiles('.las,.laz,.glb,.gltf,.bin,.png,.jpg,.jpeg,.webp');}
  if(event.key.toLowerCase()==='f'&&!/input|textarea|select/i.test(document.activeElement?.tagName||''))frameObject();
  if(event.key==='Escape'&&$('help-dialog').open)$('help-dialog').close();
});

setStatus('Listo','ready');refreshUI();
