/**
 * Compact GLB texture images to WebP using EXT_texture_webp.
 *
 * The GLB is rewritten in-place at the bufferView level (all views are compacted
 * and aligned again), so WebP replaces PNG/JPEG bytes rather than being stored
 * alongside an unused fallback image. EXT_texture_webp is marked required.
 */
const GLB_MAGIC = 0x46546c67;
const JSON_CHUNK = 0x4e4f534a;
const BIN_CHUNK = 0x004e4942;
const WEBP_EXTENSION = 'EXT_texture_webp';

const defaultQualities = Object.freeze({albedo: 0.88, orm: 0.92, normal: 0.98, other: 0.9});

function asUint8Array(value) {
  if (value instanceof Uint8Array) return value;
  if (value instanceof ArrayBuffer) return new Uint8Array(value);
  if (ArrayBuffer.isView(value)) return new Uint8Array(value.buffer, value.byteOffset, value.byteLength);
  throw new TypeError('Se esperaba un ArrayBuffer o un Uint8Array GLB.');
}
function align4(value) { return (value + 3) & ~3; }
function concatBytes(parts, totalLength) {
  const length = totalLength ?? parts.reduce((sum, part) => sum + part.length, 0);
  const output = new Uint8Array(length);
  let offset = 0;
  for (const part of parts) { output.set(part, offset); offset += part.length; }
  return output;
}

export function parseGlb(buffer) {
  const bytes = asUint8Array(buffer);
  if (bytes.byteLength < 20) throw new Error('El archivo no parece un GLB válido (demasiado pequeño).');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (view.getUint32(0, true) !== GLB_MAGIC) throw new Error('El archivo no tiene la firma GLB.');
  if (view.getUint32(4, true) !== 2) throw new Error('Solo se puede optimizar glTF binario versión 2.');
  const declaredLength = view.getUint32(8, true);
  if (declaredLength > bytes.byteLength || declaredLength < 20) throw new Error('La longitud declarada del GLB es incorrecta.');
  let offset = 12;
  let json = null;
  let bin = new Uint8Array(0);
  while (offset + 8 <= declaredLength) {
    const chunkLength = view.getUint32(offset, true);
    const chunkType = view.getUint32(offset + 4, true);
    const start = offset + 8;
    const end = start + chunkLength;
    if (end > declaredLength) throw new Error('Un bloque del GLB excede la longitud del archivo.');
    const chunk = bytes.slice(start, end);
    if (chunkType === JSON_CHUNK) {
      try { json = JSON.parse(new TextDecoder().decode(chunk).replace(/[\u0000\u0020]+$/g, '')); }
      catch { throw new Error('El bloque JSON del GLB no es válido.'); }
    } else if (chunkType === BIN_CHUNK) bin = chunk;
    offset = end;
  }
  if (!json || !Array.isArray(json.bufferViews) || !Array.isArray(json.images)) {
    throw new Error('El GLB no contiene imágenes o bufferViews editables.');
  }
  return {json, bin, originalBytes: bytes};
}

function markRole(roleMap, textureIndex, textures, role) {
  if (!Number.isInteger(textureIndex) || textureIndex < 0 || !textures[textureIndex]) return;
  const texture = textures[textureIndex];
  const source = texture.source ?? texture.extensions?.[WEBP_EXTENSION]?.source;
  if (!Number.isInteger(source) || source < 0) return;
  if (!roleMap.has(source)) roleMap.set(source, new Set());
  roleMap.get(source).add(role);
}

function rolesByImage(json) {
  const roles = new Map();
  const textures = json.textures || [];
  for (const material of json.materials || []) {
    const pbr = material.pbrMetallicRoughness || {};
    markRole(roles, pbr.baseColorTexture?.index, textures, 'albedo');
    markRole(roles, pbr.metallicRoughnessTexture?.index, textures, 'orm');
    markRole(roles, material.occlusionTexture?.index, textures, 'orm');
    markRole(roles, material.normalTexture?.index, textures, 'normal');
    markRole(roles, material.emissiveTexture?.index, textures, 'albedo');
    for (const [extensionName, extension] of Object.entries(material.extensions || {})) {
      if (extensionName === 'KHR_materials_pbrSpecularGlossiness') {
        markRole(roles, extension.diffuseTexture?.index, textures, 'albedo');
        markRole(roles, extension.specularGlossinessTexture?.index, textures, 'orm');
      }
    }
  }
  return roles;
}

async function encodeCanvasWebP(imageBytes, mimeType, quality) {
  if (typeof createImageBitmap !== 'function' || typeof document === 'undefined') {
    throw new Error('Este navegador no ofrece decodificación de imagen para optimizar WebP.');
  }
  const bitmap = await createImageBitmap(new Blob([imageBytes], {type: mimeType || 'image/png'}));
  try {
    const canvas = document.createElement('canvas');
    canvas.width = bitmap.width;
    canvas.height = bitmap.height;
    const context = canvas.getContext('2d', {alpha: true});
    if (!context) throw new Error('No se pudo crear el contexto de canvas para comprimir la textura.');
    context.drawImage(bitmap, 0, 0);
    const blob = await new Promise((resolve, reject) => {
      canvas.toBlob(result => result ? resolve(result) : reject(new Error('El navegador no ha podido codificar la textura WebP.')), 'image/webp', quality);
    });
    if (blob.type !== 'image/webp') throw new Error('El navegador no admite codificación WebP en canvas.');
    return new Uint8Array(await blob.arrayBuffer());
  } finally {
    bitmap.close?.();
  }
}

/**
 * @param {ArrayBuffer|Uint8Array} buffer Original GLB.
 * @param {object} options
 * @param {{albedo?:number, orm?:number, normal?:number, other?:number}} options.qualities
 * @param {(bytes:Uint8Array,mimeType:string,quality:number,role:string)=>Promise<Uint8Array|ArrayBuffer>} [options.encodeImage]
 * @returns {Promise<{buffer:ArrayBuffer,convertedImages:number,originalTextureBytes:number,optimizedTextureBytes:number,extension:string}>}
 */
export async function optimizeGlbTexturesToWebP(buffer, options = {}) {
  const {json, bin} = parseGlb(buffer);
  const qualities = {...defaultQualities, ...(options.qualities || {})};
  const encodeImage = options.encodeImage || encodeCanvasWebP;
  const images = json.images || [];
  const views = json.bufferViews || [];
  const roles = rolesByImage(json);
  const viewUsage = new Map();
  for (let imageIndex = 0; imageIndex < images.length; imageIndex++) {
    const image = images[imageIndex];
    if (Number.isInteger(image.bufferView)) {
      if (!viewUsage.has(image.bufferView)) viewUsage.set(image.bufferView, []);
      viewUsage.get(image.bufferView).push(imageIndex);
    }
  }

  const replacements = new Map();
  const converted = new Map();
  let originalTextureBytes = 0;
  let optimizedTextureBytes = 0;

  for (let imageIndex = 0; imageIndex < images.length; imageIndex++) {
    const image = images[imageIndex];
    const roleSet = roles.get(imageIndex);
    if (!roleSet?.size || !Number.isInteger(image.bufferView)) continue;
    if (!/^image\/(png|jpe?g)$/i.test(image.mimeType || '')) continue;
    const viewIndex = image.bufferView;
    const bufferView = views[viewIndex];
    if (!bufferView || (bufferView.buffer ?? 0) !== 0) continue;
    // Avoid changing a byte range that multiple image records refer to.
    if ((viewUsage.get(viewIndex) || []).length !== 1) continue;
    const start = bufferView.byteOffset || 0;
    const end = start + bufferView.byteLength;
    if (start < 0 || end > bin.byteLength || end < start) continue;
    const sourceBytes = bin.slice(start, end);
    const role = roleSet.has('normal') ? 'normal' : roleSet.has('orm') ? 'orm' : 'albedo';
    const quality = Math.max(0.5, Math.min(1, Number(qualities[role] ?? qualities.other)));
    let encoded;
    try { encoded = asUint8Array(await encodeImage(sourceBytes, image.mimeType || 'image/png', quality, role)); }
    catch (error) { console.warn(`No se pudo comprimir la imagen GLB ${imageIndex}; se conserva original.`, error); continue; }
    if (!encoded.length || encoded.length >= sourceBytes.length) continue;
    replacements.set(viewIndex, encoded.slice());
    converted.set(imageIndex, {viewIndex, role});
    originalTextureBytes += sourceBytes.length;
    optimizedTextureBytes += encoded.byteLength;
  }

  if (!converted.size) {
    const source = asUint8Array(buffer);
    return {buffer: source.buffer.slice(source.byteOffset, source.byteOffset + source.byteLength), convertedImages: 0, originalTextureBytes: 0, optimizedTextureBytes: 0, extension: WEBP_EXTENSION};
  }

  // Replace image MIME types and route their textures through EXT_texture_webp.
  for (const [imageIndex, info] of converted) {
    images[imageIndex] = {...images[imageIndex], mimeType: 'image/webp'};
    for (const texture of json.textures || []) {
      if (texture.source === imageIndex) {
        delete texture.source; // no PNG/JPEG fallback: saves storing two copies of each map
        texture.extensions = {...(texture.extensions || {}), [WEBP_EXTENSION]: {source: imageIndex}};
      }
      if (texture.extensions?.[WEBP_EXTENSION] && texture.extensions[WEBP_EXTENSION].source === imageIndex) {
        texture.extensions[WEBP_EXTENSION] = {source: imageIndex};
      }
    }
    // `info.viewIndex` already has replacement bytes; retain other image metadata/extras.
    void info;
  }
  json.extensionsUsed = [...new Set([...(json.extensionsUsed || []), WEBP_EXTENSION])];
  json.extensionsRequired = [...new Set([...(json.extensionsRequired || []), WEBP_EXTENSION])];

  // Compact all bufferViews sequentially. This removes the old PNG/JPEG tail from each replaced view.
  const pieces = [];
  let cursor = 0;
  for (let i = 0; i < views.length; i++) {
    const item = views[i];
    if ((item.buffer ?? 0) !== 0) throw new Error('El optimizador WebP solo admite GLB con un buffer binario interno.');
    const oldStart = item.byteOffset || 0;
    const oldEnd = oldStart + item.byteLength;
    if (oldStart < 0 || oldEnd > bin.byteLength || oldEnd < oldStart) throw new Error(`bufferView ${i} apunta fuera del bloque binario.`);
    const data = replacements.get(i) || bin.slice(oldStart, oldEnd);
    const alignedStart = align4(cursor);
    if (alignedStart > cursor) pieces.push(new Uint8Array(alignedStart - cursor));
    item.byteOffset = alignedStart;
    item.byteLength = data.byteLength;
    if (item.byteOffset === 0 && !Object.hasOwn(item, 'buffer')) item.buffer = 0;
    pieces.push(data);
    cursor = alignedStart + data.byteLength;
  }
  const compactBin = concatBytes(pieces, cursor);
  if (json.buffers?.[0]) json.buffers[0].byteLength = compactBin.byteLength;
  const out = writeGlb(json, compactBin);
  const original = asUint8Array(buffer);
  // Small textures can lose their byte savings to extension metadata. Keep the
  // original GLB if the final complete file would not actually become smaller.
  if (out.byteLength >= original.byteLength) {
    return {buffer: original.buffer.slice(original.byteOffset, original.byteOffset + original.byteLength), convertedImages: 0, originalTextureBytes: 0, optimizedTextureBytes: 0, extension: WEBP_EXTENSION};
  }
  return {
    buffer: out.buffer.slice(out.byteOffset, out.byteOffset + out.byteLength),
    convertedImages: converted.size,
    originalTextureBytes,
    optimizedTextureBytes,
    extension: WEBP_EXTENSION,
  };
}

export function writeGlb(json, bin) {
  const encoder = new TextEncoder();
  const jsonBytes = encoder.encode(JSON.stringify(json));
  const jsonLength = align4(jsonBytes.byteLength);
  const binBytes = asUint8Array(bin);
  const binLength = align4(binBytes.byteLength);
  const totalLength = 12 + 8 + jsonLength + 8 + binLength;
  if (totalLength > 0xffffffff) throw new Error('El GLB resultante supera el límite de 4 GB.');
  const output = new Uint8Array(totalLength);
  const view = new DataView(output.buffer);
  view.setUint32(0, GLB_MAGIC, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, JSON_CHUNK, true);
  output.set(jsonBytes, 20);
  output.fill(0x20, 20 + jsonBytes.byteLength, 20 + jsonLength);
  const binHeader = 20 + jsonLength;
  view.setUint32(binHeader, binLength, true);
  view.setUint32(binHeader + 4, BIN_CHUNK, true);
  output.set(binBytes, binHeader + 8);
  return output;
}

export const WEBP_GLTF_EXTENSION = WEBP_EXTENSION;
