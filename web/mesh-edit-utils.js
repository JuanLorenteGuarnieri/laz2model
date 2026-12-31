/** Pure UV utilities shared by the mesh inspector and unit tests. */
export function flipUvArray(source, invertU = false, invertV = false) {
  if (!source || source.length % 2 !== 0) throw new TypeError('UV buffer must contain pairs of coordinates.');
  const output = new Float32Array(source.length);
  if (!invertU && !invertV) {
    output.set(source);
    return output;
  }
  let minU = Infinity, maxU = -Infinity, minV = Infinity, maxV = -Infinity;
  for (let i = 0; i < source.length; i += 2) {
    const u = Number(source[i]), v = Number(source[i + 1]);
    if (!Number.isFinite(u) || !Number.isFinite(v)) throw new TypeError('UV buffer contains a non-finite value.');
    minU = Math.min(minU, u); maxU = Math.max(maxU, u);
    minV = Math.min(minV, v); maxV = Math.max(maxV, v);
  }
  const sumU = minU + maxU, sumV = minV + maxV;
  for (let i = 0; i < source.length; i += 2) {
    output[i] = invertU ? sumU - source[i] : source[i];
    output[i + 1] = invertV ? sumV - source[i + 1] : source[i + 1];
  }
  return output;
}

/**
 * Canvas pixels are addressed from the top-left while generated terrain UVs use
 * V=0 at the southern edge and V=1 at the northern edge. Canvas textures must
 * therefore flip vertically on upload so that UVs and raster rows agree.
 */
export const GENERATED_CANVAS_TEXTURE_FLIP_Y = true;
