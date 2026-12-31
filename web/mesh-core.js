/** Pure geometry utilities shared by the browser reconstruction and Node tests. */

export function filterSurfaceTriangles(points, triangles, options = {}, bounds = null) {
  const resolution = Math.max(0.01, finite(options.resolution, 1));
  const maxEdge = Math.max(resolution, finite(options.maxEdgeFactor, 5) * resolution);
  const maxHeightJump = Math.max(0, finite(options.maxEdgeHeight, 0));
  const faldonEnabled = options.edgeFaldonFilter !== false;
  const angleDegrees = clamp(finite(options.edgeFaldonAngle, 75), 1, 89.9);
  let minX = bounds?.minX, maxX = bounds?.maxX, minY = bounds?.minY, maxY = bounds?.maxY;
  if (minX == null || maxX == null || minY == null || maxY == null) {
    minX = Infinity; maxX = -Infinity; minY = Infinity; maxY = -Infinity;
    for (const point of points) {
      minX = Math.min(minX, point.x); maxX = Math.max(maxX, point.x);
      minY = Math.min(minY, point.y); maxY = Math.max(maxY, point.y);
    }
  }
  const marginRequest = options.tileEdgeMargin == null || options.tileEdgeMargin === ''
    ? Math.max(0.5, resolution * 2)
    : Math.max(0, finite(options.tileEdgeMargin, 0));
  const cap = Math.max(0, Math.min(maxX - minX, maxY - minY) * 0.02);
  const edgeMargin = Math.min(marginRequest, cap || marginRequest);
  const bandRequest = options.edgeFaldonBand == null || options.edgeFaldonBand === ''
    ? Math.max(resolution * 2, edgeMargin)
    : Math.max(0, finite(options.edgeFaldonBand, 0));
  const edgeBand = Math.min(Math.max(bandRequest, edgeMargin), cap || Math.max(bandRequest, edgeMargin));

  const valid = [];
  let removedLongEdges = 0;
  let removedHeightJumps = 0;
  const vecs = new Array(triangles.length);
  for (let i = 0; i < triangles.length; i++) {
    const tri = triangles[i];
    const a = points[tri[0]], b = points[tri[1]], c = points[tri[2]];
    if (!a || !b || !c) continue;
    const e01 = Math.hypot(a.x - b.x, a.y - b.y);
    const e12 = Math.hypot(b.x - c.x, b.y - c.y);
    const e20 = Math.hypot(c.x - a.x, c.y - a.y);
    if (Math.max(e01, e12, e20) > maxEdge) { removedLongEdges++; continue; }
    if (maxHeightJump > 0 && Math.max(a.z, b.z, c.z) - Math.min(a.z, b.z, c.z) > maxHeightJump) {
      removedHeightJumps++; continue;
    }
    // Convert LAS Z-up points to Three.js Y-up for robust normal calculations.
    const A = [a.x, a.z, -a.y], B = [b.x, b.z, -b.y], C = [c.x, c.z, -c.y];
    const ab = [B[0] - A[0], B[1] - A[1], B[2] - A[2]];
    const ac = [C[0] - A[0], C[1] - A[1], C[2] - A[2]];
    let n = cross(ab, ac);
    const area2 = Math.hypot(n[0], n[1], n[2]);
    if (!(area2 > 1e-12)) continue;
    n = n.map(v => v / area2);
    if (n[1] < 0) n = n.map(v => -v);
    const onEdge = [a, b, c].some(p =>
      p.x - minX <= edgeBand || maxX - p.x <= edgeBand ||
      p.y - minY <= edgeBand || maxY - p.y <= edgeBand);
    const item = { tri, normal: n, area: area2 * 0.5, onEdge };
    vecs[i] = item;
    valid.push(item);
  }

  let refItems = valid.filter(f => !f.onEdge && f.normal[1] >= 0.5);
  if (!refItems.length) refItems = valid.filter(f => f.normal[1] >= 0.5);
  if (!refItems.length) refItems = valid;
  const reference = [0, 0, 0];
  for (const f of refItems) for (let j = 0; j < 3; j++) reference[j] += f.normal[j] * f.area;
  const refLen = Math.hypot(...reference);
  if (refLen > 1e-12) for (let j = 0; j < 3; j++) reference[j] /= refLen;
  const threshold = Math.cos(angleDegrees * Math.PI / 180);
  const kept = [];
  let removedFaldon = 0;
  let edgeFaces = 0;
  for (const f of valid) {
    if (f.onEdge) edgeFaces++;
    const dot = Math.abs(f.normal[0] * reference[0] + f.normal[1] * reference[1] + f.normal[2] * reference[2]);
    if (faldonEnabled && f.onEdge && refLen > 1e-12 && dot < threshold) { removedFaldon++; continue; }
    kept.push(f.tri);
  }
  return {
    triangles: kept,
    stats: {
      inputFaces: triangles.length,
      facesAfterGeometricFilters: valid.length,
      keptFaces: kept.length,
      removedLongEdges,
      removedHeightJumps,
      edgeFaces,
      removedFaldon,
      edgeMarginMeters: edgeMargin,
      edgeBandMeters: edgeBand,
      thresholdDegrees: angleDegrees,
      referenceNormal: refLen > 1e-12 ? reference : null
    }
  };
}

export function thinPointsByXY(points, spacing, maxPoints = Infinity) {
  if (!points.length) return [];
  const step = Math.max(0.01, finite(spacing, 1));
  const bins = new Map();
  for (const point of points) {
    const key = `${Math.floor(point.x / step)}:${Math.floor(point.y / step)}`;
    const current = bins.get(key);
    if (!current) bins.set(key, { ...point, _count: 1 });
    else {
      const n = current._count;
      current.x = (current.x * n + point.x) / (n + 1);
      current.y = (current.y * n + point.y) / (n + 1);
      current.z = (current.z * n + point.z) / (n + 1);
      if (point.color && current.color) current.color = current.color.map((v, i) => (v * n + point.color[i]) / (n + 1));
      current.intensity = ((current.intensity ?? 0) * n + (point.intensity ?? 0)) / (n + 1);
      current.nir = ((current.nir ?? 0) * n + (point.nir ?? 0)) / (n + 1);
      current._count = n + 1;
    }
  }
  let result = [...bins.values()].map(({_count, ...point}) => point);
  if (result.length > maxPoints) {
    const stride = result.length / maxPoints;
    const reduced = [];
    for (let i = 0; i < maxPoints; i++) reduced.push(result[Math.floor(i * stride)]);
    result = reduced;
  }
  return result;
}

export function buildGridTriangles(points, resolution) {
  const step = Math.max(0.01, finite(resolution, 1));
  if (points.length < 3) return { points: [...points], triangles: [] };

  // Avoid spreading large point arrays into Math.min/Math.max (stack overflow on LAZ clouds).
  let minX = Infinity, minY = Infinity;
  for (const point of points) {
    minX = Math.min(minX, point.x);
    minY = Math.min(minY, point.y);
  }

  // Keep the first representative for each XY cell. The caller already thins/aggregates
  // the source points, so this map only makes indexing deterministic.
  const bins = new Map();
  const gridPoints = [];
  for (const point of points) {
    const gx = Math.floor((point.x - minX) / step + 1e-8);
    const gy = Math.floor((point.y - minY) / step + 1e-8);
    const key = `${gx}:${gy}`;
    if (!bins.has(key)) {
      const index = gridPoints.length;
      bins.set(key, index);
      gridPoints.push({ ...point, gx, gy });
    }
  }

  const triangles = [];
  // Emit each complete quad once. Never infer a face around an incomplete exterior cell;
  // that would introduce non-grid diagonals and can generate edge panels.
  for (let index = 0; index < gridPoints.length; index++) {
    const point = gridPoints[index];
    const right = bins.get(`${point.gx + 1}:${point.gy}`);
    const up = bins.get(`${point.gx}:${point.gy + 1}`);
    const diagonal = bins.get(`${point.gx + 1}:${point.gy + 1}`);
    if (right !== undefined && up !== undefined && diagonal !== undefined) {
      triangles.push([index, right, diagonal], [index, diagonal, up]);
    }
  }

  return { points: gridPoints.map(({ gx, gy, ...point }) => point), triangles };
}

function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
function finite(value, fallback) { const number = Number(value); return Number.isFinite(number) ? number : fallback; }
function clamp(value, min, max) { return Math.min(max, Math.max(min, value)); }
