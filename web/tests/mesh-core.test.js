import test from 'node:test';
import assert from 'node:assert/strict';
import { filterSurfaceTriangles, thinPointsByXY, buildGridTriangles } from '../mesh-core.js';

test('removes edge-wall triangles whose normals are nearly perpendicular to a flat surface', () => {
  // Flat interior triangle, a flat edge triangle, and a vertical wall at the east edge.
  const points = [
    {x: 1, y: 1, z: 0}, {x: 2, y: 1, z: 0}, {x: 1, y: 2, z: 0},
    {x: 9, y: 2, z: 0}, {x: 10, y: 2, z: 0}, {x: 9, y: 3, z: 0},
    {x: 10, y: 2, z: 0}, {x: 10, y: 3, z: 0}, {x: 10, y: 2.5, z: 8}
  ];
  const triangles = [[0, 1, 2], [3, 4, 5], [6, 7, 8]];
  const result = filterSurfaceTriangles(points, triangles, {resolution: 1, maxEdgeFactor: 20, edgeFaldonFilter: true, edgeFaldonAngle: 75, edgeFaldonBand: 1}, {minX:0,maxX:10,minY:0,maxY:10});
  assert.equal(result.stats.removedFaldon, 1);
  assert.deepEqual(result.triangles, [[0, 1, 2], [3, 4, 5]]);
});

test('can disable the edge faldon filter without changing other valid faces', () => {
  const points = [{x:9,y:2,z:0},{x:10,y:2,z:0},{x:10,y:3,z:8}];
  const result = filterSurfaceTriangles(points, [[0,1,2]], {resolution:1,maxEdgeFactor:20,edgeFaldonFilter:false}, {minX:0,maxX:10,minY:0,maxY:10});
  assert.equal(result.triangles.length, 1);
});

test('XY thinning merges points in one bin and keeps representative colors', () => {
  const input = [{x:0.1,y:0.2,z:4,color:[10,20,30]},{x:0.2,y:0.1,z:6,color:[30,40,50]},{x:2,y:2,z:3,color:[5,5,5]}];
  const out = thinPointsByXY(input, 1, 10);
  assert.equal(out.length, 2);
  assert.equal(out[0].z, 5);
  assert.deepEqual(out[0].color, [20,30,40]);
});

test('grid reconstruction creates indexed faces when four neighboring cells exist', () => {
  const points = [];
  for (let y=0;y<3;y++) for (let x=0;x<3;x++) points.push({x,y,z:0});
  const out = buildGridTriangles(points, 1);
  assert.equal(out.points.length, 9);
  assert.equal(out.triangles.length, 8);
});

test('grid reconstruction does not invent faces around an incomplete exterior cell', () => {
  const points = [
    {x: 0, y: 0, z: 0},
    {x: 1, y: 0, z: 0},
    {x: 0, y: 1, z: 0},
    // Missing (1, 1): there is no complete quad to triangulate.
  ];
  const out = buildGridTriangles(points, 1);
  assert.equal(out.points.length, 3);
  assert.equal(out.triangles.length, 0);
});

test('triangle filter finds bounds without argument-spreading a large point list', () => {
  const points = [];
  for (let i = 0; i < 100000; i++) points.push({x: i, y: i % 13, z: 0});
  const result = filterSurfaceTriangles(points, [], {resolution: 1});
  assert.equal(result.triangles.length, 0);
  assert.equal(result.stats.inputFaces, 0);
});
