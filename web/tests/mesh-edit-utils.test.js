import test from 'node:test';
import assert from 'node:assert/strict';
import { flipUvArray, GENERATED_CANVAS_TEXTURE_FLIP_Y } from '../mesh-edit-utils.js';

test('canvas textures flip vertically so top-left raster pixels align to V-up terrain UVs', () => {
  assert.equal(GENERATED_CANVAS_TEXTURE_FLIP_Y, true);
});

test('UV utility can invert V without changing U', () => {
  const source = new Float32Array([0,0, 1,0, 1,1, 0,1]);
  assert.deepEqual([...flipUvArray(source, false, true)], [0,1, 1,1, 1,0, 0,0]);
});

test('UV utility can invert U around the existing UV bounds (including non-unit UVs)', () => {
  const source = new Float32Array([2,4, 4,4, 4,8]);
  assert.deepEqual([...flipUvArray(source, true, false)], [4,4, 2,4, 2,8]);
});

test('UV utility can reset flips exactly to the unmodified coordinates', () => {
  const source = new Float32Array([-1,2, 3,6]);
  assert.deepEqual([...flipUvArray(source, false, false)], [...source]);
  assert.deepEqual([...flipUvArray(source, true, true)], [3,6,-1,2]);
});

test('UV utility rejects malformed and non-finite UV data', () => {
  assert.throws(() => flipUvArray([0,1,2]), /pairs/);
  assert.throws(() => flipUvArray([0,Infinity], true, false), /non-finite/);
});
