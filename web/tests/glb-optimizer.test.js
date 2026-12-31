import test from 'node:test';
import assert from 'node:assert/strict';
import {optimizeGlbTexturesToWebP, parseGlb, writeGlb, WEBP_GLTF_EXTENSION} from '../glb-optimizer.js';

function makeGlb() {
  const bin = new Uint8Array(912);
  for (let i=0;i<bin.length;i++) bin[i]=(i*17)%251;
  const json = {
    asset:{version:'2.0',generator:'optimizer test'},
    buffers:[{byteLength:912}],
    bufferViews:[
      {buffer:0,byteOffset:0,byteLength:12,target:34962},
      {buffer:0,byteOffset:12,byteLength:300},
      {buffer:0,byteOffset:312,byteLength:300},
      {buffer:0,byteOffset:612,byteLength:300},
    ],
    accessors:[{bufferView:0,componentType:5126,count:1,type:'VEC3'}],
    images:[
      {bufferView:1,mimeType:'image/png',name:'albedo'},
      {bufferView:2,mimeType:'image/png',name:'orm'},
      {bufferView:3,mimeType:'image/png',name:'normal'},
    ],
    textures:[{source:0},{source:1},{source:2}],
    materials:[{pbrMetallicRoughness:{baseColorTexture:{index:0},metallicRoughnessTexture:{index:1}},occlusionTexture:{index:1},normalTexture:{index:2}}],
    meshes:[{primitives:[{attributes:{POSITION:0},material:0}]}],
    nodes:[{mesh:0}],scenes:[{nodes:[0]}],scene:0,
  };
  return writeGlb(json,bin).buffer;
}

test('GLB parser/writer round-trips the JSON and BIN chunks',()=>{
  const glb=makeGlb();
  const parsed=parseGlb(glb);
  assert.equal(parsed.json.asset.version,'2.0');
  assert.equal(parsed.bin.byteLength,912);
  assert.equal(parsed.json.bufferViews.length,4);
});

test('WebP optimization replaces texture bytes, marks EXT_texture_webp required, and compacts the GLB',async()=>{
  const glb=makeGlb();
  const qualities=[];
  const optimized=await optimizeGlbTexturesToWebP(glb,{
    qualities:{albedo:0.88,orm:0.92,normal:0.98},
    encodeImage:async(bytes,mimeType,quality,role)=>{
      qualities.push({mimeType,quality,role});
      const payload=new Uint8Array(48).fill(role.length); payload.set([0x52,0x49,0x46,0x46,0,0,0,0,0x57,0x45,0x42,0x50]); return payload; // mock WebP payload
    },
  });
  assert.equal(optimized.convertedImages,3);
  assert.ok(optimized.buffer.byteLength < glb.byteLength);
  assert.deepEqual(qualities.map(item=>item.role),['albedo','orm','normal']);
  assert.equal(qualities.find(item=>item.role==='normal').quality,0.98);
  const parsed=parseGlb(optimized.buffer);
  assert.ok(parsed.json.extensionsUsed.includes(WEBP_GLTF_EXTENSION));
  assert.ok(parsed.json.extensionsRequired.includes(WEBP_GLTF_EXTENSION));
  for (const texture of parsed.json.textures) {
    assert.equal(texture.source,undefined,'WebP-only export should not retain a redundant PNG fallback');
    assert.ok(Number.isInteger(texture.extensions[WEBP_GLTF_EXTENSION].source));
  }
  assert.deepEqual(parsed.json.images.map(image=>image.mimeType),['image/webp','image/webp','image/webp']);
  assert.equal(parsed.json.accessors[0].bufferView,0,'geometry references remain stable');
  assert.equal(parsed.json.bufferViews[0].byteOffset,0);
});

test('optimizer leaves unsupported/no-texture GLBs unchanged',async()=>{
  const json={asset:{version:'2.0'},buffers:[{byteLength:4}],bufferViews:[{buffer:0,byteOffset:0,byteLength:4}],accessors:[],images:[],textures:[],materials:[]};
  const glb=writeGlb(json,new Uint8Array([1,2,3,4])).buffer;
  const result=await optimizeGlbTexturesToWebP(glb,{encodeImage:async()=>{throw new Error('must not encode');}});
  assert.equal(result.convertedImages,0);
  assert.deepEqual(new Uint8Array(result.buffer),new Uint8Array(glb));
});
