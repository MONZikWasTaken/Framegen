import test from 'node:test';
import assert from 'node:assert/strict';

const { EngineBackend, MODEL, LIGHT_MODEL, isIntegrated } = await import('../extension/src/engine.js');

const backend = Object.assign(Object.create(EngineBackend.prototype), { name: 'GPU', adapters: { FIREFOX: false } });
const spec = (over = {}) => ({ width: 1920, height: 1080, res: 480, video: false, integrated: false, ...over });
const stages = entries => ({ get: key => entries[key] || null });

test('FlyHighFG2 unless the GPU is integrated or it settled below the 480-line stage here', () => {
  assert.equal(backend.modelFor(spec(), stages({})), MODEL);
  assert.equal(backend.modelFor(spec({ integrated: true }), stages({})), LIGHT_MODEL);
  assert.equal(backend.modelFor(spec(), stages({ 'stage2|GPU|1920x1080': { iterations: 0, lines: 352 } })), LIGHT_MODEL);
  assert.equal(backend.modelFor(spec(), stages({ 'stage2|GPU|1920x1080': { iterations: 2, lines: 800 } })), MODEL);
  // another frame size, another GPU or a `stage|` key: no verdict on FlyHighFG2 here
  assert.equal(backend.modelFor(spec(), stages({ 'stage2|GPU|1280x720': { iterations: 0, lines: 288 } })), MODEL);
  assert.equal(backend.modelFor(spec(), stages({ 'stage2|Other|1920x1080': { iterations: 0, lines: 288 } })), MODEL);
  assert.equal(backend.modelFor(spec(), stages({ 'stage|GPU|1920x1080': { iterations: 0, lines: 288 } })), MODEL);
});

test('the light model is loaded up front where FlyHighFG2 settled below 480 lines at any size', () => {
  const store = entries => ({ cache: entries, get: key => entries[key] || null });
  assert.equal(backend.needsLight(store({})), false);
  assert.equal(backend.needsLight(store({ 'stage2|GPU|1280x720': { iterations: 0, lines: 288 } })), true);
  assert.equal(backend.needsLight(store({ 'stage2|GPU|1920x1080': { iterations: 2, lines: 800 } })), false);
  assert.equal(backend.needsLight(store({ 'stage2|Other|1920x1080': { iterations: 0, lines: 288 } })), false);
  assert.equal(backend.needsLight(store({ 'stage|GPU|1920x1080': { iterations: 0, lines: 288 } })), false);
});

test('a warm-up below the 480-line stage hands the stream to FlyHighFG2s, on the auto ladder only', () => {
  const low = { iterations: 0, internal: [624, 352] }, kept = { iterations: 0, internal: [848, 480] };
  assert.equal(backend.outgrown(spec({ model: MODEL }), low), true);
  assert.equal(backend.outgrown(spec({ model: MODEL }), kept), false);
  assert.equal(backend.outgrown(spec({ model: LIGHT_MODEL }), low), false);
  assert.equal(backend.outgrown(spec({ model: MODEL, res: 360 }), low), false, 'a rung the viewer chose');
  assert.equal(backend.outgrown(spec({ model: MODEL }), null), false);
});

test('a frame below 480 lines is measured against its own height', () => {
  const wide = spec({ model: MODEL, width: 1100, height: 460 });
  assert.equal(backend.outgrown(wide, { iterations: 2, internal: [1088, 448] }), false);
  assert.equal(backend.outgrown(wide, { iterations: 0, internal: [1104, 460] }), false);
  assert.equal(backend.outgrown(wide, { iterations: 0, internal: [840, 352] }), true);
  const kept = stages({ 'stage2|GPU|1100x460': { iterations: 0, lines: 460 } });
  assert.equal(backend.modelFor(wide, kept), MODEL);
  const store = { cache: { 'stage2|GPU|1100x460': { iterations: 0, lines: 460 } }, get: key => store.cache[key] || null };
  assert.equal(backend.needsLight(store), false);
});

test('each model keeps its own stage and autotune keys', () => {
  assert.equal(backend.stageKey(spec({ model: LIGHT_MODEL })), 'stage2s|GPU|1920x1080');
  assert.equal(backend.stageKey(spec({ model: MODEL })), 'stage2|GPU|1920x1080');
  assert.match(backend.tuneKey(spec({ model: LIGHT_MODEL })), /^fh2s\|GPU\|/);
  assert.match(backend.tuneKey(spec({ model: MODEL })), /^fh2\|GPU\|/);
});

test('FlyHighFG2s steps down from the 480-line rung without precise motion', () => {
  const auto = { ...spec(), model: LIGHT_MODEL };
  assert.equal(backend.sessionOptions(auto).preciseMotion, false);
  assert.equal(backend.sessionOptions(auto).internal, 'auto');
  assert.equal(backend.sessionOptions({ ...spec(), model: MODEL }).preciseMotion, 'auto');
});

test('a remembered stage on the frame\'s own size keeps that stage in the list', () => {
  const at = (iterations, lines) => backend.sessionOptions({ ...spec(), model: MODEL, stage: { iterations, lines } });
  assert.equal(at(2, 1056).preciseIterations, undefined);
  assert.equal(at(2, 800).preciseIterations, 2);
  assert.equal(at(0, 480).preciseMotion, false);
});

test('the WebGL names Firefox gives in place of the adapter info tell an Intel GPU', () => {
  assert.equal(isIntegrated('ANGLE (Intel, Intel(R) HD Graphics 400 Direct3D11 vs_5_0 ps_5_0), or similar'), true);
  assert.equal(isIntegrated('Mesa Intel(R) UHD Graphics 620 (KBL GT2), or similar'), true);
  assert.equal(isIntegrated('ANGLE (NVIDIA, NVIDIA GeForce GTX 980 Direct3D11 vs_5_0 ps_5_0), or similar'), false);
  assert.equal(isIntegrated('ANGLE (AMD, Radeon R9 200 Series Direct3D11 vs_5_0 ps_5_0), or similar'), false);
  assert.equal(isIntegrated(''), false);
  assert.equal(isIntegrated('nvidia lovelace'), false);
  assert.equal(isIntegrated('intel gen-12lp'), true);
});

test('a discrete Intel Arc is not integrated graphics', () => {
  assert.equal(isIntegrated('intel gen-12hp'), false);
  assert.equal(isIntegrated('intel xe-2hpg'), false);
  assert.equal(isIntegrated('ANGLE (Intel, Intel(R) Arc(TM) A770 Graphics Direct3D11 vs_5_0 ps_5_0), or similar'), false);
  assert.equal(isIntegrated('ANGLE (Intel, Intel(R) Arc(TM) Graphics Direct3D11 vs_5_0 ps_5_0), or similar'), true);
  assert.equal(isIntegrated('intel xe-lpg'), true);
});
