import test from 'node:test';
import assert from 'node:assert/strict';

const { EngineBackend, MODEL, LIGHT_MODEL, isIntegrated, integratedGpu, timedIntegrated } =
  await import('../extension/src/engine.js');

const backend = Object.assign(Object.create(EngineBackend.prototype),
  { name: 'GPU', adapters: { FIREFOX: false }, models: { [MODEL]: {}, [LIGHT_MODEL]: {} } });
const spec = (over = {}) => ({ width: 1920, height: 1080, res: 480, video: false, integrated: false, ...over });
const kept = model => ({ model, iterations: 0, lines: 480 });

test('the auto stages walk FlyHighFG2 and FlyHighFG2s as one ladder, from FlyHighFG2s where they kept it here', () => {
  assert.deepEqual(backend.modelsFor(spec()), [MODEL, LIGHT_MODEL]);
  assert.deepEqual(backend.modelsFor(spec({ stage: kept(MODEL) })), [MODEL, LIGHT_MODEL]);
  assert.deepEqual(backend.modelsFor(spec({ stage: kept(LIGHT_MODEL) })), [LIGHT_MODEL]);
  assert.deepEqual(backend.modelsFor(spec({ width: 1100, height: 460 })), [MODEL, LIGHT_MODEL], 'a wide frame below 480 lines');
});

test('a stream without the auto stages runs the model they kept at this size', () => {
  for (const other of [{ res: 720 }, { video: true }]) {
    assert.deepEqual(backend.modelsFor(spec(other)), [MODEL]);
    assert.deepEqual(backend.modelsFor(spec({ ...other, stage: kept(LIGHT_MODEL) })), [LIGHT_MODEL]);
  }
  assert.deepEqual(backend.modelsFor(spec({ width: 854, height: 480 })), [MODEL], 'a frame of 960 px or less');
});

test('an integrated GPU runs FlyHighFG2s, Firefox FlyHighFG2 without the auto stages', () => {
  assert.deepEqual(backend.modelsFor(spec({ integrated: true })), [LIGHT_MODEL]);
  const firefox = Object.assign(Object.create(EngineBackend.prototype), { name: 'GPU', adapters: { FIREFOX: true },
    models: { [MODEL]: {} } });
  assert.deepEqual(firefox.modelsFor(spec()), [MODEL]);
});

test('a model not loaded is left out of the ladder', () => {
  const only = models => Object.assign(Object.create(EngineBackend.prototype), { name: 'GPU', adapters: { FIREFOX: false },
    models });
  assert.deepEqual(only({ [MODEL]: {} }).modelsFor(spec()), [MODEL]);
  assert.deepEqual(only({ [MODEL]: {} }).modelsFor(spec({ stage: kept(LIGHT_MODEL) })), [MODEL]);
  assert.deepEqual(only({ [LIGHT_MODEL]: {} }).modelsFor(spec()), [LIGHT_MODEL]);
});

test('one stage key per GPU and frame size for the ladder, an autotune key per model', () => {
  assert.equal(backend.stageKey(spec({ model: LIGHT_MODEL })), 'ladder2|GPU|1920x1080');
  assert.equal(backend.stageKey(spec({ model: MODEL })), 'ladder2|GPU|1920x1080');
  assert.match(backend.tuneKey(spec({ model: LIGHT_MODEL })), /^fh2s\|GPU\|/);
  assert.match(backend.tuneKey(spec({ model: MODEL })), /^fh2\|GPU\|/);
});

test('two models open as the engine\'s ladder, in their order; one as a stream of that model', () => {
  const calls = [];
  const engine = {
    stream: (model, session) => { calls.push(['stream', model.id, session.preciseMotion]); return 'stream'; },
    streamLadder: (ladder, session) => { calls.push(['ladder', ladder.pushed, session.preciseMotion]); return 'ladder'; },
  };
  class FhLadder {
    constructor() { this.pushed = []; }
    push(model) { this.pushed.push(model.id); }
    free() { calls.push(['free']); }
  }
  const b = Object.assign(Object.create(EngineBackend.prototype), { name: 'GPU', adapters: { FIREFOX: false }, engine,
    mod: { FhLadder }, models: { [MODEL]: { id: MODEL }, [LIGHT_MODEL]: { id: LIGHT_MODEL } } });
  const open = over => { const s = spec(over); s.models = b.modelsFor(s); s.model = s.models[0]; return b.openStream(s); };
  assert.equal(open({}), 'ladder');
  assert.equal(open({ stage: kept(LIGHT_MODEL) }), 'stream');
  assert.equal(open({ res: 720 }), 'stream');
  assert.deepEqual(calls, [['ladder', [MODEL, LIGHT_MODEL], 'auto'], ['free'], ['stream', LIGHT_MODEL, false],
    ['stream', MODEL, undefined]]);
});

test('FlyHighFG2s steps down from the 480-line rung without precise motion', () => {
  const auto = { ...spec(), model: LIGHT_MODEL };
  assert.equal(backend.sessionOptions(auto).preciseMotion, false);
  assert.equal(backend.sessionOptions(auto).internal, 'auto');
  assert.equal(backend.sessionOptions({ ...spec(), model: MODEL }).preciseMotion, 'auto');
});

test('FH_Crosswind and FH_Vernier run where the stage search fits them into its budget, nowhere else', () => {
  const on = o => [o.crosswind, o.vernier];
  assert.deepEqual(on(backend.sessionOptions({ ...spec(), model: MODEL })), [true, true]);
  assert.deepEqual(on(backend.sessionOptions({ ...spec(), model: LIGHT_MODEL })), [true, true]);
  assert.deepEqual(on(backend.sessionOptions({ ...spec({ res: 1080, width: 3840, height: 2160 }), model: MODEL })),
    [undefined, undefined], 'a fixed rung has no budget to fit them into');
  assert.deepEqual(on(backend.sessionOptions({ ...spec({ video: true }), model: MODEL })), [undefined, undefined]);
});

test('the benchmark\'s budget reaches the auto stages only', () => {
  assert.equal(backend.sessionOptions({ ...spec(), model: MODEL }).preciseBudgetMs, undefined);
  assert.equal(backend.sessionOptions({ ...spec(), model: MODEL, budgetMs: 0.5 }).preciseBudgetMs, 0.5);
  assert.equal(backend.sessionOptions({ ...spec({ res: 720 }), model: MODEL, budgetMs: 0.5 }).preciseBudgetMs, undefined);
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

test('AMD graphics inside a CPU are integrated, Radeon RX and Pro cards are not', () => {
  assert.equal(isIntegrated('ANGLE (AMD, AMD Radeon(TM) 890M Graphics (0x0000150E) Direct3D11 vs_5_0 ps_5_0, D3D11)'), true);
  assert.equal(isIntegrated('ANGLE (AMD, AMD Radeon(TM) 780M Graphics (0x000015BF) Direct3D11 vs_5_0 ps_5_0, D3D11)'), true);
  assert.equal(isIntegrated('ANGLE (AMD, AMD Radeon(TM) 8060S Graphics Direct3D11 vs_5_0 ps_5_0, D3D11)'), true);
  assert.equal(isIntegrated('ANGLE (AMD, AMD Radeon(TM) Graphics (0x00001638) Direct3D11 vs_5_0 ps_5_0, D3D11)'), true);
  assert.equal(isIntegrated('AMD Radeon 890M (radeonsi, gfx1150, ACO, DRM 3.59), or similar'), true);
  assert.equal(isIntegrated('AMD Radeon Graphics (radeonsi, gfx1103_r1, ACO, DRM 3.57), or similar'), true);
  assert.equal(isIntegrated('ANGLE (AMD, AMD Radeon RX 7600S Direct3D11 vs_5_0 ps_5_0, D3D11)'), false);
  assert.equal(isIntegrated('ANGLE (AMD, AMD Radeon RX 7900 XTX (0x0000744C) Direct3D11 vs_5_0 ps_5_0, D3D11)'), false);
  assert.equal(isIntegrated('AMD Radeon Pro 5500M OpenGL Engine, or similar'), false);
  assert.equal(isIntegrated('amd rdna-3'), false);
});

test("Chrome's vendor-only AMD name is settled by WebGL's renderer, and only by an AMD one", () => {
  const gl = name => () => name;
  const apu = gl('ANGLE (AMD, AMD Radeon(TM) 890M Graphics (0x0000150E) Direct3D11 vs_5_0 ps_5_0, D3D11)');
  assert.equal(integratedGpu('amd rdna-3', apu), true);
  assert.equal(integratedGpu('amd', apu), true);
  assert.equal(integratedGpu('amd rdna-3', gl('ANGLE (AMD, AMD Radeon RX 7900 XTX Direct3D11 vs_5_0 ps_5_0, D3D11)')), false);
  // two GPUs: WebGL on the Intel one says nothing about the AMD adapter WebGPU chose
  assert.equal(integratedGpu('amd rdna-3', gl('ANGLE (Intel, Intel(R) UHD Graphics 770 Direct3D11 vs_5_0 ps_5_0, D3D11)')), false);
  assert.equal(integratedGpu('amd rdna-3', gl('')), false);
  // a named product needs no second opinion
  const never = () => { throw new Error('WebGL asked'); };
  assert.equal(integratedGpu('AMD Radeon RX 7600', never), false);
  assert.equal(integratedGpu('nvidia lovelace', never), false);
  assert.equal(integratedGpu('intel gen-12lp', never), true);
  // no adapter info (Firefox): WebGL decides, as before
  assert.equal(integratedGpu('', gl('ANGLE (Intel, Intel(R) HD Graphics 400 Direct3D11 vs_5_0 ps_5_0), or similar')), true);
  assert.equal(integratedGpu('', gl('ANGLE (NVIDIA, NVIDIA GeForce GTX 980 Direct3D11 vs_5_0 ps_5_0), or similar')), false);
});

test("AMD's integrated graphics are timed by the auto stages and run FlyHighFG2s where those do not run", () => {
  const apu = (over = {}) => spec({ integrated: true, timed: true, ...over });
  assert.equal(backend.autoStage(apu()), true);
  assert.deepEqual(backend.modelsFor(apu()), [MODEL, LIGHT_MODEL]);
  assert.deepEqual(backend.modelsFor(apu({ stage: kept(LIGHT_MODEL) })), [LIGHT_MODEL]);
  for (const other of [{ res: 720 }, { video: true }, { fixed: true }, { width: 854, height: 480 }]) {
    assert.equal(backend.autoStage(apu(other)), false);
    assert.deepEqual(backend.modelsFor(apu(other)), [LIGHT_MODEL]);
  }
  const firefox = Object.assign(Object.create(EngineBackend.prototype), { name: 'GPU', adapters: { FIREFOX: true },
    models: { [MODEL]: {}, [LIGHT_MODEL]: {} } });
  assert.deepEqual(firefox.modelsFor(apu()), [LIGHT_MODEL]);
  assert.equal(timedIntegrated('amd rdna-3'), true);
  assert.equal(timedIntegrated('ANGLE (AMD, AMD Radeon(TM) 890M Graphics (0x0000150E) Direct3D11 vs_5_0 ps_5_0, D3D11)'), true);
  assert.equal(timedIntegrated('AMD Radeon Graphics (radeonsi, gfx1103_r1, ACO, DRM 3.57), or similar'), true);
  assert.equal(timedIntegrated('intel gen-12lp'), false);
  assert.equal(timedIntegrated('ANGLE (Intel, Intel(R) UHD Graphics 770 Direct3D11 vs_5_0 ps_5_0, D3D11)'), false);
});
