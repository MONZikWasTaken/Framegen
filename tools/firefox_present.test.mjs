import assert from 'node:assert/strict';
import test from 'node:test';

globalThis.chrome = { runtime: { getURL: path => path }, i18n: { getMessage: () => '' } };
const { Presenter } = await import('../extension/src/present.js');
const { Player } = await import('../extension/src/player.js');
const { rendererName } = await import('../extension/src/engine.js');

function withNavigator(gpu, run) {
  const saved = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  Object.defineProperty(globalThis, 'navigator', { configurable: true, value: { gpu, userAgent: 'test' } });
  try { return run(); } finally { Object.defineProperty(globalThis, 'navigator', saved); }
}

test('the canvas and its pipelines use the format the browser prefers', async () => {
  const configured = [], targets = [];
  const device = { createSampler: () => ({}), createShaderModule: () => ({}),
    createRenderPipelineAsync: async d => { targets.push(d.fragment.targets[0].format); return {}; } };
  const canvas = { getContext: () => ({ configure: c => configured.push(c.format) }) };
  const presenter = withNavigator({ getPreferredCanvasFormat: () => 'bgra8unorm' }, () => new Presenter(device, canvas, () => {}));
  presenter.configure({ hdr: false, sharpness: 0 });
  await presenter.ready;
  assert.deepEqual(configured, ['bgra8unorm']);
  assert.deepEqual(targets, ['bgra8unorm', 'bgra8unorm']);
});

function firefoxPlayer() {
  const held = [], updates = [];
  const player = new Player({ settings: { cfg: {} }, overlay: { visible: true }, hooks: {} });
  player.backend = { adapters: { FIREFOX: true }, nudge: { hold: on => held.push(on) } };
  player.video = { paused: false };
  player.running = true;
  player.pacer = {};
  player.ensurePacer = () => updates.push(player.slowPresent);
  return { player, held, updates };
}

test('presents are spaced only in a Firefox that keeps stalling on them', () => {
  const smooth = firefoxPlayer();
  for (let t = 0; t < 20000; t += 4) smooth.player.notePresentStalls(t);
  // a compile now and then is not it
  for (let t = 20000; t < 60000; t += 2000) { smooth.player.notePresentStalls(t); smooth.player.notePresentStalls(t + 90); }
  assert.equal(smooth.player.slowPresent, false);
  assert.deepEqual(smooth.updates, []);

  const stalling = firefoxPlayer();
  for (let t = 0; t < 3000; t += 250) { stalling.player.notePresentStalls(t); stalling.player.notePresentStalls(t + 80); stalling.player.notePresentStalls(t + 84); }
  assert.equal(stalling.player.slowPresent, true);
  assert.deepEqual(stalling.updates, [true]);
  assert.deepEqual(stalling.held, [true]);
});

test('spaced presents are tried without again, later after every relapse', () => {
  const { player, updates } = firefoxPlayer();
  const stall = from => { for (let t = from; t < from + 3000; t += 250) { player.notePresentStalls(t); player.notePresentStalls(t + 80); } };
  const smooth = (from, to) => { for (let t = from; t < to; t += 4) player.notePresentStalls(t); };
  stall(0);
  assert.equal(player.slowPresent, true);
  smooth(3000, 25000);
  assert.equal(player.slowPresent, true);
  smooth(25000, 34000);
  assert.equal(player.slowPresent, false);
  stall(40000);
  assert.equal(player.slowPresent, true);
  smooth(43000, 80000);
  assert.equal(player.slowPresent, true, 'the second wait is twice the first');
  smooth(80000, 104000);
  assert.equal(player.slowPresent, false);
  assert.deepEqual(updates, [true, false, true, false]);
});

test('HDR output is not offered in Firefox', () => {
  const saved = [globalThis.window, globalThis.matchMedia];
  globalThis.matchMedia = () => ({ matches: true });
  globalThis.window = { matchMedia: globalThis.matchMedia };
  try {
    const nav = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
    const make = userAgent => {
      Object.defineProperty(globalThis, 'navigator', { configurable: true, value: { userAgent } });
      try { return new Player({ settings: { cfg: {} }, overlay: {}, hooks: {} }); } finally { Object.defineProperty(globalThis, 'navigator', nav); }
    };
    assert.equal(make('Mozilla/5.0 (Windows NT 10.0; rv:162.0) Gecko/20100101 Firefox/162.0').sys.hdrOk, false);
    assert.equal(make('Mozilla/5.0 (Windows NT 10.0) AppleWebKit/537.36 Chrome/160.0 Safari/537.36').sys.hdrOk, true);
  } finally { [globalThis.window, globalThis.matchMedia] = saved; }
});

test('a paused video or another browser never counts as stalling', () => {
  for (const change of [p => { p.video.paused = true; }, p => { p.backend.adapters.FIREFOX = false; }, p => { p.overlay.visible = false; }]) {
    const { player } = firefoxPlayer();
    change(player);
    for (let t = 0; t < 9000; t += 100) player.notePresentStalls(t);
    assert.equal(player.slowPresent, false);
  }
});

test('the GPU is named by the card, or by the vendor where Firefox rounds the model', () => {
  assert.equal(rendererName('ANGLE (NVIDIA, NVIDIA GeForce RTX 3070 (0x00002484) Direct3D11 vs_5_0 ps_5_0, D3D11)'), 'NVIDIA GeForce RTX 3070');
  assert.equal(rendererName('ANGLE (Intel, Intel(R) UHD Graphics 630 Direct3D11 vs_5_0 ps_5_0, D3D11)'), 'Intel(R) UHD Graphics 630');
  assert.equal(rendererName('ANGLE (NVIDIA, NVIDIA GeForce GTX 980 Direct3D11 vs_5_0 ps_5_0), or similar'), 'NVIDIA GPU');
  assert.equal(rendererName('Radeon R9 200 Series, or similar'), 'AMD GPU');
  assert.equal(rendererName(''), '');
});
