import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

const english = JSON.parse(readFileSync(new URL('../extension/_locales/en/messages.json', import.meta.url), 'utf8'));
const stored = {};
globalThis.chrome = {
  runtime: { getURL: path => path },
  i18n: { getMessage: key => english[key]?.message || '' },
  storage: { local: { get: async () => ({}), set: async values => Object.assign(stored, values) } },
};
const { Player } = await import('../extension/src/player.js');
const { EngineBackend, stageStore, tuneStore, MODEL, LIGHT_MODEL } = await import('../extension/src/engine.js');

const NAMES = { [MODEL]: 'FlyHighFG2', [LIGHT_MODEL]: 'FlyHighFG2s' };

// The engine module as the browser gives it: `stream` for one model, `streamLadder` for several; the warm-up keeps
// the stage `keep` names (the place of its model in the ladder and its picture).
function fixture({ keep = { index: 0, precise: 2, lines: 800 } } = {}) {
  const opens = [];
  const report = models => () => {
    const index = Math.min(keep.index, models.length - 1);
    return { model: NAMES[models[index]], model_index: index, precise_motion: keep.precise > 0,
      precise_iterations: keep.precise, k: 1, internal_width: Math.round(keep.lines * 16 / 9), internal_height: keep.lines };
  };
  const streamOf = models => ({ report: report(models), free() {} });
  const engine = {
    stream(model, session) { opens.push({ models: [model.id], session }); return streamOf([model.id]); },
    streamLadder(ladder, session) { opens.push({ models: ladder.models, session }); return streamOf(ladder.models); },
    compiledKernels: () => [],
  };
  class FhLadder {
    constructor() { this.models = []; }
    push(model) { this.models.push(model.id); }
    free() {}
  }
  const backend = Object.assign(Object.create(EngineBackend.prototype), {
    name: 'GPU', class: 'tc-f16', engine, mod: { FhLadder }, device: {},
    models: { [MODEL]: { id: MODEL }, [LIGHT_MODEL]: { id: LIGHT_MODEL } },
    adapters: { FIREFOX: false, VideoSource: class {}, warmUp: async () => {} },
  });
  const cfg = { fg: true, res: 480, renderCubic: true, guard: true, anime: false, cadenceSmoothing: false,
    periodicRepair: false };
  const tunes = [];
  const player = () => {
    const p = new Player({ settings: { cfg }, overlay: {}, subtitles: {}, notices: {}, hooks: {} });
    p.backend = backend;
    p.video = {};
    p.scheduleTune = spec => tunes.push(backend.tuneKey(spec));
    return p;
  };
  return { backend, opens, tunes, cfg, player };
}

function fresh() {
  stageStore.cache = {};
  stageStore.loaded = true;
  tuneStore.cache = {};
  tuneStore.loaded = true;
}

test('a ladder that keeps FlyHighFG2s settles in one warm-up and is remembered with its model', async () => {
  fresh();
  const { opens, tunes, player } = fixture({ keep: { index: 1, precise: 0, lines: 480 } });
  const p = player();
  assert.equal(p.ensureStream(1920, 1080), true);
  assert.equal(await p.settleStream(p.backend, p.epoch, p.video), true);
  assert.deepEqual(opens.map(o => o.models), [[MODEL, LIGHT_MODEL]], 'one stream, no second warm-up');
  assert.equal(opens[0].session.preciseMotion, 'auto');
  assert.deepEqual({ ...p.stage, pairMs: undefined },
    { label: 'plain k1', iterations: 0, pairMs: undefined, internal: [853, 480], model: LIGHT_MODEL, name: 'FlyHighFG2s' });
  assert.equal(p.status().model, LIGHT_MODEL);
  const { at, ...kept } = stageStore.cache['ladder2|GPU|1920x1080'];
  assert.deepEqual(kept, { model: LIGHT_MODEL, iterations: 0, lines: 480 });
  assert.deepEqual(tunes, ['fh2|GPU|auto|1920x1080', 'fh2s|GPU|auto|1920x1080'], 'the autotune follows the model');
  assert.equal(p.ensureStream(1920, 1080), false, 'saving the stage does not rebuild the warmed-up stream');

  // held frames told apart on a slow source: rebuilt in this page with the same models and options, so the engine
  // starts it at the stage it kept
  p.cfg.anime = true;
  p.slowSource = true;
  assert.equal(p.ensureStream(1920, 1080), true);
  assert.deepEqual(opens.at(-1).models, [MODEL, LIGHT_MODEL]);
  assert.deepEqual(opens.at(-1).session, opens[0].session);
  await p.settleStream(p.backend, p.epoch, p.video);
  p.cfg.anime = false;

  // the next page starts on FlyHighFG2s alone, as the stage it kept
  const next = player();
  next.ensureStream(1920, 1080);
  await next.settleStream(next.backend, next.epoch, next.video);
  assert.deepEqual(opens.at(-1).models, [LIGHT_MODEL]);
  assert.equal(opens.at(-1).session.preciseMotion, false);
  assert.equal(stageStore.cache['ladder2|GPU|1920x1080'].at, at, 'the day-old entry stays');
});

test('a ladder that keeps FlyHighFG2 stays on it, and its remembered refinements narrow the next start', async () => {
  fresh();
  const { opens, tunes, player } = fixture({ keep: { index: 0, precise: 2, lines: 800 } });
  const p = player();
  p.ensureStream(1920, 1080);
  await p.settleStream(p.backend, p.epoch, p.video);
  assert.equal(p.stage.model, MODEL);
  assert.equal(p.status().model, MODEL);
  assert.deepEqual(tunes, ['fh2|GPU|auto|1920x1080']);
  const next = player();
  next.ensureStream(1920, 1080);
  assert.deepEqual(opens.at(-1).models, [MODEL, LIGHT_MODEL]);
  assert.equal(opens.at(-1).session.preciseIterations, 2);
});

test('a stream without the auto stages runs the model the ladder kept at this size, on its own', async () => {
  fresh();
  const { opens, cfg, player } = fixture({ keep: { index: 1, precise: 0, lines: 480 } });
  const p = player();
  p.ensureStream(1920, 1080);
  await p.settleStream(p.backend, p.epoch, p.video);
  // anime with cadence smoothing on a slow source: video mode, the exact render at the rung
  Object.assign(cfg, { anime: true, cadenceSmoothing: true });
  p.slowSource = true;
  assert.equal(p.ensureStream(1920, 1080), true);
  assert.deepEqual(opens.at(-1).models, [LIGHT_MODEL]);
  assert.deepEqual(opens.at(-1).session.internal, [848, 480]);
  Object.assign(cfg, { anime: false, cadenceSmoothing: false, res: 720 });
  p.slowSource = false;
  p.ensureStream(1920, 1080);
  assert.deepEqual(opens.at(-1).models, [LIGHT_MODEL]);
  p.ensureStream(1280, 720);
  assert.deepEqual(opens.at(-1).models, [MODEL], 'another size has no verdict');
  cfg.res = 480;
});
