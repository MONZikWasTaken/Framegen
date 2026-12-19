import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

const english = JSON.parse(readFileSync(new URL('../extension/_locales/en/messages.json', import.meta.url), 'utf8'));
globalThis.chrome = { runtime: { getURL: path => path }, i18n: { getMessage: key => english[key]?.message || '' } };
const { framesReadable } = await import('../extension/src/capture.js');
const { Player } = await import('../extension/src/player.js');

let pixels = () => 0, drawError = null;
globalThis.OffscreenCanvas = class {
  getContext() {
    return { drawImage() { if (drawError) throw drawError; }, getImageData: () => ({ data: new Uint8ClampedArray(32 * 18 * 4).fill(pixels()) }) };
  }
};

test('black or unreadable frames mean a protected video, a picture does not', async () => {
  pixels = () => 0;
  assert.equal(await framesReadable({ paused: false }, 200), false);
  assert.equal(await framesReadable({ paused: true }), false);
  let looks = 0;
  pixels = () => (++looks > 2 ? 90 : 0);
  assert.equal(await framesReadable({ paused: false }, 2000), true, 'a fade from black');
  drawError = Object.assign(new Error('no frame'), { name: 'InvalidStateError' });
  assert.equal(await framesReadable({ paused: false }, 200), false);
  drawError = Object.assign(new Error('tainted'), { name: 'SecurityError' });
  assert.equal(await framesReadable({ paused: false }, 200), true, 'cross-origin is for the CORS reload');
  drawError = null;
});

const makePlayer = () => {
  const preparing = [];
  const player = new Player({ settings: { cfg: {} }, overlay: {}, notices: { setHud() {} }, hooks: { onPreparing: on => preparing.push(on) } });
  return { player, preparing };
};

test('a protected video says so at once instead of starting forever, and stays as it is', async () => {
  pixels = () => 0;
  const { player, preparing } = makePlayer();
  const video = { mediaKeys: {}, paused: true };
  await assert.rejects(player.start(video), e => e.notice === true);
  assert.deepEqual(preparing, [true, false]);
  assert.equal(player.running, false);
  assert.equal(player.video, null, 'nothing was attached to it');
});

test('a 30 Hz page names the energy saver', () => {
  const { player } = makePlayer();
  player.settings.cfg = { fg: true, factor: 'auto' };
  player.source = { path: 'external' };
  const report = raw_hz => ({ display: { measured: true, raw_hz }, plan: { state: 'ok' } });
  assert.notEqual(player.warningText(report(30)), null);
  assert.equal(player.warningText(report(60)), null);
  assert.equal(player.warningText(report(48)), null);
});

test('a quality too heavy for the display rate is named when frames drop, whatever the fixed rate setting', () => {
  const player = new Player({ settings: { cfg: {} }, overlay: {}, hooks: {} });
  player.source = { path: 'external' };
  const report = pair_cost_ms => ({ display: { measured: true, raw_hz: 240 }, display_floor_ms: 4.17, pair_cost_ms, plan: { state: 'ok' } });
  const dropping = share => { player.stats.fpsWin = Array(200).fill(0); player.stats.dropWin = Array(Math.round(400 * share)).fill(0); };
  player.settings.cfg = { fg: true, factor: 'hz' };
  dropping(0.08);
  assert.notEqual(player.warningText(report(11.7)), null);
  assert.equal(player.warningText(report(4.5)), null);
  dropping(0.02);
  assert.equal(player.warningText(report(11.7)), null);
  player.settings.cfg = { fg: true, factor: 4 };
  dropping(0.08);
  assert.equal(player.warningText(report(4.5)), null);
  dropping(0.2);
  assert.notEqual(player.warningText(report(4.5)), null);
});

test('a heavy pair cut into slices is not named for drops it no longer causes', () => {
  const player = new Player({ settings: { cfg: { fg: true, factor: 'hz' } }, overlay: {}, hooks: {} });
  player.source = { path: 'external' };
  const report = (pair_cost_ms, pair_slices) => ({ display: { measured: true, raw_hz: 240 }, display_floor_ms: 4.17, pair_cost_ms,
    pair_slices, plan: { state: 'ok' } });
  player.stats.fpsWin = Array(200).fill(0);
  player.stats.dropWin = Array(32).fill(0);
  assert.notEqual(player.warningText(report(20.7, 1)), null);
  assert.equal(player.warningText(report(20.7, 8)), null);
  player.settings.cfg = { fg: true, factor: 4 };
  player.stats.dropWin = Array(80).fill(0);
  assert.notEqual(player.warningText(report(20.7, 8)), null, 'a fixed factor that drops is still named');
});
