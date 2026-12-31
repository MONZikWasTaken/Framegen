import assert from 'node:assert/strict';
import test from 'node:test';

async function siteControlsOkOn(hostname) {
  globalThis.location = { hostname, href: `https://${hostname}/` };
  const sites = await import(`../extension/src/sites.js?host=${hostname}`);
  return sites.SITE_CONTROLS_OK;
}

test('players whose own controls stay above the canvas get no second control bar', async () => {
  for (const host of ['kick.com', 'www.kick.com', 'www.twitch.tv', 'www.youtube.com', 'youtu.be', 'vimeo.com']) {
    assert.equal(await siteControlsOkOn(host), true, host);
  }
  for (const host of ['notkick.com', 'kick.com.example.org', 'jut.su']) {
    assert.equal(await siteControlsOkOn(host), false, host);
  }
});

globalThis.location = { hostname: 'player.test', href: 'https://player.test/' };
const { findSiteControls, shownRect, SiteControls } = await import('../extension/src/sites.js?controls');
const rect = { left: 0, top: 0, width: 1280, height: 720, bottom: 720 };

// Elements at any point, top to bottom; a control is its own closest control.
function page(...layers) {
  const make = ({ height = 24, ours = false, control = true } = {}) => {
    const el = { getBoundingClientRect: () => ({ height }) };
    el.closest = selector => (selector.includes('fc-') ? (ours ? el : null) : control ? el : null);
    return el;
  };
  const canvas = { style: { pointerEvents: 'none', zIndex: '2' } }, video = {};
  const els = layers.map(l => (l === 'canvas' ? canvas : l === 'video' ? video : make(l)));
  return { canvas, video, doc: { elementsFromPoint: () => { assert.equal(canvas.style.pointerEvents, 'auto'); return els; } } };
}
const look = p => findSiteControls(p.video, p.canvas, rect, p.doc);

test('a site control bar is found above the canvas, or under it', () => {
  assert.equal(look(page({}, {}, 'canvas', 'video')), 'above');
  assert.equal(look(page('canvas', {}, {}, 'video')), 'below');
  assert.equal(look(page('canvas', 'video', {}, {})), 'none', 'behind the video');
  const p = page({}, {}, 'canvas', 'video');
  look(p);
  assert.equal(p.canvas.style.pointerEvents, 'none', 'the canvas lets the pointer through again');
});

test('a click catcher, a lone button, plain layers and our own controls are not a control bar', () => {
  assert.equal(look(page({ height: 720 }, { height: 720 }, 'canvas', 'video')), 'none');
  assert.equal(look(page({}, 'canvas', 'video')), 'none');
  assert.equal(look(page({ control: false }, { control: false }, 'canvas', 'video')), 'none');
  assert.equal(look(page({ ours: true }, { ours: true }, 'canvas', 'video')), 'none');
});

test('our bar waits for a few looks, gives way for good to a site bar, and the canvas goes under one it covered', async () => {
  const { Overlay } = await import('../extension/src/overlay.js');
  globalThis.document = { fullscreenElement: null };
  globalThis.getComputedStyle = video => ({ zIndex: video.z ?? 'auto' });
  const overlay = new Overlay({ log() {} });
  overlay.canvas = { style: { zIndex: '2' } };
  const video = {};
  let places = [];
  const site = new SiteControls({ find: () => places.shift() ?? 'none' });
  const ours = (now, near = true) => site.needOurs(video, overlay, rect, near, now);
  assert.equal(ours(0), false);
  assert.equal(ours(130), false);
  assert.equal(ours(260), true, 'no site bar after three looks');
  places = ['above'];
  assert.equal(ours(400), false);
  assert.equal(ours(9000), false, 'kept');

  places = ['below', 'above'];
  assert.equal(site.needOurs({}, overlay, rect, true, 0), false);
  assert.equal(overlay.canvas.style.zIndex, 'auto');
  places = ['below', 'below'];
  assert.equal(site.needOurs({}, overlay, rect, true, 0), false);
  assert.equal(overlay.canvas.style.zIndex, '2', 'no better there: back on top');

  overlay.layer('7', video);
  assert.equal(overlay.canvas.style.zIndex, '7', 'never under a video the site lifted');
  overlay.layer('1', video);
  assert.equal(overlay.canvas.style.zIndex, '2');
  delete globalThis.document;
  delete globalThis.getComputedStyle;
});

test('X player controls stay above the canvas even before the first hover', async () => {
  const { Overlay } = await import('../extension/src/overlay.js');
  const { usesSiteControls } = await import('../extension/src/sites.js');
  const overlay = new Overlay({});
  overlay.canvas = { style: {} };
  const previous = globalThis.location;
  try {
    for (const [hostname, matches, expected] of [
      ['x.com', true, true], ['x.com', false, false], ['notx.com', true, false],
    ]) {
      globalThis.location = { hostname };
      const video = { matches: selector => matches &&
        selector === '[data-testid="videoPlayer"] [data-testid="videoComponent"] video' };
      overlay.layer('auto', video);
      assert.equal(overlay.canvas.style.zIndex, expected ? 'auto' : '2');
      assert.equal(usesSiteControls(video), expected);
    }
  } finally {
    globalThis.location = previous;
  }
});

test('the controls are looked for in the part of the video its frame shows', () => {
  globalThis.document = { body: {} };
  const box = (left, top, width, height) => ({ left, top, width, height, right: left + width, bottom: top + height });
  const plain = { overflow: 'visible', parentElement: globalThis.document.body, getBoundingClientRect: () => box(0, 0, 10, 10) };
  const frame = { overflow: 'hidden', parentElement: plain, getBoundingClientRect: () => box(0, 0, 1180, 570) };
  globalThis.getComputedStyle = el => el;
  assert.deepEqual(shownRect({ parentElement: frame }, box(0, -50, 1180, 664)), box(0, 0, 1180, 570));
  assert.deepEqual(shownRect({ parentElement: plain }, box(0, -50, 1180, 664)), box(0, -50, 1180, 664));
  delete globalThis.document;
  delete globalThis.getComputedStyle;
});
