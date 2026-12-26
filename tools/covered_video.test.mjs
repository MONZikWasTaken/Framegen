// Firefox gives a covered <video> a swap chain of its own that holds the window at every video frame; the overlay blends
// the video while the canvas covers it, and only then.
import test from 'node:test';
import assert from 'node:assert/strict';
import { Overlay } from '../extension/src/overlay.js';

globalThis.getComputedStyle = el => ({ mixBlendMode: el.style.mixBlendMode || el.sheet || 'normal' });

const system = userAgent => Object.defineProperty(globalThis, 'navigator', { value: { userAgent }, configurable: true });
const WINDOWS = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:162.0) Gecko/20100101 Firefox/162.0';
system(WINDOWS);

const video = (props = {}) => ({ style: { mixBlendMode: '' }, mozPaintedFrames: 0, ...props });
function fixture(v) {
  const overlay = new Overlay({ log() {} });
  overlay.canvas = { style: { opacity: '0', visibility: 'hidden' } };
  overlay.video = v;
  return overlay;
}

test('the video is blended only while the canvas covers it', () => {
  for (const hide of ['passthrough', 'hideInstant', 'show']) {
    const v = video(), overlay = fixture(v);
    overlay.blendCovered();
    assert.equal(v.style.mixBlendMode, '');
    overlay.reveal();
    assert.equal(v.style.mixBlendMode, 'lighten');
    overlay[hide]();
    assert.equal(v.style.mixBlendMode, '', hide);
  }
});

test('another video takes the blend over', () => {
  const first = video(), second = video(), overlay = fixture(first);
  overlay.reveal();
  overlay.video = second;
  overlay.blendCovered();
  assert.equal(first.style.mixBlendMode, '');
  assert.equal(second.style.mixBlendMode, 'lighten');
});

test('a blend the site wiped is set again, and its new inline value comes back', () => {
  for (const inline of ['', 'normal']) {
    const v = video(), overlay = fixture(v);
    overlay.reveal();
    v.style.mixBlendMode = inline;
    overlay.blendCovered();
    assert.equal(v.style.mixBlendMode, 'lighten');
    overlay.passthrough();
    assert.equal(v.style.mixBlendMode, inline);
  }
});

test('a layout sets the wiped blend again and moves it to a new video', () => {
  globalThis.devicePixelRatio = 1;
  const rect = { left: 0, top: 0, width: 1280, height: 720 };
  const parentElement = { insertBefore() {} };
  const placed = () => video({ isConnected: true, parentElement, videoWidth: 1280, videoHeight: 720,
    getBoundingClientRect: () => rect });
  const first = placed(), second = placed(), overlay = fixture(null);
  Object.assign(overlay.canvas, { parentElement, getBoundingClientRect: () => rect });
  const layout = v => overlay.position(v, null, { needsCanvas: true });

  layout(first);
  assert.equal(first.style.mixBlendMode, '', 'nothing is drawn yet');
  overlay.reveal();
  assert.equal(first.style.mixBlendMode, 'lighten');
  first.style.mixBlendMode = '';
  layout(first);
  assert.equal(first.style.mixBlendMode, 'lighten');
  layout(second);
  assert.equal(first.style.mixBlendMode, '');
  assert.equal(second.style.mixBlendMode, 'lighten');
});

test('stopping gives the video its own blend back at once', () => {
  const v = video(), overlay = fixture(v);
  overlay.reveal();
  overlay.fadeOut(() => false);
  assert.equal(v.style.mixBlendMode, '');
});

test('Firefox on other systems is left alone', () => {
  for (const ua of ['Mozilla/5.0 (X11; Linux x86_64; rv:162.0) Gecko/20100101 Firefox/162.0',
    'Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:162.0) Gecko/20100101 Firefox/162.0']) {
    system(ua);
    const v = video();
    fixture(v).reveal();
    assert.equal(v.style.mixBlendMode, '');
  }
  system(WINDOWS);
});

test('other browsers and the site\'s own blend mode are left alone', () => {
  const chromium = video({ mozPaintedFrames: undefined });
  fixture(chromium).reveal();
  assert.equal(chromium.style.mixBlendMode, '');

  const styled = video({ sheet: 'screen' });
  fixture(styled).reveal();
  assert.equal(styled.style.mixBlendMode, '');

  const v = video(), overlay = fixture(v);
  overlay.reveal();
  v.style.mixBlendMode = 'screen';
  overlay.blendCovered();
  assert.equal(v.style.mixBlendMode, 'screen');
  overlay.passthrough();
  assert.equal(v.style.mixBlendMode, 'screen');
});
