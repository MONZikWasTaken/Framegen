// Firefox gives a covered <video> a swap chain of its own that holds the window at every video frame; the overlay blends
// the video while the canvas covers it, and only then.
import test from 'node:test';
import assert from 'node:assert/strict';
import { Overlay } from '../extension/src/overlay.js';

globalThis.getComputedStyle = el => ({ mixBlendMode: el.style.mixBlendMode || el.sheet || 'normal' });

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
  overlay.passthrough();
  assert.equal(v.style.mixBlendMode, 'screen');
});
