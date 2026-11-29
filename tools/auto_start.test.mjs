import test from 'node:test';
import assert from 'node:assert/strict';

globalThis.location = { hostname: 'example.com', href: 'https://example.com/watch', pathname: '/watch' };
globalThis.document = { pictureInPictureElement: null };
globalThis.MediaStream = class MediaStream {};
const { autoStartEligible } = await import('../extension/src/sites.js');

const view = { width: 1920, height: 1080 };
const video = (over = {}) => ({
  isConnected: true, paused: false, ended: false, readyState: 4, mediaKeys: null, srcObject: null,
  muted: false, volume: 1, videoWidth: 1920, videoHeight: 1080, duration: 1400,
  rect: { left: 100, top: 100, right: 1380, bottom: 820, width: 1280, height: 720 },
  ads: null,
  getBoundingClientRect() { return this.rect; },
  closest(selector) { return this.ads && selector.includes(this.ads) ? { querySelector: () => ({}) } : null; },
  ...over,
});
const box = (left, top, width, height) => ({ left, top, right: left + width, bottom: top + height, width, height });

test('a video being watched starts, and so does a live stream', () => {
  assert.equal(autoStartEligible(video(), view), true);
  assert.equal(autoStartEligible(video({ duration: Infinity }), view), true);
  assert.equal(autoStartEligible(video({ videoWidth: 720, videoHeight: 1280, rect: box(700, 0, 540, 960) }), view), true);
});

test('what nobody sat down to watch is left to the button', () => {
  const no = (over, why) => assert.equal(autoStartEligible(video(over), view), false, why);
  no({ paused: true }, 'paused');
  no({ readyState: 1 }, 'no frame yet');
  no({ mediaKeys: {} }, 'DRM');
  no({ srcObject: new MediaStream(), duration: Infinity }, 'a call or a camera');
  no({ muted: true }, 'a muted feed video');
  no({ volume: 0 }, 'volume at zero');
  no({ duration: 30 }, 'a 30 second ad or clip');
  no({ rect: box(1500, 840, 400, 225) }, 'a corner player');
  no({ rect: box(100, 700, 1280, 720) }, 'mostly scrolled off screen');
  no({ videoWidth: 320, videoHeight: 180 }, 'a thumbnail stream');
  no({ ads: '.ad-showing' }, 'an ad in the main player');
  no({ ads: '.video-player' }, 'an ad label on a stream');
});

test('picture-in-picture is left alone', () => {
  const v = video();
  document.pictureInPictureElement = v;
  assert.equal(autoStartEligible(v, view), false);
  document.pictureInPictureElement = null;
});
