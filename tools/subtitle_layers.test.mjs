import assert from 'node:assert/strict';
import test from 'node:test';

import { paintsOverVideo, shownCues } from '../extension/src/ui/subtitles.js';

const box = (left, top, width, height) => ({ left, top, width, height, right: left + width, bottom: top + height });
const element = (rect, children = []) => ({
  children,
  getBoundingClientRect: () => rect,
  contains(other) { return other === this || children.some(child => child.contains(other)); },
});

function page(stack) {
  globalThis.innerWidth = 1920;
  globalThis.innerHeight = 1080;
  globalThis.document = { elementsFromPoint: () => stack };
}

const videoRect = box(0, 0, 940, 792);

test('a caption layer the player draws over the video is raised', () => {
  const video = element(videoRect);
  const caption = element(box(300, 600, 340, 40));
  const ui = element(box(0, 0, 940, 792), [caption]);
  const videoBranch = element(videoRect, [video]);
  page([caption, ui, video, videoBranch]);
  assert.equal(paintsOverVideo(ui, caption.getBoundingClientRect(), video, videoBranch, videoRect), true);
});

test('a page block the open video covers stays where it is', () => {
  const video = element(videoRect);
  const viewer = element(box(0, 0, 1484, 792), [video]);
  const caption = element(box(296, 422, 132, 20));
  const content = element(box(240, 0, 1236, 2088), [caption]);
  page([video, viewer, caption, content]);
  assert.equal(paintsOverVideo(content, caption.getBoundingClientRect(), video, viewer, videoRect), false);
});

test('without a hit test only a layer about the size of the video is raised', () => {
  const video = element(videoRect);
  const videoBranch = element(videoRect, [video]);
  page([video, videoBranch]);
  const captions = element(box(0, 700, 940, 60));
  assert.equal(paintsOverVideo(captions, captions.getBoundingClientRect(), video, videoBranch, videoRect), true);
  const content = element(box(240, 0, 1236, 2088));
  assert.equal(paintsOverVideo(content, box(296, 422, 132, 20), video, videoBranch, videoRect), false);
});

test('only subtitles and captions are drawn, not the preview addresses a player keeps in a track', () => {
  const track = (kind, mode, ...cues) => ({ kind, mode, activeCues: cues });
  const video = { textTracks: [track('metadata', 'hidden', 'https://image.test/storyboard.jpg#xywh=0,0'), track('chapters', 'hidden', 'Intro'),
    track('subtitles', 'disabled', 'off'), track('subtitles', 'showing', 'Hello'), track('captions', 'hidden', '[door]')] };
  assert.deepEqual(shownCues(video), ['Hello', '[door]']);
  assert.deepEqual(shownCues({}), []);
});
