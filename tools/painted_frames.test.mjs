import assert from 'node:assert/strict';
import test from 'node:test';

const { PaintedFrames } = await import('../extension/src/painted-frames.js');

const TICK_MS = 1000 / 240, POSITION_MS = 40;

// A video in Firefox: the count of painted frames moves with every frame, a frame callback comes when the playback
// position updates, before the display tick it falls on. Media times in whole milliseconds, as a WebM file has them.
function play({ fps, seconds, count = (frame => frame + 1), from = 0, frames = null, video = { mozPaintedFrames: 0 } }) {
  const frameMs = 1000 / fps;
  const clock = frames || new PaintedFrames(video);
  const taken = [];
  let position = -1;
  for (let tick = 0; tick * TICK_MS < seconds * 1000; tick++) {
    const now = from + tick * TICK_MS;
    const frame = Math.floor(tick * TICK_MS / frameMs);
    video.mozPaintedFrames = count(frame);
    if (Math.floor(now / POSITION_MS) !== position) {
      position = Math.floor(now / POSITION_MS);
      clock.anchor(Math.round(frame * frameMs), frame + 7);
    }
    if (clock.pending()) taken.push({ now, frame, ...clock.take(now, 1) });
  }
  return { clock, taken, frameMs, video };
}

const steps = taken => taken.slice(1).map((t, i) => t.pts - taken[i].pts);

for (const fps of [30, 60]) {
  test(`every frame of a ${fps} fps video is taken once, a frame apart in media time`, () => {
    const { clock, taken, frameMs } = play({ fps, seconds: 4 });
    assert.equal(taken.length, fps * 4);
    assert.ok(taken.every(t => t.skipped === 0));
    assert.ok(Math.abs(clock.frameMs - frameMs) < 0.05, `frame of ${clock.frameMs} ms`);
    const settled = steps(taken.filter(t => t.now > 1000));
    assert.ok(settled.every(step => Math.abs(step - frameMs) < 0.05), 'steps of one frame');
    assert.equal(clock.usable, true);
  });
}

test('frames the compositor never painted come out as skipped, and the times stay with the video', () => {
  // frames 150 to 153 of a 60 fps video are not painted
  const { clock, taken, frameMs } = play({ fps: 60, seconds: 5, count: frame => frame + 1 - Math.min(4, Math.max(0, frame - 149)) });
  assert.equal(taken.reduce((sum, t) => sum + t.skipped, 0), 4);
  const last = taken.at(-1), before = taken.find(t => t.frame === 140);
  assert.ok(Math.abs((last.pts - before.pts) - (last.frame - before.frame) * frameMs) < 1);
  assert.equal(clock.usable, true);
});

test('a second frame painted between two ticks is skipped', () => {
  const { taken } = play({ fps: 300, seconds: 2 });
  assert.ok(taken.length <= 480);
  assert.ok(taken.slice(1).every(t => t.skipped >= 0));
  assert.ok(taken.filter(t => t.now > 1000).some(t => t.skipped === 1));
});

test('a count that stands while the video plays is given up', () => {
  const { clock } = play({ fps: 60, seconds: 1, count: () => 5 });
  assert.equal(clock.usable, false);
});

test('a count that stops for half a second and goes on is kept', () => {
  const { clock, taken } = play({ fps: 60, seconds: 4, count: frame => frame + 1 - Math.min(30, Math.max(0, frame - 99)) });
  assert.equal(clock.usable, true);
  assert.equal(taken.reduce((sum, t) => sum + t.skipped, 0), 30);
});

test('a count that runs ahead of the video is given up', () => {
  const { clock } = play({ fps: 24, seconds: 4, count: frame => Math.floor(frame * 30 / 24) });
  assert.equal(clock.usable, false);
});

test('another quality of the same video: the length of a frame follows', () => {
  const first = play({ fps: 30, seconds: 3 });
  first.clock.restart();
  const { clock, taken } = play({ fps: 60, seconds: 3, from: 3000, frames: first.clock, video: first.video });
  assert.ok(Math.abs(clock.frameMs - 1000 / 60) < 0.05, `frame of ${clock.frameMs} ms`);
  const settled = steps(taken.filter(t => t.now > 4500));
  assert.ok(settled.every(step => Math.abs(step - 1000 / 60) < 0.05));
  assert.equal(clock.usable, true);
});

test('only a video with the count is taken on ticks', () => {
  assert.equal(PaintedFrames.supported({ mozPaintedFrames: 0 }), true);
  assert.equal(PaintedFrames.supported({}), false);
  assert.equal(PaintedFrames.supported(null), false);
});
