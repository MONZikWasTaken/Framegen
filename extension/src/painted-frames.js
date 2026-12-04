// Firefox runs requestVideoFrameCallback when the playback position updates, once in 40 ms: of a 30 fps video 25 frames
// a second reach the callback, of a 60 fps one 25 as well, and the rest were never seen. Its count of painted frames
// moves with every frame, so there a display tick asks the count for a new frame, and the callbacks that do arrive give
// the media time: how long a frame lasts, and how far the video has really gone.
const RATIOS = 15, RATIOS_MIN = 9;
// callbacks 40 ms apart: a count that never moved is given up in 0.4 s, one that stopped in 3 s (while the browser
// compiles pipelines it paints nothing for half a second, and the video plays on)
const DEAD_ANCHORS = 10, STOPPED_ANCHORS = 75;
const AHEAD_ANCHORS = 25;

const median = values => values.slice().sort((a, b) => a - b)[values.length >> 1];

export class PaintedFrames {
  static supported(video) {
    return typeof video?.mozPaintedFrames === 'number';
  }

  constructor(video) {
    this.video = video;
    this.usable = true;
    this.frameMs = 0;
    this.span = 0;
    this.spanFrames = 0;
    this.recent = [];
    this.moved = false;
    this.restart();
  }

  // A seek, a new source, another playback rate: the count and the media time start over.
  restart() {
    this.count = -1;
    this.pts = 0;
    this.at = 0;
    this.anchorMedia = null;
    this.anchorCount = -1;
    this.anchorPresented = NaN;
    this.rebase();
    this.dead = 0;
  }

  rebase() {
    this.bias = null;
    this.lastOff = 0;
    this.missed = 0;
    this.aheadRun = 0;
  }

  pending() {
    return this.video.mozPaintedFrames !== this.count;
  }

  // The frame on screen is a new one: its presentation time in media milliseconds and the frames since the last one
  // taken that nobody saw.
  take(now, rate) {
    const count = this.video.mozPaintedFrames;
    let step = count - this.count;
    const first = this.count < 0 || step < 0;
    this.count = count;
    const elapsed = now - this.at;
    this.at = now;
    if (first) {
      this.pts = this.anchorMedia ?? now * rate;
      this.rebase();
      return { pts: this.pts, skipped: 0 };
    }
    if (!this.frameMs) {
      this.pts += Math.max(1, elapsed * rate);
      return { pts: this.pts, skipped: step - 1 };
    }
    step += this.missed;
    this.missed = 0;
    this.pts += step * this.frameMs;
    return { pts: this.pts, skipped: step - 1 };
  }

  // A callback: the media time of the frame on screen and the browser's own count of frames. Two callbacks in a row
  // are a few whole frames apart; the count says roughly how many, and the media time then how long a frame is.
  anchor(mediaMs, presented) {
    if (!Number.isFinite(mediaMs)) return;
    const count = this.video.mozPaintedFrames;
    const delta = this.anchorMedia === null ? NaN : mediaMs - this.anchorMedia;
    const frames = presented - this.anchorPresented;
    const stood = count === this.anchorCount;
    this.anchorMedia = mediaMs;
    this.anchorCount = count;
    this.anchorPresented = presented;
    if (!(delta > 0 && delta < 500)) return;
    // media time moves and the count stands: the count is switched off
    this.dead = stood ? this.dead + 1 : 0;
    if (!stood) this.moved = true;
    if (this.dead >= (this.moved ? STOPPED_ANCHORS : DEAD_ANCHORS)) this.usable = false;
    if (frames >= 1 && frames <= 8) {
      this.recent.push({ delta, ratio: delta / frames });
      if (this.recent.length > RATIOS) this.recent.shift();
    }
    if (this.recent.length < RATIOS_MIN) return;
    const coarse = median(this.recent.map(r => r.ratio));
    if (!this.frameMs || Math.abs(this.frameMs / coarse - 1) > 0.25) {
      // the first seconds of a video, or its frame rate has changed (another quality)
      this.span = 0;
      this.spanFrames = 0;
      for (const r of this.recent) this.tally(r.delta, coarse);
      this.frameMs = this.spanFrames ? this.span / this.spanFrames : coarse;
      this.rebase();
    } else {
      this.tally(delta, this.frameMs);
      this.frameMs = this.span / this.spanFrames;
    }
    if (this.count >= 0) this.follow((mediaMs - this.pts) / this.frameMs - (count - this.count) - this.missed);
  }

  // How many frames the times handed out are behind the video. A frame the compositor never painted is not in the
  // count while the media time has moved past it: seen at two callbacks in a row, the next frame taken carries it as
  // skipped. One callback alone is the callback and the count read at different moments.
  follow(behind) {
    if (this.bias === null) { this.bias = behind; return; }
    const off = behind - this.bias;
    if (off >= 1.5 && this.lastOff >= 1.5) {
      this.missed += Math.round(Math.min(off, this.lastOff));
      this.lastOff = 0;
    } else {
      this.lastOff = off;
    }
    // a count that keeps running ahead of the video is made up
    this.aheadRun = off <= -1.5 ? this.aheadRun + 1 : 0;
    if (this.aheadRun >= AHEAD_ANCHORS) this.usable = false;
  }

  tally(delta, frameMs) {
    const frames = Math.round(delta / frameMs);
    if (frames < 1 || frames > 8) return;
    this.span += delta;
    this.spanFrames += frames;
  }
}
