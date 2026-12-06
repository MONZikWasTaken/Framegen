// Firefox calls requestVideoFrameCallback only when the playback position updates, not per frame; mozPaintedFrames
// moves per frame, so the count finds the frames and the callbacks give their media time.
const RATIOS = 15, RATIOS_MIN = 9;
// in callbacks; a count that stopped waits longer: Firefox paints nothing while it compiles pipelines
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

  // a lead seen at one callback alone is the callback and the count read at different moments, not a missed frame
  follow(behind) {
    if (this.bias === null) { this.bias = behind; return; }
    const off = behind - this.bias;
    if (off >= 1.5 && this.lastOff >= 1.5) {
      this.missed += Math.round(Math.min(off, this.lastOff));
      this.lastOff = 0;
    } else {
      this.lastOff = off;
    }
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
