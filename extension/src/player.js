// The pipeline of one page: a <video> into the engine's stream, the Pacer's ticks onto the overlay canvas. Source
// frames arrive through requestVideoFrameCallback, display ticks through requestAnimationFrame; the Pacer says what to
// present on each tick and what to generate for the coming ones (the engine's ARCHITECTURE.md, the Pacer). Everything
// GPU-side lives on the backend's device: the stream's slots, the canvas, the upscaler.
import { log } from './log.js';
import { loadEngine, tuneStore, stageStore, SIZES, MODEL, LIGHT_MODEL, integratedGpu, timedIntegrated, webglRenderer,
  rendererName } from './engine.js';
import { makeReadable, isCorsError, framesReadable } from './capture.js';
import { Presenter } from './present.js';
import { Profiles } from './profiles.js';
import { Upscaler } from './upscale.js';
import { PaintedFrames } from './painted-frames.js';
import { t, tEnglish } from './i18n.js';

const url = p => chrome.runtime.getURL(p);
const ENGINE_URLS = {
  [MODEL]: { graph: url('engine/graph2.json'), manifest: url('engine/flyhighfg2.json'), weights: url('engine/flyhighfg2.bin') },
  [LIGHT_MODEL]: { graph: url('engine/graph2s.json'), manifest: url('engine/flyhighfg2s.json'), weights: url('engine/flyhighfg2s.bin') },
};
const SR_URLS = { weights: url('assets/rt_sr.bin'), manifest: url('assets/rt_sr.json') };
const MAX_INPUTS = 24, MAX_OUTPUTS = 20;
// an output not named by a present within this time after its due was dropped or superseded: the slot is free again
const OUTPUT_HOLD_MS = 250;
const UNREADABLE_FRAMES = 30;
// a playing video that gives no frame for this long will not give one
const NO_FRAMES_MS = 6000;
// Firefox reading the canvas back through the CPU shows as this many stalls of the page within the window
const PRESENT_STALLS = 6, PRESENT_STALL_WINDOW_MS = 3000;
// spaced presents are tried without again after this long, twice as long after every relapse
const SLOW_PRESENT_RETRY_MS = 30000, SLOW_PRESENT_RETRY_MAX_MS = 480000;
// a count given up is tried again: one bad stretch (a run of cuts, a browser stall) must not cost the rest of the video
const COUNT_RETRY_MS = 5000, COUNT_RETRY_MAX_MS = 80000;
const UI_INTERVAL_MS = 1000 / 15;
const HUD_INTERVAL_MS = 400;
const TUNE_IDLE_POLL_MS = 3000, TUNE_FORCE_AFTER_MS = 120000;
const rateNumber = value => Number(value.toFixed(2));

function planWarning(plan, message = t) {
  switch (plan.state) {
    case 'no_two_x_gpu': return message('state_no_two_x_gpu');
    case 'no_two_x_display': return message('state_no_two_x_display');
    case 'invalid_target': return message('state_invalid_target');
    case 'probing_gpu': return message('state_probing_gpu');
  }
  if (plan.clamp === 'gpu' && plan.requested_hz != null && plan.output_hz != null) {
    return message('warning_gpu_clamp', {
      requested: rateNumber(plan.requested_hz), output: rateNumber(plan.output_hz),
    });
  }
  return plan.warning;
}

export const STREAM_KEYS = ['res', 'maxRes', 'anime', 'periodicRepair', 'cadenceSmoothing', 'guard', 'renderCubic', 'sr'];
export const PACER_KEYS = ['factor', 'targetFps', 'fpsLimit', 'limitToDisplay', 'fillDisplay', 'motionAdaptive', 'anime', 'cadenceSmoothing', 'periodicRepair'];
export const PRESENT_KEYS = ['hdr', 'hdrPeak', 'sharpness', 'pictureMode'];
export const MODE_KEYS = ['fg', 'sr', 'hdr', 'sharpness', 'pictureMode', 'compare'];


// The pair stage the engine kept at the warm-up (precise motion and its refinements, or the plain stage and passes) and
// the model it runs, of the spec's models.
function stageOf(stream, spec) {
  try {
    const r = stream.report();
    const label = r.precise_motion ? `precise x${r.precise_iterations}` : `plain k${r.k}`;
    const iterations = r.precise_motion ? r.precise_iterations : 0;
    return { label, iterations, pairMs: r.precise_pair_ms ?? null, internal: [r.internal_width, r.internal_height],
      model: spec.models?.[r.model_index ?? 0] ?? spec.model, name: r.model || '' };
  } catch { return null; }
}

export class Player {
  constructor({ settings, overlay, subtitles, notices, hooks, benchMode = false }) {
    this.settings = settings;
    this.overlay = overlay;
    this.subtitles = subtitles;
    this.notices = notices;
    this.hooks = hooks;
    this.benchMode = benchMode;
    this.benchBudgetMs = null;
    this.backend = null;
    this.backendLoading = null;
    this.kernelsReady = null;
    this.interpolationReady = false;
    this.blocked = null;
    this.sys = { gpu: '-', f16: false, integrated: false, timed: false, renderer: '', hdrOk: false, hdrOn: false };
    // Firefox shows a float canvas through the CPU (present.js): HDR there stalls the page
    this.firefox = typeof navigator !== 'undefined' && /firefox/i.test(navigator.userAgent);
    try { this.sys.hdrOk = !this.firefox && !!(window.matchMedia && matchMedia('(dynamic-range: high)').matches); } catch { /* no media queries */ }
    this.video = null;
    this.slowSource = false;
    this.sourceRun = 0;
    this.sourceRunSlow = false;
    this.lastSourcePts = NaN;
    this.watched = null;
    this.running = false;
    this.epoch = 0;
    this.rvfc = { id: null, video: null };
    this.paintedFrames = null;
    this.unreadableFrames = 0;
    this.noFramesSince = null;
    this.slowPresent = false;
    this.slowPresentWait = 0;
    this.slowPresentUntil = 0;
    this.tickStalls = [];
    this.lastTickAt = 0;
    this.countGivenUp = false;
    this.countRetryAt = 0;
    this.countRetryMs = COUNT_RETRY_MS;
    this.rafId = null;
    this.stream = null;
    this.streamKey = '';
    this.spec = null;
    this.startStages = new Map();
    // counts the resets within a stream: a frame taken before one must not reach the Pacer or the history after it
    this.sourceGen = 0;
    this.pacer = null;
    this.pacerKey = '';
    this.recording = false;
    this.source = null;
    this.pictureInput = null;
    this.costs = null;
    this.costSink = null;
    this.presenter = null;
    this.upscaler = null;
    this.poolDims = null;
    this.prev = -1;
    this.recent = [];
    this.outputSlots = [];
    this.compareRing = [];
    this.lastShownSource = -1;
    this.busyEpoch = null;
    this.lastPts = null;
    this.lastPresentedFrames = null;
    this.sourceIntervalMs = 42;
    this.stats = this.freshStats();
    this.nextUiAt = 0;
    this.hudAt = 0;
    this.lastRect = null;
    this.tuneTimer = 0;
    this.tuning = false;
    this.recovering = false;
    this.onSourceChange = () => this.resetPipeline('source change', true);
    this.onRateChange = () => this.resetPipeline('rate change', false);
    this.onPlayState = () => this.holdGpu();
  }

  freshStats() {
    return { fpsWin: [], dropWin: [], sourceWin: [], drops: 0, factor: 1, inputExhausted: 0, presents: 0 };
  }

  get cfg() { return this.settings.cfg; }
  isRunning() { return this.running; }

  needsCanvas() {
    const c = this.cfg;
    return c.fg || (c.sr && !!this.backend?.f16) || (c.hdr && this.sys.hdrOk) || c.sharpness > 0 || c.pictureMode !== 'original' || c.compare;
  }

  // ---------- backend ----------
  async ensureBackend() {
    if (this.backend) return this.backend;
    if (!this.backendLoading) {
      this.backendLoading = (async () => {
        await this.settings.ready;
        if (!navigator.gpu) throw new Error(t('gpu_help'));
        // the engine would fail on the same empty answer with wgpu's backend dump instead of something a viewer can act on
        const adapter = await navigator.gpu.requestAdapter().catch(() => null);
        if (!adapter) throw new Error(t('no_adapter_help'));
        let backend;
        try {
          backend = await loadEngine(ENGINE_URLS);
        } catch (e) {
          if (e?.wasmBlocked) {
            // Chrome applies the page's CSP to the content script's world when WebAssembly compiles: without
            // 'wasm-unsafe-eval' or 'unsafe-eval' in its script-src nothing in the extension can run the engine here
            this.blocked = true;
            log(t('blocked_wasm'), e.message);
            throw new Error(t('blocked_wasm'));
          }
          throw e;
        }
        this.sys.gpu = backend.name;
        this.sys.f16 = backend.f16;
        this.detectGpu(backend.hidden ? '' : backend.name);
        backend.device.lost
          .then(info => this.onDeviceLost(backend, info))
          .catch(e => log('device loss handler', e));
        this.backend = backend;
        log('backend', backend.kind, backend.class, backend.name, backend.timestamps ? 'timestamps' : 'no timestamps');
        return backend;
      })().finally(() => { this.backendLoading = null; });
    }
    return this.backendLoading;
  }

  // Whether the GPU is integrated, and the WebGL renderer when that had to decide, for the status readout.
  detectGpu(name) {
    let renderer = '';
    this.sys.integrated = integratedGpu(name, () => (renderer = webglRenderer()));
    this.sys.timed = this.sys.integrated && timedIntegrated(name || renderer);
    this.sys.renderer = rendererName(renderer);
  }

  // Adapter info for the popup before any device exists: no device, no weights.
  async probeAdapter() {
    if (this.backend || this.sys.gpu !== '-') return true;
    if (!navigator.gpu) return false;
    try {
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (this.backend) return true;
      if (!adapter) return false;
      const info = adapter.info || {};
      const name = info.description || [info.vendor, info.architecture].filter(Boolean).join(' ');
      this.sys.gpu = name || rendererName(webglRenderer());
      this.sys.f16 = adapter.features.has('shader-f16');
      this.detectGpu(name);
      return true;
    } catch { return !!this.backend; }
  }

  // An integrated GPU loads FlyHighFG2s only and Firefox FlyHighFG2 only. Chromium loads both, on an integrated GPU
  // the auto stages time too: a ladder stream needs them when it opens, and the quality and the frame size that decide
  // whether a stream runs the auto stages change without a new page.
  prepareInterpolation(backend) {
    if (!this.kernelsReady) {
      this.kernelsReady = Promise.all([tuneStore.loaded ? null : tuneStore.load(), stageStore.loaded ? null : stageStore.load()])
        .then(() => {
          const full = !this.sys.integrated || (this.sys.timed && !backend.adapters.FIREFOX);
          return Promise.all([full ? backend.loadModel(MODEL) : null,
            this.sys.integrated || !backend.adapters.FIREFOX ? backend.loadModel(LIGHT_MODEL) : null]);
        })
        .then(() => backend.precompile((done, total) => {
          if (this.isPreparing) this.notices.setHud(t('starting_kernels', { done, total }), true);
        }).catch(e => log('precompile', e)))
        .then(() => { if (this.backend === backend) this.interpolationReady = true; })
        .catch(e => {
          if (this.backend === backend) this.kernelsReady = null;
          throw e;
        });
    }
    return this.kernelsReady;
  }

  async preload() {
    if (this.blocked) throw new Error(t('blocked_wasm'));
    const backend = await this.ensureBackend();
    if (this.cfg.fg) await this.prepareInterpolation(backend);
    return backend;
  }

  // ---------- the stream and the pacer ----------
  repairLevel() {
    const c = this.cfg;
    return c.periodicRepair === false ? 0 : c.anime ? 2 : 1;
  }

  // Video mode: one source frame of lookahead and cadence re-timing of drawings held on twos; Animation mode with
  // cadence smoothing, sources up to 30 fps. At 60 fps animation is not drawn on twos and the lookahead only costs.
  videoMode() {
    const c = this.cfg;
    return !!(c.anime && c.cadenceSmoothing && this.slowSource);
  }

  // Held frames are told apart only at 32 ms a frame or more, where animation is drawn on twos and a change after a held
  // frame is shown as drawn. Game footage in a 60 fps stream repeats frames unevenly, and every change after a repeat
  // would lose its in-betweens.
  heldFrames() {
    return !!(this.cfg.anime && this.slowSource);
  }

  // Eight source intervals in a row on one side of 32 ms decide; a seek or a dropped frame does not.
  noteSourceInterval(pts) {
    const interval = pts - this.lastSourcePts;
    this.lastSourcePts = pts;
    if (!(interval > 0 && interval < 200)) return;
    const slow = interval >= 32;
    this.sourceRun = slow === this.sourceRunSlow ? this.sourceRun + 1 : 1;
    this.sourceRunSlow = slow;
    if (this.sourceRun >= 8) this.slowSource = slow;
  }

  // Kept only when the stream timed the whole ladder or stepped below the remembered stage, so the day-old entry, not
  // each start, decides when the stages above are timed again.
  rememberStage(backend) {
    const spec = this.spec;
    if (!spec || !this.stage || !backend.autoStage(spec)) return;
    const { model, iterations } = this.stage, lines = this.stage.internal[1];
    const key = backend.stageKey(spec), known = stageStore.get(key);
    if (!known || model !== known.model || iterations < known.iterations || lines < (known.lines ?? Infinity)) {
      stageStore.put(key, { model, iterations, lines, at: Date.now() });
    }
  }

  buildSpec(width, height) {
    const c = this.cfg;
    const spec = { width, height, res: c.res, repair: this.repairLevel(), render: c.renderCubic ? 'bicubic' : 'bilinear',
      guard: !!c.guard, video: this.videoMode(), held: this.heldFrames(), integrated: this.sys.integrated,
      timed: this.sys.timed,
      budgetMs: this.benchBudgetMs, tune: null };
    const key = this.backend.stageKey(spec);
    spec.stage = stageStore.get(key);
    if (this.backend.autoStage(spec)) {
      // a size's auto streams in one page start as its first did: the engine starts a stream of the same models and
      // options at the stage it kept, which a start narrowed by the stage saved since would miss
      if (!this.startStages.has(key)) this.startStages.set(key, spec.stage);
      spec.stage = this.startStages.get(key);
    }
    spec.models = this.backend.modelsFor(spec);
    spec.model = spec.models[0];
    spec.tune = tuneStore.get(this.backend.tuneKey(spec));
    return spec;
  }

  // The tune table and the status follow the model the warm-up kept; the stream is not rebuilt for it.
  followModel(backend) {
    const spec = this.spec, model = this.stage?.model;
    if (!spec || !model || model === spec.model) return;
    spec.model = model;
    spec.tune = tuneStore.get(backend.tuneKey(spec));
    if (!spec.tune) this.scheduleTune(spec);
  }

  pacerOptions() {
    const c = this.cfg;
    const mode = c.factor === 'auto' ? 'auto' : c.factor === 'hz' ? 'display_hz'
      : c.factor === 'target' ? { target: c.targetFps } : { factor: Number(c.factor) };
    const w = this.spec?.width || 848, h = this.spec?.height || 480;
    return {
      ...this.backend?.pacerDefaults(this.slowPresent),
      mode,
      fpsLimit: c.factor === 'auto' ? c.fpsLimit : null,
      limitToDisplay: c.limitToDisplay !== false,
      fillDisplay: c.fillDisplay === true,
      motionAdaptive: c.motionAdaptive !== false,
      lookahead: !!this.spec?.video,
      gpuTimestamps: !!this.backend?.timestamps,
      // a pair over a tick and a half goes out in slices between the ticks' presents (tickBody)
      slicePair: true,
      playbackRate: this.playbackRate(),
      // until the first measurement; a seed far above the real cost keeps fixed factors from generating at all and
      // holds Auto at x2 wherever the measurement does not land
      midCostSeedMs: this.backend?.sessionOptions(this.spec || { width: w, height: h, res: this.cfg.res }).linearT ? 1 : 3,
    };
  }

  playbackRate() {
    return Math.max(0.01, Math.abs(Number(this.video?.playbackRate) || 1));
  }

  ensurePacer(now = performance.now()) {
    const options = this.pacerOptions();
    const key = JSON.stringify(options);
    if (!this.pacer) {
      this.pacer = this.backend.createPacer(options);
      this.pacerKey = key;
      this.syncRecording();
      return;
    }
    if (key === this.pacerKey) return;
    this.pacerKey = key;
    try { this.pacer.setOptions(now, options); } catch (e) { log('pacer options', e); }
  }

  syncRecording() {
    if (!this.pacer) return;
    const wanted = this.benchMode || this.cfg.debug;
    if (wanted && !this.recording) {
      this.pacer.record(`Framegen ${this.hooks.version} ${this.backend.class} ${navigator.userAgent}`);
      this.recording = true;
    } else if (!wanted && this.recording) {
      this.pacer.stopRecording();
      this.recording = false;
    }
  }

  // The stream for the current pool size and settings; rebuilt when either changes (tens of milliseconds).
  ensureStream(width, height) {
    const spec = this.buildSpec(width, height);
    // the remembered stage, the models it starts from and the autotune table steer the next build only: saving them
    // after a warm-up must not rebuild the warmed-up stream and time its stages again
    const key = JSON.stringify({ ...spec, stage: undefined, tune: undefined, models: undefined, model: undefined });
    if (this.stream && key === this.streamKey) return false;
    const replacing = !!this.stream;
    const now = performance.now();
    this.freeStream();
    this.stream = this.backend.openStream(spec);
    this.source = new this.backend.adapters.VideoSource(this.backend.device, this.stream);
    this.spec = spec;
    this.streamKey = key;
    this.warmedUp = false;
    this.presenter?.invalidate();
    this.resetSlots();
    if (this.pacer) {
      this.ensurePacer(now);
      this.pacer.reset(now);
      if (replacing) this.pacer.modeChange(now);
      const pacer = this.pacer, stream = this.stream;
      this.costSink = { costSample: (...sample) =>
        this.stream === stream && this.pacer === pacer && pacer.costSample(...sample),
      wantsPair: () => pacer.wantsPair() };
      this.costs = new this.backend.adapters.CostSampler(this.costSink, this.backend.nudge);
    }
    log('stream', `${width}x${height}`, spec.video ? 'video' : 'realtime', spec.models.join(' > '), `rung ${spec.res}`, `repair ${spec.repair}`, spec.tune ? 'tuned' : 'untuned', this.backend.class);
    if (!spec.tune) this.scheduleTune(spec);
    return true;
  }

  // Times the new stream's pair stages, of every model it holds, and keeps the one the GPU has room for. False when the
  // player moved to another start or video.
  async settleStream(backend, epoch, video) {
    if (!this.cfg.fg || !this.stream || this.warmedUp) return true;
    const stream = this.stream;
    const t0 = performance.now();
    try { await backend.warmUp(stream); } catch (e) { if (stream === this.stream) log('warm-up skipped', e); }
    if (epoch !== this.epoch || this.video !== video) return false;
    if (stream !== this.stream) return true;
    this.warmedUp = true;
    this.stage = stageOf(stream, this.spec);
    log('warm-up', `${(performance.now() - t0).toFixed(0)} ms`, this.stage?.name || this.spec.model, this.stage?.label || '');
    this.rememberStage(backend);
    this.followModel(backend);
    backend.rememberKernels();
    return true;
  }

  freeStream() {
    this.costSink = null;
    if (!this.stream) return;
    try { this.stream.free(); } catch { /* already freed */ }
    this.stream = null;
    this.source = null;
    this.streamKey = '';
  }

  releaseInterpolation() {
    if (!this.stream && !this.pacer) return;
    clearTimeout(this.tuneTimer);
    this.presenter?.invalidate();
    this.freeStream();
    this.pacer?.free();
    this.pacer = null;
    this.pacerKey = '';
    this.recording = false;
    this.costs = null;
    this.spec = null;
    this.resetSlots();
  }

  resetSlots() {
    this.prev = -1;
    this.recent = [];
    this.outputSlots = [];
    this.compareRing = [];
    this.lastShownSource = -1;
    this.lastPts = null;
    this.lastPresentedFrames = null;
  }

  // A seek, a new source, a rate change: forget the pushed frames and the output grid.
  resetPipeline(reason, hideCanvas) {
    const now = performance.now();
    this.sourceGen++;
    this.resetSlots();
    this.paintedFrames?.restart();
    this.poolDims = null;
    if (this.stream) { try { this.stream.reset(); } catch (e) { log('stream reset', e); } }
    if (this.pacer) {
      this.pacerKey = '';
      this.ensurePacer(now);
      this.pacer.reset(now);
    }
    if (hideCanvas) {
      this.overlay.hideInstant();
      this.overlay.resetGeometry();
    }
    if (this.cfg.debug) log('pipeline reset:', reason);
  }

  // ---------- autotune ----------
  // it takes seconds of GPU time, so it waits for an idle player
  scheduleTune(spec) {
    clearTimeout(this.tuneTimer);
    // Firefox compiles every tuned variant again, and the GPU shows nothing for 1 to 2 s meanwhile; it gained nothing there
    if (this.backend.adapters.FIREFOX) return;
    const key = this.backend.tuneKey(spec);
    const t0 = performance.now();
    const tick = () => {
      if (!this.backend || tuneStore.get(key) || this.tuning) return;
      if (!this.spec || this.backend.tuneKey(this.spec) !== key) return;
      const idle = !this.running || !this.video || this.video.paused;
      if (idle || performance.now() - t0 > TUNE_FORCE_AFTER_MS) { this.runTune(spec, key); return; }
      this.tuneTimer = setTimeout(tick, TUNE_IDLE_POLL_MS);
    };
    this.tuneTimer = setTimeout(tick, 4000);
  }

  async runTune(spec, key) {
    this.tuning = true;
    const backend = this.backend;
    try {
      const t0 = performance.now();
      const table = await backend.autotune(spec);
      if (!table) { log('autotune: no timestamp queries, default kernel routing kept'); return; }
      await tuneStore.put(key, table);
      log('autotune', key, `${(performance.now() - t0).toFixed(0)} ms`);
      // the table applies at the next stream build: when idle, now
      if (this.backend === backend && this.stream && !this.running) this.streamKey = '';
    } catch (e) {
      log('autotune skipped', e);
    } finally {
      this.tuning = false;
    }
  }

  // ---------- pool size ----------
  // Presentation-sized pools for the sharp full-resolution render; with the upscaler active and a genuinely smaller
  // source, the native pixels, so it gets real low-resolution input instead of a frame already enlarged to the canvas.
  maxDims() {
    return this.cfg.maxRes === 2160 ? [3840, 2160] : this.cfg.maxRes === 1440 ? [2560, 1440] : [1920, 1080];
  }

  wantedPoolDims() {
    const v = this.video;
    const fw = v.videoWidth, fh = v.videoHeight;
    const [maxW, maxH] = this.maxDims();
    const s = Math.min(1, maxW / fw, maxH / fh);
    const sw = Math.round(fw * s), sh = Math.round(fh * s);
    const ow = this.overlay.width, oh = this.overlay.height;
    if (this.wantsUpscale() && this.backend.f16 && Upscaler.needed(sw, sh, ow, oh)) return [sw, sh];
    if (ow && oh) {
      // Above 1920x1080 the pool is no larger than the source: a 4K pool for a 1080p video costs four times the memory
      // for a picture the canvas scales just as well.
      const k = Math.min(1, Math.max(sw / ow, sh / oh, Math.min(1920 / ow, 1080 / oh)));
      return [Math.round(ow * k), Math.round(oh * k)];
    }
    return [sw, sh];
  }

  // Dead-banded against the committed size: the canvas backing is round(rect * DPR) and player chrome, hover controls
  // or a scrollbar nudge it by a few pixels every tick, and a rebuilt stream is a visible freeze.
  poolDimsNow() {
    const dims = this.wantedPoolDims();
    const stable = this.poolDims;
    if (stable) {
      const tolW = Math.max(16, Math.round(dims[0] * 0.02)), tolH = Math.max(16, Math.round(dims[1] * 0.02));
      if (Math.abs(stable[0] - dims[0]) <= tolW && Math.abs(stable[1] - dims[1]) <= tolH) return stable;
    }
    this.poolDims = dims;
    return dims;
  }

  // ---------- presenting ----------
  pictureFrame(video) {
    const [width, height] = this.poolDimsNow();
    if (this.pictureInput?.width !== width || this.pictureInput?.height !== height) {
      this.freePictureInput();
      const { device, adapters } = this.backend;
      const texture = device.createTexture({ label: 'fc-picture-input', size: [width, height], format: 'rgba8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT });
      this.pictureInput = { texture, width, height, source: new adapters.VideoSource(device, { inputTexture: () => texture }) };
    }
    const { texture, source } = this.pictureInput;
    // Capture and presentation are submitted to the same queue in order; nothing holds a picture frame for a later tick.
    source.write(0, video);
    return texture;
  }

  freePictureInput() {
    if (!this.pictureInput) return;
    this.presenter?.invalidate();
    this.pictureInput.texture.destroy();
    this.pictureInput = null;
  }

  ensurePresenter() {
    if (this.presenter) return;
    this.presenter = new Presenter(this.backend.device, this.overlay.ensure(), log);
    this.configurePresenter();
  }

  configurePresenter() {
    if (!this.presenter) return;
    this.sys.hdrOn = this.presenter.configure({ hdr: this.cfg.hdr && this.sys.hdrOk, hdrPeak: this.cfg.hdrPeak, sharpness: this.cfg.sharpness, pictureMode: this.cfg.pictureMode });
  }

  // Resolves false while nothing is presented yet or the canvas cannot be HDR.
  drawHdrLevels(canvas) {
    if (!this.presenter || !this.sys.hdrOk) return Promise.resolve(false);
    return this.presenter.drawLevels(canvas, Profiles.HDR_PEAKS).catch(() => false);
  }

  wantsUpscale() {
    return this.cfg.sr || this.cfg.pictureMode === 'detail';
  }

  ensureUpscaler() {
    if (!this.wantsUpscale() || !this.backend?.f16) return;
    if (!this.upscaler) this.upscaler = new Upscaler(this.backend.device, SR_URLS, { nudge: this.backend.nudge, log });
    this.upscaler.load().catch(e => log('SR', e));
  }

  // Half a source frame's time is the most the upscale may take. When it stops, the Pacer drops its present cost
  // with a mode change, or nothing would be generated with the cost of an upscale that no longer runs.
  upscalerTooSlow(now) {
    const up = this.upscaler;
    if (up.slowMs) return true;
    if (!up.tooSlow(this.sourceIntervalMs / this.playbackRate() / 2)) return false;
    this.pacer?.modeChange(now);
    return true;
  }

  present(texture, now, { source = -1 } = {}) {
    if (!this.presenter || !this.overlay.fitSupported) return;
    let tex = texture;
    if (this.wantsUpscale() && this.backend.f16 && this.upscaler?.ready
        && Upscaler.needed(texture.width, texture.height, this.overlay.width, this.overlay.height)
        && !this.upscalerTooSlow(now)) {
      tex = this.upscaler.process(texture, now, this.costSink) || texture;
    }
    let compare = null;
    if (this.cfg.compare) {
      if (!this.cfg.fg) {
        // generation off: the frame on screen is the source frame itself, so there is nothing to delay
        compare = texture;
      } else if (this.stream) {
        const ring = this.compareRing;
        while (ring.length > 1 && ring[1].at <= now) ring.shift();
        if (ring.length && ring[0].at <= now) compare = this.stream.inputTexture(ring[0].slot);
      }
    }
    const drawn = this.presenter.present(tex, { compare, splitX: this.hooks.splitX(), width: this.overlay.width, height: this.overlay.height });
    if (!drawn) return;
    if (source >= 0) this.lastShownSource = source;
    if (!this.overlay.visible) this.preparing(false);
    this.overlay.reveal();
    this.stats.presents++;
    const win = this.stats.fpsWin;
    win.push(now);
    while (win.length && win[0] < now - 1000) win.shift();
  }

  // ---------- lifecycle ----------
  cancelLoops() {
    this.epoch++;
    this.settling = null;
    if (this.rvfc.id !== null && this.rvfc.video) {
      try { this.rvfc.video.cancelVideoFrameCallback(this.rvfc.id); } catch { /* gone */ }
    }
    this.rvfc = { id: null, video: null };
    if (this.rafId !== null) { try { cancelAnimationFrame(this.rafId); } catch { /* gone */ } }
    this.rafId = null;
    return this.epoch;
  }

  watch(video) {
    if (this.watched === video) return;
    if (this.watched) {
      this.watched.removeEventListener('emptied', this.onSourceChange);
      this.watched.removeEventListener('seeking', this.onSourceChange);
      this.watched.removeEventListener('ratechange', this.onRateChange);
      for (const type of ['play', 'pause']) this.watched.removeEventListener(type, this.onPlayState);
    }
    this.watched = video;
    video.addEventListener('emptied', this.onSourceChange);
    video.addEventListener('seeking', this.onSourceChange);
    video.addEventListener('ratechange', this.onRateChange);
    for (const type of ['play', 'pause']) video.addEventListener(type, this.onPlayState);
  }

  holdGpu() {
    this.backend?.nudge?.hold(this.slowPresent && this.running && !!this.video && !this.video.paused);
  }

  // Not every Firefox shows the canvas straight from the GPU (software compositing, a preference): there the page stops
  // again and again while frames go up. Spaced presents and a polled GPU keep it going.
  notePresentStalls(now) {
    const gap = now - this.lastTickAt;
    this.lastTickAt = now;
    if (this.slowPresent) {
      if (now < this.slowPresentUntil) return;
      // one bad stretch (a compile, a busy page) must not keep a browser that shows the canvas directly at spaced presents
      this.slowPresent = false;
      this.tickStalls = [];
      log('presents are no longer spaced');
      this.holdGpu();
      if (this.pacer) this.ensurePacer(now);
      return;
    }
    if (!this.backend?.adapters.FIREFOX || !this.overlay.visible || this.video.paused) return;
    if (gap < 45 || gap > 400) return;
    const stalls = this.tickStalls;
    stalls.push(now);
    while (stalls[0] < now - PRESENT_STALL_WINDOW_MS) stalls.shift();
    if (stalls.length < PRESENT_STALLS) return;
    this.slowPresent = true;
    this.slowPresentWait = Math.min(2 * (this.slowPresentWait || SLOW_PRESENT_RETRY_MS / 2), SLOW_PRESENT_RETRY_MAX_MS);
    this.slowPresentUntil = now + this.slowPresentWait;
    log('the browser stalls on canvas presents: spacing them');
    this.holdGpu();
    if (this.pacer) this.ensurePacer(now);
  }

  async start(video) {
    if (this.running && this.video === video) return;
    this.running = false;
    const epoch = this.cancelLoops();
    this.preparing(true);
    if (video.mediaKeys && !(await framesReadable(video))) {
      if (epoch === this.epoch) this.preparing(false);
      throw Object.assign(new Error(t('protected_video')), { notice: true });
    }
    if (epoch !== this.epoch) return;
    if (this.video !== video) {
      this.slowSource = false;
      this.sourceRun = 0;
      this.paintedFrames = PaintedFrames.supported(video) ? new PaintedFrames(video) : null;
      this.countGivenUp = false;
      this.countRetryMs = COUNT_RETRY_MS;
    }
    this.paintedFrames?.restart();
    this.video = video;
    this.watch(video);
    await this.ensureBackend();
    if (epoch !== this.epoch || this.video !== video) return;
    const backend = this.backend;
    this.overlay.ensure();
    this.ensurePresenter();
    this.overlay.show();
    this.resetSlots();
    this.poolDims = null;
    this.overlay.resetGeometry();
    this.layoutOverlay(null);
    this.stats = this.freshStats();
    if (!this.cfg.fg) this.releaseInterpolation();

    if (this.needsCanvas() && video.videoWidth && video.videoHeight && this.overlay.fitSupported) {
      const fg = this.cfg.fg;
      await Promise.all([this.presenter.ready, fg ? this.prepareInterpolation(backend) : null]);
      if (epoch !== this.epoch || this.video !== video) return;
      if (fg && this.cfg.fg) {
        this.freePictureInput();
        this.ensurePacer();
        this.ensureStream(...this.poolDimsNow());
      }
      // a cross-origin video fails on its first read: find out (and reload it with CORS) before anything is shown
      try {
        this.probe(video);
      } catch (e) {
        if (isCorsError(e)) {
          this.notices.showCritical(t('cors_reload'));
          await makeReadable(video, log);
          if (epoch !== this.epoch || this.video !== video) return;
          try { this.probe(video); } catch (e2) { log('probe skipped', e2.name || e2); }
        } else if (e?.name === 'OperationError') {
          log('probe skipped (no decoded frame yet)');
        } else throw e;
      }
      if (epoch !== this.epoch || this.video !== video) return;
      if (!(await this.settleStream(backend, epoch, video))) return;
    }
    this.ensureUpscaler();
    this.running = true;
    this.noFramesSince = null;
    this.tickStalls = [];
    this.holdGpu();
    this.pacer?.reset(performance.now());
    // the first seconds stall while the browser prepares pipelines: not a GPU limit
    this.pacer?.modeChange(performance.now());
    if (!this.needsCanvas()) { this.overlay.passthrough(); this.preparing(false); }
    if (!this.isPreparing) this.notices.setHud('', this.cfg.showFps);
    if (this.sys.integrated) {
      this.notices.advise(t('integrated_advice', { gpu: this.sys.gpu || t('unknown_gpu') }), 14000);
    }
    this.hooks.onStateChange(true);
    this.armVideoFrames(epoch);
    this.armTicks(epoch);
    if (!this.cfg.fg && video.paused) this.redrawPaused();
  }

  // Reads the current frame into a slot without presenting it: the canvas stays transparent over the playing video until
  // the Pacer's first present, so the kernels' first-use compilation (the warm-up) never shows as a frozen frame.
  probe(video) {
    if (!this.needsCanvas()) return;
    if (!this.cfg.fg) { this.pictureFrame(video); return; }
    if (!this.stream) return;
    const slot = this.stream.nextInput([]);
    if (slot < 0) return;
    this.source.write(slot, video);
  }

  preparing(on) {
    if (this.isPreparing === on) return;
    this.isPreparing = on;
    this.notices.setHud(on ? t('starting') : '', on || (this.running && this.cfg.showFps));
    this.hooks.onPreparing?.(on);
  }

  stop() {
    const wasRunning = this.running;
    this.preparing(false);
    // kernels compiled while running (the classifier, the cadence composite, a tuned conv variant) join the list
    if (this.stream) this.backend?.rememberKernels();
    this.running = false;
    this.holdGpu();
    this.cancelLoops();
    this.busyEpoch = null;
    this.releaseInterpolation();
    this.freePictureInput();
    this.overlay.fadeOut(() => !this.running);
    this.notices.hideAll();
    this.subtitles.sync({ active: false, video: this.video, canvas: this.overlay.canvas, canvasVisible: false });
    if (wasRunning) this.hooks.onStateChange(false);
  }

  armVideoFrames(epoch) {
    const video = this.video;
    if (!this.running || epoch !== this.epoch || !video) return;
    const id = video.requestVideoFrameCallback((now, metadata) => {
      if (this.rvfc.id === id) this.rvfc = { id: null, video: null };
      if (!this.running || epoch !== this.epoch || this.video !== video) return;
      this.onVideoFrame(metadata, epoch);
    });
    this.rvfc = { id, video };
  }

  armTicks(epoch) {
    if (!this.running || epoch !== this.epoch) return;
    const id = requestAnimationFrame(now => {
      if (this.rafId === id) this.rafId = null;
      if (!this.running || epoch !== this.epoch) return;
      this.onTick(now, epoch);
    });
    this.rafId = id;
  }

  // ---------- source frames ----------
  onVideoFrame(metadata, epoch) {
    this.armVideoFrames(epoch);
    if (this.countGivenUp && !this.paintedFrames && performance.now() >= this.countRetryAt) {
      this.paintedFrames = new PaintedFrames(this.video);
      this.countGivenUp = false;
      log('painted frame count tried again');
      this.resetPipeline('frame count', false);
    }
    if (this.paintedFrames) return this.onFrameTime(metadata);
    if (this.frameWanted()) return this.takeFrame(epoch, at => this.callbackTiming(metadata, at));
  }

  onFrameTime(metadata) {
    const frames = this.paintedFrames;
    frames.anchor(Number(metadata?.mediaTime) * 1000, Number(metadata?.presentedFrames));
    if (frames.usable) return;
    this.paintedFrames = null;
    this.countGivenUp = true;
    this.countRetryAt = performance.now() + this.countRetryMs;
    this.countRetryMs = Math.min(this.countRetryMs * 2, COUNT_RETRY_MAX_MS);
    log('painted frame count does not follow the video, frames from the callbacks');
    this.resetPipeline('frame count', false);
  }

  frameWanted() {
    const video = this.video;
    if (video.videoWidth !== this.overlay.sourceWidth || video.videoHeight !== this.overlay.sourceHeight) this.layoutOverlay(null);
    if (!this.overlay.fitSupported) return false;
    if (!this.needsCanvas()) { this.overlay.passthrough(); return false; }
    return this.busyEpoch === null;
  }

  callbackTiming(metadata, now) {
    const pts = Number.isFinite(metadata?.mediaTime) ? metadata.mediaTime * 1000 : now * this.playbackRate();
    const presented = Number(metadata?.presentedFrames);
    let skipped = 0;
    if (Number.isFinite(presented)) {
      if (this.lastPresentedFrames !== null && presented - this.lastPresentedFrames > 1) skipped = presented - this.lastPresentedFrames - 1;
      this.lastPresentedFrames = presented;
    }
    return { pts, skipped };
  }

  async takeFrame(epoch, timing) {
    const video = this.video;
    this.busyEpoch = epoch;
    let stream;
    try {
      const now = performance.now();
      const { pts, skipped } = timing(now);
      const taken = this.stats.sourceWin;
      taken.push({ at: now, skipped });
      while (taken[0].at < now - 1000) taken.shift();
      if (!video.videoWidth || !video.videoHeight) return;
      if (this.cfg.fg && !this.interpolationReady && !this.kernelsReady) {
        this.prepareInterpolation(this.backend).catch(e => {
          if (this.running && this.cfg.fg && epoch === this.epoch) this.fail(t('framegen_error', { detail: e?.message || e }), e);
        });
      }
      if (!this.cfg.fg || !this.interpolationReady) {
        this.present(this.pictureFrame(video), now);
        this.unreadableFrames = 0;
        this.noFramesSince = null;
        this.stats.factor = 1;
        return;
      }
      if (!this.pacer) {
        this.freePictureInput();
        this.ensurePacer();
        this.pacer.modeChange(performance.now());
      }
      this.noteSourceInterval(pts);
      const [w, h] = this.poolDimsNow();
      if (this.ensureStream(w, h)) {
        const settling = this.settleStream(this.backend, epoch, video)
          .catch(e => log('warm-up skipped', e))
          .finally(() => {
            if (this.settling !== settling) return;
            this.settling = null;
            if (this.stream) this.freePictureInput();
            this.pacer?.reset(performance.now());
          });
        this.settling = settling;
      }
      // the stream is timed before frames go in: until then the source frames show as they are
      if (this.settling) {
        this.present(this.pictureFrame(video), now);
        this.stats.factor = 1;
        return;
      }
      stream = this.stream;
      if (this.lastPts !== null && pts > this.lastPts) {
        const d = (pts - this.lastPts) / (skipped + 1);
        if (d > 1 && d < 500) this.sourceIntervalMs = this.sourceIntervalMs * 0.9 + d * 0.1;
      }
      this.lastPts = pts;

      const slot = stream.nextInput(this.inUse());
      if (slot < 0) {
        if (stream.report().inputs < MAX_INPUTS) { stream.addInput(); this.presenter?.invalidate(); }
        this.stats.inputExhausted++;
        return;
      }
      this.source.write(slot, video);
      // the first frame after a start goes up at once and holds for the presentation delay: appearing with the Pacer's
      // first frame would step the picture back by that delay
      if (!this.overlay.visible) this.present(stream.inputTexture(slot), now, { source: slot });
      let kind = 'motion', motion;
      const gen = this.sourceGen;
      if (this.prev >= 0) {
        const c = await this.backend.nudge.wrap(stream.classify(this.prev, slot));
        if (!this.running || epoch !== this.epoch || stream !== this.stream || gen !== this.sourceGen) return;
        kind = c.kind;
        motion = c.motion;
      }
      const t = performance.now();
      // media time as it is: the Pacer applies the playback rate, and dividing here too would count it twice
      const flush = this.pacer.sourceFrame(t, { id: slot, ptsMs: pts, kind, motion, skipped });
      this.generate(t, flush);
      stream.setPairSlices(this.pacer.pairSlices());
      const p = this.costs.push(stream, slot, pts);
      if (p.statsPending) await this.backend.nudge.wrap(stream.stats());
      if (epoch !== this.epoch || stream !== this.stream || gen !== this.sourceGen) return;
      this.prev = slot;
      const history = Math.max(3, Math.ceil(this.pacer.delayMs() / Math.max(1, this.sourceIntervalMs / this.playbackRate())) + 3);
      this.recent.push(slot);
      this.unreadableFrames = 0;
      this.noFramesSince = null;
      while (this.recent.length > history) this.recent.shift();
      if (this.cfg.compare) {
        this.compareRing.push({ slot, at: t + this.pacer.delayMs() });
        while (this.compareRing.length > history) this.compareRing.shift();
      }
    } catch (e) {
      if (epoch !== this.epoch || (stream && stream !== this.stream)) return;
      if (e?.name === 'OperationError') {
        const now = performance.now();
        this.noFramesSince ??= now;
        if (!video.paused && now - this.noFramesSince > NO_FRAMES_MS) this.fail(t(video.mediaKeys ? 'protected_video' : 'no_frames'), e);
        else log('frame skipped (decoder gap)');
      } else if (isCorsError(e) && ++this.unreadableFrames < UNREADABLE_FRAMES) {
        // Firefox refuses the frames of a seek with SecurityError; a cross-origin video never gives one
        if (this.unreadableFrames === 1) log('frame skipped (unreadable)', e?.name || e);
      } else if (isCorsError(e)) {
        this.fail(t('cors_unreadable'), e);
      } else {
        this.fail(t('framegen_error', { detail: e?.message || e }), e);
      }
    } finally {
      if (this.busyEpoch === epoch) this.busyEpoch = null;
    }
  }

  inUse() {
    const used = this.recent.slice();
    for (const c of this.compareRing) used.push(c.slot);
    if (this.lastShownSource >= 0) used.push(this.lastShownSource);
    return used;
  }

  fail(message, error) {
    log(message, error);
    this.stop();
    this.notices.showCritical(message);
  }

  // ---------- generated frames ----------
  acquireOutput(now, dueMs) {
    const slots = this.outputSlots;
    const count = this.stream.report().outputs;
    while (slots.length < count) slots.push({ token: null, freeAt: 0 });
    let slot = slots.findIndex(output => output.freeAt <= now);
    if (slot < 0) {
      if (count >= MAX_OUTPUTS) return -1;
      slot = this.stream.addOutput();
      slots[slot] = { token: null, freeAt: 0 };
      this.presenter?.invalidate();
    }
    slots[slot].token = null;
    slots[slot].freeAt = Math.max(now, dueMs) + OUTPUT_HOLD_MS;
    return slot;
  }

  generate(now, requests) {
    if (!requests || !requests.length) return;
    for (const r of requests) {
      const out = this.acquireOutput(now, r.due_ms);
      if (out < 0) {
        this.pacer.skipped(r.id);
        continue;
      }
      let written = false;
      try { written = this.costs.generate(this.stream, r, out); } catch (e) { log('generate', e); }
      const slot = this.outputSlots[out];
      if (written) {
        // The Pacer's output ID is an opaque u32. A late tick must name the frame, even after the texture is recycled.
        slot.token = r.id >>> 0;
        this.pacer.generated(now, r.id, slot.token);
      } else {
        slot.freeAt = 0;
        this.pacer.skipped(r.id);
      }
    }
  }

  // ---------- display ticks ----------
  onTick(now, epoch) {
    try { this.tickBody(now); } catch (e) { log('tick', e); }
    finally { this.armTicks(epoch); }
  }

  tickBody(now) {
    const video = this.video;
    if (video && !video.isConnected) { this.stop(); this.hooks.onVideoGone(); return; }
    this.notePresentStalls(now);
    if (now >= this.nextUiAt) {
      this.nextUiAt = now + UI_INTERVAL_MS;
      const rect = video.getBoundingClientRect();
      this.lastRect = rect;
      this.layoutOverlay(rect);
      this.hooks.onUiTick(now, rect);
    }
    if (!this.needsCanvas()) { this.overlay.passthrough(); return; }
    const frames = this.paintedFrames;
    if (frames && frames.pending() && this.frameWanted()) this.takeFrame(this.epoch, at => frames.take(at, this.playbackRate()));
    if (!this.cfg.fg || !this.stream || !this.pacer) return;
    const tick = this.pacer.tick(now);
    if (tick.present) {
      const f = tick.present.frame;
      if ('output' in f) {
        const slot = this.outputSlots.findIndex(output => output.token === f.output);
        if (slot >= 0) {
          this.present(this.stream.outputTexture(slot), now);
          this.outputSlots[slot].token = null;
          this.outputSlots[slot].freeAt = 0;
        } else if (this.lastShownSource >= 0) {
          this.present(this.stream.inputTexture(this.lastShownSource), now, { source: this.lastShownSource });
        } else {
          this.overlay.passthrough();
        }
      } else {
        this.present(this.stream.inputTexture(f.source), now, { source: f.source });
      }
    }
    if (tick.dropped) {
      this.stats.drops += tick.dropped;
      for (let i = 0; i < tick.dropped; i++) this.stats.dropWin.push(now);
    }
    while (this.stats.dropWin.length && this.stats.dropWin[0] < now - 2000) this.stats.dropWin.shift();
    this.stats.factor = tick.factor;
    let requests = tick.generate;
    // the next slice of a pair goes behind this tick's present; the pair's in-betweens wait for its last one
    if (this.stream.slicesLeft() > 0 && this.stream.slice() === 0) requests = requests.concat(this.pacer.pairReady(now));
    this.generate(now, requests);
    if (now - this.hudAt > HUD_INTERVAL_MS) {
      this.hudAt = now;
      // showFps is the switch for the plate itself; Debug only picks the verbose text
      if (!this.isPreparing) this.notices.setHud(this.hudText(), this.cfg.showFps);
      this.hooks.onStatus();
    }
  }

  layoutOverlay(rect) {
    const [maxWidth, maxHeight] = this.maxDims();
    const changed = this.overlay.position(this.video, rect, { needsCanvas: this.needsCanvas(), debug: this.cfg.debug, maxWidth, maxHeight });
    if (changed && this.running) this.resetPipeline('canvas geometry', false);
    this.subtitles.sync({ active: this.cfg.subtitleOverlay && this.running && this.needsCanvas() && !!this.video,
      video: this.video, canvas: this.overlay.canvas, canvasVisible: this.overlay.fitSupported && this.overlay.visible });
  }

  // ---------- settings ----------
  applySettings(changed) {
    const has = keys => keys.some(k => changed.has(k));
    if (changed.has('fg') && !this.cfg.fg) this.releaseInterpolation();
    if (has(STREAM_KEYS)) {
      this.streamKey = '';
      this.poolDims = null;
    }
    if (has(PACER_KEYS) && this.pacer && this.backend) {
      this.pacerKey = '';
      this.ensurePacer();
      this.pacer.reset(performance.now());
    }
    if (has(PRESENT_KEYS)) this.configurePresenter();
    if (changed.has('sr') || changed.has('pictureMode')) this.ensureUpscaler();
    if (has(MODE_KEYS) && this.running) {
      if (this.pacer) this.pacer.reset(performance.now());
      if (!this.needsCanvas()) {
        this.freePictureInput();
        this.overlay.passthrough();
      } else this.layoutOverlay(null);
    }
    if (!this.cfg.compare) this.compareRing = [];
    if (changed.has('debug')) this.syncRecording();
    if (changed.has('showFps') || changed.has('debug')) this.notices.hudVisible(this.running && this.cfg.showFps);
    if (changed.has('showWarnings') && !this.cfg.showWarnings) this.notices.hideWarnings();
    if (changed.has('showWatermark') && !this.cfg.showWatermark) this.notices.watermark.style.display = 'none';
    if (changed.has('maxRes') && this.running) this.layoutOverlay(null);
    if (changed.has('subtitleOverlay')) this.layoutOverlay(null);
    if (has(MODE_KEYS) || changed.has('maxRes') || changed.has('hdrPeak')) this.redrawPaused();
  }

  // A paused video delivers no frames, so a new look would not show until playback resumed.
  redrawPaused() {
    const epoch = this.epoch, presenter = this.presenter;
    return presenter?.ready?.then(() => {
      if (!this.running || epoch !== this.epoch || presenter !== this.presenter) return;
      if (!this.video?.paused || !this.video.videoWidth || !this.video.videoHeight || !this.overlay.fitSupported || !this.needsCanvas()) return;
      if (!this.cfg.fg) { this.present(this.pictureFrame(this.video), performance.now()); return; }
      if (!this.stream || !this.source || this.settling) return;
      const slot = this.stream.nextInput(this.inUse());
      if (slot < 0) return;
      this.source.write(slot, this.video);
      this.present(this.stream.inputTexture(slot), performance.now(), { source: slot });
    }).catch(e => {
      if (epoch === this.epoch && this.running && e?.name !== 'OperationError') this.fail(t('redraw_failed'), e);
    });
  }

  onFullscreenChange() {
    if (this.pacer) this.pacer.modeChange(performance.now());
    this.poolDims = null;
    this.nextUiAt = 0;
  }

  // ---------- device loss ----------
  async onDeviceLost(backend, info) {
    if (this.backend !== backend) return;
    log('device lost', info?.reason || 'unknown', info?.message || '');
    const video = this.video, wasRunning = this.running;
    this.running = false;
    backend.nudge?.hold(false);
    this.cancelLoops();
    clearTimeout(this.tuneTimer);
    this.freePictureInput();
    this.freeStream();
    try { this.presenter?.destroy(); } catch { /* gone */ }
    try { this.upscaler?.destroy(); } catch { /* gone */ }
    try { backend.free(); } catch { /* gone */ }
    this.presenter = null;
    this.upscaler = null;
    this.pacer = null;
    this.pacerKey = '';
    this.recording = false;
    this.backend = null;
    this.kernelsReady = null;
    this.interpolationReady = false;
    this.overlay.hideInstant();
    if (!wasRunning || !video?.isConnected || this.recovering) { this.hooks.onStateChange(false); return; }
    this.recovering = true;
    this.notices.showCritical(t('gpu_recovering'));
    try {
      for (let attempt = 0; attempt < 3; attempt++) {
        try {
          await this.ensureBackend();
          await this.start(video);
          if (this.running) { this.notices.advise(t('gpu_restored'), 3500); return; }
        } catch (e) {
          log('recovery attempt failed', e);
        }
      }
      this.notices.showCritical(t('gpu_recovery_failed'));
      this.hooks.onStateChange(false);
    } finally {
      this.recovering = false;
    }
  }

  // ---------- readouts ----------
  report() {
    try { return this.pacer ? this.pacer.report() : null; } catch { return null; }
  }

  rateLabel(message = t) {
    const c = this.cfg;
    if (c.factor === 'auto') return c.fpsLimit !== null ? message('auto_limit', { rate: rateNumber(c.fpsLimit) }) : message('auto');
    if (c.factor === 'hz') return message('match_display');
    if (c.factor === 'target') return message('custom_rate', { rate: rateNumber(c.targetFps) });
    return message('factor_source', { factor: c.factor });
  }

  rateState(r, message = t) {
    const label = this.rateLabel(message);
    const plan = r?.plan;
    if (!plan || plan.state === 'factor') return label;
    const hz = plan.output_hz ? message('rate_approx', { rate: rateNumber(plan.output_hz) }) : '';
    if (plan.state === 'measuring') return `${label} · ${message('measuring')}`;
    if (!plan.interpolation_allowed) return `${label} · ${planWarning(plan, message) || plan.state.replaceAll('_', ' ')}`;
    if (plan.clamp) return `${label}${hz} · ${message(`clamp_${plan.clamp}`)}`;
    return `${label}${hz}`;
  }

  // The plate the viewer can act on, or null: a rate capped by the display, the 2x floor or the scheduler is the
  // planner doing its job and stays in the status line.
  warningText(r) {
    const c = this.cfg;
    if (!c.fg || !r) return null;
    if (this.source?.path === 'canvas') return t('warning_old_firefox');
    // Energy and battery savers draw a page 30 times a second; a display that slow is rare and reads the same
    if (r.display?.measured && r.display.raw_hz > 20 && r.display.raw_hz < 35) return t('warning_browser_limit', { rate: Math.round(r.display.raw_hz) });
    const presents = Math.max(1, this.stats.fpsWin.length);
    // presents wait behind a pair, or a slice of one, on the GPU: one that takes several display ticks hitches at any rate
    // above the source's
    const heavy = r.display_floor_ms > 0 && r.pair_cost_ms / (r.pair_slices || 1) > 2.5 * r.display_floor_ms;
    const dropping = (this.stats.dropWin.length / 2) / presents > (heavy ? 0.04 : 0.12);
    const fixed = typeof c.factor === 'number';
    if ((fixed || (heavy && c.factor !== 'auto')) && dropping) return t('warning_drops');
    const plan = r.plan;
    if (c.factor === 'auto' && plan?.state === 'no_two_x_gpu') return t('warning_auto_gpu');
    if (plan?.warning && !['measuring', 'factor'].includes(plan.state)
        && !['display', 'minimum', 'runtime'].includes(plan.clamp)) return planWarning(plan);
    if (fixed && this.stats.factor > 1 && this.stats.factor < c.factor) {
      return t('warning_fixed_gpu', { actual: this.stats.factor, requested: c.factor });
    }
    return null;
  }

  hudText() {
    const r = this.report();
    const fps = this.stats.fpsWin.length;
    const v = this.video;
    const mid = r ? r.mid_cost_ms : 0;
    if (!this.cfg.debug) return t('hud_fps_rate', { fps, rate: this.rateLabel(), mid: mid.toFixed(0) });
    if (!r) return `FG ${fps}fps`;
    const srcHz = r.source_hz ? r.source_hz.toFixed(0) : '?';
    return [
      `${v.videoWidth}x${v.videoHeight}@${srcHz} → ${fps}fps ×${this.stats.factor} (${this.rateLabel(tEnglish)})`,
      `pair ${r.pair_cost_ms.toFixed(1)}${r.pair_slices > 1 ? ` /${r.pair_slices}` : ''} + mid ${mid.toFixed(1)}ms@${this.cfg.res}p · present ${r.present_cost_ms.toFixed(1)}`,
      `buf ${r.delay_ms.toFixed(0)} · rAF ${r.display.display_hz}Hz · late ${r.late_avg_ms.toFixed(1)}`,
      `drop ${this.stats.drops} (${r.pressure.toFixed(1)}) · penalty ${r.penalty}+${r.strain_penalty}`,
      `cut ${r.counters.cuts} hold ${r.counters.holds} · motion ${r.motion_avg.toFixed(0)} · queue ${r.queued}`,
      `${this.backend.class} · pool ${this.spec?.width}x${this.spec?.height}${this.spec?.video ? ' video' : ''}`,
    ].join('  ·  ');
  }

  intakeLine() {
    const now = performance.now();
    const taken = this.stats.sourceWin.filter(f => f.at >= now - 1000);
    const missed = taken.reduce((sum, f) => sum + f.skipped, 0);
    const via = this.paintedFrames ? 'painted count' : this.countGivenUp ? 'video callbacks (painted count given up)' : 'video callbacks';
    return `frames: ${via} · taken: ${taken.length}/s · missed: ${missed}/s`;
  }

  statusLines() {
    const c = this.cfg;
    const r = this.report();
    const video = this.video || this.hooks.candidateVideo();
    const frameSize = this.spec || this.pictureInput;
    const srNeeded = !frameSize || Upscaler.needed(frameSize.width, frameSize.height, this.overlay.width, this.overlay.height);
    let srState = 'off';
    if (this.wantsUpscale()) {
      if (this.backend && !this.backend.f16) srState = 'unavailable (no f16)';
      else if (!this.upscaler?.ready) srState = 'loading';
      else if (this.upscaler.slowMs) srState = `off, too slow on this GPU (${this.upscaler.slowMs.toFixed(0)} ms a frame)`;
      else srState = srNeeded ? 'on x2' : 'ready, not needed at this size';
    }
    const engine = this.backend?.class || (this.blocked
      ? `unavailable (${tEnglish('blocked_wasm')})` : 'not loaded');
    const hdr = this.firefox ? 'not in Firefox' : !this.sys.hdrOk ? 'display not HDR' : c.hdr ? (this.sys.hdrOn ? `on, peak ${c.hdrPeak}x` : 'failed, SDR') : 'off';
    const lines = [
      `GPU: ${this.sys.gpu || 'unknown GPU'}${this.sys.renderer && this.sys.renderer !== this.sys.gpu ? ` (WebGL: ${this.sys.renderer})` : ''}`
        + `${this.sys.integrated ? ' ⚠ INTEGRATED' : ''}`,
      `engine: ${engine}`,
      `FG: ${c.fg ? 'on' : 'OFF'} · upscale: ${srState}`,
      `source: ${video?.videoWidth ? `${video.videoWidth}×${video.videoHeight}` : 'unknown'}`,
      `output rate: ${this.rateState(r, tEnglish)}`,
      `HDR: ${hdr}`,
      `sharpness: ${c.sharpness === 0 ? 'off' : c.sharpness}`,
      `status: ${this.running ? 'running' : 'stopped'}`,
    ];
    if (this.running && r) {
      const pool = this.spec ? this.spec.width * this.spec.height * 4 * (this.stream?.report().inputs + this.stream?.report().outputs) / 1048576 : 0;
      lines.push(
        `out: ${this.stats.fpsWin.length}fps · factor ×${this.stats.factor}`,
        `browser callbacks: ${r.display.measured ? r.display.display_hz + 'Hz' : 'measuring'} · source: ${r.source_hz ? r.source_hz.toFixed(2) : '?'}fps`,
        this.intakeLine(),
        `pair: ${r.pair_cost_ms.toFixed(1)}ms${r.pair_slices > 1 ? ` in ${r.pair_slices} slices` : ''} · mid: ${r.mid_cost_ms.toFixed(1)}ms @ ${c.res}p · present: ${r.present_cost_ms.toFixed(1)}ms`,
        `delay: ${r.delay_ms.toFixed(0)}ms · drops: ${this.stats.drops} · queue: ${r.queued}`,
        `VRAM pool: ~${pool.toFixed(0)}MB${this.spec?.video ? ' · video mode (lookahead)' : ''}`);
    }
    return lines;
  }

  status() {
    const r = this.report();
    const frameSize = this.spec || this.pictureInput;
    return {
      running: this.running,
      gpu: this.sys.gpu, integrated: this.sys.integrated, renderer: this.sys.renderer, f16: this.sys.f16,
      engine: this.backend ? this.backend.class : null, blocked: this.blocked ? t('blocked_wasm') : null,
      fps: this.stats.fpsWin.length, factor: this.stats.factor,
      midMs: r ? +r.mid_cost_ms.toFixed(1) : 0, pairMs: r ? +r.pair_cost_ms.toFixed(1) : 0,
      drops: this.stats.drops, res: this.cfg.res, stage: this.stage || null, model: this.spec?.model || null,
      rateLabel: this.rateLabel(), rateState: this.rateState(r),
      browserCallbackHz: r?.display?.measured ? r.display.raw_hz : null,
      presentationMode: this.needsCanvas() ? 'canvas' : 'native',
      pool: frameSize ? { width: frameSize.width, height: frameSize.height, video: !!frameSize.video } : null,
      pacer: r,
    };
  }
}
