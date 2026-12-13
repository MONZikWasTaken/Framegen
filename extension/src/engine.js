// The FlyHigh engine as Framegen's backend: the wasm module and its browser adapters, one device and one model per
// page, streams and pacers built from a host-neutral stream spec. The autotune tables live in chrome.storage.local
// beside the previous engine's conv tunes (key fcTune).

// Internal network sizes per Quality setting (the model's rungs). The engine clamps them to the frame.
export const SIZES = { 288: [512, 288], 360: [640, 352], 480: [848, 480], 720: [1280, 720], 1080: [1920, 1088] };
export const INPUT_SLOTS = 12;
export const OUTPUT_SLOTS = 8;
// Scene cuts at a mean cell difference above 90 / 765: the threshold the extension has used since 1.0 (the engine's
// default 0.08 flags fast anime action as cuts).
const SCENE_CUT = 90 / 765;
const HELD_FRAMES = { mean: 2.5 / 765, max: 45 / 765 };

function fetchOk(url, as) {
  return fetch(url).then(r => {
    if (!r.ok) throw new Error(`${url} HTTP ${r.status}`);
    return r[as]();
  });
}

export const tuneStore = {
  cache: {},
  loaded: false,
  async load() {
    try {
      const st = await chrome.storage.local.get('fcTune');
      this.cache = st.fcTune || {};
    } catch { this.cache = {}; }
    this.loaded = true;
  },
  get(key) { return this.cache[key] || null; },
  async put(key, value) {
    if (!this.loaded) await this.load();
    this.cache[key] = value;
    try { await chrome.storage.local.set({ fcTune: this.cache }); } catch { /* storage unavailable */ }
  },
};

// The pair stage the engine kept on a GPU at a frame size: `iterations` of precise motion, 0 for the plain stage. A
// stream starts there instead of timing the stages above it; a day later it times them all again.
const STAGE_TTL_MS = 24 * 3600 * 1000;
export const stageStore = {
  cache: {},
  loaded: false,
  async load() {
    try {
      const st = await chrome.storage.local.get('fcStage');
      this.cache = st.fcStage || {};
    } catch { this.cache = {}; }
    this.loaded = true;
  },
  get(key) {
    const s = this.cache[key];
    return s && Date.now() - s.at < STAGE_TTL_MS ? s : null;
  },
  async put(key, value) {
    if (!this.loaded) await this.load();
    this.cache[key] = value;
    try { await chrome.storage.local.set({ fcStage: this.cache }); } catch { /* storage unavailable */ }
  },
};

// The kernels the default configurations compile (realtime at 720p and 1080p, the 720 rung), recorded with engine
// 0.20.1. Periodic repair and cadence smoothing, both off by default, add theirs on first use; what a device compiles
// beyond this list is remembered in kernelStore.
const DEFAULT_KERNELS = ['age_tiles', 'avgpool', 'binary', 'blendmix', 'chcopy', 'chcopy_odd', 'classify', 'classify_cells',
  'classify_move', 'classify_sum', 'convex', 'film', 'fine_a', 'fine_b', 'grad', 'interp', 'keep_static',
  'keep_static_age', 'keep_static_age_tex', 'keep_static_change_tex', 'keep_static_lock', 'keep_static_near', 'luma',
  'pack_maps', 'render_static', 'render_tex', 'sad', 'skreduce', 'static_mask_bits', 'tconv', 'tconv32', 'tex_down',
  'tex_down_h', 'tex_down_sep', 'tex_down_v', 'tex_in', 'tex_out', 'unary', 'warp'];
// Kernels compiled per animation frame: Chrome compiles in the process that composites the page, about 20 ms a kernel
// on a site whose shader cache is cold (the cache is per site), so a stream's worth at once froze the video for a second.
const KERNELS_PER_FRAME = 2;

export const kernelStore = {
  names: null,
  async load() {
    if (this.names) return this.names;
    let stored = [];
    try { stored = (await chrome.storage.local.get('fhKernels')).fhKernels || []; } catch { /* storage unavailable */ }
    this.names = [...new Set([...DEFAULT_KERNELS, ...stored])];
    return this.names;
  },
  async remember(compiled) {
    const names = await this.load();
    const fresh = compiled.filter(k => !names.includes(k));
    if (!fresh.length) return;
    names.push(...fresh);
    try { await chrome.storage.local.set({ fhKernels: names.filter(k => !DEFAULT_KERNELS.includes(k)) }); } catch { /* storage unavailable */ }
  },
};

const nextFrame = () => new Promise(resolve => {
  // a hidden tab gets no animation frames; the timer keeps the compilation going there
  const timer = setTimeout(resolve, 50);
  requestAnimationFrame(() => { clearTimeout(timer); resolve(); });
});

export async function loadEngine(urls) {
  const [mod, adapters] = await Promise.all([import('../engine/flyhigh_web.js'), import('../engine/adapters.js')]);
  try {
    await mod.default();
  } catch (e) {
    // a page CSP without 'wasm-unsafe-eval' governs the content script's world too: the module cannot compile here
    const blocked = new Error('WebAssembly unavailable on this page: ' + (e?.message || e));
    blocked.wasmBlocked = true;
    throw blocked;
  }
  const engine = await mod.FhEngine.create({});
  return new EngineBackend(mod, adapters, engine, urls, await adapterName());
}

// The engine reports wgpu's adapter name, which in a browser is the WebGPU implementation; the adapter's own info
// names the GPU (for the status readouts and the autotune keys).
async function adapterName() {
  try {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    const info = adapter?.info || {};
    return info.description || [info.vendor, info.architecture].filter(Boolean).join(' ');
  } catch { return ''; }
}

export class EngineBackend {
  constructor(mod, adapters, engine, urls, gpuName) {
    this.kind = 'engine';
    this.freed = false;
    this.mod = mod;
    this.adapters = adapters;
    this.engine = engine;
    this.urls = urls;
    this.model = null;
    this.modelLoading = null;
    this.device = engine.device();
    this.info = engine.info();
    this.name = gpuName || this.info.name || 'unknown GPU';
    this.class = this.info.class;
    this.f16 = this.info.class !== 'portable-f32';
    this.timestamps = !!this.info.timestamps;
    this.nudge = new adapters.ReadbackNudge(this.device);
  }

  loadModel() {
    if (this.model) return Promise.resolve(this.model);
    if (!this.modelLoading) {
      const urls = this.urls;
      this.modelLoading = Promise.all([
        fetchOk(urls.weights, 'arrayBuffer'), fetchOk(urls.manifest, 'text'), fetchOk(urls.graph, 'text'),
      ]).then(([weights, manifest, graph]) => {
        if (this.freed) throw new Error('Framegen GPU backend was replaced');
        this.model = this.engine.loadModel(graph, manifest, new Uint8Array(weights));
        return this.model;
      }).finally(() => { this.modelLoading = null; });
    }
    return this.modelLoading;
  }

  sessionOptions(spec) {
    if (this.autoStage(spec)) {
      const known = spec.stage?.iterations;
      return {
        width: spec.width,
        height: spec.height,
        internal: 'auto',
        k: 0,
        preciseMotion: known === 0 ? false : 'auto',
        ...(known >= 2 ? { preciseIterations: known } : {}),
        repair: spec.repair,
        render: spec.render,
        staticProtection: spec.guard,
        nearestSource: true,
        fastRender: true,
        linearT: true,
        tune: spec.tune || null,
      };
    }
    const [rw, rh] = SIZES[spec.res] || SIZES[480];
    const iw = Math.min(rw, spec.width), ih = Math.min(rh, spec.height);
    const fast = !spec.video && (iw < spec.width || ih < spec.height);
    return {
      width: spec.width,
      height: spec.height,
      internal: [iw, ih],
      k: 1,
      repair: spec.repair,
      render: spec.render,
      staticProtection: spec.guard,
      nearestSource: true,
      // mids rendered straight from the source textures with the t-dependent network once per pair: the same picture
      // at a fraction of the GPU time; needs an internal size below the frame, and cadence re-timing (video mode)
      // renders the exact path
      fastRender: fast,
      linearT: fast,
      tune: spec.tune || null,
    };
  }

  streamOptions(spec) {
    return {
      mode: spec.video ? 'video' : 'realtime',
      cadence: spec.video,
      sceneCut: { threshold: SCENE_CUT },
      heldFrames: spec.held ? HELD_FRAMES : null,
      inputs: INPUT_SLOTS,
      outputs: OUTPUT_SLOTS,
    };
  }

  // Balanced on a frame of 1080 lines or more: the engine times its pair stages at the warm-up and keeps the most
  // precise one the GPU has room for, precise motion on an 800-line picture down to the 480-line rung; both stay below
  // the frame, as the fast render needs. Video mode keeps the exact render of its cadence re-timing; `fixed` keeps the
  // rung for comparisons at matched settings. Firefox times every stage over the budget and ends on the rung after
  // 1.8 s more of warm-up; an integrated GPU would too.
  autoStage(spec) {
    return !spec.fixed && !spec.integrated && !this.adapters.FIREFOX && spec.res === 480 && !spec.video
      && spec.width > 1280 && spec.height >= 864;
  }

  stageKey(spec) {
    return `stage|${this.name}|${spec.width}x${spec.height}`;
  }

  tuneKey(spec) {
    const s = this.sessionOptions(spec);
    const internal = Array.isArray(s.internal) ? `${s.internal[0]}x${s.internal[1]}` : s.internal;
    return `fh|${this.name}|${internal}|${s.width}x${s.height}`;
  }

  openStream(spec) {
    return this.engine.stream(this.model, this.sessionOptions(spec), this.streamOptions(spec));
  }

  // setOptions replaces all options, so every update must carry these too
  pacerDefaults() {
    return this.adapters.pacerDefaults();
  }

  createPacer(options) {
    return new this.mod.FhPacer(options);
  }

  async autotune(spec) {
    const table = await this.engine.autotune(this.model, { ...this.sessionOptions(spec), tune: null });
    return table || null;
  }

  warmUp(stream) {
    return this.adapters.warmUp(this.device, stream);
  }

  report() {
    return this.engine.report();
  }

  // Compiles the remembered kernels before the stream opens. The browser first compiles all of them at once with
  // createComputePipelineAsync (in parallel, off the thread that composites the page: a cold site takes about 0.5 s
  // instead of about 2 s one by one); the engine's own creation, a few per frame, then finds them in the browser's
  // cache. Firefox compiles them one by one and keeps no such cache: there they cost 2 s of a 7.5 s start.
  async precompile(onProgress = () => {}) {
    const names = await kernelStore.load();
    if (this.engine.kernelSource && !this.adapters.FIREFOX) {
      await Promise.all(names.map(name => {
        const k = this.engine.kernelSource(name);
        if (!k) return null;
        const module = this.device.createShaderModule({ label: name, code: k.code });
        return this.device.createComputePipelineAsync({ label: name, layout: 'auto', compute: { module, entryPoint: k.entry } })
          .catch(() => null);
      }));
    }
    for (let i = 0; i < names.length; i += KERNELS_PER_FRAME) {
      if (this.freed) return;
      onProgress(i, names.length);
      if (this.engine.precompile(names.slice(i, i + KERNELS_PER_FRAME))) {
        await this.device.queue.onSubmittedWorkDone();
        await nextFrame();
      }
    }
  }

  rememberKernels() {
    try { return kernelStore.remember(this.engine.compiledKernels()); } catch { return Promise.resolve(); }
  }

  free() {
    this.freed = true;
    try { this.model?.free(); } catch { /* already freed */ }
    this.model = null;
    try { this.engine.free(); } catch { /* already freed */ }
  }
}
