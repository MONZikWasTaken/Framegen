// The FlyHigh engine as Framegen's backend: the wasm module and its browser adapters, one device per page and the
// models it needs, streams and pacers built from a host-neutral stream spec. The autotune tables live in
// chrome.storage.local (key fcTune).

// Internal network sizes per Quality setting (the model's rungs). The engine clamps them to the frame.
export const SIZES = { 288: [512, 288], 360: [640, 352], 480: [848, 480], 720: [1280, 720], 1080: [1920, 1088] };
export const INPUT_SLOTS = 12;
// FlyHighFG2 is the model; FlyHighFG2s, whose pair stage costs less, runs where FlyHighFG2 does not fit: on an
// integrated GPU, and where the auto stages would take FlyHighFG2 below the network FlyHighFG2s holds, which the
// engine's ladder of the two decides in one warm-up (the engine's models/README.md).
export const MODEL = 'fg2', LIGHT_MODEL = 'fg2s';
// the engine's precise-motion picture; a stage above it ran on the frame's own size
const PRECISE_LINES = 800;
export const OUTPUT_SLOTS = 8;
// Scene cuts at a mean cell difference above 90 / 765: the engine's default 0.06 flags fast anime action as cuts.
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

// The pair stage the auto stages kept on a GPU at a frame size: its `model`, `iterations` of precise motion, 0 for the
// plain stage, and the `lines` of its network. A stream starts there instead of timing the stages above it; a day later
// it times them all again.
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

// The kernels the default configurations compile (realtime at 720p and 1080p, the 720 rung), recorded with FlyHighFG2
// and FlyHighFG2s. Periodic repair and cadence smoothing, both off by default, add theirs on first use; what a device
// compiles beyond this list is remembered in kernelStore.
const DEFAULT_KERNELS = ['age_tiles', 'anchor_edges', 'anchor_motion', 'anchor_raise', 'anchor_spread', 'avgpool',
  'binary', 'blendmix', 'chcopy', 'chcopy_odd', 'classify', 'classify_cells', 'classify_move', 'classify_sum',
  'contrail_feats', 'contrail_gate', 'contrail_k', 'contrail_save', 'contrail_tau', 'convex', 'film', 'fine_a',
  'fine_b', 'gmatch', 'grad', 'interp', 'keep_static', 'keep_static_age', 'keep_static_age_tex',
  'keep_static_change_tex', 'keep_static_lock', 'keep_static_near', 'luma', 'pack_maps', 'pack_maps_pick',
  'photo_stats', 'pick_cols', 'pick_rows', 'pin_stats', 'render_static', 'render_tex', 'sad', 'skreduce',
  'static_mask_bits', 'tconv', 'tconv32', 'tex_down', 'tex_down_h', 'tex_down_sep', 'tex_down_v', 'tex_in',
  'tex_out', 'unary', 'warp'];
// Kernels compiled per animation frame: Chrome compiles in the process that composites the page, and on a cold shader
// cache (one per site) a stream's worth at once freezes the video.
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

// Discrete Intel Arc: Chrome names the architecture (gen-12hp, xe-2hpg), WebGL the card ("Arc(TM) A770"); the Arc
// graphics inside a CPU carry no A or B model number. AMD's graphics inside a CPU are "Radeon(TM) Graphics" or a
// number with M or S ("Radeon(TM) 890M Graphics", "Radeon 8060S"); its cards are "Radeon RX", "Radeon Pro" or a series.
export const isIntegrated = name => /intel|iris|uhd|graphics 6|vega|radeon(\(tm\))? (\d{3,4}[ms]\b|graphics)|apu/i.test(name)
  && !/nvidia|geforce|rtx|gtx|radeon rx|gen-12hp|xe-?2?-?hpg|arc(\(tm\))? [ab]\d/i.test(name);

// Whether the GPU named by the WebGPU adapter info is integrated. Without a name (Firefox) WebGL's renderer decides.
// Chrome names an AMD GPU by vendor and architecture only ("amd rdna-3"), alike for an APU and a Radeon RX card, so
// WebGL's renderer, which names the product, decides there too; with two GPUs it may name the other one, so only an
// AMD renderer counts.
export function integratedGpu(name, renderer = webglRenderer) {
  if (!name) return isIntegrated(renderer());
  if (isIntegrated(name)) return true;
  if (!/^amd\b/i.test(name) || /radeon/i.test(name)) return false;
  const gl = renderer();
  return /\bamd\b|radeon/i.test(gl) && isIntegrated(gl);
}

// AMD's graphics inside a CPU differ too widely in speed for the name to pick a model: the auto stages time them as
// they time a card, and the name decides only where those stages do not run.
export const timedIntegrated = name => /\bamd\b|radeon/i.test(name);

// Firefox leaves the WebGPU adapter info empty; its WebGL renderer string names the vendor and a rounded model
// ("..., or similar"), enough to tell an Intel GPU. With two GPUs WebGL may name the other one.
export function webglRenderer() {
  try {
    const gl = document.createElement('canvas').getContext('webgl', { powerPreference: 'high-performance' });
    if (!gl) return '';
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const name = String(gl.getParameter(ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER) || '');
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return name;
  } catch { return ''; }
}

// "ANGLE (NVIDIA, NVIDIA GeForce RTX 3070 (0x2484) Direct3D11 vs_5_0 ps_5_0, D3D11)" -> the card's name. Firefox rounds
// the model ("GeForce GTX 980 ..., or similar" on an RTX card), and a wrong card reads worse than the vendor alone.
export function rendererName(renderer) {
  if (/or similar/i.test(renderer)) {
    const vendor = [['NVIDIA', /nvidia|geforce/i], ['AMD', /amd|radeon/i], ['Intel', /intel/i], ['Apple', /apple/i]].find(([, is]) => is.test(renderer));
    return vendor ? `${vendor[0]} GPU` : '';
  }
  const inside = /^ANGLE \([^,]*, (.*)$/.exec(renderer)?.[1] ?? renderer;
  return inside.replace(/ (?:\(0x[0-9a-f]+\) ?)?(?:Direct3D|OpenGL|Vulkan|Metal|vs_\d).*$/i, '').trim();
}

export class EngineBackend {
  constructor(mod, adapters, engine, urls, gpuName) {
    this.kind = 'engine';
    this.freed = false;
    this.mod = mod;
    this.adapters = adapters;
    this.engine = engine;
    this.urls = urls;
    this.models = {};
    this.modelLoading = {};
    this.device = engine.device();
    this.info = engine.info();
    this.hidden = !gpuName;
    this.name = gpuName || rendererName(webglRenderer()) || this.info.name || 'unknown GPU';
    this.class = this.info.class;
    this.f16 = this.info.class !== 'portable-f32';
    this.timestamps = !!this.info.timestamps;
    this.nudge = new adapters.ReadbackNudge(this.device);
  }

  get model() {
    return this.models[MODEL] || this.models[LIGHT_MODEL] || null;
  }

  loadModel(id = MODEL) {
    if (this.models[id]) return Promise.resolve(this.models[id]);
    if (!this.modelLoading[id]) {
      const urls = this.urls[id];
      this.modelLoading[id] = Promise.all([
        fetchOk(urls.weights, 'arrayBuffer'), fetchOk(urls.manifest, 'text'), fetchOk(urls.graph, 'text'),
      ]).then(([weights, manifest, graph]) => {
        if (this.freed) throw new Error('Framegen GPU backend was replaced');
        this.models[id] = this.engine.loadModel(graph, manifest, new Uint8Array(weights));
        return this.models[id];
      }).finally(() => { delete this.modelLoading[id]; });
    }
    return this.modelLoading[id];
  }

  // The models a stream of `spec` runs, in order of preference: the auto stages walk FlyHighFG2's and FlyHighFG2s's
  // stages together, or FlyHighFG2s's alone where they kept it here (`spec.stage`); any other stream runs the model
  // they kept at this size, an integrated GPU FlyHighFG2s.
  modelsFor(spec) {
    const auto = this.autoStage(spec);
    const kept = (spec.integrated && !auto) || spec.stage?.model === LIGHT_MODEL ? LIGHT_MODEL : MODEL;
    const wanted = kept === MODEL && auto ? [MODEL, LIGHT_MODEL] : [kept];
    const loaded = wanted.filter(id => this.models[id]);
    return loaded.length ? loaded : [this.models[MODEL] ? MODEL : LIGHT_MODEL];
  }

  sessionOptions(spec) {
    if (this.autoStage(spec)) {
      const known = spec.stage?.iterations;
      // precise motion on the frame's own size leads the stage list only when no refinements are given
      const full = spec.stage?.lines > PRECISE_LINES;
      return {
        width: spec.width,
        height: spec.height,
        internal: 'auto',
        k: 0,
        // FlyHighFG2s has no lifted level: the auto stages step down from the 480-line rung
        preciseMotion: known === 0 || spec.model === LIGHT_MODEL ? false : 'auto',
        ...(known >= 2 && !full ? { preciseIterations: known } : {}),
        ...(spec.budgetMs ? { preciseBudgetMs: spec.budgetMs } : {}),
        repair: spec.repair,
        render: spec.render,
        staticProtection: spec.guard,
        // the stage search counts their time against its budget: a GPU without it to spare keeps a smaller stage
        crosswind: true,
        vernier: true,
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
      // mids straight from the source textures, the t-dependent network once per pair; needs an internal size below
      // the frame, and cadence re-timing (video mode) needs the exact render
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

  // The auto stages (docs/architecture.md). Video mode keeps the exact render its cadence re-timing needs, `fixed`
  // the rung for matched comparisons; Firefox and integrated GPUs would find every stage over the budget, AMD's
  // (`spec.timed`) aside.
  autoStage(spec) {
    return !spec.fixed && (!spec.integrated || spec.timed) && !this.adapters.FIREFOX && spec.res === 480 && !spec.video
      && Math.max(spec.width, spec.height) > 960;
  }

  stageKey(spec) {
    return `ladder2|${this.name}|${spec.width}x${spec.height}`;
  }

  tuneKey(spec) {
    const s = this.sessionOptions(spec);
    const internal = Array.isArray(s.internal) ? `${s.internal[0]}x${s.internal[1]}` : s.internal;
    return `${spec.model === LIGHT_MODEL ? 'fh2s' : 'fh2'}|${this.name}|${internal}|${s.width}x${s.height}`;
  }

  modelOf(spec, id = spec.model || MODEL) {
    const model = this.models[id];
    if (!model) throw new Error(`model ${id} is not loaded`);
    return model;
  }

  // A ladder builds a later model only when its auto stages reach one of that model's stages.
  openStream(spec) {
    const models = (spec.models || [spec.model || MODEL]).map(id => this.modelOf(spec, id));
    const session = this.sessionOptions(spec), stream = this.streamOptions(spec);
    if (models.length === 1) return this.engine.stream(models[0], session, stream);
    const ladder = new this.mod.FhLadder();
    try {
      for (const model of models) ladder.push(model);
      return this.engine.streamLadder(ladder, session, stream);
    } finally { ladder.free(); }
  }

  // setOptions replaces all options, so every update must carry these too
  pacerDefaults(slowPresent) {
    return this.adapters.pacerDefaults(slowPresent);
  }

  createPacer(options) {
    return new this.mod.FhPacer(options);
  }

  async autotune(spec) {
    const table = await this.engine.autotune(this.modelOf(spec), { ...this.sessionOptions(spec), tune: null });
    return table || null;
  }

  warmUp(stream) {
    return this.adapters.warmUp(this.device, stream);
  }

  report() {
    return this.engine.report();
  }

  // Compiles the remembered kernels before the stream opens. Chromium first compiles them all with
  // createComputePipelineAsync, in parallel and off the thread that composites the page; the engine's own creation, a
  // few per frame, then finds them in the browser's cache. Firefox compiles one by one and keeps no such cache.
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
    for (const model of Object.values(this.models)) {
      try { model.free(); } catch { /* already freed */ }
    }
    this.models = {};
    try { this.engine.free(); } catch { /* already freed */ }
  }
}
