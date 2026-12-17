// Host adapters for the browser (ARCHITECTURE.md): what every WebGPU host needs around the engine's
// classes and nothing the engine itself should know about: how a <video> gets into a slot in each browser, how a slot
// gets onto a canvas, requestAnimationFrame as the Pacer's ticks, the readbacks Firefox sits on, the GPU cost samples
// the Pacer learns from. A plain ES module, no build step; it is shipped next to flyhigh_web.js.

export const FIREFOX = typeof navigator !== 'undefined' && /firefox/i.test(navigator.userAgent);

/** Pacer options for a Firefox that reads the canvas back through the CPU (`slowPresent`: software compositing, or its
 * direct path switched off): there it stalls 40 to 90 ms when two presents come closer than 7 ms. */
export function pacerDefaults(slowPresent = false) {
  return FIREFOX && slowPresent ? { min_present_interval_ms: 7 } : {};
}

/** Firefox resolves mapAsync only on its GPU polls (70 to 100 ms) unless work is submitted; empty submits while a
 * readback is pending bring it to 5 ms. Wrap every promise of a readback: classify, stats, cost, readRgba.
 * Canvas presents wait on the same polls: once one frame is late the next present waits up to 100 ms, the page's
 * frames stop with it, and playback settles at 10 fps. `hold(true)` keeps the submits going while frames are made. */
export class ReadbackNudge {
  constructor(device, enabled = FIREFOX) {
    this.device = device; this.enabled = enabled; this.pending = 0; this.held = false; this.running = false;
  }
  wrap(promise) {
    if (!this.enabled) return promise;
    this.pending++;
    this.kick();
    return promise.finally(() => { this.pending--; });
  }
  hold(on) {
    this.held = !!on;
    if (this.enabled && this.held) this.kick();
  }
  kick() {
    if (this.running) return;
    this.running = true;
    const tick = () => {
      if (this.pending <= 0 && !this.held) { this.running = false; return; }
      try { this.device.queue.submit([]); } catch { /* the device is gone */ }
      setTimeout(tick, 1);
    };
    setTimeout(tick, 0);
  }
}

/** Compiles every kernel a session or a stream runs and waits for the GPU, before the first real frame: Firefox
 * compiles pipelines serially in its GPU process, 0.1 to 2 s each, and they would land on the first frames. */
export async function warmUp(device, sessionOrStream) {
  sessionOrStream.warmUp();
  await device.queue.onSubmittedWorkDone();
  if (typeof sessionOrStream.settlePrecise === 'function') {
    await sessionOrStream.settlePrecise();
    await device.queue.onSubmittedWorkDone();
  }
}

const BLIT = `
struct VOut { @builtin(position) p: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex fn vs(@builtin(vertex_index) i: u32) -> VOut {
  var pos = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
  let p = pos[i]; var o: VOut; o.p = vec4<f32>(p, 0.0, 1.0); o.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5); return o;
}
@group(0) @binding(0) var t: texture_2d<f32>;
@group(0) @binding(1) var s: sampler;
@fragment fn fs(i: VOut) -> @location(0) vec4<f32> { return vec4<f32>(textureSampleLevel(t, s, i.uv, 0.0).rgb, 1.0); }`;
const BLIT_EXTERNAL = BLIT
  .replace('var t: texture_2d<f32>;', 'var t: texture_external;')
  .replace('textureSampleLevel(t, s, i.uv, 0.0)', 'textureSampleBaseClampToEdge(t, s, i.uv)');

function pipeline(device, code, format) {
  const module = device.createShaderModule({ code });
  return device.createRenderPipeline({
    layout: 'auto',
    vertex: { module, entryPoint: 'vs' },
    fragment: { module, entryPoint: 'fs', targets: [{ format }] },
    primitive: { topology: 'triangle-list' },
  });
}
function draw(device, pipe, bindGroup, view) {
  const enc = device.createCommandEncoder();
  const pass = enc.beginRenderPass({ colorAttachments: [{ view, loadOp: 'clear', clearValue: { r: 0, g: 0, b: 0, a: 1 }, storeOp: 'store' }] });
  pass.setPipeline(pipe); pass.setBindGroup(0, bindGroup); pass.draw(3); pass.end();
  device.queue.submit([enc.finish()]);
}

/** Renders the current <video> frame into a persistent RGBA slot, scaling to fit the slot. Prefer sampling an
 * external texture: direct video copies can misalign chroma on Chromium's hardware-decoded frames.
 * Browsers without external textures use a 2D canvas. */
export class VideoSource {
  constructor(device, stream) {
    this.device = device; this.stream = stream; this.pipe = null; this.sampler = null; this.views = new Map();
    this.external = typeof device.importExternalTexture === 'function'; this.canvas = null; this.ctx = null;
    this.path = this.external ? 'external' : 'canvas';
  }
  write(slot, video) {
    const tex = this.stream.inputTexture(slot);
    if (!this.external) {
      if (!this.canvas || this.canvas.width !== tex.width || this.canvas.height !== tex.height) {
        this.canvas = new OffscreenCanvas(tex.width, tex.height);
        this.ctx = this.canvas.getContext('2d', { alpha: false });
      }
      this.ctx.drawImage(video, 0, 0, tex.width, tex.height);
      try {
        this.device.queue.copyExternalImageToTexture({ source: this.canvas }, { texture: tex }, [tex.width, tex.height]);
      } catch (e) {
        // A CORS retry must start with an origin-clean canvas.
        this.canvas = null; this.ctx = null;
        throw e;
      }
      return;
    }
    const d = this.device;
    if (!this.pipe) {
      this.sampler = d.createSampler({ magFilter: 'linear', minFilter: 'linear' });
      this.pipe = pipeline(d, BLIT_EXTERNAL, 'rgba8unorm');
    }
    const ext = d.importExternalTexture({ source: video });
    const bg = d.createBindGroup({ layout: this.pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: ext }, { binding: 1, resource: this.sampler }] });
    let view = this.views.get(slot);
    if (!view || view.texture !== tex) { view = tex.createView(); view.texture = tex; this.views.set(slot, view); }
    draw(d, this.pipe, bg, view);
  }
}

/** Presents the frame a tick names, a source slot or an output slot of the stream, onto a canvas. */
export class CanvasPresenter {
  constructor(device, canvas, stream) {
    this.device = device; this.stream = stream;
    this.ctx = canvas.getContext('webgpu');
    const format = navigator.gpu.getPreferredCanvasFormat();
    this.ctx.configure({ device, format, alphaMode: 'opaque' });
    this.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    this.pipe = pipeline(device, BLIT, format);
    this.bindGroups = new Map();
  }
  /** `frame` is `tick.present.frame`: `{ source: slot }` or `{ output: slot }`. */
  present(frame) {
    const source = 'source' in frame;
    const slot = source ? frame.source : frame.output;
    const key = (source ? 'i' : 'o') + slot;
    let bg = this.bindGroups.get(key);
    if (!bg) {
      const tex = source ? this.stream.inputTexture(slot) : this.stream.outputTexture(slot);
      bg = this.device.createBindGroup({ layout: this.pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: tex.createView() }, { binding: 1, resource: this.sampler }] });
      this.bindGroups.set(key, bg);
    }
    draw(this.device, this.pipe, bg, this.ctx.getCurrentTexture().createView());
  }
}

/** requestAnimationFrame as the Pacer's display ticks. A tick later than `stallMs` after the previous one is reported
 * as a host stall (a long task, a hidden tab), so the Pacer does not charge the drops to the GPU. `onTick(now, tick)`
 * presents and generates. */
export class TickSource {
  constructor(pacer, onTick, stallMs = 50) {
    this.pacer = pacer; this.onTick = onTick; this.stallMs = stallMs; this.running = false; this.last = 0;
  }
  start() {
    this.running = true; this.last = 0;
    const loop = (now) => {
      if (!this.running) return;
      requestAnimationFrame(loop);
      if (this.last && now - this.last > this.stallMs) this.pacer.hostStall(now, now - this.last);
      this.last = now;
      this.onTick(now, this.pacer.tick(now));
    };
    requestAnimationFrame(loop);
  }
  stop() { this.running = false; }
}

/** GPU cost samples for the Pacer from the frames' own work: a timed push and a timed generate every `every` calls,
 * plus every probe the Pacer asks for. Replaces `stream.push` and `stream.generate` in the host's loop; call `push`
 * after `pacer.sourceFrame` for the same frame: a pair the Pacer will not generate from is pushed idle, except the one
 * the pair sample is due on (`pacer` may be any object with `costSample` and, for that, `wantsPair`). A sample that
 * did not land is taken again on the next call: a request that wrote nothing has no cost (in video mode the requests
 * of an interval start with the re-timing of a real frame, and a fixed stride over 2 or 5 requests an interval only
 * ever met those), and the Pacer refuses samples inside a settle window. Without a sample Auto stays on the seeds. */
export class CostSampler {
  constructor(pacer, nudge, every = 30) {
    this.pacer = pacer; this.nudge = nudge; this.every = every; this.pushes = 0; this.mids = 0;
    this.due = { pair: false, mid: false };
    this.missed = { pair: 0, mid: 0 };
  }
  push(stream, slot, pts) {
    const stride = this.pushes++ % this.every === 0;
    if (stride) this.missed.pair = 0;
    // The pair sample keeps its stride through the pairs nothing is generated from: the Pacer decides with it whether
    // the GPU has time for a pair, and an estimate that went up would otherwise never come down. A sample that did
    // not land waits for a pair that is wanted or for the next stride. A host may hand in its own sink for the
    // samples instead of the Pacer: without `wantsPair` every pair is run
    const wanted = !this.pacer.wantsPair || this.pacer.wantsPair();
    const sampled = stride || (this.due.pair && wanted);
    if (!sampled && !wanted) return stream.pushIdle(slot, pts);
    if (sampled) {
      const p = stream.pushTimed(slot, pts);
      this.take('pair', p.cost);
      return p;
    }
    return stream.push(slot, pts);
  }
  /** Returns whether a frame was written (what `pacer.generated` / `pacer.skipped` want to know). */
  generate(stream, request, out) {
    const stride = this.mids++ % this.every === 0;
    if (stride) this.missed.mid = 0;
    if (request.probe || stride || this.due.mid) {
      const g = stream.generateTimed(request.t, out);
      this.take('mid', g.written ? g.cost : null);
      return g.written;
    }
    return stream.generate(request.t, out);
  }
  take(stage, cost) {
    // a device without timestamp queries never has a cost: eight misses, then the stride again
    const miss = () => { this.due[stage] = ++this.missed[stage] < 8; };
    if (!cost) { miss(); return; }
    this.due[stage] = false;
    this.nudge.wrap(cost)
      .then((ms) => { if (ms !== null && this.pacer.costSample(performance.now(), stage, ms)) this.missed[stage] = 0; else miss(); })
      .catch(miss);
  }
}
