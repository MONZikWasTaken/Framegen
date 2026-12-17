// The overlay canvas's present path: a frame texture (a source slot, an output slot or an upscaled frame) onto the
// canvas, SDR or HDR (inverse tone mapping on an fp16 canvas in extended tone-mapping mode: highlights expand past SDR
// white, the idea of RTX Video HDR; the browser only ever hands us tonemapped SDR), with the optional sharpening and the
// compare split (the delayed source frame on the left of the divider, drawn as the video has it: no sharpening, no
// picture mode, no HDR expansion, so the divider compares everything that is on with the original).
import { pictureMode, pictureGradeWGSL } from './picture-modes.js';

const BLIT_VS = `
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex fn vs(@builtin(vertex_index) i: u32) -> VOut {
  var p = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
  var o: VOut;
  o.pos = vec4(p[i], 0.0, 1.0);
  o.uv = vec2(p[i].x * 0.5 + 0.5, 0.5 - p[i].y * 0.5);
  return o;
}`;

function fragment(sharpness, hdr, mode, peak = 2) {
  sharpness = Math.max(sharpness, pictureMode(mode).detail);
  const sampleColor = sharpness ? `
fn sampleColor(uv: vec2<f32>) -> vec3<f32> {
  let c = textureSampleLevel(tex, samp, uv, 0.0).rgb;
  let px = 1.0 / vec2<f32>(textureDimensions(tex));
  let blur = (textureSampleLevel(tex, samp, uv + vec2<f32>(px.x, 0.0), 0.0).rgb
    + textureSampleLevel(tex, samp, uv - vec2<f32>(px.x, 0.0), 0.0).rgb
    + textureSampleLevel(tex, samp, uv + vec2<f32>(0.0, px.y), 0.0).rgb
    + textureSampleLevel(tex, samp, uv - vec2<f32>(0.0, px.y), 0.0).rgb) * 0.25;
  return clamp(c + (c - blur) * ${sharpness.toFixed(1)}, vec3<f32>(0.0), vec3<f32>(1.0));
}` : `
fn sampleColor(uv: vec2<f32>) -> vec3<f32> {
  return textureSampleLevel(tex, samp, uv, 0.0).rgb;
}`;
  return sampleColor + pictureGradeWGSL(mode) + (hdr ? `
@fragment fn fs(v: VOut) -> @location(0) vec4<f32> {
  let c = grade(sampleColor(v.uv));
  let lin = pow(max(c, vec3(0.0)), vec3(2.2));
  // driven by luminance, not the brightest channel: a saturated fill (a yellow logo, a red shirt) has a channel at
  // white and would glow like a highlight. One gain for all channels keeps the hue, and no channel passes the peak,
  // which is set to what the display can show: past it the display clips each channel on its own, hue goes to
  // white and gradation flat
  let y = dot(lin, vec3(0.2126, 0.7152, 0.0722));
  let t = smoothstep(0.35, 1.0, y);
  let gain = 1.0 + ${(peak - 1).toFixed(3)} * t * t;
  return vec4(pow(lin * gain, vec3(1.0 / 2.2)), 1.0);
}` : `
@fragment fn fs(v: VOut) -> @location(0) vec4<f32> {
  return vec4<f32>(grade(sampleColor(v.uv)), 1.0);
}`);
}

export class Presenter {
  constructor(device, canvas, log) {
    this.device = device;
    this.log = log;
    // Firefox shows a canvas straight from the GPU in this format only. Any other one is read back through the CPU, which
    // stopped the page for 50 to 100 ms several times a second.
    this.sdrFormat = navigator.gpu.getPreferredCanvasFormat();
    this.ctx = canvas.getContext('webgpu');
    this.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    this.pipe = null;
    this.sourcePipe = null;
    this.hdr = false;
    this.bindGroups = new Map();
    this.sourceBindGroups = new Map();
    this.presents = 0;
  }

  // Returns whether HDR output is on after this configuration.
  configure({ hdr, hdrPeak = 2, sharpness, pictureMode: mode = 'original' }) {
    let hdrOn = !!hdr;
    try {
      this.ctx.configure({ device: this.device, format: hdrOn ? 'rgba16float' : this.sdrFormat, alphaMode: 'opaque',
        ...(hdrOn ? { colorSpace: 'srgb', toneMapping: { mode: 'extended' } } : {}) });
    } catch (e) {
      this.log('hdr configure failed, falling back to SDR', e);
      hdrOn = false;
      this.ctx.configure({ device: this.device, format: this.sdrFormat, alphaMode: 'opaque' });
    }
    // compiled off the thread that composites the page: a synchronous pipeline on a site whose shader cache is cold
    // held the video for about 0.2 s at the first present
    const pipeline = (fs) => {
      const module = this.device.createShaderModule({ code: BLIT_VS + fs });
      return this.device.createRenderPipelineAsync({ layout: 'auto',
        vertex: { module, entryPoint: 'vs' },
        fragment: { module, entryPoint: 'fs', targets: [{ format: hdrOn ? 'rgba16float' : this.sdrFormat }] } });
    };
    this.pipe = null;
    this.sourcePipe = null;
    this.invalidate();
    const gen = (this.gen || 0) + 1;
    this.gen = gen;
    this.ready = Promise.all([pipeline(fragment(sharpness, hdrOn, mode, hdrPeak)), pipeline(fragment(0, false, 'original'))])
      .then(([pipe, sourcePipe]) => {
        if (this.gen !== gen) return;
        this.pipe = pipe;
        this.sourcePipe = sourcePipe;
        this.invalidate();
      })
      .catch(e => this.log('present pipeline', e));
    this.hdr = hdrOn;
    return hdrOn;
  }

  // Draws `levels` (multiples of SDR white, encoded as the HDR present encodes them) side by side on `canvas`, so the
  // viewer can see the last level the display still tells apart from the one before. Returns false on an SDR canvas.
  async drawLevels(canvas, levels) {
    const ctx = canvas.getContext('webgpu');
    try {
      ctx.configure({ device: this.device, format: 'rgba16float', alphaMode: 'opaque', colorSpace: 'srgb',
        toneMapping: { mode: 'extended' } });
    } catch {
      return false;
    }
    const values = levels.map(l => Math.pow(l, 1 / 2.2).toFixed(4)).join(', ');
    const module = this.device.createShaderModule({ code: `
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
  var p = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
  return vec4(p[i], 0.0, 1.0);
}
@fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  var v = array<f32, ${levels.length}>(${values});
  let i = min(u32(pos.x / ${(canvas.width / levels.length).toFixed(3)}), ${levels.length - 1}u);
  return vec4(vec3(v[i]), 1.0);
}` });
    const pipe = await this.device.createRenderPipelineAsync({ layout: 'auto', vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format: 'rgba16float' }] } });
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginRenderPass({ colorAttachments: [{ view: ctx.getCurrentTexture().createView(),
      loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
    pass.setPipeline(pipe);
    pass.draw(3);
    pass.end();
    this.device.queue.submit([enc.finish()]);
    return true;
  }

  // Bind groups belong to the pipeline whose layout made them, so each pipeline keeps its own cache.
  bindGroup(pipe, cache, texture) {
    let bg = cache.get(texture);
    if (!bg) {
      if (cache.size > 48) cache.clear();
      bg = this.device.createBindGroup({ layout: pipe.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: texture.createView() }, { binding: 1, resource: this.sampler }] });
      cache.set(texture, bg);
    }
    return bg;
  }

  // Returns whether anything was drawn (nothing until the pipeline exists).
  present(texture, { compare = null, splitX = 0.5, width = 0, height = 0 } = {}) {
    if (!this.pipe) return false;
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginRenderPass({ colorAttachments: [{
      view: this.ctx.getCurrentTexture().createView(),
      loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
    pass.setPipeline(this.pipe);
    pass.setBindGroup(0, this.bindGroup(this.pipe, this.bindGroups, texture));
    pass.draw(3);
    if (compare && width && height) {
      pass.setScissorRect(0, 0, Math.max(1, Math.round(splitX * width)), height);
      pass.setPipeline(this.sourcePipe);
      pass.setBindGroup(0, this.bindGroup(this.sourcePipe, this.sourceBindGroups, compare));
      pass.draw(3);
    }
    pass.end();
    this.device.queue.submit([enc.finish()]);
    this.presents++;
    return true;
  }

  // The slot textures changed (a new stream): the cached bind groups point at destroyed textures.
  invalidate() {
    this.bindGroups.clear();
    this.sourceBindGroups.clear();
  }

  destroy() {
    this.invalidate();
    try { this.ctx.unconfigure(); } catch { /* never configured */ }
  }
}
