# Framegen 1.x runtime - technical notes

Framegen 2.0 and later run on the FlyHigh engine ([architecture.md](architecture.md)). These notes cover the runtime
of Framegen 1.x, which stays in this repository and on npm as [`framegen`](https://www.npmjs.com/package/framegen)
(`packages/rt`). The extension keeps only its 2x upscaler, TinySR (`extension/rt`).

- The model: a slimmed RIFE-family network (IFNet_m) with an arbitrary timestep; 2.9 MB of weights.
- The inference runtime: hand-written WGSL compute kernels on plain WebGPU (`web/rt/rt.js`), without onnxruntime-web,
  TensorFlow.js or a WASM BLAS. `web/rt_test.html` checks it against the ONNX reference. The same kernels run natively
  on `wgpu` (`crates/rife-wgpu`).
- The pipeline (`web/player.html` and its worker) stays on the GPU: video frame, texture, dedup and cut detection,
  interpolation, the optional 2x upscale, canvas. The CPU reads only an 8-byte dedup statistic per frame.

## Models

The t-factored model splits the network into a timestep-free trunk, run once per frame pair, and a small FiLM(t) head,
run per interpolated frame, so a mid at 6x costs a fraction of a full pass.

All models take an arbitrary timestep (t = k/n for 2x to 6x). TinySR is a 26 KB residual 2x upscaler applied to the
presented frames.

## Repo layout

```
extension/               the browser extension, on the FlyHigh engine (docs/architecture.md)
web/rt/rt.js             the 1.x WGSL inference runtime
web/rt/sr.js             TinySR 2x upscaler kernels
web/player.html          standalone real-time player demo (+ worker)
web/rt_test.html         parity harness vs the ONNX reference (+ built-in bench)
crates/rife-core         backend-neutral frame type and interpolation trait
crates/rife-wgpu         the same kernels on native wgpu (Rust)
crates/framegen-native   native TensorRT path + candle correctness oracle
packages/rt              the runtime as an npm library (npm "framegen", MIT)
tools/                   export, benchmarks, packaging, tests
docs/                    technical notes
```

## Limits

- DRM sites (Netflix, Crunchyroll, anything on EME) hand every extension black frames; Framegen says so and leaves the
  video alone. YouTube and plain
  `<video>`/MSE sites are fine.
- Interpolation cannot recover what a very low frame rate leaves out: at 5 fps there is too little information between
  frames, and fast motion shows artifacts.
