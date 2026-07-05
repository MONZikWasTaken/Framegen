# Framegen - technical notes

Everything in the hot path is ours:

- **The model** - a slimmed RIFE-family network (IFNet_m, arbitrary timestep)
  trained by us; 2.9 MB of weights (v7 small, the default).
- **The inference runtime** - hand-written WGSL compute kernels on raw WebGPU
  (`web/rt/rt.js`), matching the PyTorch/ONNX reference to within one uint8
  LSB (mean |err| < 0.01, max 1). No onnxruntime-web,
  no TensorFlow.js, no WASM BLAS. The same kernels run natively via `wgpu`
  (`crates/rife-wgpu`).
- **The pipeline** - fully GPU-resident: video frame → texture → dedup/cut
  detection → interpolation → (optional 2× super-resolution) → canvas. The CPU
  only ever sees an 8-byte dedup statistic per frame.

## Numbers (RTX 4060 Ti, 720p, one interpolated frame)

| backend | latency | note |
|---|---|---|
| ort-web WebGPU EP, full model (day 0) | 1957 ms | where we started |
| ort-web WebGPU EP, compact model | 218 ms | model shrink alone |
| **our WGSL runtime, slim model** | **9.8 ms** | plain WebGPU, no flags |
| **our WGSL runtime, potato model** | **6 ms** | 1 MB weights |
| our kernels on native wgpu (Rust) | 9.5 ms | Vulkan/DX12/Metal, any GPU |
| TensorRT engine (NVIDIA path) | 5.8 ms | 178 fps end-to-end with audio |

Browser total speed-up: **×200-×330** depending on the model (1957 → 6-10 ms).
All latencies are p50 on an otherwise idle 4060 Ti; expect ±10% run to run.
The remaining gap to TensorRT is structural - WGSL has no tensor-core access
yet (waiting on `subgroup-matrix` shipping in Chrome). The kernels are NOT
memory-bound: measured at ~5% of achievable bandwidth (issue/shared-memory
bound), which is why INT8 and layer fusion were evaluated and rejected.

## Models

The t-factored model splits the network into a timestep-free trunk (run once
per frame pair) and a tiny FiLM(t) head (run per interpolated frame): at 6x a
mid costs ~2 ms instead of a full 8 ms pass. v7 small is the extension default
since v0.7.5; the earlier t-factored model with a quarter-res refine head stays
selectable as "v6".

All models keep **arbitrary timestep** (t = k/n for 2×-6× factors). Plus
**TinySR**: a 26 KB residual 2× upscaler applied to interpolated frames.

## The extension pipeline

Chrome MV3, works on YouTube and most video sites (`all_frames` covers
cross-origin iframe players):

- 2×-6× factor, or **auto** - an AIMD controller driven by a leaky-bucket drop
  detector picks the highest factor the GPU and compositor actually sustain
- anime mode: GPU dedup detects frames drawn "on twos" and doubles the budget;
  scene-cut detection avoids interpolating across cuts
- quality presets 360p → 1080p inserts, hot-swapped without restart
- own glass player UI (the canvas covers native controls): play/seek/volume,
  fullscreen, click-to-pause, compare slider (original | interpolated),
  optional HDR via inverse tone mapping, debug telemetry HUD
- just-in-time GPU scheduling: each mid is submitted one compute-time before
  its display slot; presentation delay is ~2 frame-times, not a whole batch
- the dedup readback is pipelined (a GPU→CPU roundtrip never blocks the frame
  loop); shaders compile in parallel off the main thread
- the hot path allocates ~1 KB per interpolated frame (measured; GC pauses
  used to be a visible frame-drop source at 240 Hz)

## Repo layout

```
extension/               Chrome extension (content.js = full pipeline)
web/rt/rt.js             WGSL inference runtime (the heart of the project)
web/rt/sr.js             TinySR 2x upscaler kernels
web/player.html          standalone real-time player demo (+ worker)
web/rt_test.html         parity harness vs the ONNX reference (+built-in bench)
crates/rife-wgpu         same kernels on native wgpu (Rust)
crates/framegen-native   native TensorRT path + candle correctness oracle
packages/rt              the runtime as an npm library (npm "framegen", MIT)
tools/                   export, benchmarks, packaging
docs/                    technical notes
```

## Known limitations

- **Chrome only** (WebGPU + shader-f16; the UI also uses base-select).
- **DRM sites (Netflix, Crunchyroll/EME) cannot work** - the browser hands us
  black frames by design. YouTube and plain `<video>`/MSE sites are fine.
- SDR sources only get *simulated* HDR (inverse tone mapping, RTX-Video-HDR
  style) - the browser never exposes true HDR video data.
- Interpolation is honest about impossible cases: 5 fps sources have too little
  information between frames; artifacts on fast motion are expected there.
