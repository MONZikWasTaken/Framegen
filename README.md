# Framecast

Real-time neural frame interpolation for video **in the browser** - a Chrome
extension that takes any `<video>` on any page (24 fps anime, 30 fps footage)
and plays it at 2×-6× the frame rate, entirely on your GPU, with no server and
no external ML runtime.

Everything in the hot path is ours:

  timestep) trained by us; 4.6 MB of weights.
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
| **our WGSL runtime, slim model** | **9.8 ms** | plain WebGPU, no flags |
| **our WGSL runtime, potato model** | **6 ms** | 1 MB weights |
| our kernels on native wgpu (Rust) | 9.5 ms | Vulkan/DX12/Metal, any GPU |
| TensorRT engine (NVIDIA path) | 5.8 ms | 178 fps end-to-end with audio |

Browser total speed-up: **×200-×330** depending on the model (1957 → 6-10 ms).
All latencies are p50 on an otherwise idle 4060 Ti; expect ±10% run to run.
The remaining gap to TensorRT is structural - WGSL has no tensor-core access
yet (waiting on `subgroup-matrix` shipping in Chrome).


|---|---|---|---|---|

The t-factored model splits the network into a timestep-free trunk (run once
per frame pair) and a tiny FiLM(t) head (run per interpolated frame): at 6x a
mid costs ~2 ms instead of a full 8 ms pass (~2.4x), and it scores HIGHER than
plain slim at every timestep (t=0.25: 37.56 vs 36.86 dB on stride-4 pairs).
tfact2 adds a quarter-res refine head (occlusion repair) on top and ships as
the extension default since v0.5.0.

It matches-or-beats the tfact2 default (summed PSNR 75.43 vs 75.38) at
two-thirds the trunk width: the full 2x cycle drops from 3.05 to 2.57 ms at
480p and from 5.51 to 3.75 ms at 720p on the reference GPU. Switchable in the
extension's model selector.

All models keep **arbitrary timestep** (t = k/n for 2×-6× factors) - trained
with stride-4 ground-truth samples, not just t=0.5. Plus **TinySR**: a 26 KB
residual 2× upscaler (+1.1 dB over bilinear) applied to interpolated frames.

## The extension (`extension/`)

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

**Install:** grab `framecast-extension.zip` from Releases and extract it (or
run `tools/build_extension.ps1` with weights in `assets/`), then
`chrome://extensions` → enable Developer mode → **Load unpacked** → select the
extracted `framecast-extension` folder.

## Repo layout

```
extension/               Chrome extension (content.js = full pipeline)
web/rt/rt.js             WGSL inference runtime (the heart of the project)
web/rt/sr.js             TinySR 2x upscaler kernels
web/player.html          standalone real-time player demo (+ worker)
web/rt_test.html         parity harness vs the ONNX reference (+built-in bench)
crates/rife-wgpu         same kernels on native wgpu (Rust)
crates/framecast-native  native TensorRT path + candle correctness oracle
docs/                    measurements and phase notes
```

## Training your own weights

thin channels, `--arbitrary-t` to keep timestep conditioning - without it any
`tools/export_rt_weights.py` / `export_sr_weights.py` produce the `.bin/.json`
from any movies you have locally.

## Known limitations

- **Chrome only** (WebGPU + shader-f16; the UI also uses base-select).
- **DRM sites (Netflix, Crunchyroll/EME) cannot work** - the browser hands us
  black frames by design. YouTube and plain `<video>`/MSE sites are fine.
- SDR sources only get *simulated* HDR (inverse tone mapping, RTX-Video-HDR
  style) - the browser never exposes true HDR video data.
- Interpolation is honest about impossible cases: 5 fps sources have too little
  information between frames; artifacts on fast motion are expected there.

## License

Code: **AGPLv3** - see [`LICENSE`](LICENSE). Model weights: non-commercial
research/personal use - see [`WEIGHTS_LICENSE.md`](WEIGHTS_LICENSE.md).
