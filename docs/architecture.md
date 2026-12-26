# Framegen on the FlyHigh engine

The FlyHigh engine does the generation, the stream and the pacing: its WebAssembly module, its browser adapters and the
two models are in `extension/engine`. The extension is the host, ES modules in `extension/src`: the page, the video,
the canvas, the settings and the UI. The runtime of Framegen 1.x stays in `web/rt` ([TECHNICAL.md](TECHNICAL.md)).

## The loop

Per source frame, in `src/player.js` (from `requestVideoFrameCallback`; in Firefox, whose callback does not come for
every frame, from the video's `mozPaintedFrames` count on the next display tick):

1. the pool size for this frame (the canvas backing, down to 1920 x 1080 or the source size, whichever is larger, with
   the source capped at the Maximum output resolution; the native size when the upscaler needs small input),
   dead-banded so player chrome does not rebuild the stream every tick;
2. `stream.nextInput(inUse)`: a slot the stream no longer reads and the host no longer shows; the frame goes in through
   the adapters' `VideoSource` (an `importExternalTexture` pass, or a 2D canvas on browsers without external textures);
3. `stream.classify(previous, slot)`: motion, cut or hold (holds only in Animation mode, on sources at 32 ms a frame
   or slower);
4. `pacer.sourceFrame(now, { id, ptsMs, kind, motion, skipped })`: the requests it returns are the previous pair's mids
   that must go out before the pair changes; they are generated at once;
5. the push through the adapters' `CostSampler`: `stream.push(slot, pts)`, `pushTimed` every thirtieth call (the pair
   cost for the Pacer), `pushIdle` for a pair the Pacer will not generate from; in video mode the pair statistics are
   awaited when the stream says so.

Per display tick (`requestAnimationFrame`): `pacer.tick(now)` names the frame to present (a source slot or an output
slot) and the mids to generate just in time; the host blits the texture onto the overlay canvas (HDR, sharpening and
the compare split live in `src/present.js`, the 2x upscaler in `src/upscale.js`) and generates through the
`CostSampler`, which times every thirtieth mid and every probe for the Pacer.

Output slots are a small ring: a slot is free once its frame was presented, or 250 ms after its due time when the
Pacer dropped it. Input slots the host still needs (the Pacer's history, the compare ring, the slot on screen) are
passed to `nextInput`; the ring grows up to 24 slots.

The canvas takes the browser's preferred format. Firefox shows a canvas straight from the GPU in that format only
(`bgra8unorm` on Windows); in any other one, with software compositing or with
`dom.webgpu.allow-present-without-readback` off, it reads every frame back through the CPU and the page stalls for 50 to
100 ms when presents come close together. The player counts those stalls: six within three seconds turn on the Pacer's
`min_present_interval_ms` (7) and keep the GPU polled (`ReadbackNudge.hold`) while the video plays.

Firefox on Windows appears to show the covered `<video>` through a DirectComposition swap chain of its own (inferred from
its preferences), and the window misses refreshes around its frames. While the canvas covers the video,
`Overlay.blendCovered` sets `mix-blend-mode: lighten` on it, which stops that, and sets it again at the next layout when
the site rewrites the video's style. Other systems and browsers are left alone.

## Over the site's player

The canvas lies right after the `<video>` in its parent, at `z-index` 2 or the video's own when that is higher.
`SiteControls` (`src/sites.js`) decides whose control bar shows. With the pointer over the video it hit-tests the lower part
of the picture: two or more buttons or sliders above the canvas are the site's bar, and Framegen's stays away. Controls
that lie between the canvas and the video are covered by the canvas, which then moves to the video's own layer. Only
where there is neither does Framegen show its own bar. YouTube, Twitch, Kick, Vimeo and Niconico are known to have one.

A video with `mediaKeys` is checked for pixels before anything starts: protected frames are black or refused, and the
viewer is told so.

## Models

The extension ships FlyHighFG2 (`flyhighfg2.json`, `flyhighfg2.bin`, `graph2.json`) and its light version FlyHighFG2s
(`flyhighfg2s.json`, `flyhighfg2s.bin`, `graph2s.json`), whose pair stage costs less. `src/engine.js` gives each
stream its models:

- an integrated GPU runs FlyHighFG2s and never loads FlyHighFG2. The GPU is told by its adapter name or, where the
  adapter info is empty (Firefox) or names an AMD GPU by vendor and architecture only (Chrome), by the WebGL renderer
  string, whose vendor is also the name shown in Firefox. AMD's integrated graphics differ too widely in speed for
  the name to decide: where the auto stages (below) run they are timed as a card is, with both models loaded, and
  they run FlyHighFG2s everywhere else;
- a stream on the auto stages (below) opens with both, FlyHighFG2 first (`engine.streamLadder`): the warm-up walks
  the stages of the two together and runs FlyHighFG2s where FlyHighFG2 would step below the 480-line network
  FlyHighFG2s holds within the budget. Where it kept FlyHighFG2s for this GPU and frame size, the next stream there
  starts on FlyHighFG2s alone;
- any other stream runs the model the auto stages kept for this GPU and frame size, FlyHighFG2 where they kept none;
- Chromium loads both models at start, Firefox, which has no auto stages, FlyHighFG2 only.

The stage kept is remembered with its model (`ladder2|` keys in `fcStage`); the autotune tables are per model (`fh2|`
and `fh2s|` in `fcTune`), and the one of the model the warm-up kept is the one tuned.

## Settings to engine options

| Setting | Engine |
|---|---|
| Quality (288 to 1080) | session `internal` = the rung, clamped to the frame, `k` 1 |
| Balanced on a frame above 960 px on the long side, realtime mode, Chromium, discrete GPU | the auto stages: session `internal: 'auto'`, `k` 0, `preciseMotion: 'auto'` (`false` on FlyHighFG2s alone). The engine times its pair stages at the warm-up (`settlePrecise`) and keeps the most precise one within its `precise_budget_ms`, from precise motion on the frame or an 800-line picture down to plain stages at 480, 352 and 264 lines, of FlyHighFG2 and FlyHighFG2s in one ladder. These streams also turn on `crosswind` and `vernier` (FH_Crosswind for scrolled lists and slides of the whole picture, FH_Vernier for edges and text a pixel off): the search counts their time, so a GPU without it to spare keeps a smaller stage. The stage kept is stored with its model per GPU and frame size (`fcStage`) and the next stream starts there (`preciseIterations`, the plain stage, or FlyHighFG2s alone); a day later the whole ladder is timed again |
| Animation mode | stream `heldFrames` on sources at 32 ms a frame or slower; `repair` 2 instead of 1 when Repeating-pattern repair is on |
| Anime cadence smoothing (with Animation mode, on the same sources) | stream `mode: 'video'`, `cadence: true` (the engine raises `repair` to 1 for it), Pacer `lookahead` |
| Repeating-pattern repair (off by default) | session `repair` 1 (2 with Animation mode), 0 when off |
| Sharper edges | session `render: 'bicubic'`, else `'bilinear'` |
| Subtitle protection | session `staticProtection: true` |
| Maximum output resolution | the cap of the pool: 1920 x 1080, 2560 x 1440 or 3840 x 2160 |
| Output rate, FPS limit, Custom FPS | Pacer `mode` (`auto`, `display_hz`, `{ factor }`, `{ target }`), `fpsLimit` |
| Limit to display, Full refresh rate, Motion-adaptive | Pacer `limitToDisplay`, `fillDisplay`, `motionAdaptive` |
| Frame generation off | no Pacer: each source frame is presented at once (upscale, HDR, sharpening, compare) |

Realtime mode runs with `fastRender` and `linearT` on the auto stages and on a rung below the frame size; video mode
renders the exact path, which the cadence re-timing needs. Scene cuts use the extension's threshold (a mean cell
difference above 90 of 765), not the engine's default 0.06.

The autotune (`engine.autotune`, seconds of GPU time; not in Firefox, which compiles every variant again and shows
nothing meanwhile) runs while the video is paused, or after two minutes of playback, once per model, GPU, rung and pool
size; the table is stored in `chrome.storage.local` (`fcTune`) and applied at the next stream build.

## Pages whose CSP blocks WebAssembly

Chrome applies the page's Content Security Policy to the content script's world when WebAssembly compiles: a
`script-src` without `'wasm-unsafe-eval'` or `'unsafe-eval'` refuses the engine module. Neither the extension's own
CSP nor an iframe of the extension gets around it: the wasm runs in such an iframe, but the page's frames cannot be
handed across the origin boundary (`VideoFrame`, `ImageBitmap` and `MediaStreamTrack` all fail to transfer, measured
2026-11-02). Framegen says so in the HUD, the panel and the popup and does nothing else on such a page. Of 24 video
sites checked the same day only reddit.com sends such a policy; YouTube, Twitch, Vimeo, Dailymotion, Kick, Bilibili,
Rumble, Odysee, VK, TikTok and the anime sites allow it. Firefox applies the extension's policy to content scripts and
is not affected.

## What a bug report attaches

With the Debug setting on, the Pacer records its session (`pacer.record`); `window.__framegenDiagnostics()` in the
content script's console shows the status, the model and the pair stage included. On a loopback page with the bench
token (`src/bench.js`) the `trace` command returns the recording as `trace v1`, which the engine's `flyhigh-dev replay`
reproduces bit for bit.

## Tests

`node --test tools/*.test.mjs`: the settings schema and profile migrations, the extension layout (every import
resolves, the engine payload holds both models, the upscaler is self-contained), the model choice, frame intake and
output slots, site quirks and localization. Browser runs are manual: load unpacked and play any 24 fps video; the quick
panel's status block shows the engine class, the measured costs and the Pacer's decisions.
