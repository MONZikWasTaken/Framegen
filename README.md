<div align="center">

<img src="docs/media/logo.svg" width="112" alt="Framegen">

# Framegen

**Smooth video right in your browser.**<br>
Framegen adds new frames between the real ones, so 24 fps video plays at 60, 120 or even 240 fps.<br>
It all runs on your own graphics card. No servers, no accounts, nothing leaves your computer.

<br>

[![Chrome Web Store](https://img.shields.io/badge/Chrome_Web_Store-Install-10D98A?style=for-the-badge&logo=googlechrome&logoColor=white&labelColor=121418)](https://chromewebstore.google.com/detail/framegen-frame-interpolat/hpdpcjakhclhljfdkpjolonjlopbdhfk)
[![Firefox Add-ons](https://img.shields.io/badge/Firefox_Add--ons-Install-10D98A?style=for-the-badge&logo=firefoxbrowser&logoColor=white&labelColor=121418)](https://addons.mozilla.org/firefox/addon/framegen-frame-interpolation/)

[![Version](https://img.shields.io/chrome-web-store/v/hpdpcjakhclhljfdkpjolonjlopbdhfk?style=flat-square&label=version&labelColor=121418&color=2B3335)](https://chromewebstore.google.com/detail/framegen-frame-interpolat/hpdpcjakhclhljfdkpjolonjlopbdhfk)
[![License](https://img.shields.io/badge/code-MIT-2B3335?style=flat-square&labelColor=121418)](LICENSE)
[![Built on FlyHigh](https://img.shields.io/badge/built_on-FlyHigh_engine-2B3335?style=flat-square&labelColor=121418)](https://github.com/getflyhigh/flyhigh-engine)
[![Ko-fi](https://img.shields.io/badge/support-Ko--fi-2B3335?style=flat-square&labelColor=121418)](https://ko-fi.com/monzikxd)

<br>

<a href="https://github.com/MONZikWasTaken/Framegen/releases/download/v1.0.0/framegen-live-demo.mp4">
  <img src="docs/media/hero.gif" width="880" alt="15 fps source vs Framegen x4 interpolation, side by side">
</a>

<sub>An older Framegen version on YouTube, with the compare slider.
<a href="https://github.com/MONZikWasTaken/Framegen/releases/download/v1.0.0/framegen-live-demo.mp4">Watch the full 50-second video</a>.
Footage: Sintel © Blender Foundation (CC BY).</sub>

[What it does](#what-it-does) / [Install](#install) / [How to use](#how-to-use) / [Picture modes](#picture-modes) /
[FAQ](#faq) / [Translate](#translate-framegen) / [Development](#development) /
[Support](#support-the-project)

</div>

## What it does

- Makes 2 to 6 times more frames on almost any video: films, shows, sports, anime, screen recordings. Works on YouTube
  and most other sites.
- **Auto** makes as many frames as your graphics card and screen can handle, and backs off when the card can't keep
  up.
- **Animation mode** is for anime and cartoons. A drawing there often stays on screen for 2 or 3 frames; Framegen
  notices that and keeps it sharp instead of smearing it into the next drawing.
- **Match display** and **Custom FPS** give you frames at exactly your monitor's refresh rate, or any rate you pick.
- **Compare slider**: the original on the left, Framegen on the right.
- **Private**: everything happens on your graphics card. Nothing is collected.

Under the hood is the [FlyHigh engine](https://github.com/getflyhigh/flyhigh-engine) with its FlyHighFG2 network
(0.77 M parameters). Built-in graphics get the lighter FlyHighFG2s (0.25 M), and so do slower cards in Chrome and
Edge.

## Install

- **Chrome / Edge**: [Chrome Web Store](https://chromewebstore.google.com/detail/framegen-frame-interpolat/hpdpcjakhclhljfdkpjolonjlopbdhfk)
- **Firefox**: [Firefox Add-ons](https://addons.mozilla.org/firefox/addon/framegen-frame-interpolation/)

> [!NOTE]
> You need Chrome or Edge 121+ (Windows, Linux, Mac with Apple Silicon) or Firefox 142+ on Windows, and a graphics
> card with WebGPU. Cards without `shader-f16` still work, just slower, and the picture is the same. Upscaling needs
> `shader-f16`.

<details>
<summary><b>Install by hand</b></summary>
<br>

Get the zip for your browser from the [latest release](https://github.com/MONZikWasTaken/Framegen/releases/latest).

- **Chrome / Edge**: unzip `framegen-chrome.zip`, open `chrome://extensions` (or `edge://extensions`), turn on
  **Developer mode**, click **Load unpacked** and pick the unzipped folder.
- **Firefox**: open `about:debugging#/runtime/this-firefox`, click **Load Temporary Add-on** and pick
  `framegen-firefox.zip`.

</details>

## How to use

1. Open a video and move the mouse over it. An **FG** button shows up on the left edge of the player.
2. Click it. The button turns green, an fps counter appears, and Framegen is on. Click again to turn it off.
3. The two buttons below FG open the **Picture** panel (looks, sharpness, upscaling, HDR) and the quick settings.
   Everything else is on the full settings page: click **Advanced settings** there or in the extension's menu.

### Settings

| Setting | What it does |
|---|---|
| **Output rate** | How many frames to make. `Auto` picks what your card and screen can handle, and you can set a cap. `Match display` follows your monitor's refresh rate, `Custom FPS` uses the rate you type in, `2x` to `6x` multiply the video's own fps. **Limit to display refresh rate** (on by default) never goes above what your screen can show. **Motion-adaptive Auto** (on by default) makes fewer frames in fast scenes, where mistakes would show |
| **Quality** | The resolution the network works at. `Balanced` is what it was made for. Higher costs more GPU time and rarely looks better. In Chrome and Edge, on `Balanced` with videos over 960 px, the engine uses a more precise mode when the card has time for it |
| **Animation mode** | On by default. For anime and cartoons up to 30 fps: a drawing that stays on screen for a few frames stays sharp instead of melting into the next one. Also makes Repeating-pattern repair stronger |
| **Anime cadence smoothing** | Experimental, off by default, needs Animation mode. The picture slides smoothly from drawing to drawing instead of stepping. Every frame you see is generated, so big jumps can look softer. Adds one video frame of delay |
| **Repeating-pattern repair** | Off by default. Takes a second look at fences, railings and window grids, which can double up when the camera pans |
| **Subtitle protection** | On by default. Parts of the picture that stay still, like burnt-in subtitles or a channel logo, are copied from the original so they don't drift with the picture behind them |
| **Sharper edges** | On by default. Slightly sharper new frames (bicubic sampling) |
| **[Picture mode](#picture-modes)** | A color and sharpness look on top of the video: Cinema, Cinema Home, Noir, Vivid, Sports, Detail Boost. `Original` leaves the video as it is |
| **Upscale** | Neural 2x upscaling when the player is bigger than the video |
| **Compare** | A slider with the original on one side and Framegen on the other |

You can save as many setups as you like as profiles on the full settings page.

> [!TIP]
> Try it first on something shot at 24 fps, like a film scene with a slow camera pan or an anime opening. On a 60 Hz
> screen that's 24 → 60 fps; on a 144 to 240 Hz screen it's a lot more.

## Picture modes

<img src="docs/media/picture-modes/banner.webp" alt="The same butterfly photo in seven picture modes: Original, Cinema, Cinema Home, Noir, Vivid, Sports and Detail Boost">

<details>
<summary><b>About this picture</b></summary>
<br>

Color and sharpness looks you can put on top of any video. The effects here are a bit stronger than in the player, so
the difference is easy to see.

Photo: [Monarch butterfly on a zinnia](https://commons.wikimedia.org/wiki/File:Monarch_Butterfly_(20210717-FPAC-PJK-2022).jpg)
by Preston Keres, USDA/FPAC (public domain).

</details>

## FAQ

<details>
<summary><b>The FG button doesn't show up</b></summary>
<br>

Start the video first. On some sites the button only appears when the mouse is right over the video.

</details>

<details>
<summary><b>Does it work on Netflix or Crunchyroll?</b></summary>
<br>

No. These sites use copy protection (DRM), and the browser only gives extensions black frames there. YouTube and most
other sites work.

</details>

<details>
<summary><b>The fps counter is lower than what I picked</b></summary>
<br>

Your graphics card can't make that many frames. Lower the Quality setting to give it more room.

</details>

<details>
<summary><b>It says the site blocks WebAssembly</b></summary>
<br>

A few sites (Reddit, for example) have a security setting that Chrome applies to extensions too, so Framegen can't
start there. Firefox is fine.

</details>

<details>
<summary><b>Does it send any data?</b></summary>
<br>

No. No server, no tracking, no analytics. All the code is here, you can check.

</details>

## Translate Framegen

Framegen speaks English, Русский, 日本語 and 简体中文. It picks your browser's language, and you can switch it in the
settings. Want your language too? It's one file.

1. Copy [`extension/_locales/en/messages.json`](extension/_locales/en/messages.json) into a new folder named after
   your language, like `_locales/de/` or `_locales/pt_BR/`.
2. Translate the text in each `"message"`. Leave the rest as it is, including `{fps}` and `{name}`.
3. Send it as a pull request, or attach the file to a [new issue](https://github.com/MONZikWasTaken/Framegen/issues/new)
   and I'll add it.

<sub>Sending a pull request? Also add your language to `LANGUAGES` in [i18n.js](extension/src/i18n.js).</sub>

## Development

```pwsh
node --test tools/*.test.mjs                        # run the tests
pwsh tools/build_extension.ps1                      # check the files, build the Chrome and Firefox zips
pwsh tools/build_extension.ps1 -EngineRepo <path>   # same, with a fresh engine from FlyHigh
```

The `extension/` folder loads as is with **Load unpacked**. How the extension uses the engine:
[docs/architecture.md](docs/architecture.md).

The old engine still lives in `web/rt` and on npm as [`framegen`](https://www.npmjs.com/package/framegen)
([packages/rt](packages/rt)), with notes in [docs/TECHNICAL.md](docs/TECHNICAL.md). For new projects, use the
[FlyHigh engine](https://github.com/getflyhigh/flyhigh-engine) directly.

## Support the project

Framegen is made by one person with one mid-range graphics card. It's free and will stay free. The networks are
trained on rented cloud GPUs that I pay for myself. If Framegen made your videos smoother, you can help here:

[![Support on Ko-fi](https://img.shields.io/badge/Support_on-Ko--fi-10D98A?style=for-the-badge&logo=kofi&logoColor=white&labelColor=121418)](https://ko-fi.com/monzikxd)

## License

Code: **MIT** ([LICENSE](LICENSE)). FlyHighFG2 and FlyHighFG2s weights: [CC BY-NC 4.0](extension/engine/WEIGHTS_LICENSE.md).
The old engine's weights: for personal and research use ([WEIGHTS_LICENSE.md](WEIGHTS_LICENSE.md)).
