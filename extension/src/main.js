// The content script's module: settings, the player and the in-page UI wired together, the popup protocol, page
// navigation and the hover behaviour. content.js imports this once per frame.
import { createSettings } from './settings.js';
import { log } from './log.js';
import { Player } from './player.js';
import { Overlay } from './overlay.js';
import { Notices } from './ui/notices.js';
import { Subtitles } from './ui/subtitles.js';
import { ControlBar, CompareSplit } from './ui/bar.js';
import { Controls, pointInsideRect } from './ui/controls.js';
import { svgIcon } from './ui/icons.js';
import { usesSiteControls, inFeed, keepTwitchControlsAboveOverlay, biggestVideo } from './sites.js';
import { installBenchBridge, benchToken } from './bench.js';
import { watchKickDvr } from './kick-dvr.js';
import { initLanguage, onLanguageChange, t } from './i18n.js';

export const VERSION = chrome.runtime.getManifest().version;

export async function boot() {
  await initLanguage();
  const bench = benchToken();
  const settings = createSettings({ live: !bench, log });
  const overlay = new Overlay({ log });
  const notices = new Notices();
  const subtitles = new Subtitles();
  if (window.top === window && /(^|\.)kick\.com$/.test(location.hostname)) watchKickDvr({ log });
  let controls = null;
  let bar = null;
  let split = null;
  let toggling = false;
  let settingsReady = !!bench;
  let hoverVideo = null, hoverScanAt = -1e9, mouseMoveAt = -1e9, preloadFailedAt = -1e9;
  let autoStartTimer = null;
  let lastAutoPollAt = 0;

  // Per-(video, url, src) guards so manually stopping or hitting an unreadable video stays quiet until navigation/source change.
  const suppressedVideos = new WeakMap();
  const autoFailedVideos = new WeakMap();
  const videoKey = video => `${location.href}\0${video.currentSrc || video.src || ''}`;
  const isGuarded = (map, video) => {
    const saved = map.get(video);
    if (!saved) return false;
    if (saved !== videoKey(video)) { map.delete(video); return false; }
    return true;
  };
  const suppressAutoStart = video => { if (video) suppressedVideos.set(video, videoKey(video)); };
  const markAutoFailed = video => { if (video) autoFailedVideos.set(video, videoKey(video)); };
  const clearAutoStartGuards = video => {
    if (!video) return;
    suppressedVideos.delete(video);
    autoFailedVideos.delete(video);
  };

  const activeVideo = () => (player.isRunning() ? player.video : hoverVideo);

  const player = new Player({
    settings, overlay, subtitles, notices, benchMode: !!bench,
    hooks: {
      version: VERSION,
      splitX: () => (split ? split.x : 0.5),
      candidateVideo: () => hoverVideo || biggestVideo(),
      onStateChange: running => controls?.setActive(running),
      onPreparing: on => controls?.setPreparing(on),
      onStatus: () => { if (controls?.isPanelOpen()) controls.updateStatus(); },
      onVideoGone: () => {
        if (inFeed()) reattach();
        else if (settings.cfg.autoStart) scheduleAutoStart(250);
      },
      onUiTick: (now, rect) => uiTick(now, rect),
    },
  });
  onLanguageChange(() => {
    controls?.localize();
    bar?.localize();
    split?.localize();
  });

  // ---------- the UI tick (15 Hz from the player's display loop) ----------
  function uiTick(now, rect) {
    const cfg = settings.cfg;
    const video = player.video;
    if (!controls) return;
    if (cfg.hoverReveal && (video.controls || !usesSiteControls(video))) {
      bar.layout(rect, now < controls.revealUntil, now);
    } else {
      bar.hide();
    }
    bar.update();
    notices.layout(rect, { hud: cfg.debug || cfg.showFps, watermark: cfg.showWatermark });
    notices.warn(player.warningText(player.report()), now, rect, cfg.showWarnings);
    if (controls.isVisible()) controls.place(rect, video);
    split.layout(rect, cfg.compare);
  }

  // ---------- the in-page UI ----------
  function injectUI() {
    if (controls) return;
    keepTwitchControlsAboveOverlay();
    controls = new Controls({
      version: VERSION, settings, log,
      host: {
        onToggle: () => toggle(),
        onOpenAdvanced: () => openAdvancedSettings(),
        activeVideo,
        hdrSupported: () => player.sys.hdrOk,
        statusLines: () => player.statusLines(),
      },
    });
    controls.inject();
    bar = new ControlBar({ video: () => player.video, log,
      onReveal: ms => controls.revealFor(ms),
      onFlash: icon => { if (player.video) notices.flash(icon, player.video.getBoundingClientRect()); } });
    bar.ensure();
    split = new CompareSplit({ video: () => player.video });
    overlay.onClick = () => { if (player.video?.controls) bar.togglePlay(); };
    overlay.onDblClick = () => { if (player.video?.controls) bar.toggleFullscreen(); };
    notices.mount(document.body);
    if (document.fullscreenElement) reparentUI();
    settings.onProfilesChange(store => controls.loadProfiles(store).catch(e => log('profile sync', e)));
  }

  async function openAdvancedSettings() {
    // after the extension was updated or reloaded, the script already in a page has lost it: nothing it asks for can
    // be answered until the page is loaded again, so say that instead of doing nothing
    if (!chrome.runtime?.id) { controls?.setAdvancedLabel('reload_updated'); return; }
    try {
      const response = await chrome.runtime.sendMessage({ type: 'fcOpenOptions' });
      if (!response?.ok) throw new Error(response?.error || 'Could not open settings');
    } catch (messageError) {
      try { await chrome.runtime.openOptionsPage(); }
      catch (directError) {
        log('open settings', directError || messageError);
        controls?.setAdvancedLabel(chrome.runtime?.id ? 'settings_from_toolbar' : 'reload_updated');
      }
    }
  }

  async function toggle() {
    if (toggling) return;
    if (!controls) injectUI();
    toggling = true;
    try {
      if (player.isRunning()) {
        if (player.video) suppressAutoStart(player.video);
        player.stop();
        return;
      }
      const video = biggestVideo();
      if (!video) { notices.showCritical(t('no_video')); return; }
      clearAutoStartGuards(video);
      try { await player.start(video); }
      catch (e) {
        player.preparing(false);
        notices.showCritical(t('framegen_error', { detail: e?.message || e }));
        if (!player.blocked) log(e);
      }
    } finally { toggling = false; }
  }

  // ---------- auto-start on video playback ----------
  function isAutoStartEligible(video) {
    if (!video || !video.isConnected) return false;
    if (video.paused || video.ended || video.readyState < 2) return false;
    if (video.mediaKeys) return false; // DRM (EME) decodes to black frames
    const vw = video.videoWidth || 0;
    const vh = video.videoHeight || 0;
    if (Math.max(vw, vh) < 480 || Math.min(vw, vh) < 240) return false;
    const r = video.getBoundingClientRect();
    const visW = Math.max(0, Math.min(r.right, innerWidth) - Math.max(r.left, 0));
    const visH = Math.max(0, Math.min(r.bottom, innerHeight) - Math.max(r.top, 0));
    if (Math.max(visW, visH) < 300 || Math.min(visW, visH) < 180) return false;
    if (video.muted && (Math.max(visW, visH) < 480 || Math.min(visW, visH) < 270)) return false;
    const dur = video.duration;
    if (Number.isFinite(dur) && dur > 0) {
      if (dur < 10) return false;
      if (video.loop && video.muted && dur < 30) return false;
    }
    return true;
  }

  async function tryAutoStart() {
    if (bench || !settingsReady || !settings.cfg.autoStart) return;
    if (toggling || player.isRunning() || player.isPreparing || player.blocked || document.hidden) return;
    const video = biggestVideo();
    if (!video || !isAutoStartEligible(video)) return;
    if (isGuarded(suppressedVideos, video) || isGuarded(autoFailedVideos, video)) return;
    if (!controls) injectUI();
    toggling = true;
    try {
      await player.start(video);
    } catch (e) {
      player.preparing(false);
      markAutoFailed(video);
      if (!player.blocked) log('auto-start', e);
    } finally {
      toggling = false;
    }
  }

  function scheduleAutoStart(delayMs = 150) {
    if (bench || !settingsReady || !settings.cfg.autoStart || document.hidden) return;
    if (player.isRunning() || player.isPreparing || player.blocked) return;
    if (autoStartTimer !== null) clearTimeout(autoStartTimer);
    autoStartTimer = setTimeout(() => {
      autoStartTimer = null;
      tryAutoStart();
    }, delayMs);
  }

  // Fullscreen renders in the browser's top layer: anything not inside the fullscreen element is invisible there.
  // The whole UI moves in and back out, from the site's own fullscreen button too.
  function reparentUI() {
    const host = document.fullscreenElement || document.body;
    if (host.tagName === 'VIDEO') return;
    controls?.mount(host);
    notices.mount(host);
    bar?.mount(host);
    split?.mount(host);
  }

  document.addEventListener('fullscreenchange', () => {
    reparentUI();
    controls?.resetGeometry();
    controls?.setPanelOpen(false);
    controls?.setVisible(false);
    hoverScanAt = 0;
    player.onFullscreenChange();
    requestAnimationFrame(() => requestAnimationFrame(() => {
      const v = activeVideo();
      if (v && controls && performance.now() < controls.revealUntil) controls.place(v.getBoundingClientRect(), v);
    }));
  });

  // ---------- hover: the controls appear, the backend preloads ----------
  document.addEventListener('mousemove', (e) => {
    const now = performance.now();
    // gaming mice fire at up to 1000 Hz and the rect read below forces layout
    if (now - mouseMoveAt < 33) return;
    mouseMoveAt = now;
    if (!player.isRunning() && now - hoverScanAt > 300) { hoverScanAt = now; hoverVideo = biggestVideo(); }
    const v = activeVideo();
    if (!v || !controls) return;
    const r = (player.isRunning() && player.lastRect && now - player.nextUiAt < 250) ? player.lastRect : v.getBoundingClientRect();
    const insideVideo = pointInsideRect(e.clientX, e.clientY, r);
    const insideControls = controls.pointInsideControls(e.clientX, e.clientY, r);
    if (insideVideo || insideControls) {
      controls.revealFor(2000);
      controls.place(r, v);
      // hovering a video signals intent: the weights and the kernels load now, so the click lands instantly
      if (insideVideo && !player.backend && !player.backendLoading && !player.blocked && now - preloadFailedAt > 5000) {
        player.preload().catch(err => { preloadFailedAt = performance.now(); if (!player.blocked) log('preload', err); });
      }
    } else {
      controls.limitReveal(250);
    }
  }, { passive: true });

  // Capture playback events from any <video> (including dynamically mounted ones) without keeping a DOM observer alive.
  const onVideoPlaybackEvent = event => {
    if (event.target?.tagName === 'VIDEO') scheduleAutoStart(150);
  };
  document.addEventListener('playing', onVideoPlaybackEvent, true);
  document.addEventListener('loadeddata', onVideoPlaybackEvent, true);
  document.addEventListener('visibilitychange', () => {
    if (!document.hidden) scheduleAutoStart(200);
  });

  // ---------- navigation ----------
  let reattachSeq = 0;
  function reattach() {
    const seq = ++reattachSeq, t0 = performance.now();
    const tick = async () => {
      if (seq !== reattachSeq || player.isRunning() || !inFeed()) return;
      if (performance.now() - t0 > 12000) return;
      const v = biggestVideo();
      if (!v || !v.videoWidth || toggling) { setTimeout(tick, 150); return; }
      toggling = true;
      try { await player.start(v); }
      catch (e) { player.preparing(false); log('feed reattach', e); }
      finally { toggling = false; }
    };
    setTimeout(tick, 120);
  }

  let pageHref = location.href;
  setInterval(() => {
    // SPA navigation: the old stream is dead and its frames on the new page are nonsense. Off; the viewer re-enables,
    // except inside feeds, where the enable carries to the next clip.
    if (location.href !== pageHref) {
      pageHref = location.href;
      const wasRunning = player.isRunning();
      if (wasRunning) {
        player.stop();
        if (inFeed()) reattach();
      }
      if (settings.cfg.autoStart && !(wasRunning && inFeed())) scheduleAutoStart(300);
    }
    const now = performance.now();
    if (settingsReady && settings.cfg.autoStart && !player.isRunning() && !toggling && !document.hidden && now - lastAutoPollAt >= 1000) {
      lastAutoPollAt = now;
      tryAutoStart();
    }
    if (!controls) return;
    if (controls.isPanelOpen()) {
      controls.revealFor(2000);
      controls.schedulePlacement();
      return;
    }
    if (controls.isVisible()) controls.schedulePlacement();
    if (now > controls.revealUntil) {
      controls.blurFocus();
      controls.setPanelOpen(false);
      controls.setVisible(false);
    }
  }, 300);

  document.addEventListener('scroll', () => {
    if (!controls?.isVisible()) return;
    const v = activeVideo();
    if (v) controls.place(v.getBoundingClientRect(), v);
  }, { passive: true, capture: true });
  window.addEventListener('resize', () => controls?.schedulePlacement(), { passive: true });
  window.visualViewport?.addEventListener('resize', () => controls?.schedulePlacement(), { passive: true });

  // ---------- settings ----------
  settings.onChange(({ changed }) => {
    controls?.syncPanel();
    player.applySettings(changed);
    if (changed.has('autoStart') && settings.cfg.autoStart) {
      const v = biggestVideo();
      if (v) clearAutoStartGuards(v);
      scheduleAutoStart(100);
    }
  });

  // ---------- the toolbar popup ----------
  // With all_frames every frame gets the message; the running frame answers at once, a frame with a video after
  // 120 ms, video-less frames after 250 ms: the first response wins, so the most relevant frame speaks for the tab.
  try {
    chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
      if (msg?.type === 'fcStatus') {
        const v = player.video || biggestVideo();
        const respond = async () => {
          const hasAdapter = await player.probeAdapter();
          const { gpu, integrated } = player.sys;
          try {
            sendResponse({ hasAdapter, gpu, integrated, blocked: !!player.blocked });
          } catch { /* popup closed */ }
        };
        if (player.isRunning()) respond();
        else setTimeout(respond, v ? 120 : 250);
        return true;
      }
      if (msg?.type === 'fcToggle') {
        const v = player.video || biggestVideo();
        if (!player.isRunning() && !v) return undefined;
        toggle().then(() => { try { sendResponse({ running: player.isRunning() }); } catch { /* popup closed */ } });
        return true;
      }
      return undefined;
    });
  } catch { /* messaging unavailable in some frames */ }

  // ---------- boot ----------
  const observer = new MutationObserver(() => mount());
  const mount = () => {
    if (controls) { observer.disconnect(); return; }
    if (document.querySelector('video')) { injectUI(); observer.disconnect(); }
  };
  mount();
  if (!controls) observer.observe(document.documentElement, { childList: true, subtree: true });
  if (!bench) {
    settings.ready.then(() => {
      settingsReady = true;
      scheduleAutoStart(150);
    });
  }
  if (bench) installBenchBridge({ token: bench, settings, player, version: VERSION, start: toggle, biggestVideo });
  window.__framegenDiagnostics = () => player.status();
  window.addEventListener('pagehide', () => { if (player.isRunning()) player.stop(); });
}

export { svgIcon };
