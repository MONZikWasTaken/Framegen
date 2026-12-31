// What differs from site to site: which players keep their own controls above our canvas, which pages are feeds,
// which need a CSS nudge, and which <video> on a page is the one to work on.

// Sites whose own DOM controls are known to render above the overlay: no second control bar there. Everywhere else
// (jut.su-style players put their bar below the canvas) ours are the only usable controls.
export const SITE_CONTROLS_OK = /(^|\.)(youtube\.com|youtu\.be|vimeo\.com|twitch\.tv|kick\.com)$/.test(location.hostname);

// X paints its controls in a later sibling at z-index 0. Keep the canvas
// beside the video at its own level even before hover detection runs.
export function isXPlayer(video) {
  return /(^|\.)x\.com$/.test(location.hostname) &&
    video.matches('[data-testid="videoPlayer"] [data-testid="videoComponent"] video');
}

export function usesSiteControls(video) {
  return SITE_CONTROLS_OK || isXPlayer(video) || (
    location.hostname === 'www.nicovideo.jp' &&
    location.pathname.startsWith('/watch/') &&
    video.matches('[data-name="stage"] [data-name="content"] > video[data-name="video-content"]')
  );
}

const CONTROL = 'button, [role="button"], [role="slider"], input[type="range"], [class*="vjs-control"]';
const OURS = '[class^="fc-"], [class*=" fc-"], [id^="fc"]';

// Where a player's own controls are: 'above' our canvas, 'below' it (above the video, so the canvas hides them), or
// 'none'. Two controls of a button's height in the lower part of the picture make a control bar; a click catcher the
// size of the video does not.
export function findSiteControls(video, canvas, rect, doc = document) {
  const found = { above: new Set(), below: new Set() };
  const pointer = canvas.style.pointerEvents;
  // hit testing skips an element that takes no pointer, and the canvas marks what is above and below it
  canvas.style.pointerEvents = 'auto';
  try {
    for (const up of [14, 26, 40, 56, 76, 100]) {
      for (let i = 0; i < 14; i++) {
        let place = 'above';
        for (const el of doc.elementsFromPoint(rect.left + rect.width * (i + 0.5) / 14, rect.bottom - up)) {
          if (el === canvas) { place = 'below'; continue; }
          if (el === video) break;
          if (el.closest(OURS)) continue;
          const control = el.closest(CONTROL);
          if (control && control.getBoundingClientRect().height < Math.min(90, rect.height * 0.3)) found[place].add(control);
        }
      }
    }
  } finally {
    canvas.style.pointerEvents = pointer;
  }
  return found.above.size > 1 ? 'above' : found.below.size > 1 ? 'below' : 'none';
}

// The part of the video its page lets show: players crop it with a frame around it.
export function shownRect(video, rect) {
  let { left, top, right = left + rect.width, bottom } = rect;
  for (let el = video.parentElement; el && el !== document.body; el = el.parentElement) {
    if (getComputedStyle(el).overflow === 'visible') continue;
    const frame = el.getBoundingClientRect();
    left = Math.max(left, frame.left); right = Math.min(right, frame.right);
    top = Math.max(top, frame.top); bottom = Math.min(bottom, frame.bottom);
  }
  return { left, top, right, bottom, width: Math.max(0, right - left), height: Math.max(0, bottom - top) };
}

// Keeps one control bar over the video: the site's where it has one, ours elsewhere. Sites build and show their bar when
// the pointer comes, so the look-up repeats while the pointer is there, and a bar once found stays found.
export class SiteControls {
  constructor({ find = findSiteControls } = {}) {
    this.find = find;
    this.video = null;
  }

  // Whether our own bar may show.
  needOurs(video, overlay, rect, pointerNear, now) {
    const { canvas } = overlay;
    const full = !!document.fullscreenElement;
    if (this.video !== video || this.full !== full) {
      Object.assign(this, { video, full, has: false, looks: 0, nextAt: 0 });
      overlay.setLow(video, false);
    }
    if (this.has) return false;
    if (pointerNear && canvas && now >= this.nextAt) {
      this.nextAt = now + (this.looks++ < 6 ? 120 : 2000);
      const shown = shownRect(video, rect);
      let place = this.find(video, canvas, shown);
      if (place === 'below') {
        // right above the video in its own layer: everything the site draws over the video shows over the canvas too
        overlay.setLow(video, true);
        place = this.find(video, canvas, shown);
        if (place !== 'above') overlay.setLow(video, false);
      }
      this.has = place === 'above';
    }
    // a few looks before ours appears, so it does not flash up over a site's bar that is fading in
    return !this.has && this.looks > 2;
  }
}

// Vertical feeds: every scroll is an SPA navigation to the next clip, and the enable carries over to it.
export const inFeed = () => /youtube\.com\/shorts|tiktok\.com/.test(location.href);

export function keepTwitchControlsAboveOverlay() {
  if (!/(^|\.)twitch\.tv$/.test(location.hostname)) return;
  if (document.getElementById('fc-twitch-controls')) return;
  const css = document.createElement('style');
  css.id = 'fc-twitch-controls';
  // Theater and fullscreen rebuild the player and these layers fall under the canvas. z-index alone puts them back;
  // position:relative would too, but pins the bar to the top of the player.
  css.textContent = `.video-player__overlay { z-index: 3 !important; }
.video-player__overlay [data-a-target="player-controls"],
.video-player__overlay .player-controls,
.video-player__overlay .top-bar { z-index: 100 !important; }`;
  (document.head || document.documentElement).appendChild(css);
}

// Ranked by visible area in the viewport, not raw size: virtualized feeds (TikTok) keep several same-sized players
// mounted and rotate them through the viewport, and an off-screen one must never win. Playing beats paused.
export function biggestVideo() {
  let best = null, score = 0;
  for (const v of document.querySelectorAll('video')) {
    if (v.readyState < 2) continue;
    const r = v.getBoundingClientRect();
    const visible = Math.max(0, Math.min(r.bottom, innerHeight) - Math.max(r.top, 0))
      * Math.max(0, Math.min(r.right, innerWidth) - Math.max(r.left, 0));
    const s = visible * (v.paused ? 0.5 : 1);
    if (s > score) { score = s; best = v; }
  }
  return best;
}

// A site's own ad in the main player: the same <video> element plays it, so nothing about the element tells.
export function adPlaying(video) {
  if (video.closest('.html5-video-player.ad-showing, .html5-video-player.ad-interrupting')) return true;
  const twitch = video.closest('.video-player');
  return !!twitch?.querySelector('[data-a-target="video-ad-label"], [data-a-target="video-ad-countdown"]');
}

// Whether a video may be started without a click. It has to be something a person sat down to watch: playing with
// sound, at player size, long enough, and not a call, an ad or a floating player. Everything else is left to the
// button, which stays one click away; a start nobody asked for on a feed preview or a webcam is worse than a miss.
export function autoStartEligible(video, view = { width: innerWidth, height: innerHeight }) {
  if (!video?.isConnected || video.paused || video.ended || video.readyState < 2) return false;
  // EME video decodes to black frames in an extension
  if (video.mediaKeys) return false;
  // a camera, a call or a screen share: generation adds delay where none is wanted
  if (typeof MediaStream !== 'undefined' && video.srcObject instanceof MediaStream) return false;
  // feeds, hover previews and banner ads autoplay muted
  if (video.muted || video.volume === 0) return false;
  if (document.pictureInPictureElement === video) return false;
  const long = Math.max(video.videoWidth, video.videoHeight), short = Math.min(video.videoWidth, video.videoHeight);
  if (!(long >= 480 && short >= 240)) return false;
  const r = video.getBoundingClientRect();
  const visibleWidth = Math.max(0, Math.min(r.right, view.width) - Math.max(r.left, 0));
  const visibleHeight = Math.max(0, Math.min(r.bottom, view.height) - Math.max(r.top, 0));
  // most of the picture on screen, and larger than the corner players sites keep while you browse (400x225 and less)
  if (visibleWidth * visibleHeight < r.width * r.height * 0.6) return false;
  if (Math.max(visibleWidth, visibleHeight) < 480 || Math.min(visibleWidth, visibleHeight) < 270) return false;
  // a live stream has no duration; anything under a minute is a clip, a bumper or an ad
  if (Number.isFinite(video.duration) && video.duration < 60) return false;
  return !adPlaying(video);
}
