// What differs from site to site: which players keep their own controls above our canvas, which pages are feeds,
// which need a CSS nudge, and which <video> on a page is the one to work on.

// Sites whose own DOM controls are known to render above the overlay: no second control bar there. Everywhere else
// (jut.su-style players put their bar below the canvas) ours are the only usable controls.
export const SITE_CONTROLS_OK = /(^|\.)(youtube\.com|youtu\.be|vimeo\.com|twitch\.tv|kick\.com)$/.test(location.hostname);

// The main Niconico watch player keeps its own controls above the overlay.
export function usesSiteControls(video) {
  return SITE_CONTROLS_OK || (
    location.hostname === 'www.nicovideo.jp' &&
    location.pathname.startsWith('/watch/') &&
    video.matches('[data-name="stage"] [data-name="content"] > video[data-name="video-content"]')
  );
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
