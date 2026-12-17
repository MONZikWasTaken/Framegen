// Cross-origin video taints the pixel path (a SecurityError on the first read). The extension's DNR rule puts
// Access-Control-Allow-Origin: * on media responses, so reloading the element in CORS mode makes it readable: one
// reload, playback position preserved, reverted when the CDN refuses.
export async function makeReadable(video, log) {
  if (video.crossOrigin === 'anonymous') throw new Error('video unreadable even with CORS');
  const t = video.currentTime, playing = !video.paused;
  video.crossOrigin = 'anonymous';
  video.load();
  try {
    await new Promise((resolve, reject) => {
      const ok = () => { cleanup(); resolve(); };
      const bad = () => { cleanup(); reject(new Error('CDN refuses CORS for this video')); };
      const timer = setTimeout(bad, 8000);
      const cleanup = () => {
        clearTimeout(timer);
        video.removeEventListener('loadeddata', ok);
        video.removeEventListener('error', bad);
      };
      video.addEventListener('loadeddata', ok);
      video.addEventListener('error', bad);
    });
  } catch (e) {
    video.removeAttribute('crossorigin');
    video.load();
    video.currentTime = t;
    if (playing) video.play().catch(() => {});
    throw e;
  }
  video.currentTime = t;
  if (playing) video.play().catch(() => {});
  // loadeddata is not a decoded frame: a copy right away throws "no back resource"
  await new Promise(resolve => {
    let done = false;
    const finish = () => { if (!done) { done = true; resolve(); } };
    video.requestVideoFrameCallback(() => finish());
    setTimeout(finish, 1500);
  });
  log('video reloaded with CORS, pixels readable now');
}

// A video with DRM attached gives an extension black frames (Chromium) or refuses them (Firefox), even where the stream
// itself is clear. One pixel that is not black within two seconds says this browser hands them over after all.
export async function framesReadable(video, timeoutMs = 2000) {
  const width = 32, height = 18;
  const ctx = new OffscreenCanvas(width, height).getContext('2d', { willReadFrequently: true });
  for (const end = performance.now() + timeoutMs; ;) {
    try {
      ctx.drawImage(video, 0, 0, width, height);
      const { data } = ctx.getImageData(0, 0, width, height);
      for (let i = 0; i < data.length; i += 4) if (Math.max(data[i], data[i + 1], data[i + 2]) > 16) return true;
    } catch (e) {
      // cross-origin, not protected: the CORS reload deals with it
      if (isCorsError(e)) return true;
    }
    if (video.paused || performance.now() > end) return false;
    await new Promise(resolve => setTimeout(resolve, 150));
  }
}

export const isCorsError = e => e?.name === 'SecurityError' || String(e).includes('cross-origin');
