import { Presenter } from '../extension/src/present.js';
import { Upscaler } from '../extension/src/upscale.js';

export function testPairs({ scale, pairs }) {
  if (scale !== 2 || !Array.isArray(pairs)) throw new Error('Expected a 2x pair manifest');
  const test = pairs.filter(p => p.split === 'test');
  if (!test.length) throw new Error('No test pairs');
  for (const p of test) {
    if (!/^test\/\d+_lr\.png$/.test(p.lr) || p.hr !== p.lr.replace('_lr.png', '_hr.png')) {
      throw new Error('Expected matching test PNGs');
    }
  }
  return test;
}

async function image(url) {
  const img = new Image();
  img.src = url;
  await img.decode();
  return img;
}

export async function scorePairs(path, psnr, ssimGray, log) {
  const manifest = new URL(path, location.href);
  if (manifest.origin !== location.origin) throw new Error('Serve pairs from this origin');
  const response = await fetch(manifest, { cache: 'no-store' });
  if (!response.ok) throw new Error('Pair manifest: HTTP ' + response.status);
  const pairs = testPairs(await response.json());
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter?.features.has('shader-f16')) throw new Error('TinySR requires shader-f16');
  const device = await adapter.requestDevice({ requiredFeatures: ['shader-f16'] });
  const sr = new Upscaler(device, {
    weights: '../extension/assets/rt_sr.bin', manifest: '../extension/assets/rt_sr.json',
  }, { log });
  const canvas = new OffscreenCanvas(1, 1);
  const presenter = new Presenter(device, canvas, log);
  const scores = [];
  try {
    presenter.configure({ hdr: false, sharpness: 0 });
    await Promise.all([sr.load(), presenter.ready]);
    for (const { source, hr, lr } of pairs) {
      const [target, low] = await Promise.all([hr, lr].map(file => image(new URL(file, manifest))));
      const { width, height } = target;
      if (width !== low.width * 2 || height !== low.height * 2) throw new Error('Mismatched pair: ' + hr);
      canvas.width = width;
      canvas.height = height;
      const ctx = new OffscreenCanvas(width, height).getContext('2d', { willReadFrequently: true });
      const read = frame => {
        ctx.drawImage(frame, 0, 0);
        return ctx.getImageData(0, 0, width, height).data;
      };
      const truth = read(target);
      const score = texture => {
        if (!presenter.present(texture)) throw new Error('Presenter unavailable');
        const pixels = read(canvas);
        const db = psnr(pixels, truth);
        return { psnr: db === Infinity ? 'lossless' : db, ssim: ssimGray(pixels, truth, width, height) };
      };
      device.pushErrorScope('validation');
      const input = device.createTexture({ size: [low.width, low.height], format: 'rgba8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT });
      const bitmap = await createImageBitmap(low);
      device.queue.copyExternalImageToTexture({ source: bitmap }, { texture: input }, [low.width, low.height]);
      bitmap.close();
      let output;
      for (let tries = 0; tries < 100; tries++) {
        output = sr.process(input);
        if (output) break;
        await new Promise(resolve => setTimeout(resolve, 50));
      }
      if (!output) throw new Error('TinySR unavailable: ' + lr);
      const row = { source, bilinear: score(input), tinySR: score(output) };
      const error = await device.popErrorScope();
      if (error) throw new Error(error.message);
      scores.push(row);
      log(JSON.stringify(row));
      presenter.invalidate();
      input.destroy();
    }
    const mean = method => ({
      psnr: scores.some(row => row[method].psnr === 'lossless') ? 'infinite'
        : scores.reduce((sum, row) => sum + row[method].psnr, 0) / scores.length,
      ssim: scores.reduce((sum, row) => sum + row[method].ssim, 0) / scores.length,
    });
    return { split: 'test', bilinear: mean('bilinear'), tinySR: mean('tinySR'), scores };
  } finally {
    presenter.destroy();
    sr.destroy();
    device.destroy();
  }
}
