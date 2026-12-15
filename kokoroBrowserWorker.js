const MODEL_ID = 'onnx-community/Kokoro-82M-v1.0-ONNX';

const ORIGIN = self.location.origin;
const origFetch = self.fetch.bind(self);

function rewriteAssetUrl(rawUrl) {
  if (typeof rawUrl !== 'string') return rawUrl;
  if (rawUrl.startsWith('https://huggingface.co/')) {
    return `${ORIGIN}/kokoro-assets/hf/${rawUrl.slice('https://huggingface.co/'.length)}`;
  }
  if (rawUrl.startsWith('https://cdn.jsdelivr.net/npm/@huggingface/transformers')) {
    const distMarker = '/dist/';
    const idx = rawUrl.indexOf(distMarker);
    if (idx >= 0) {
      return `${ORIGIN}/kokoro-assets/wasm/${rawUrl.slice(idx + distMarker.length)}`;
    }
  }
  return rawUrl;
}

let onnxNetworkFetchCount = 0;

self.fetch = (input, init) => {
  const rawUrl =
    typeof input === 'string'
      ? input
      : input instanceof URL
        ? input.href
        : input instanceof Request
          ? input.url
          : '';
  if (rawUrl.includes('.onnx')) {
    onnxNetworkFetchCount += 1;
  }
  if (typeof input === 'string') {
    return origFetch(rewriteAssetUrl(input), init);
  }
  if (input instanceof URL) {
    return origFetch(rewriteAssetUrl(input.href), init);
  }
  if (input instanceof Request) {
    const nextUrl = rewriteAssetUrl(input.url);
    if (nextUrl !== input.url) {
      return origFetch(new Request(nextUrl, input), init);
    }
  }
  return origFetch(input, init);
};

let initPromise = null;
let loadedTts = null;
let activeDevice = null;
let activeDtype = null;
let activeLoadSeconds = null;
let activeDownloadedFromNetwork = null;

async function ensureKokoroReady() {
  if (loadedTts) {
    return {
      tts: loadedTts,
      device: activeDevice,
      dtype: activeDtype,
      loadSeconds: activeLoadSeconds,
      downloadedFromNetwork: activeDownloadedFromNetwork,
    };
  }
  if (!initPromise) {
    const loadStartMs = performance.now();
    const fetchesBefore = onnxNetworkFetchCount;
    initPromise = (async () => {
      const mod = await import(`${ORIGIN}/kokoro-assets/kokoro.web.js`);
      const { KokoroTTS, env } = mod;
      if (env) {
        env.wasmPaths = `${ORIGIN}/kokoro-assets/wasm/`;
      }

      let hasWebGpu = false;
      if (typeof navigator !== 'undefined' && navigator.gpu) {
        try {
          const adapter = await navigator.gpu.requestAdapter();
          hasWebGpu = Boolean(adapter);
        } catch {
          hasWebGpu = false;
        }
      }

      if (hasWebGpu) {
        try {
          const tts = await KokoroTTS.from_pretrained(MODEL_ID, {
            device: 'webgpu',
            dtype: 'fp32',
          });
          loadedTts = tts;
          activeDevice = 'webgpu';
          activeDtype = 'fp32';
          activeLoadSeconds = Number(((performance.now() - loadStartMs) / 1000).toFixed(2));
          activeDownloadedFromNetwork = onnxNetworkFetchCount > fetchesBefore;
          console.log('[Kokoro Browser] Ready with WebGPU acceleration (device=webgpu, dtype=fp32)');
          return {
            tts,
            device: 'webgpu',
            dtype: 'fp32',
            loadSeconds: activeLoadSeconds,
            downloadedFromNetwork: activeDownloadedFromNetwork,
          };
        } catch (webgpuErr) {
          console.warn(
            '[Kokoro Browser] WebGPU unavailable or failed, falling back to WASM q8:',
            webgpuErr
          );
        }
      }

      const tts = await KokoroTTS.from_pretrained(MODEL_ID, {
        device: 'wasm',
        dtype: 'q8',
      });
      loadedTts = tts;
      activeDevice = 'wasm';
      activeDtype = 'q8';
      activeLoadSeconds = Number(((performance.now() - loadStartMs) / 1000).toFixed(2));
      activeDownloadedFromNetwork = onnxNetworkFetchCount > fetchesBefore;
      console.log('[Kokoro Browser] Ready with WASM fallback (device=wasm, dtype=q8)');
      return {
        tts,
        device: 'wasm',
        dtype: 'q8',
        loadSeconds: activeLoadSeconds,
        downloadedFromNetwork: activeDownloadedFromNetwork,
      };
    })().catch((err) => {
      initPromise = null;
      throw err;
    });
  }
  return initPromise;
}

function encodePcm16Wav(samples, sampleRate) {
  const numSamples = samples.length;
  const dataByteLength = numSamples * 2;
  const buffer = new ArrayBuffer(44 + dataByteLength);
  const view = new DataView(buffer);

  const writeAscii = (offset, str) => {
    for (let i = 0; i < str.length; i += 1) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeAscii(0, 'RIFF');
  view.setUint32(4, 36 + dataByteLength, true);
  writeAscii(8, 'WAVE');
  writeAscii(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeAscii(36, 'data');
  view.setUint32(40, dataByteLength, true);

  let offset = 44;
  for (let i = 0; i < numSamples; i += 1) {
    const clamped = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
    offset += 2;
  }

  return new Uint8Array(buffer);
}

function trimSilenceAndEncodeWav(rawSamples, sampleRate) {
  const len = rawSamples.length;
  if (len === 0) {
    return encodePcm16Wav(new Float32Array(Math.round(sampleRate * 0.04)), sampleRate);
  }

  const findBounds = (threshold) => {
    let start = 0;
    let end = len - 1;
    while (start < len && Math.abs(rawSamples[start]) <= threshold) start += 1;
    while (end > start && Math.abs(rawSamples[end]) <= threshold) end -= 1;
    return [start, end];
  };

  let [start, end] = findBounds(0.008);
  if (start >= end) [start, end] = findBounds(0.0015);
  if (start >= end) return encodePcm16Wav(rawSamples, sampleRate);

  const prePad = Math.round(sampleRate * 0.015);
  const postPad = Math.round(sampleRate * 0.02);
  const sliceStart = Math.max(0, start - prePad);
  const sliceEnd = Math.min(len, end + 1 + postPad);
  const trimmed = rawSamples.slice(sliceStart, sliceEnd);

  const fadeSamples = Math.min(Math.round(sampleRate * 0.004), Math.floor(trimmed.length / 4));
  for (let i = 0; i < fadeSamples; i += 1) {
    const gain = i / fadeSamples;
    trimmed[i] *= gain;
    trimmed[trimmed.length - 1 - i] *= gain;
  }

  return encodePcm16Wav(trimmed, sampleRate);
}

function uint8ToBase64(bytes) {
  const chunkSize = 0x8000;
  let binary = '';
  for (let i = 0; i < bytes.length; i += chunkSize) {
    binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunkSize));
  }
  return btoa(binary);
}

let queue = Promise.resolve();

self.onmessage = (event) => {
  const msg = event.data || {};
  const { id, type, text, voice, speed } = msg;

  queue = queue
    .then(async () => {
      if (type === 'init') {
        const info = await ensureKokoroReady();
        self.postMessage({
          id,
          ok: true,
          type: 'init',
          device: info.device,
          dtype: info.dtype,
          loadSeconds: info.loadSeconds,
          downloadedFromNetwork: info.downloadedFromNetwork,
        });
        return;
      }

      if (type === 'generate') {
        const { tts, device, dtype } = await ensureKokoroReady();
        const t0 = performance.now();
        const cleanText = String(text || '').trim();
        const rawAudio = await tts.generate(cleanText, {
          voice: voice || 'am_michael',
          speed: typeof speed === 'number' && Number.isFinite(speed) ? speed : 0.94,
        });
        const sampleRate = rawAudio.sampling_rate || 24000;
        const wavBytes = trimSilenceAndEncodeWav(rawAudio.audio, sampleRate);
        const audioBase64 = `data:audio/wav;base64,${uint8ToBase64(wavBytes)}`;
        const sec = ((performance.now() - t0) / 1000).toFixed(2);
        console.log(
          `[Kokoro Browser ${device}/${dtype}] Generated in ${sec}s: "${cleanText.slice(0, 48)}"`
        );
        self.postMessage({
          id,
          ok: true,
          type: 'generate',
          audioBase64,
          mimeType: 'audio/wav',
          device,
          dtype,
        });
      }
    })
    .catch((err) => {
      self.postMessage({
        id,
        ok: false,
        type,
        error: err instanceof Error ? err.message : String(err),
      });
    });
};
