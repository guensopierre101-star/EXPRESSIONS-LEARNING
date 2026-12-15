import { parentPort } from 'node:worker_threads';
import { KokoroTTS } from 'kokoro-js';

const KOKORO_MODEL_ID = 'onnx-community/Kokoro-82M-v1.0-ONNX';

let ttsPromise = null;

function getTts() {
  if (!ttsPromise) {
    ttsPromise = KokoroTTS.from_pretrained(KOKORO_MODEL_ID, {
      dtype: 'q4',
      device: 'cpu',
    }).catch((err) => {
      ttsPromise = null;
      throw err;
    });
  }
  return ttsPromise;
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
  if (len === 0) return encodePcm16Wav(new Float32Array(Math.round(sampleRate * 0.04)), sampleRate);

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

if (parentPort) {
  parentPort.on('message', async (msg) => {
    const { id, cleanText, voice, speed } = msg || {};
    try {
      const tts = await getTts();
      const t0 = Date.now();
      const rawAudio = await tts.generate(cleanText, { voice, speed });
      const sampleRate = rawAudio.sampling_rate || 24000;
      const wavUint8 = trimSilenceAndEncodeWav(rawAudio.audio, sampleRate);
      const sec = ((Date.now() - t0) / 1000).toFixed(2);
      console.log(`[Kokoro Local q8] Sentence generated in ${sec}s: "${String(cleanText).slice(0, 48)}"`);
      parentPort.postMessage(
        { id, ok: true, wavBytes: wavUint8 },
        [wavUint8.buffer]
      );
    } catch (err) {
      parentPort.postMessage({
        id,
        ok: false,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  });
}
