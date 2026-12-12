import { parentPort } from 'node:worker_threads';
import { KokoroTTS } from 'kokoro-js';

const KOKORO_MODEL_ID = 'onnx-community/Kokoro-82M-v1.0-ONNX';

let ttsPromise = null;

function getTts() {
  if (!ttsPromise) {
    ttsPromise = KokoroTTS.from_pretrained(KOKORO_MODEL_ID, {
      dtype: 'q8',
      device: 'cpu',
    }).catch((err) => {
      ttsPromise = null;
      throw err;
    });
  }
  return ttsPromise;
}

if (parentPort) {
  parentPort.on('message', async (msg) => {
    const { id, cleanText, voice, speed } = msg || {};
    try {
      const tts = await getTts();
      const rawAudio = await tts.generate(cleanText, { voice, speed });
      const wavUint8 = new Uint8Array(rawAudio.toWav());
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
