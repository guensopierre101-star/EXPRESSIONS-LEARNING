import { Worker } from 'node:worker_threads';
import { Client } from '@gradio/client';
import {
  DEFAULT_COACH_SPEAKER,
  prepareCalmCoachSpeechText,
  resolveCoachSpeaker,
} from './coachSpeechUtils.ts';
import type { CoachVoiceSpeaker } from './coachSpeechUtils.ts';

export type KokoroVoiceId = 'af_bella' | 'am_michael';

export const KOKORO_PAUSED = false;
const KOKORO_CPU_VOICE_SPACE = 'ysharma/Make_Custom_Voices_With_KokoroTTS';
const PAUSE_REMOTE_KOKORO_SPACE = false;
const KOKORO_REMOTE_ONLY = true;
const MAX_KOKORO_CACHE = 240;

const SPEAKER_TO_KOKORO_VOICE: Record<CoachVoiceSpeaker, KokoroVoiceId> = {
  'flux-haley-en': 'af_bella',
  'flux-sienna-en': 'af_bella',
  'flux-kit-en': 'am_michael',
};

export interface KokoroSynthesisResult {
  audioBase64: string;
  mimeType: string;
  speaker: CoachVoiceSpeaker;
  voice: KokoroVoiceId;
}

const kokoroAudioCache = new Map<string, KokoroSynthesisResult>();
let localWorker: Worker | null = null;
let localWorkerSeq = 0;
const localWorkerPending = new Map<
  number,
  { resolve: (buf: Buffer) => void; reject: (err: Error) => void }
>();
let localInferenceQueue: Promise<void> = Promise.resolve();
let localInFlightCount = 0;
const clientPromises = new Map<string, Promise<Client>>();
const spaceInFlightCount = new Map<string, number>();

function rejectAllPendingWorkerRequests(reason: string): void {
  for (const [id, pending] of localWorkerPending.entries()) {
    localWorkerPending.delete(id);
    pending.reject(new Error(reason));
  }
}

function getLocalKokoroWorker(): Worker {
  if (!localWorker) {
    const worker = new Worker(new URL('./kokoroLocalWorker.mjs', import.meta.url));
    worker.on(
      'message',
      (msg: { id?: number; ok?: boolean; wavBytes?: Uint8Array; error?: string }) => {
        if (typeof msg?.id !== 'number') return;
        const pending = localWorkerPending.get(msg.id);
        if (!pending) return;
        localWorkerPending.delete(msg.id);
        if (msg.ok && msg.wavBytes) {
          pending.resolve(Buffer.from(msg.wavBytes));
        } else {
          pending.reject(new Error(msg.error || 'Erreur worker local Kokoro q8'));
        }
      }
    );
    worker.on('error', (err) => {
      if (localWorker === worker) {
        localWorker = null;
      }
      rejectAllPendingWorkerRequests(err instanceof Error ? err.message : String(err));
    });
    worker.on('exit', (code) => {
      if (localWorker === worker) {
        localWorker = null;
      }
      if (code !== 0) {
        rejectAllPendingWorkerRequests(`Worker local Kokoro arrêté (code ${code})`);
      }
    });
    localWorker = worker;
  }
  return localWorker;
}

function enqueueLocalKokoro<T>(task: () => Promise<T>): Promise<T> {
  localInFlightCount += 1;
  const next = localInferenceQueue.then(task, task);
  localInferenceQueue = next.then(
    () => undefined,
    () => undefined
  );
  return next.finally(() => {
    localInFlightCount = Math.max(0, localInFlightCount - 1);
  });
}

function getSpaceClient(spaceId: string): Promise<Client> {
  let pending = clientPromises.get(spaceId);
  if (!pending) {
    pending = Client.connect(spaceId).catch((err) => {
      clientPromises.delete(spaceId);
      throw err;
    });
    clientPromises.set(spaceId, pending);
  }
  return pending;
}

function resetSpaceClient(spaceId: string): void {
  clientPromises.delete(spaceId);
}

function withTimeout<T>(promise: Promise<T>, timeoutMs: number, label: string): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | null = null;
  const timeoutPromise = new Promise<never>((_resolve, reject) => {
    timer = setTimeout(() => {
      reject(new Error(`${label} (timeout ${timeoutMs}ms)`));
    }, timeoutMs);
  });
  return Promise.race([promise, timeoutPromise]).finally(() => {
    if (timer !== null) {
      clearTimeout(timer);
    }
  });
}

async function synthesizeLocalKokoro(
  cleanText: string,
  voice: KokoroVoiceId,
  speed: number,
  timeoutMs: number
): Promise<Buffer> {
  return enqueueLocalKokoro(() =>
    withTimeout(
      new Promise<Buffer>((resolve, reject) => {
        const worker = getLocalKokoroWorker();
        const id = ++localWorkerSeq;
        localWorkerPending.set(id, { resolve, reject });
        worker.postMessage({ id, cleanText, voice, speed });
      }),
      timeoutMs,
      'Synthèse locale Kokoro q8 expirée'
    )
  );
}

async function predictOnSpace(
  spaceId: string,
  endpoint: string,
  params: Record<string, unknown>,
  timeoutMs: number
): Promise<string> {
  spaceInFlightCount.set(spaceId, (spaceInFlightCount.get(spaceId) ?? 0) + 1);
  try {
    const client = await withTimeout(
      getSpaceClient(spaceId),
      Math.min(timeoutMs, 10000),
      `Connexion ${spaceId} expirée`
    );
    const prediction = await withTimeout(
      client.predict(endpoint, params),
      timeoutMs,
      `Synthèse ${spaceId} expirée`
    );
    const dataArr = Array.isArray(prediction?.data) ? prediction.data : [];
    const fileData = dataArr[0] as { url?: string } | undefined;
    const fileUrl = typeof fileData?.url === 'string' ? fileData.url : undefined;
    if (!fileUrl) {
      throw new Error(`Aucun flux audio retourné par ${spaceId}.`);
    }
    return fileUrl;
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    if (!/expirée|timeout/i.test(msg)) {
      resetSpaceClient(spaceId);
    }
    throw err;
  } finally {
    spaceInFlightCount.set(spaceId, Math.max(0, (spaceInFlightCount.get(spaceId) ?? 1) - 1));
  }
}

function detectAudioMimeFromBuffer(buffer: Buffer, headerType: string): string | null {
  if (
    buffer.length >= 12 &&
    buffer.subarray(0, 4).toString('ascii') === 'RIFF' &&
    buffer.subarray(8, 12).toString('ascii') === 'WAVE'
  ) {
    return 'audio/wav';
  }
  if (buffer.length >= 4 && buffer.subarray(0, 4).toString('ascii') === 'fLaC') {
    return 'audio/flac';
  }
  if (buffer.length >= 4 && buffer.subarray(0, 4).toString('ascii') === 'OggS') {
    return 'audio/ogg';
  }
  if (
    buffer.length >= 3 &&
    (buffer.subarray(0, 3).toString('ascii') === 'ID3' ||
      (buffer[0] === 0xff && (buffer[1] & 0xe0) === 0xe0))
  ) {
    return 'audio/mpeg';
  }
  const cleanHeader = headerType.split(';')[0].trim().toLowerCase();
  if (cleanHeader.startsWith('audio/')) {
    return cleanHeader;
  }
  return null;
}

async function downloadAudioFromUrl(
  fileUrl: string,
  timeoutMs: number
): Promise<{ buffer: Buffer; mimeType: string }> {
  const audioResponse = await fetch(fileUrl, {
    signal: AbortSignal.timeout(timeoutMs),
  });
  if (!audioResponse.ok) {
    throw new Error(`Téléchargement audio Kokoro (${audioResponse.status})`);
  }

  const buffer = Buffer.from(await audioResponse.arrayBuffer());
  const mimeType = detectAudioMimeFromBuffer(
    buffer,
    audioResponse.headers.get('content-type') || ''
  );
  if (!mimeType || buffer.length < 128) {
    throw new Error('Réponse audio Kokoro non valide.');
  }

  return { buffer, mimeType };
}

function trimPcmWavSilence(buffer: Buffer): Buffer {
  if (
    buffer.length < 44 ||
    buffer.toString('ascii', 0, 4) !== 'RIFF' ||
    buffer.toString('ascii', 8, 12) !== 'WAVE'
  ) {
    return buffer;
  }

  let offset = 12;
  let fmtOffset = -1;
  let fmtSize = 0;
  let dataOffset = -1;
  let dataSize = 0;

  while (offset + 8 <= buffer.length) {
    const chunkId = buffer.toString('ascii', offset, offset + 4);
    const chunkSize = buffer.readUInt32LE(offset + 4);
    const bodyOffset = offset + 8;
    if (bodyOffset > buffer.length) break;

    if (chunkId === 'fmt ') {
      fmtOffset = bodyOffset;
      fmtSize = Math.min(chunkSize, buffer.length - bodyOffset);
    } else if (chunkId === 'data') {
      dataOffset = bodyOffset;
      dataSize = Math.min(chunkSize, buffer.length - bodyOffset);
      break;
    }

    const paddedSize = chunkSize + (chunkSize & 1);
    offset = bodyOffset + paddedSize;
  }

  if (fmtOffset < 0 || fmtSize < 16 || dataOffset < 0 || dataSize < 4) {
    return buffer;
  }

  const audioFormat = buffer.readUInt16LE(fmtOffset);
  const numChannels = buffer.readUInt16LE(fmtOffset + 2);
  const sampleRate = buffer.readUInt32LE(fmtOffset + 4);
  const bitsPerSample = buffer.readUInt16LE(fmtOffset + 14);

  if (audioFormat !== 1 || bitsPerSample !== 16 || numChannels < 1 || sampleRate < 8000) {
    return buffer;
  }

  const blockAlign = numChannels * 2;
  const numFrames = Math.floor(dataSize / blockAlign);
  if (numFrames < 16) {
    return buffer;
  }

  const framePeak = (frameIdx: number): number => {
    const base = dataOffset + frameIdx * blockAlign;
    let peak = 0;
    for (let ch = 0; ch < numChannels; ch += 1) {
      const sampleAbs = Math.abs(buffer.readInt16LE(base + ch * 2));
      if (sampleAbs > peak) peak = sampleAbs;
    }
    return peak;
  };

  const findBounds = (threshold: number): [number, number] => {
    let start = 0;
    let end = numFrames - 1;
    while (start < numFrames && framePeak(start) <= threshold) start += 1;
    while (end > start && framePeak(end) <= threshold) end -= 1;
    return [start, end];
  };

  let [startFrame, endFrame] = findBounds(260);
  if (startFrame >= endFrame) {
    [startFrame, endFrame] = findBounds(50);
  }
  if (startFrame >= endFrame) {
    return buffer;
  }

  const prePad = Math.round(sampleRate * 0.015);
  const postPad = Math.round(sampleRate * 0.02);
  const sliceStart = Math.max(0, startFrame - prePad);
  const sliceEnd = Math.min(numFrames, endFrame + 1 + postPad);
  if (sliceStart === 0 && sliceEnd === numFrames) {
    return buffer;
  }

  const trimmedFrames = sliceEnd - sliceStart;
  const trimmedDataBytes = trimmedFrames * blockAlign;
  const out = Buffer.allocUnsafe(44 + trimmedDataBytes);

  out.write('RIFF', 0, 'ascii');
  out.writeUInt32LE(36 + trimmedDataBytes, 4);
  out.write('WAVE', 8, 'ascii');
  out.write('fmt ', 12, 'ascii');
  out.writeUInt32LE(16, 16);
  out.writeUInt16LE(1, 20);
  out.writeUInt16LE(numChannels, 22);
  out.writeUInt32LE(sampleRate, 24);
  out.writeUInt32LE(sampleRate * blockAlign, 28);
  out.writeUInt16LE(blockAlign, 32);
  out.writeUInt16LE(16, 34);
  out.write('data', 36, 'ascii');
  out.writeUInt32LE(trimmedDataBytes, 40);

  const srcStartByte = dataOffset + sliceStart * blockAlign;
  const srcEndByte = srcStartByte + trimmedDataBytes;
  buffer.copy(out, 44, srcStartByte, srcEndByte);

  const fadeFrames = Math.min(Math.round(sampleRate * 0.004), Math.floor(trimmedFrames / 4));
  for (let i = 0; i < fadeFrames; i += 1) {
    const gain = i / fadeFrames;
    const headBase = 44 + i * blockAlign;
    const tailBase = 44 + (trimmedFrames - 1 - i) * blockAlign;
    for (let ch = 0; ch < numChannels; ch += 1) {
      const h = Math.round(out.readInt16LE(headBase + ch * 2) * gain);
      out.writeInt16LE(Math.max(-32768, Math.min(32767, h)), headBase + ch * 2);
      const t = Math.round(out.readInt16LE(tailBase + ch * 2) * gain);
      out.writeInt16LE(Math.max(-32768, Math.min(32767, t)), tailBase + ch * 2);
    }
  }

  return out;
}

export function mapSpeakerToKokoroVoice(speaker: CoachVoiceSpeaker): KokoroVoiceId {
  return SPEAKER_TO_KOKORO_VOICE[speaker] ?? SPEAKER_TO_KOKORO_VOICE[DEFAULT_COACH_SPEAKER];
}

export async function synthesizeWithKokoroTts(options: {
  text: string;
  speaker?: CoachVoiceSpeaker;
  speed?: number;
  timeoutMs?: number;
}): Promise<KokoroSynthesisResult> {
  if (KOKORO_PAUSED) {
    throw new Error('Kokoro est actuellement en pause.');
  }
  const cleanText = prepareCalmCoachSpeechText(options.text).slice(0, 1900);
  if (!cleanText || !/[A-Za-z0-9]/.test(cleanText)) {
    throw new Error('Texte vocal vide pour Kokoro TTS.');
  }

  const speaker = resolveCoachSpeaker(options.speaker);
  const voice = mapSpeakerToKokoroVoice(speaker);
  const speed =
    typeof options.speed === 'number' && Number.isFinite(options.speed)
      ? Math.max(0.5, Math.min(2.0, options.speed))
      : 0.9;
  const cacheKey = `${voice}::${speed.toFixed(2)}::${cleanText}`;

  const cached = kokoroAudioCache.get(cacheKey);
  if (cached) {
    return cached;
  }

  const timeoutMs = options.timeoutMs ?? 45000;
  const deadlineMs = Date.now() + timeoutMs;
  const errors: string[] = [];
  let buffer: Buffer | null = null;
  let mimeType = 'audio/wav';

  const voiceSpaceBusy = spaceInFlightCount.get(KOKORO_CPU_VOICE_SPACE) ?? 0;
  const preferLocalFirst = voiceSpaceBusy >= 1 && localInFlightCount === 0;

  const tryRemoteVoiceSpace = async (): Promise<{ buffer: Buffer; mimeType: string }> => {
    const remaining = deadlineMs - Date.now();
    if (remaining < 1500) {
      throw new Error('Budget de temps Kokoro distant épuisé.');
    }
    const capMs = Math.min(remaining, 15000);
    const url = await predictOnSpace(
      KOKORO_CPU_VOICE_SPACE,
      '/text_to_speech',
      {
        text: cleanText,
        formula: `1.0 * ${voice}`,
      },
      capMs
    );
    const dlCapMs = Math.min(Math.max(2000, deadlineMs - Date.now()), 5000);
    return downloadAudioFromUrl(url, dlCapMs);
  };

  const tryLocalQ8 = async (): Promise<{ buffer: Buffer; mimeType: string }> => {
    const remaining = deadlineMs - Date.now();
    if (remaining < 2200) {
      throw new Error('Budget de temps local Kokoro q8 épuisé.');
    }
    const localCapMs = Math.min(remaining, 35000);
    const localBuf = await synthesizeLocalKokoro(cleanText, voice, speed, localCapMs);
    return { buffer: localBuf, mimeType: 'audio/wav' };
  };

  const workers = KOKORO_REMOTE_ONLY
    ? [tryRemoteVoiceSpace]
    : PAUSE_REMOTE_KOKORO_SPACE
      ? [tryLocalQ8]
      : preferLocalFirst
        ? [tryLocalQ8, tryRemoteVoiceSpace]
        : [tryRemoteVoiceSpace, tryLocalQ8];

  for (const worker of workers) {
    if (buffer) break;
    if (deadlineMs - Date.now() < 1200) break;
    try {
      const out = await worker();
      buffer = out.buffer;
      mimeType = out.mimeType;
    } catch (err) {
      errors.push(err instanceof Error ? err.message : String(err));
    }
  }

  if (!buffer || buffer.length < 128) {
    throw new Error(errors[errors.length - 1] || 'Flux audio Kokoro vide ou invalide.');
  }

  if (mimeType === 'audio/wav') {
    buffer = trimPcmWavSilence(buffer);
  }

  const result: KokoroSynthesisResult = {
    audioBase64: `data:${mimeType};base64,${buffer.toString('base64')}`,
    mimeType,
    speaker,
    voice,
  };

  if (kokoroAudioCache.size >= MAX_KOKORO_CACHE) {
    const oldestKey = kokoroAudioCache.keys().next().value;
    if (oldestKey !== undefined) {
      kokoroAudioCache.delete(oldestKey);
    }
  }
  kokoroAudioCache.set(cacheKey, result);

  return result;
}

setTimeout(() => {
  if (KOKORO_PAUSED) return;
  if (!PAUSE_REMOTE_KOKORO_SPACE) {
    void getSpaceClient(KOKORO_CPU_VOICE_SPACE).catch(() => {
      // Ignore background pre-connect error; lazy connect retries on demand
    });
  }

  if (!KOKORO_REMOTE_ONLY) {
    void synthesizeLocalKokoro('Hi.', 'am_michael', 0.94, 30000).catch(() => {
      // Ignore background local warmup failure
    });
  }
}, 250);
