import { Worker } from 'node:worker_threads';
import { Client } from '@gradio/client';
import {
  DEFAULT_DEEPGRAM_SPEAKER,
  prepareCalmCoachSpeechText,
  resolveDeepgramSpeaker,
} from './deepgramTts.ts';
import type { DeepgramCoachSpeaker } from './deepgramTts.ts';

export type KokoroVoiceId = 'af_bella' | 'am_onyx';

const KOKORO_CPU_VOICE_SPACE = 'ysharma/Make_Custom_Voices_With_KokoroTTS';
const MAX_KOKORO_CACHE = 240;

const SPEAKER_TO_KOKORO_VOICE: Record<DeepgramCoachSpeaker, KokoroVoiceId> = {
  'aura-2-andromeda-en': 'af_bella',
  'aura-2-arcas-en': 'am_onyx',
};

export interface KokoroSynthesisResult {
  audioBase64: string;
  mimeType: string;
  speaker: DeepgramCoachSpeaker;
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
  return withTimeout(
    enqueueLocalKokoro(
      () =>
        new Promise<Buffer>((resolve, reject) => {
          const worker = getLocalKokoroWorker();
          const id = ++localWorkerSeq;
          localWorkerPending.set(id, { resolve, reject });
          worker.postMessage({ id, cleanText, voice, speed });
        })
    ),
    timeoutMs,
    'Synthèse locale Kokoro q8 expirée'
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
    resetSpaceClient(spaceId);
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

export function mapSpeakerToKokoroVoice(speaker: DeepgramCoachSpeaker): KokoroVoiceId {
  return SPEAKER_TO_KOKORO_VOICE[speaker] ?? SPEAKER_TO_KOKORO_VOICE[DEFAULT_DEEPGRAM_SPEAKER];
}

export async function synthesizeWithKokoroTts(options: {
  text: string;
  speaker?: DeepgramCoachSpeaker;
  speed?: number;
  timeoutMs?: number;
}): Promise<KokoroSynthesisResult> {
  const cleanText = prepareCalmCoachSpeechText(options.text).slice(0, 1900);
  if (!cleanText) {
    throw new Error('Texte vocal vide pour Kokoro TTS.');
  }

  const speaker = resolveDeepgramSpeaker(options.speaker);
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

  const timeoutMs = options.timeoutMs ?? 20000;
  const deadlineMs = Date.now() + timeoutMs;
  const errors: string[] = [];
  let buffer: Buffer | null = null;
  let mimeType = 'audio/wav';

  const voiceSpaceBusy = spaceInFlightCount.get(KOKORO_CPU_VOICE_SPACE) ?? 0;
  const preferLocalFirst = voiceSpaceBusy >= 2 && localInFlightCount === 0;

  const tryRemoteVoiceSpace = async (): Promise<{ buffer: Buffer; mimeType: string }> => {
    const remaining = deadlineMs - Date.now();
    if (remaining < 1500) {
      throw new Error('Budget de temps Kokoro distant épuisé.');
    }
    const capMs = Math.min(remaining, 4800);
    const url = await predictOnSpace(
      KOKORO_CPU_VOICE_SPACE,
      '/text_to_speech',
      {
        text: cleanText,
        formula: `1.0 * ${voice}`,
      },
      capMs
    );
    const dlCapMs = Math.min(Math.max(1500, deadlineMs - Date.now()), 3500);
    return downloadAudioFromUrl(url, dlCapMs);
  };

  const tryLocalQ4 = async (): Promise<{ buffer: Buffer; mimeType: string }> => {
    const remaining = deadlineMs - Date.now();
    if (remaining < 2200) {
      throw new Error('Budget de temps local Kokoro épuisé.');
    }
    const localCapMs = Math.min(remaining, 18000);
    const localBuf = await synthesizeLocalKokoro(cleanText, voice, speed, localCapMs);
    return { buffer: localBuf, mimeType: 'audio/wav' };
  };

  const supportsRemoteVoiceSpace = voice !== 'am_onyx';
  const workers = !supportsRemoteVoiceSpace
    ? [tryLocalQ4]
    : preferLocalFirst
      ? [tryLocalQ4, tryRemoteVoiceSpace]
      : [tryRemoteVoiceSpace, tryLocalQ4];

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
  void getSpaceClient(KOKORO_CPU_VOICE_SPACE).catch(() => {
    // Ignore background pre-warm error; lazy connect retries on demand
  });

  // Pre-warm local Kokoro q4 worker ONNX weights in background so am_onyx/fallback stays fast
  void synthesizeLocalKokoro('Hi.', 'am_onyx', 0.94, 25000).catch(() => {
    // Ignore background local warmup failure
  });
}, 250);
