import { Worker } from 'node:worker_threads';
import { stripBracketedTags } from './coachSpeechUtils.ts';

export type SupertonicVoiceId =
  | 'M1'
  | 'M2'
  | 'M3'
  | 'M4'
  | 'M5'
  | 'F1'
  | 'F2'
  | 'F3'
  | 'F4'
  | 'F5';

export const DEFAULT_SUPERTONIC_VOICE: SupertonicVoiceId = 'M1';

const ALLOWED_SUPERTONIC_VOICES: ReadonlySet<string> = new Set([
  'M1',
  'M2',
  'M3',
  'M4',
  'M5',
  'F1',
  'F2',
  'F3',
  'F4',
  'F5',
]);

const LEGACY_SPEAKER_TO_SUPERTONIC: Record<string, SupertonicVoiceId> = {
  'aura-2-apollo-en': 'M4',
  'aura-2-orion-en': 'M2',
  'aura-2-arcas-en': 'M3',
  'aura-2-thalia-en': 'F4',
  'aura-2-andromeda-en': 'F2',
  'aura-2-asteria-en': 'F3',
  'flux-kit-en': 'M1',
  'flux-haley-en': 'F1',
  'flux-sienna-en': 'F2',
};

const MAX_SUPERTONIC_CACHE = 240;

export interface SupertonicSynthesisResult {
  audioBase64: string;
  mimeType: string;
  voice: SupertonicVoiceId;
}

const supertonicAudioCache = new Map<string, SupertonicSynthesisResult>();
let supertonicWorker: Worker | null = null;
let workerSeq = 0;
const workerPending = new Map<
  number,
  { resolve: (buf: Buffer) => void; reject: (err: Error) => void }
>();
let inferenceQueue: Promise<void> = Promise.resolve();

function rejectAllPending(reason: string): void {
  for (const [id, pending] of workerPending.entries()) {
    workerPending.delete(id);
    pending.reject(new Error(reason));
  }
}

function getSupertonicWorker(): Worker {
  if (!supertonicWorker) {
    const worker = new Worker(new URL('./supertonicWorker.mjs', import.meta.url));
    worker.on(
      'message',
      (msg: { id?: number; ok?: boolean; wavBytes?: Uint8Array; error?: string }) => {
        if (typeof msg?.id !== 'number') return;
        const pending = workerPending.get(msg.id);
        if (!pending) return;
        workerPending.delete(msg.id);
        if (msg.ok && msg.wavBytes) {
          pending.resolve(Buffer.from(msg.wavBytes));
        } else {
          pending.reject(new Error(msg.error || 'Erreur worker Supertonic 3.'));
        }
      }
    );
    worker.on('error', (err) => {
      if (supertonicWorker === worker) {
        supertonicWorker = null;
      }
      rejectAllPending(err instanceof Error ? err.message : String(err));
    });
    worker.on('exit', (code) => {
      if (supertonicWorker === worker) {
        supertonicWorker = null;
      }
      if (code !== 0) {
        rejectAllPending(`Worker Supertonic 3 arrêté (code ${code})`);
      }
    });
    supertonicWorker = worker;
  }
  return supertonicWorker;
}

function enqueueSupertonic<T>(task: () => Promise<T>): Promise<T> {
  const next = inferenceQueue.then(task, task);
  inferenceQueue = next.then(
    () => undefined,
    () => undefined
  );
  return next;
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

export function resolveSupertonicVoice(raw: unknown): SupertonicVoiceId {
  if (typeof raw !== 'string') return DEFAULT_SUPERTONIC_VOICE;
  const trimmed = raw.trim();
  const upper = trimmed.toUpperCase();
  if (ALLOWED_SUPERTONIC_VOICES.has(upper)) {
    return upper as SupertonicVoiceId;
  }
  if (trimmed in LEGACY_SPEAKER_TO_SUPERTONIC) {
    return LEGACY_SPEAKER_TO_SUPERTONIC[trimmed];
  }
  if (/^(?:af_|bf_)|(?:Ava|Emma|Aria|Jenny|Sonia)/i.test(trimmed)) {
    return 'F1';
  }
  if (/^(?:am_|bm_)|(?:Andrew|Brian|Guy|Ryan)/i.test(trimmed)) {
    return 'M1';
  }
  return DEFAULT_SUPERTONIC_VOICE;
}

export async function synthesizeWithSupertonic3(options: {
  text: string;
  speaker?: string;
  speed?: number;
  timeoutMs?: number;
}): Promise<SupertonicSynthesisResult> {
  const cleanText = stripBracketedTags(options.text).slice(0, 1900);
  if (!cleanText || !/[A-Za-z0-9]/.test(cleanText)) {
    throw new Error('Texte vocal vide pour Supertonic 3.');
  }

  const voice = resolveSupertonicVoice(options.speaker);
  const speed = 0.86;
  const cacheKey = `${voice}::${speed.toFixed(2)}::${cleanText}`;

  const cached = supertonicAudioCache.get(cacheKey);
  if (cached) {
    return cached;
  }

  const timeoutMs = options.timeoutMs ?? 30000;
  const buffer = await enqueueSupertonic(() =>
    withTimeout(
      new Promise<Buffer>((resolve, reject) => {
        const worker = getSupertonicWorker();
        const id = ++workerSeq;
        workerPending.set(id, { resolve, reject });
        worker.postMessage({ id, cleanText, voice, speed });
      }),
      timeoutMs,
      'Synthèse Supertonic 3 expirée'
    )
  );

  if (!buffer || buffer.length < 128) {
    throw new Error('Flux audio Supertonic 3 vide ou invalide.');
  }

  const result: SupertonicSynthesisResult = {
    audioBase64: `data:audio/wav;base64,${buffer.toString('base64')}`,
    mimeType: 'audio/wav',
    voice,
  };

  if (supertonicAudioCache.size >= MAX_SUPERTONIC_CACHE) {
    const oldestKey = supertonicAudioCache.keys().next().value;
    if (oldestKey !== undefined) {
      supertonicAudioCache.delete(oldestKey);
    }
  }
  supertonicAudioCache.set(cacheKey, result);

  return result;
}

setTimeout(() => {
  void synthesizeWithSupertonic3({
    text: 'Hi.',
    speaker: DEFAULT_SUPERTONIC_VOICE,
    timeoutMs: 45000,
  }).catch((err) => {
    console.warn('[Supertonic 3] Warmup warning:', err instanceof Error ? err.message : String(err));
  });
}, 250);
