const ALLOWED_KOKORO_VOICES = new Set<string>([
  'af_heart',
  'af_alloy',
  'af_aoede',
  'af_bella',
  'af_jessica',
  'af_kore',
  'af_nicole',
  'af_nova',
  'af_river',
  'af_sarah',
  'af_sky',
  'am_adam',
  'am_echo',
  'am_eric',
  'am_fenrir',
  'am_liam',
  'am_michael',
  'am_onyx',
  'am_puck',
  'am_santa',
  'bf_emma',
  'bf_isabella',
  'bf_alice',
  'bf_lily',
  'bm_george',
  'bm_lewis',
  'bm_daniel',
  'bm_fable',
]);

const SPEAKER_TO_KOKORO_VOICE: Record<string, string> = {
  'flux-haley-en': 'af_bella',
  'flux-kit-en': 'am_michael',
  'flux-sienna-en': 'af_bella',
  'en-US-AndrewMultilingualNeural': 'am_michael',
  'en-US-AvaMultilingualNeural': 'af_bella',
  'en-US-BrianMultilingualNeural': 'am_fenrir',
  'en-US-EmmaMultilingualNeural': 'af_heart',
  'en-US-AriaNeural': 'af_sarah',
  'en-US-GuyNeural': 'am_adam',
  'en-US-JennyNeural': 'af_nova',
  'en-GB-SoniaNeural': 'bf_emma',
  'en-GB-RyanNeural': 'bm_george',
};

export function mapSpeakerToBrowserKokoroVoice(speaker: string): string {
  const trimmed = speaker.trim();
  if (ALLOWED_KOKORO_VOICES.has(trimmed)) return trimmed;
  return SPEAKER_TO_KOKORO_VOICE[trimmed] ?? 'am_michael';
}

export interface BrowserKokoroStats {
  status: 'idle' | 'loading' | 'ready' | 'failed';
  loadSeconds: number | null;
  device: string | null;
  dtype: string | null;
  reopened: boolean;
  downloadedFromNetwork: boolean | null;
  error: string | null;
}

const KOKORO_LOADED_ONCE_KEY = 'ec_kokoro_loaded_once';

interface WorkerResponse {
  id: number;
  ok: boolean;
  type?: 'init' | 'generate';
  audioBase64?: string;
  mimeType?: string;
  device?: string;
  dtype?: string;
  loadSeconds?: number;
  downloadedFromNetwork?: boolean;
  error?: string;
}

let worker: Worker | null = null;
let seq = 0;
const pending = new Map<
  number,
  { resolve: (res: WorkerResponse) => void; reject: (err: Error) => void }
>();

let readyState: 'idle' | 'loading' | 'ready' | 'failed' = 'idle';
let initPromise: Promise<void> | null = null;
let currentStats: BrowserKokoroStats = {
  status: 'idle',
  loadSeconds: null,
  device: null,
  dtype: null,
  reopened: false,
  downloadedFromNetwork: null,
  error: null,
};
const statsListeners = new Set<(stats: BrowserKokoroStats) => void>();

function updateStats(patch: Partial<BrowserKokoroStats>): void {
  currentStats = { ...currentStats, ...patch };
  for (const listener of statsListeners) {
    listener(currentStats);
  }
}

export function getBrowserKokoroStats(): BrowserKokoroStats {
  return currentStats;
}

export function subscribeBrowserKokoroStats(
  listener: (stats: BrowserKokoroStats) => void
): () => void {
  statsListeners.add(listener);
  listener(currentStats);
  return () => {
    statsListeners.delete(listener);
  };
}

function resetWorker(reason: string): void {
  if (worker) {
    worker.terminate();
    worker = null;
  }
  for (const [id, entry] of pending.entries()) {
    pending.delete(id);
    entry.reject(new Error(reason));
  }
}

function getWorker(): Worker {
  if (!worker) {
    const w = new Worker('/kokoro-assets/kokoro-worker.js', { type: 'module' });
    w.onmessage = (event: MessageEvent<WorkerResponse>) => {
      const msg = event.data;
      if (!msg || typeof msg.id !== 'number') return;
      const entry = pending.get(msg.id);
      if (!entry) return;
      pending.delete(msg.id);
      if (msg.ok) {
        entry.resolve(msg);
      } else {
        entry.reject(new Error(msg.error || 'Kokoro browser worker error'));
      }
    };
    w.onerror = (event) => {
      const message = event.message || 'Kokoro browser worker failed';
      readyState = 'failed';
      initPromise = null;
      updateStats({ status: 'failed', error: message });
      resetWorker(message);
    };
    worker = w;
  }
  return worker;
}

function sendCommand(payload: Record<string, unknown>): Promise<WorkerResponse> {
  return new Promise<WorkerResponse>((resolve, reject) => {
    const id = ++seq;
    pending.set(id, { resolve, reject });
    getWorker().postMessage({ id, ...payload });
  });
}

export function isBrowserKokoroReady(): boolean {
  return readyState === 'ready';
}

export function initBrowserKokoro(): Promise<void> {
  if (typeof window === 'undefined' || typeof Worker === 'undefined') {
    readyState = 'failed';
    updateStats({ status: 'failed', error: 'Worker unavailable' });
    return Promise.resolve();
  }
  if (readyState === 'ready') return Promise.resolve();
  if (initPromise) return initPromise;

  let hadPriorLoad = false;
  try {
    hadPriorLoad = window.localStorage.getItem(KOKORO_LOADED_ONCE_KEY) === '1';
  } catch {
    hadPriorLoad = false;
  }

  readyState = 'loading';
  updateStats({ status: 'loading', reopened: hadPriorLoad, error: null });
  initPromise = sendCommand({ type: 'init' })
    .then((res) => {
      readyState = 'ready';
      try {
        window.localStorage.setItem(KOKORO_LOADED_ONCE_KEY, '1');
      } catch {
        // Ignore storage write error
      }
      updateStats({
        status: 'ready',
        loadSeconds: typeof res.loadSeconds === 'number' ? res.loadSeconds : null,
        device: res.device || null,
        dtype: res.dtype || null,
        reopened: hadPriorLoad,
        downloadedFromNetwork:
          typeof res.downloadedFromNetwork === 'boolean' ? res.downloadedFromNetwork : null,
        error: null,
      });
    })
    .catch((err) => {
      readyState = 'failed';
      initPromise = null;
      const msg = err instanceof Error ? err.message : String(err);
      updateStats({ status: 'failed', error: msg });
      console.warn('[Kokoro Browser] Initialization failed, server TTS remains active:', err);
    });

  return initPromise;
}

export async function synthesizeBrowserKokoro(
  text: string,
  speaker: string,
  speed: number
): Promise<{ audioBase64: string; mimeType: string }> {
  const cleanText = text.trim();
  if (!cleanText) {
    throw new Error('Texte vide pour Kokoro.');
  }
  const voice = mapSpeakerToBrowserKokoroVoice(speaker);
  const res = await sendCommand({
    type: 'generate',
    text: cleanText,
    voice,
    speed,
  });
  if (!res.audioBase64 || !res.audioBase64.startsWith('data:audio/')) {
    throw new Error('Aucun audio généré par Kokoro.');
  }
  return {
    audioBase64: res.audioBase64,
    mimeType: res.mimeType || 'audio/wav',
  };
}
