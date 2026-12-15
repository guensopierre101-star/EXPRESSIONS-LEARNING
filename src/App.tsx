import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react';
import type { User } from 'firebase/auth';
import {
  ArrowLeft,
  Check,
  ChevronDown,
  ChevronUp,
  Clock,
  Copy,
  History,
  KeyRound,
  Loader2,
  LogIn,
  LogOut,
  Mic,
  Pause,
  Play,
  RotateCcw,
  ShieldCheck,
  SlidersHorizontal,
  Square,
  Trash2,
  UserX,
  Volume2,
  X,
} from 'lucide-react';
import {
  ADMIN_EMAIL,
  buildPracticeEntryId,
  clearCloudPracticeHistory,
  deleteAccessRequestRecord,
  deleteCloudPracticeEntry,
  ensureUserAccessProfile,
  isAdminUser,
  loadCloudPracticeHistory,
  loadUserApiKeys,
  recordCloudPractice,
  saveUserApiKeys,
  signInWithGoogle,
  signOutUser,
  subscribeAllAccessRequests,
  subscribeAuthState,
  subscribeUserAccessStatus,
  syncLocalHistoryToCloud,
  updateUserAccessStatus,
  type AccessRequestRecord,
  type AccessStatus,
  type ApiKeyService,
  type PracticeHistoryItem,
  type UserApiKeys,
} from './firebase';

type CoachSpeakerId =
  | 'aura-2-thalia-en'
  | 'aura-2-orion-en'
  | 'aura-2-apollo-en'
  | 'aura-2-andromeda-en'
  | 'aura-2-arcas-en'
  | 'aura-2-asteria-en';
type VoiceEngine = 'kokoro' | 'edge-neural' | 'deepgram-aura-2';

const MIN_PLAYBACK_RATE = 0.5;
const MAX_PLAYBACK_RATE = 2;
const PLAYBACK_RATE_STEP = 0.01;
const PLAYBACK_RATE_STORAGE_KEY = 'expression_coach_playback_rate';

function clampPlaybackRate(rate: number): number {
  if (!Number.isFinite(rate)) return 1;
  const stepped = Math.round(rate * 100) / 100;
  return Math.max(MIN_PLAYBACK_RATE, Math.min(MAX_PLAYBACK_RATE, Number(stepped.toFixed(2))));
}

function formatPlaybackRate(rate: number): string {
  const clean = clampPlaybackRate(rate);
  return Number.isInteger(clean) ? `${clean}x` : `${Number(clean.toFixed(2))}x`;
}

function readSavedPlaybackRate(): number {
  try {
    const raw = window.localStorage.getItem(PLAYBACK_RATE_STORAGE_KEY);
    if (!raw) return 1;
    return clampPlaybackRate(Number(raw));
  } catch {
    return 1;
  }
}

interface CoachSentence {
  text: string;
  audioBase64?: string;
  mimeType?: string;
  cachedSpeaker?: CoachSpeakerId;
  cachedSpeed?: number;
}

interface CoachPayload {
  engine: VoiceEngine;
  speaker: CoachSpeakerId;
  fullAudioBase64?: string;
  fullMimeType?: string;
  sentences: CoachSentence[];
  error?: string;
}

interface CachedSentenceAudio {
  audioBase64: string;
  mimeType?: string;
  engine: VoiceEngine;
}

interface CoachScriptPayload {
  transcript?: string;
  script?: string;
  speaker?: CoachSpeakerId;
  error?: string;
  sttFallbackSuggested?: boolean;
  timings?: {
    transcriptionMs?: number;
    correctionMs?: number;
  };
}

interface PracticeTimings {
  transcriptionMs?: number;
  correctionMs?: number;
  firstAudioMs?: number;
  totalMs?: number;
}

function buildSentenceCacheKey(
  targetSpeaker: CoachSpeakerId,
  text: string,
  speed: number
): string {
  return `${targetSpeaker}::${speed.toFixed(2)}::${text}`;
}

interface BrowserSpeechRecognitionResultItem {
  transcript?: string;
}

interface BrowserSpeechRecognitionEvent {
  results: ArrayLike<ArrayLike<BrowserSpeechRecognitionResultItem>>;
}

interface BrowserSpeechRecognitionErrorEvent {
  error?: string;
}

interface BrowserSpeechRecognition {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  maxAlternatives: number;
  onresult: ((event: BrowserSpeechRecognitionEvent) => void) | null;
  onerror: ((event: BrowserSpeechRecognitionErrorEvent) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
  abort: () => void;
}

type SpeechRecognitionCtor = new () => BrowserSpeechRecognition;

function getSpeechRecognitionConstructor(): SpeechRecognitionCtor | null {
  if (typeof window === 'undefined') return null;
  const win = window as unknown as {
    SpeechRecognition?: SpeechRecognitionCtor;
    webkitSpeechRecognition?: SpeechRecognitionCtor;
  };
  return win.SpeechRecognition || win.webkitSpeechRecognition || null;
}

function formatVoiceEngineLabel(engine: VoiceEngine): string {
  if (engine === 'kokoro') return 'Kokoro';
  if (engine === 'deepgram-aura-2') return 'Aura-2';
  return 'Edge';
}

const DEFAULT_SPEAKER: CoachSpeakerId = 'aura-2-apollo-en';
const SPEAKER_STORAGE_KEY = 'expression_coach_speaker';
const LEGACY_SPEAKER_STORAGE_KEY = 'expression_coach_qwen_speaker';
const HISTORY_STORAGE_KEY = 'expression_coach_practice_history';
const MAX_HISTORY_ITEMS = 50;

const SPEAKER_OPTIONS: Array<{
  id: CoachSpeakerId;
  name: string;
  tag: string;
  description: string;
}> = [
  {
    id: 'aura-2-thalia-en',
    name: 'Thalia',
    tag: 'Female',
    description: 'Clear, Confident & Expressive',
  },
  {
    id: 'aura-2-orion-en',
    name: 'Orion',
    tag: 'Male',
    description: 'Deep, Warm & Confident',
  },
  {
    id: 'aura-2-apollo-en',
    name: 'Apollo',
    tag: 'Male',
    description: 'Calm & Clear',
  },
  {
    id: 'aura-2-andromeda-en',
    name: 'Andromeda',
    tag: 'Female',
    description: 'Warm & Conversational',
  },
  {
    id: 'aura-2-arcas-en',
    name: 'Arcas',
    tag: 'Male',
    description: 'Smooth & Deep',
  },
  {
    id: 'aura-2-asteria-en',
    name: 'Asteria',
    tag: 'Female',
    description: 'Bright & Articulate',
  },
];

const SPEED_MARKS: readonly number[] = [0.5, 1, 1.5, 2];

function readSavedSpeaker(): CoachSpeakerId {
  try {
    const saved =
      window.localStorage.getItem(SPEAKER_STORAGE_KEY) ||
      window.localStorage.getItem(LEGACY_SPEAKER_STORAGE_KEY);
    if (saved && SPEAKER_OPTIONS.some((opt) => opt.id === saved)) {
      return saved as CoachSpeakerId;
    }
    if (saved === 'Ryan') return 'aura-2-apollo-en';
    if (saved === 'Vivian') return 'aura-2-thalia-en';
    if (saved === 'Serena') return 'aura-2-andromeda-en';
  } catch {
    // Ignore storage access errors
  }
  return DEFAULT_SPEAKER;
}

function getHistoryStorageKey(uid: string): string {
  return `${HISTORY_STORAGE_KEY}_${uid}`;
}

function clearLegacySharedLocalHistory(): void {
  try {
    window.localStorage.removeItem(HISTORY_STORAGE_KEY);
  } catch {
    // Ignore storage access errors
  }
}

function readLocalHistory(uid: string | null | undefined): PracticeHistoryItem[] {
  if (!uid) return [];
  try {
    const raw = window.localStorage.getItem(getHistoryStorageKey(uid));
    if (!raw) return [];
    const parsed = JSON.parse(raw) as unknown;
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter(
        (item): item is PracticeHistoryItem =>
          Boolean(item) &&
          typeof item === 'object' &&
          typeof (item as PracticeHistoryItem).expression === 'string' &&
          (item as PracticeHistoryItem).expression.trim().length > 0
      )
      .slice(0, MAX_HISTORY_ITEMS);
  } catch {
    return [];
  }
}

function saveLocalHistory(uid: string | null | undefined, items: PracticeHistoryItem[]): void {
  if (!uid) return;
  try {
    window.localStorage.setItem(
      getHistoryStorageKey(uid),
      JSON.stringify(items.slice(0, MAX_HISTORY_ITEMS))
    );
  } catch {
    // Ignore storage write errors
  }
}

function formatTime(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return '0:00';
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${s.toString().padStart(2, '0')}`;
}

const TARGET_STT_SAMPLE_RATE = 16000;

function encodePcm16MonoWavBase64(samples: Float32Array, sampleRate: number): string {
  const dataLength = samples.length * 2;
  const buffer = new ArrayBuffer(44 + dataLength);
  const view = new DataView(buffer);

  const writeAscii = (offset: number, value: string) => {
    for (let i = 0; i < value.length; i += 1) {
      view.setUint8(offset + i, value.charCodeAt(i));
    }
  };

  writeAscii(0, 'RIFF');
  view.setUint32(4, 36 + dataLength, true);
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
  view.setUint32(40, dataLength, true);

  let offset = 44;
  for (let i = 0; i < samples.length; i += 1) {
    const clamped = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
    offset += 2;
  }

  const bytes = new Uint8Array(buffer);
  const chunkSize = 0x8000;
  let binary = '';
  for (let i = 0; i < bytes.length; i += chunkSize) {
    const slice = bytes.subarray(i, Math.min(i + chunkSize, bytes.length));
    binary += String.fromCharCode(...slice);
  }
  return window.btoa(binary);
}

async function blobToRawBase64(blob: Blob): Promise<string> {
  return new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onloadend = () => {
      const result = typeof reader.result === 'string' ? reader.result : '';
      const commaIdx = result.indexOf(',');
      const b64 = commaIdx >= 0 ? result.slice(commaIdx + 1) : result;
      if (!b64) {
        reject(new Error('Impossible de lire votre enregistrement audio.'));
        return;
      }
      resolve(b64);
    };
    reader.onerror = () => reject(new Error('Impossible de lire votre enregistrement audio.'));
    reader.readAsDataURL(blob);
  });
}

async function prepareRecordedAudioPayload(
  audioBlob: Blob
): Promise<{ audioBase64: string; mimeType: string }> {
  const AudioCtx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
  const OfflineCtx =
    window.OfflineAudioContext ||
    (window as unknown as { webkitOfflineAudioContext?: typeof OfflineAudioContext })
      .webkitOfflineAudioContext;

  if (!AudioCtx || !OfflineCtx) {
    return {
      audioBase64: await blobToRawBase64(audioBlob),
      mimeType: audioBlob.type || 'audio/webm',
    };
  }

  let decodeCtx: AudioContext | null = null;
  try {
    const rawArrayBuf = await audioBlob.arrayBuffer();
    decodeCtx = new AudioCtx();
    const decoded = await decodeCtx.decodeAudioData(rawArrayBuf.slice(0));

    const targetLength = Math.max(1, Math.ceil(decoded.duration * TARGET_STT_SAMPLE_RATE));
    const offlineCtx = new OfflineCtx(1, targetLength, TARGET_STT_SAMPLE_RATE);
    const source = offlineCtx.createBufferSource();
    source.buffer = decoded;
    source.connect(offlineCtx.destination);
    source.start(0);

    const rendered = await offlineCtx.startRendering();
    const channelData = rendered.getChannelData(0);

    let peak = 0;
    for (let i = 0; i < channelData.length; i += 1) {
      const abs = Math.abs(channelData[i]);
      if (abs > peak) peak = abs;
    }

    if (peak < 0.015) {
      throw new Error(
        'USER_SILENCE:Aucun son détecté. Parlez clairement en anglais près du micro avant d’arrêter.'
      );
    }

    const trimThreshold = Math.min(0.006, peak * 0.025);
    let firstActive = 0;
    while (firstActive < channelData.length && Math.abs(channelData[firstActive]) < trimThreshold) {
      firstActive += 1;
    }
    let lastActive = channelData.length - 1;
    while (lastActive > firstActive && Math.abs(channelData[lastActive]) < trimThreshold) {
      lastActive -= 1;
    }

    const leadingPad = Math.round(0.4 * TARGET_STT_SAMPLE_RATE);
    const trailingPad = Math.round(0.35 * TARGET_STT_SAMPLE_RATE);
    const startIdx = Math.max(0, firstActive - leadingPad);
    const endIdx = Math.min(channelData.length, lastActive + trailingPad);
    const trimmed = channelData.subarray(startIdx, endIdx);

    if (trimmed.length < Math.round(0.35 * TARGET_STT_SAMPLE_RATE)) {
      throw new Error(
        'USER_SILENCE:Enregistrement trop court. Parlez en anglais pendant au moins une seconde avant d’arrêter.'
      );
    }

    const outputSamples = new Float32Array(trimmed.length);
    const gain = peak > 0 && peak < 0.35 ? Math.min(4, 0.55 / peak) : 1;
    for (let i = 0; i < trimmed.length; i += 1) {
      outputSamples[i] = Math.max(-1, Math.min(1, trimmed[i] * gain));
    }

    return {
      audioBase64: encodePcm16MonoWavBase64(outputSamples, TARGET_STT_SAMPLE_RATE),
      mimeType: 'audio/wav',
    };
  } catch (err) {
    const msg = err instanceof Error ? err.message : '';
    if (msg.startsWith('USER_SILENCE:')) {
      throw new Error(msg.slice('USER_SILENCE:'.length));
    }
    return {
      audioBase64: await blobToRawBase64(audioBlob),
      mimeType: audioBlob.type || 'audio/webm',
    };
  } finally {
    if (decodeCtx) {
      void decodeCtx.close().catch(() => {
        // Ignore decode AudioContext close error
      });
    }
  }
}

function splitCoachingParagraphsToSentences(script: string): string[] {
  const cleaned = script.replace(/\r\n/g, '\n').replace(/\s+/g, ' ').trim();
  if (!cleaned) return [];

  const rawSentences = cleaned
    .split(/(?<!\b\d)(?<=[.!?])(?<!\.\.\.)\s+/)
    .map((s) => s.trim())
    .filter((s) => s.length > 1);

  const chunks: string[] = [];
  for (const sentence of rawSentences) {
    if (sentence.length <= 200) {
      chunks.push(sentence);
      continue;
    }
    const subParts = sentence
      .split(/(?<=[,;])\s+/)
      .map((p) => p.trim())
      .filter((p) => p.length > 1);
    if (subParts.length > 1) {
      chunks.push(...subParts);
    } else {
      chunks.push(sentence);
    }
  }
  return chunks;
}

const API_KEY_FIELDS: {
  id: ApiKeyService;
  label: string;
  hint: string;
  url: string;
  urlLabel: string;
  required: boolean;
}[] = [
  {
    id: 'gemini',
    label: 'Gemini',
    hint: 'Cerveau principal et transcription.',
    url: 'https://aistudio.google.com/apikey',
    urlLabel: 'aistudio.google.com/apikey',
    required: true,
  },
  {
    id: 'groq',
    label: 'Groq',
    hint: 'Cerveau de secours rapide et transcription.',
    url: 'https://console.groq.com/keys',
    urlLabel: 'console.groq.com/keys',
    required: false,
  },
  {
    id: 'deepgram',
    label: 'Deepgram',
    hint: 'Voix Aura-2 en 2e secours (après Edge).',
    url: 'https://console.deepgram.com',
    urlLabel: 'console.deepgram.com',
    required: false,
  },
  {
    id: 'nvidia',
    label: 'NVIDIA NIM',
    hint: 'Dernier secours si Gemini et Groq sont saturés.',
    url: 'https://build.nvidia.com',
    urlLabel: 'build.nvidia.com',
    required: false,
  },
];

type BrainChoice = 'gemini' | 'groq' | 'nvidia';
type VoiceChoice = 'kokoro' | 'edge-neural' | 'deepgram-aura-2';

const EDGE_VOICE_OPTIONS: { id: string; name: string; tag: string }[] = [
  { id: 'en-US-JennyNeural', name: 'Jenny', tag: 'Femme · Américain' },
  { id: 'en-US-AriaNeural', name: 'Aria', tag: 'Femme · Américain' },
  { id: 'en-US-AvaNeural', name: 'Ava', tag: 'Femme · Américain' },
  { id: 'en-US-EmmaNeural', name: 'Emma', tag: 'Femme · Américain' },
  { id: 'en-US-MichelleNeural', name: 'Michelle', tag: 'Femme · Américain' },
  { id: 'en-US-AvaMultilingualNeural', name: 'Ava Multilingual', tag: 'Femme · Américain' },
  { id: 'en-US-EmmaMultilingualNeural', name: 'Emma Multilingual', tag: 'Femme · Américain' },
  { id: 'en-GB-SoniaNeural', name: 'Sonia', tag: 'Femme · Britannique' },
  { id: 'en-GB-LibbyNeural', name: 'Libby', tag: 'Femme · Britannique' },
  { id: 'en-AU-NatashaNeural', name: 'Natasha', tag: 'Femme · Australien' },
  { id: 'en-US-GuyNeural', name: 'Guy', tag: 'Homme · Américain' },
  { id: 'en-US-AndrewNeural', name: 'Andrew', tag: 'Homme · Américain' },
  { id: 'en-US-BrianNeural', name: 'Brian', tag: 'Homme · Américain' },
  { id: 'en-US-ChristopherNeural', name: 'Christopher', tag: 'Homme · Américain' },
  { id: 'en-US-EricNeural', name: 'Eric', tag: 'Homme · Américain' },
  { id: 'en-US-RogerNeural', name: 'Roger', tag: 'Homme · Américain' },
  { id: 'en-US-SteffanNeural', name: 'Steffan', tag: 'Homme · Américain' },
  { id: 'en-US-AndrewMultilingualNeural', name: 'Andrew Multilingual', tag: 'Homme · Américain' },
  { id: 'en-US-BrianMultilingualNeural', name: 'Brian Multilingual', tag: 'Homme · Américain' },
  { id: 'en-GB-RyanNeural', name: 'Ryan', tag: 'Homme · Britannique' },
  { id: 'en-GB-ThomasNeural', name: 'Thomas', tag: 'Homme · Britannique' },
];

interface EnginePrefs {
  preferredEdgeVoice: string;
  auto: boolean;
  brain: BrainChoice;
  voice: VoiceChoice;
}

const ENGINE_PREFS_STORAGE_KEY = 'expression_coach_engines';
const DEFAULT_ENGINE_PREFS: EnginePrefs = {
  auto: true,
  brain: 'gemini',
  voice: 'edge-neural',
  preferredEdgeVoice: 'en-US-EmmaMultilingualNeural',
};

const BRAIN_OPTIONS: { id: BrainChoice; name: string; hint: string; key: ApiKeyService }[] = [
  { id: 'gemini', name: 'Gemini', hint: 'Principal · Précis', key: 'gemini' },
  { id: 'groq', name: 'Groq', hint: 'Secours rapide', key: 'groq' },
  { id: 'nvidia', name: 'NVIDIA NIM', hint: 'Modèles ouverts', key: 'nvidia' },
];

const VOICE_OPTIONS: { id: VoiceChoice; name: string; hint: string; key: ApiKeyService | null }[] = [
  { id: 'kokoro', name: 'Kokoro', hint: 'Dernier secours', key: null },
  { id: 'edge-neural', name: 'Edge Neural', hint: 'Principal · Gratuit', key: null },
  { id: 'deepgram-aura-2', name: 'Deepgram Aura-2', hint: '2e secours', key: 'deepgram' },
];

function readEnginePrefs(): EnginePrefs {
  try {
    const raw = window.localStorage.getItem(ENGINE_PREFS_STORAGE_KEY);
    if (!raw) return DEFAULT_ENGINE_PREFS;
    const parsed = JSON.parse(raw) as Partial<EnginePrefs>;
    return {
      auto: parsed.auto !== false,
      preferredEdgeVoice: EDGE_VOICE_OPTIONS.some((o) => o.id === parsed.preferredEdgeVoice)
        ? (parsed.preferredEdgeVoice as string)
        : DEFAULT_ENGINE_PREFS.preferredEdgeVoice,
      brain: BRAIN_OPTIONS.some((o) => o.id === parsed.brain)
        ? (parsed.brain as BrainChoice)
        : DEFAULT_ENGINE_PREFS.brain,
      voice: VOICE_OPTIONS.some((o) => o.id === parsed.voice)
        ? (parsed.voice as VoiceChoice)
        : DEFAULT_ENGINE_PREFS.voice,
    };
  } catch {
    return DEFAULT_ENGINE_PREFS;
  }
}

function buildRequestHeaders(keys: UserApiKeys, prefs: EnginePrefs): Record<string, string> {
  return {
    ...buildKeyHeaders(keys),
    'x-brain-engine': prefs.auto ? 'auto' : prefs.brain,
    'x-voice-engine': prefs.auto ? 'auto' : prefs.voice,
    'x-edge-voice': prefs.preferredEdgeVoice,
  };
}

function buildKeyHeaders(keys: UserApiKeys): Record<string, string> {
  const headers: Record<string, string> = {};
  if (keys.gemini) headers['x-user-gemini-key'] = keys.gemini;
  if (keys.groq) headers['x-user-groq-key'] = keys.groq;
  if (keys.deepgram) headers['x-user-deepgram-key'] = keys.deepgram;
  if (keys.nvidia) headers['x-user-nvidia-key'] = keys.nvidia;
  return headers;
}

type StressMarks = Record<string, [number, number]>;

const WORD_PATTERN = /[A-Za-z]+(?:['’][A-Za-z]+)?/g;

/** Mots dont l'accent change : nom = 1re syllabe, verbe = 2e. */
const HOMOGRAPH = /^(record|present|object|produce|permit|conduct|contract|contest|convert|desert|increase|decrease|insult|protest|progress|rebel|refuse|subject|suspect|export|import|transport|project)(s?)$/;
const BEFORE_NOUN = new Set(['a', 'an', 'the', 'my', 'your', 'his', 'her', 'our', 'their', 'this', 'new', 'no']);
const BEFORE_VERB = new Set(['to', 'will', 'would', 'can', 'could', 'should', 'must', 'may', 'might', 'i', 'you', 'we', 'they', 'not', "don't", "doesn't", "didn't", "can't", "won't", 'please']);

/** Choisit la syllabe d'après le mot précédent. Rien n'est marqué en cas de doute. */
function homographStress(word: string, previous: string): [number, number] | undefined {
  const before = previous.replace('’', "'");
  const index = BEFORE_NOUN.has(before) ? 0 : BEFORE_VERB.has(before) ? 1 : -1;
  if (index < 0) return undefined;
  const group = [...word.matchAll(/[aeiouy]+/g)][index];
  return group ? [group.index, group.index + group[0].length] : undefined;
}

/** Texte dont la voyelle accentuée de chaque mot (2 syllabes et plus) est soulignée. */
function StressText({ text, marks }: { text: string; marks: StressMarks }) {
  const parts: ReactNode[] = [];
  let last = 0;
  let previous = '';
  for (const match of text.matchAll(WORD_PATTERN)) {
    const word = match[0].toLowerCase();
    const range = HOMOGRAPH.test(word) ? homographStress(word, previous) : marks[word];
    previous = word;
    if (!range) continue;
    const start = match.index + range[0];
    const end = match.index + range[1];
    parts.push(
      text.slice(last, start),
      <span key={start} className="font-bold text-blue-700 underline decoration-2 underline-offset-4">
        {text.slice(start, end)}
      </span>
    );
    last = end;
  }
  parts.push(text.slice(last));
  return <>{parts}</>;
}

export default function App() {
  const [expression, setExpression] = useState('');
  const [speaker, setSpeaker] = useState<CoachSpeakerId>(() => readSavedSpeaker());
  const [showTranscript, setShowTranscript] = useState(false);
  const [stressMarks, setStressMarks] = useState<StressMarks>({});
  const [settingsOpen, setSettingsOpen] = useState(false);

  const [isLoading, setIsLoading] = useState(false);
  const [isCorrecting, setIsCorrecting] = useState(false);
  const [isAudioLoading, setIsAudioLoading] = useState(false);
  const [practiceTimings, setPracticeTimings] = useState<PracticeTimings | null>(null);
  const [timingsCopied, setTimingsCopied] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [isWebSpeechListening, setIsWebSpeechListening] = useState(false);
  const [showWebSpeechFallback, setShowWebSpeechFallback] = useState(false);
  const [recordingSeconds, setRecordingSeconds] = useState(0);
  const [loadingSentenceIndex, setLoadingSentenceIndex] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [loadedExpression, setLoadedExpression] = useState<string | null>(null);
  const [loadedSessionType, setLoadedSessionType] = useState<'coach' | 'correction'>('coach');
  const [loadedStudentTranscript, setLoadedStudentTranscript] = useState<string | null>(null);
  const [loadedSpeaker, setLoadedSpeaker] = useState<CoachSpeakerId>(DEFAULT_SPEAKER);
  const [loadedEngine, setLoadedEngine] = useState<VoiceEngine>('kokoro');
  const [fullAudioBase64, setFullAudioBase64] = useState<string | null>(null);
  const [sentences, setSentences] = useState<CoachSentence[]>([]);
  const [activeIndex, setActiveIndex] = useState<number | null>(null);
  const [playMode, setPlayMode] = useState<'full' | 'sequence' | 'single'>('full');
  const [heardIndices, setHeardIndices] = useState<Set<number>>(() => new Set());
  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackRate, setPlaybackRate] = useState<number>(() => readSavedPlaybackRate());
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);

  const [historyItems, setHistoryItems] = useState<PracticeHistoryItem[]>([]);
  const [showHistory, setShowHistory] = useState(true);
  const [authReady, setAuthReady] = useState(false);
  const [authUser, setAuthUser] = useState<User | null>(null);
  const [authBusy, setAuthBusy] = useState(false);
  const [authError, setAuthError] = useState<string | null>(null);
  const [accessStatus, setAccessStatus] = useState<AccessStatus | null>(null);
  const [accessLoading, setAccessLoading] = useState(false);
  const [adminOpen, setAdminOpen] = useState(false);
  const [accessRequests, setAccessRequests] = useState<AccessRequestRecord[]>([]);
  const [adminActionUid, setAdminActionUid] = useState<string | null>(null);
  const [userKeys, setUserKeys] = useState<UserApiKeys>({});
  const userKeysRef = useRef<UserApiKeys>({});
  const [enginePrefs, setEnginePrefs] = useState<EnginePrefs>(() => readEnginePrefs());
  const enginePrefsRef = useRef<EnginePrefs>(enginePrefs);
  const [keysLoaded, setKeysLoaded] = useState(false);
  const [keysOpen, setKeysOpen] = useState(false);
  const [keyDrafts, setKeyDrafts] = useState<UserApiKeys>({});
  const [keyTests, setKeyTests] = useState<
    Partial<Record<ApiKeyService, { busy: boolean; ok?: boolean; message?: string }>>
  >({});
  const [keysSaving, setKeysSaving] = useState(false);
  const [keysMessage, setKeysMessage] = useState<string | null>(null);

  const audioRef = useRef<HTMLAudioElement | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const speechRecognitionRef = useRef<BrowserSpeechRecognition | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const audioContextRef = useRef<AudioContext | null>(null);
  const voiceMonitorTimerRef = useRef<number | null>(null);
  const recordingStatsRef = useRef<{
    startedAt: number;
    analyzedFrames: number;
    peakRms: number;
    peakSample: number;
    speechFrames: number;
  }>({
    startedAt: 0,
    analyzedFrames: 0,
    peakRms: 0,
    peakSample: 0,
    speechFrames: 0,
  });
  const audioChunksRef = useRef<Blob[]>([]);
  const recordingTimerRef = useRef<number | null>(null);
  const lessonCacheRef = useRef<Map<string, CoachPayload>>(new Map());
  const sentenceCacheRef = useRef<Map<string, CachedSentenceAudio>>(new Map());
  const inFlightSentenceRef = useRef<Map<string, Promise<CachedSentenceAudio>>>(new Map());
  const sentencesRef = useRef<CoachSentence[]>([]);
  const activeIndexRef = useRef<number | null>(null);
  const playbackRateRef = useRef<number>(playbackRate);
  const playModeRef = useRef<'full' | 'sequence' | 'single'>('full');
  const prefetchSessionRef = useRef<number>(0);
  const sequenceAdvanceTokenRef = useRef<number>(0);
  const interSentenceTimerRef = useRef<number | null>(null);
  const practiceEndAtRef = useRef<number | null>(null);
  const activeLessonContextRef = useRef<{
    speaker: CoachSpeakerId;
    cacheKey: string;
    expr: string;
  }>({
    speaker: DEFAULT_SPEAKER,
    cacheKey: '',
    expr: '',
  });

  useEffect(() => {
    sentencesRef.current = sentences;
  }, [sentences]);

  useEffect(() => {
    activeIndexRef.current = activeIndex;
  }, [activeIndex]);

  useEffect(() => {
    playbackRateRef.current = playbackRate;
    if (audioRef.current) {
      audioRef.current.playbackRate = playbackRate;
    }
    try {
      window.localStorage.setItem(PLAYBACK_RATE_STORAGE_KEY, String(playbackRate));
    } catch {
      // Ignore storage write errors
    }
  }, [playbackRate]);

  useEffect(() => {
    try {
      window.localStorage.setItem(SPEAKER_STORAGE_KEY, speaker);
    } catch {
      // Ignore storage write errors
    }
  }, [speaker]);

  // Accent des syllabes : les mots affichés sont cherchés dans un dictionnaire de prononciation.
  const stressWords = Array.from(
    new Set(
      `${loadedExpression || ''} ${sentences.map((s) => s.text).join(' ')}`
        .toLowerCase()
        .match(WORD_PATTERN) || []
    )
  ).join(' ');

  useEffect(() => {
    if (!stressWords) return;
    let active = true;
    fetch('/api/stress', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ words: stressWords.split(' ') }),
    })
      .then((response) => response.json())
      .then((payload: { marks?: StressMarks }) => {
        if (active) setStressMarks(payload.marks || {});
      })
      .catch(() => {
        // Sans marquage, le texte reste simplement affiché tel quel.
      });
    return () => {
      active = false;
    };
  }, [stressWords]);

  const isAdmin = isAdminUser(authUser);
  const isAccessApproved = Boolean(authUser && (isAdmin || accessStatus === 'approved'));

  useEffect(() => {
    const timer = window.setTimeout(() => {
      void fetch('/api/tts', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          ...buildRequestHeaders(userKeysRef.current, enginePrefsRef.current),
        },
        body: JSON.stringify({
          text: 'Hi.',
          speaker,
          speed: playbackRateRef.current,
          warmup: true,
        }),
      }).catch(() => {
        // Ignore silent Kokoro warmup error
      });
    }, 300);
    return () => window.clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    clearLegacySharedLocalHistory();
    let active = true;
    let unsubscribeAccess: (() => void) | null = null;

    const unsubscribeAuth = subscribeAuthState((user) => {
      if (!active) return;

      if (unsubscribeAccess) {
        unsubscribeAccess();
        unsubscribeAccess = null;
      }

      setAuthUser(user);
      setAuthReady(true);
      setAuthError(null);

      if (!user) {
        setAccessStatus(null);
        setAccessLoading(false);
        setAdminOpen(false);
        setAccessRequests([]);
        setHistoryItems([]);
        setLoadedExpression(null);
        setSentences([]);
        sentencesRef.current = [];
        setFullAudioBase64(null);
        setLoadedStudentTranscript(null);
        return;
      }

      setHistoryItems(readLocalHistory(user.uid));

      if (!user.emailVerified) {
        setAccessStatus('rejected');
        setAccessLoading(false);
        setAuthError('Votre adresse email doit être vérifiée pour accéder à l’application.');
        return;
      }

      const admin = isAdminUser(user);
      setAccessLoading(!admin);
      if (admin) {
        setAccessStatus('approved');
      }

      void (async () => {
        try {
          const initialStatus = await ensureUserAccessProfile(user);
          if (!active) return;
          setAccessStatus(initialStatus);
          setAccessLoading(false);

          unsubscribeAccess = subscribeUserAccessStatus(
            user.uid,
            (liveStatus) => {
              if (!active) return;
              if (liveStatus) {
                setAccessStatus(liveStatus);
              }
            },
            () => {
              // Keep current status if live listener hits transient error
            }
          );
        } catch {
          if (!active) return;
          setAccessLoading(false);
          if (!admin) {
            setAuthError('Impossible de vérifier votre autorisation d’accès.');
          }
        }
      })();
    });

    return () => {
      active = false;
      if (unsubscribeAccess) unsubscribeAccess();
      unsubscribeAuth();
    };
  }, []);

  useEffect(() => {
    if (!authUser || !isAccessApproved) return;
    let active = true;
    const uid = authUser.uid;
    void (async () => {
      try {
        clearLegacySharedLocalHistory();
        const localItems = readLocalHistory(uid);
        if (localItems.length > 0) {
          await syncLocalHistoryToCloud(uid, localItems);
        }
        const cloudItems = await loadCloudPracticeHistory(uid);
        if (!active) return;
        setHistoryItems(cloudItems);
        saveLocalHistory(uid, cloudItems);
      } catch {
        // Keep user-scoped local history visible if cloud sync hits a transient error
      }
    })();
    return () => {
      active = false;
    };
  }, [authUser, isAccessApproved]);

  useEffect(() => {
    if (!authUser || !isAccessApproved) {
      userKeysRef.current = {};
      setUserKeys({});
      setKeyDrafts({});
      setKeysLoaded(false);
      return;
    }
    let active = true;
    void (async () => {
      try {
        const loaded = await loadUserApiKeys(authUser.uid);
        if (!active) return;
        userKeysRef.current = loaded;
        setUserKeys(loaded);
        setKeyDrafts(loaded);
        if (!loaded.gemini && !loaded.groq) setKeysOpen(true);
      } catch {
        if (!active) return;
        setKeysMessage('Impossible de charger vos clés pour le moment.');
      } finally {
        if (active) setKeysLoaded(true);
      }
    })();
    return () => {
      active = false;
    };
  }, [authUser, isAccessApproved]);

  const updateEnginePrefs = (patch: Partial<EnginePrefs>) => {
    const next = { ...enginePrefsRef.current, ...patch };
    enginePrefsRef.current = next;
    setEnginePrefs(next);
    try {
      window.localStorage.setItem(ENGINE_PREFS_STORAGE_KEY, JSON.stringify(next));
    } catch {
      // Ignore storage access errors
    }
    // Le moteur change : les leçons et audios mis en cache par l'ancien moteur ne doivent plus être réutilisés.
    lessonCacheRef.current.clear();
    sentenceCacheRef.current.clear();
    inFlightSentenceRef.current.clear();
    // L'audio déjà attaché aux phrases affichées doit être régénéré avec la nouvelle voix.
    const stale = sentencesRef.current.map((s) => ({ ...s, cachedSpeaker: undefined }));
    sentencesRef.current = stale;
    setSentences(stale);
  };

  const handleTestKey = async (service: ApiKeyService) => {
    const key = (keyDrafts[service] || '').trim();
    if (!key) return;
    setKeyTests((prev) => ({ ...prev, [service]: { busy: true } }));
    try {
      const response = await fetch('/api/test-key', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ service, key }),
      });
      const payload = (await response.json().catch(() => ({}))) as {
        ok?: boolean;
        message?: string;
      };
      setKeyTests((prev) => ({
        ...prev,
        [service]: {
          busy: false,
          ok: Boolean(payload.ok),
          message: payload.message || 'Test impossible.',
        },
      }));
    } catch {
      setKeyTests((prev) => ({
        ...prev,
        [service]: { busy: false, ok: false, message: 'Test impossible pour le moment.' },
      }));
    }
  };

  const handleSaveKeys = async () => {
    if (!authUser || keysSaving) return;
    setKeysSaving(true);
    setKeysMessage(null);
    try {
      const cleaned: UserApiKeys = {};
      for (const field of API_KEY_FIELDS) {
        const value = (keyDrafts[field.id] || '').trim();
        if (value) cleaned[field.id] = value;
      }
      await saveUserApiKeys(authUser.uid, cleaned);
      userKeysRef.current = cleaned;
      setUserKeys(cleaned);
      setKeyDrafts(cleaned);
      setKeysMessage('Vos clés sont enregistrées.');
    } catch {
      setKeysMessage('Enregistrement impossible. Réessayez.');
    } finally {
      setKeysSaving(false);
    }
  };

  useEffect(() => {
    if (!isAdmin) {
      setAccessRequests([]);
      return;
    }
    const unsubscribe = subscribeAllAccessRequests(
      (items) => {
        setAccessRequests(items);
      },
      () => {
        setError('Impossible de charger la liste des utilisateurs.');
      }
    );
    return () => {
      unsubscribe();
    };
  }, [isAdmin]);

  const clearInterSentenceTimer = useCallback(() => {
    if (interSentenceTimerRef.current !== null) {
      window.clearTimeout(interSentenceTimerRef.current);
      interSentenceTimerRef.current = null;
    }
  }, []);

  const stopActiveRecorderStream = useCallback(() => {
    if (recordingTimerRef.current !== null) {
      window.clearInterval(recordingTimerRef.current);
      recordingTimerRef.current = null;
    }
    if (voiceMonitorTimerRef.current !== null) {
      window.clearInterval(voiceMonitorTimerRef.current);
      voiceMonitorTimerRef.current = null;
    }
    if (audioContextRef.current) {
      void audioContextRef.current.close().catch(() => {
        // Ignore AudioContext close error
      });
      audioContextRef.current = null;
    }
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((track) => track.stop());
      mediaStreamRef.current = null;
    }
    if (speechRecognitionRef.current) {
      try {
        speechRecognitionRef.current.abort();
      } catch {
        // Ignore abort error
      }
      speechRecognitionRef.current = null;
    }
    mediaRecorderRef.current = null;
  }, []);

  useEffect(() => {
    return () => {
      clearInterSentenceTimer();
      stopActiveRecorderStream();
      if (audioRef.current) {
        audioRef.current.pause();
        audioRef.current.removeAttribute('src');
      }
    };
  }, [clearInterSentenceTimer, stopActiveRecorderStream]);

  const markSentenceHeard = useCallback((index: number) => {
    setHeardIndices((prev) => {
      if (prev.has(index)) return prev;
      const next = new Set(prev);
      next.add(index);
      return next;
    });
  }, []);

  const playAudioSource = useCallback(
    async (
      src: string,
      mode: 'full' | 'sequence' | 'single',
      index: number | null,
      autoPlay: boolean
    ) => {
      const audio = audioRef.current;
      if (!audio) return;
      clearInterSentenceTimer();
      if (!src.startsWith('data:audio/') && !src.startsWith('https://')) {
        setError('Source audio invalide.');
        setIsPlaying(false);
        return;
      }

      playModeRef.current = mode;
      setPlayMode(mode);
      setActiveIndex(index);
      activeIndexRef.current = index;

      audio.pause();
      audio.src = src;
      audio.defaultPlaybackRate = playbackRateRef.current;
      audio.playbackRate = playbackRateRef.current;
      audio.load();

      setCurrentTime(0);
      setDuration(0);

      if (!autoPlay) {
        setIsPlaying(false);
        return;
      }

      try {
        await audio.play();
        audio.playbackRate = playbackRateRef.current;
        setIsPlaying(true);
        if (index !== null) {
          markSentenceHeard(index);
        }
      } catch (playErr) {
        setIsPlaying(false);
        const name = playErr instanceof Error ? playErr.name : '';
        if (name === 'NotAllowedError') {
          setError('Audio prêt : appuyez sur « Tout écouter » pour démarrer sur cet appareil.');
        } else {
          setError('Impossible de démarrer la lecture audio.');
        }
      }
    },
    [markSentenceHeard]
  );

  const fetchSentenceAudio = useCallback(
    async (
      text: string,
      targetSpeaker: CoachSpeakerId,
      targetSpeed: number = playbackRateRef.current
    ): Promise<CachedSentenceAudio> => {
      const sentenceKey = buildSentenceCacheKey(targetSpeaker, text, targetSpeed);
      const cached = sentenceCacheRef.current.get(sentenceKey);
      if (cached) {
        return cached;
      }

      const existingPromise = inFlightSentenceRef.current.get(sentenceKey);
      if (existingPromise) {
        return existingPromise;
      }

      const requestPromise = (async (): Promise<CachedSentenceAudio> => {
        const response = await fetch('/api/tts', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', ...buildRequestHeaders(userKeysRef.current, enginePrefsRef.current) },
          body: JSON.stringify({
            text,
            speaker: targetSpeaker,
            speed: targetSpeed,
          }),
        });

        const payload = (await response.json().catch(() => ({}))) as {
          audioBase64?: string;
          mimeType?: string;
          engine?: VoiceEngine;
          error?: string;
        };

        if (!response.ok || !payload.audioBase64?.startsWith('data:audio/')) {
          throw new Error(payload.error || 'Impossible de synthétiser cette phrase.');
        }

        const resolvedEngine: VoiceEngine =
          payload.engine === 'edge-neural'
            ? 'edge-neural'
            : payload.engine === 'deepgram-aura-2'
              ? 'deepgram-aura-2'
              : 'kokoro';
        const result: CachedSentenceAudio = {
          audioBase64: payload.audioBase64,
          mimeType: payload.mimeType,
          engine: resolvedEngine,
        };
        sentenceCacheRef.current.set(sentenceKey, result);
        return result;
      })().finally(() => {
        inFlightSentenceRef.current.delete(sentenceKey);
      });

      inFlightSentenceRef.current.set(sentenceKey, requestPromise);
      return requestPromise;
    },
    []
  );

  const attachSentenceAudio = useCallback(
    (
      index: number,
      text: string,
      audio: CachedSentenceAudio,
      cachedSpeaker?: CoachSpeakerId,
      cachedSpeed?: number
    ) => {
      const updateList = (prev: CoachSentence[]) =>
        prev.map((s, idx) =>
          idx === index && s.text === text
            ? {
                ...s,
                audioBase64: audio.audioBase64,
                mimeType: audio.mimeType,
                cachedSpeaker: cachedSpeaker ?? s.cachedSpeaker,
                cachedSpeed: cachedSpeed ?? s.cachedSpeed,
              }
            : s
        );
      sentencesRef.current = updateList(sentencesRef.current);
      setSentences(updateList);
    },
    []
  );

  const prefetchRemainingSentences = useCallback(
    async (
      sessionId: number,
      sentenceTexts: string[],
      targetSpeaker: CoachSpeakerId,
      lessonCacheKey: string,
      lessonEngine: VoiceEngine,
      targetSpeed: number = playbackRateRef.current
    ) => {
      let nextCursor = 1;
      const concurrency = Math.min(2, Math.max(1, sentenceTexts.length - 1));

      const runWorker = async () => {
        while (prefetchSessionRef.current === sessionId) {
          const idx = nextCursor;
          nextCursor += 1;
          if (idx >= sentenceTexts.length) return;

          const text = sentenceTexts[idx];
          try {
            const audio = await fetchSentenceAudio(text, targetSpeaker, targetSpeed);
            if (prefetchSessionRef.current !== sessionId) return;
            attachSentenceAudio(idx, text, audio, targetSpeaker, targetSpeed);
          } catch {
            // Keep silent during background prefetch; on-demand playback handles retries
          }
        }
      };

      await Promise.all(Array.from({ length: concurrency }, () => runWorker()));

      if (prefetchSessionRef.current === sessionId) {
        const snapshot = sentencesRef.current;
        if (lessonCacheKey && snapshot.length > 0 && snapshot.every((s) => Boolean(s.audioBase64))) {
          lessonCacheRef.current.set(lessonCacheKey, {
            engine: lessonEngine,
            speaker: targetSpeaker,
            sentences: snapshot,
          });
        }
      }
    },
    [attachSentenceAudio, fetchSentenceAudio]
  );

  const applyLessonPayload = useCallback(
    async (cleanedExpr: string, payload: CoachPayload) => {
      prefetchSessionRef.current += 1;
      sequenceAdvanceTokenRef.current += 1;
      activeLessonContextRef.current = {
        speaker: payload.speaker,
        cacheKey: `${payload.speaker}::${cleanedExpr.toLowerCase()}`,
        expr: cleanedExpr,
      };
      setLoadedExpression(cleanedExpr);
      setLoadedSessionType('coach');
      setLoadedStudentTranscript(null);
      setLoadedSpeaker(payload.speaker);
      setLoadedEngine(payload.engine);
      setSentences(payload.sentences);
      sentencesRef.current = payload.sentences;
      setFullAudioBase64(payload.fullAudioBase64 || null);
      setHeardIndices(new Set());
      setShowTranscript(false);

      if (payload.fullAudioBase64) {
        await playAudioSource(payload.fullAudioBase64, 'full', null, true);
      } else if (payload.sentences[0]?.audioBase64) {
        await playAudioSource(payload.sentences[0].audioBase64, 'sequence', 0, true);
      } else {
        throw new Error('Aucun extrait audio valide reçu du serveur.');
      }
    },
    [playAudioSource]
  );

  const recordPracticeEntry = useCallback(
    (expr: string, usedSpeaker: CoachSpeakerId) => {
      const uid = authUser?.uid;
      const entryId = buildPracticeEntryId(expr);
      const nowMs = Date.now();
      setHistoryItems((prev) => {
        const existing = prev.find((item) => item.id === entryId);
        const updatedItem: PracticeHistoryItem = {
          id: entryId,
          expression: expr,
          speaker: usedSpeaker,
          practiceCount: existing ? existing.practiceCount + 1 : 1,
          lastPracticedAtMs: nowMs,
        };
        const next = [updatedItem, ...prev.filter((item) => item.id !== entryId)].slice(
          0,
          MAX_HISTORY_ITEMS
        );
        saveLocalHistory(uid, next);
        return next;
      });
      if (uid) {
        void recordCloudPractice(uid, expr, usedSpeaker).catch(() => {
          // Non-blocking sync; user-scoped local history already persisted
        });
      }
    },
    [authUser]
  );

  const startExpressionLesson = async (rawExpr: string) => {
    if (isLoading || isCorrecting || isRecording || loadingSentenceIndex !== null) return;

    const cleaned = rawExpr.trim().replace(/\s+/g, ' ');
    if (cleaned.length < 1) {
      setError('Veuillez saisir une expression anglaise ou un mot de vocabulaire.');
      return;
    }

    setExpression(cleaned);
    setError(null);
    setSettingsOpen(false);

    // Déverrouillage mobile dans le gestionnaire de clic utilisateur
    if (audioRef.current) {
      audioRef.current.playbackRate = playbackRateRef.current;
    }

    const cacheKey = `${speaker}::${cleaned.toLowerCase()}`;
    const cached = lessonCacheRef.current.get(cacheKey);
    if (cached) {
      recordPracticeEntry(cleaned, cached.speaker);
      await applyLessonPayload(cleaned, cached);
      return;
    }

    const sessionId = prefetchSessionRef.current + 1;
    prefetchSessionRef.current = sessionId;
    sequenceAdvanceTokenRef.current += 1;

    setIsLoading(true);
    try {
      const response = await fetch('/api/coach-audio', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...buildRequestHeaders(userKeysRef.current, enginePrefsRef.current) },
        body: JSON.stringify({
          expression: cleaned,
          speaker,
          scriptOnly: true,
        }),
      });

      const scriptPayload = (await response.json().catch(() => ({}))) as CoachScriptPayload;
      if (!response.ok || typeof scriptPayload.script !== 'string') {
        throw new Error(
          scriptPayload.error || 'Le service vocal du coach est temporairement indisponible.'
        );
      }

      const sentenceTexts = splitCoachingParagraphsToSentences(scriptPayload.script);
      if (sentenceTexts.length === 0) {
        throw new Error('Aucun extrait audio valide reçu du serveur.');
      }

      const resolvedSpeaker = scriptPayload.speaker || speaker;
      const activeSpeed = playbackRateRef.current;
      const firstAudio = await fetchSentenceAudio(sentenceTexts[0], resolvedSpeaker, activeSpeed);

      if (prefetchSessionRef.current !== sessionId) return;

      const initialSentences: CoachSentence[] = sentenceTexts.map((text, idx) => {
        if (idx === 0) {
          return {
            text,
            audioBase64: firstAudio.audioBase64,
            mimeType: firstAudio.mimeType,
            cachedSpeaker: resolvedSpeaker,
            cachedSpeed: activeSpeed,
          };
        }
        const cachedItem = sentenceCacheRef.current.get(
          buildSentenceCacheKey(resolvedSpeaker, text, activeSpeed)
        );
        return cachedItem
          ? {
              text,
              audioBase64: cachedItem.audioBase64,
              mimeType: cachedItem.mimeType,
              cachedSpeaker: resolvedSpeaker,
              cachedSpeed: activeSpeed,
            }
          : { text };
      });

      activeLessonContextRef.current = {
        speaker: resolvedSpeaker,
        cacheKey,
        expr: cleaned,
      };
      setLoadedExpression(cleaned);
      setLoadedSessionType('coach');
      setLoadedStudentTranscript(null);
      setLoadedSpeaker(resolvedSpeaker);
      setLoadedEngine(firstAudio.engine);
      setFullAudioBase64(null);
      setSentences(initialSentences);
      sentencesRef.current = initialSentences;
      setHeardIndices(new Set());
      setShowTranscript(false);
      recordPracticeEntry(cleaned, resolvedSpeaker);

      if (initialSentences.every((s) => Boolean(s.audioBase64))) {
        lessonCacheRef.current.set(cacheKey, {
          engine: firstAudio.engine,
          speaker: resolvedSpeaker,
          sentences: initialSentences,
        });
      } else {
        void prefetchRemainingSentences(
          sessionId,
          sentenceTexts,
          resolvedSpeaker,
          cacheKey,
          firstAudio.engine,
          activeSpeed
        );
      }

      await playAudioSource(firstAudio.audioBase64, 'sequence', 0, true);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Erreur lors de la génération vocale.');
    } finally {
      setIsLoading(false);
    }
  };

  const handleListenSubmit = async () => {
    await startExpressionLesson(expression);
  };

  const sendPracticePayload = async (
    bodyPayload:
      | { expression: string; speaker: CoachSpeakerId; audioBase64: string; mimeType: string }
      | { expression: string; speaker: CoachSpeakerId; textAttempt: string }
  ) => {
    const cleanedExpr = bodyPayload.expression;
    const sessionId = prefetchSessionRef.current + 1;
    prefetchSessionRef.current = sessionId;
    sequenceAdvanceTokenRef.current += 1;

    setError(null);
    setShowWebSpeechFallback(false);
    setSettingsOpen(false);
    setIsCorrecting(true);
    setIsAudioLoading(false);

    if (audioRef.current) {
      audioRef.current.playbackRate = playbackRateRef.current;
    }

    try {
      const response = await fetch('/api/practice-speaking', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...buildRequestHeaders(userKeysRef.current, enginePrefsRef.current) },
        body: JSON.stringify(bodyPayload),
      });

      const rawBody = await response.text();
      let payload: CoachScriptPayload = {};
      try {
        payload = rawBody ? (JSON.parse(rawBody) as CoachScriptPayload) : {};
      } catch {
        payload = {};
      }
      if (!response.ok || typeof payload.script !== 'string') {
        if (response.status === 429 || payload.sttFallbackSuggested) {
          setShowWebSpeechFallback(Boolean(getSpeechRecognitionConstructor()));
        }
        throw new Error(
          payload.error ||
            `Service temporairement indisponible (${response.status}). Rechargez la page puis réessayez.`
        );
      }

      if (payload.timings) {
        if (typeof payload.timings.transcriptionMs === 'number') {
          console.log(`[TIMING] (a) groq_transcription: ${payload.timings.transcriptionMs}ms`);
        }
        if (typeof payload.timings.correctionMs === 'number') {
          console.log(`[TIMING] (b) groq_correction: ${payload.timings.correctionMs}ms`);
        }
      }
      setTimingsCopied(false);
      setPracticeTimings({
        transcriptionMs: payload.timings?.transcriptionMs,
        correctionMs: payload.timings?.correctionMs,
      });

      const sentenceTexts = splitCoachingParagraphsToSentences(payload.script);
      if (sentenceTexts.length === 0) {
        throw new Error('Aucune correction vocale exploitable reçue.');
      }

      const resolvedSpeaker = payload.speaker || speaker;
      const activeSpeed = playbackRateRef.current;
      const initialSentences: CoachSentence[] = sentenceTexts.map((text) => {
        const cachedItem = sentenceCacheRef.current.get(
          buildSentenceCacheKey(resolvedSpeaker, text, activeSpeed)
        );
        return cachedItem
          ? {
              text,
              audioBase64: cachedItem.audioBase64,
              mimeType: cachedItem.mimeType,
              cachedSpeaker: resolvedSpeaker,
              cachedSpeed: activeSpeed,
            }
          : { text };
      });

      activeLessonContextRef.current = {
        speaker: resolvedSpeaker,
        cacheKey: '',
        expr: cleanedExpr,
      };
      setLoadedExpression(cleanedExpr);
      setLoadedSessionType('correction');
      setLoadedStudentTranscript(payload.transcript || null);
      setLoadedSpeaker(resolvedSpeaker);
      setFullAudioBase64(null);
      setSentences(initialSentences);
      sentencesRef.current = initialSentences;
      setActiveIndex(null);
      activeIndexRef.current = null;
      setPlayMode('sequence');
      playModeRef.current = 'sequence';
      setIsPlaying(false);
      setHeardIndices(new Set());
      setShowTranscript(true);
      setIsCorrecting(false);
      recordPracticeEntry(cleanedExpr, resolvedSpeaker);

      const firstAudioStartMs = Date.now();
      const firstSentenceCached = initialSentences[0]?.audioBase64;
      setIsAudioLoading(!firstSentenceCached);
      console.time('[TIMING] (c) kokoro_first_audio');

      let firstAudio: CachedSentenceAudio;
      let firstAudioMs = 0;
      try {
        firstAudio = await fetchSentenceAudio(sentenceTexts[0], resolvedSpeaker, activeSpeed);
      } finally {
        console.timeEnd('[TIMING] (c) kokoro_first_audio');
        firstAudioMs = Date.now() - firstAudioStartMs;
        console.log(`[TIMING] (c) kokoro_first_audio: ${firstAudioMs}ms`);
      }

      if (prefetchSessionRef.current !== sessionId) {
        setIsAudioLoading(false);
        return;
      }

      setPracticeTimings((prev) => ({ ...prev, firstAudioMs }));
      setIsAudioLoading(false);
      setLoadedEngine(firstAudio.engine);
      attachSentenceAudio(0, sentenceTexts[0], firstAudio, resolvedSpeaker, activeSpeed);

      if (sentenceTexts.length > 1) {
        void prefetchRemainingSentences(
          sessionId,
          sentenceTexts,
          resolvedSpeaker,
          '',
          firstAudio.engine,
          activeSpeed
        );
      }

      await playAudioSource(firstAudio.audioBase64, 'sequence', 0, true);
      if (practiceEndAtRef.current !== null) {
        const totalMs = Date.now() - practiceEndAtRef.current;
        console.log(`[TIMING] (d) total_end_to_first_audio_play: ${totalMs}ms`);
        setPracticeTimings((prev) => ({ ...prev, totalMs }));
        practiceEndAtRef.current = null;
      }
    } catch (err) {
      setIsAudioLoading(false);
      practiceEndAtRef.current = null;
      setError(err instanceof Error ? err.message : 'Erreur lors de la correction vocale.');
    } finally {
      setIsCorrecting(false);
    }
  };

  const submitPracticeAttempt = async (audioBlob: Blob) => {
    const cleanedExpr = expression.trim().replace(/\s+/g, ' ');
    if (cleanedExpr.length < 1) {
      setError('Veuillez d’abord saisir le mot ou l’expression à pratiquer.');
      return;
    }

    setError(null);
    setShowWebSpeechFallback(false);
    setSettingsOpen(false);
    setIsCorrecting(true);

    try {
      const { audioBase64, mimeType } = await prepareRecordedAudioPayload(audioBlob);
      await sendPracticePayload({
        expression: cleanedExpr,
        speaker,
        audioBase64,
        mimeType,
      });
    } catch (err) {
      setIsCorrecting(false);
      setError(err instanceof Error ? err.message : 'Erreur lors de la correction vocale.');
    }
  };

  const startWebSpeechPractice = () => {
    if (isLoading || isCorrecting || isRecording || loadingSentenceIndex !== null) return;

    if (isWebSpeechListening && speechRecognitionRef.current) {
      try {
        speechRecognitionRef.current.stop();
      } catch {
        setIsWebSpeechListening(false);
      }
      return;
    }

    const cleanedExpr = expression.trim().replace(/\s+/g, ' ');
    if (cleanedExpr.length < 1) {
      setError('Veuillez d’abord saisir le mot ou l’expression à pratiquer.');
      return;
    }

    const RecognitionCtor = getSpeechRecognitionConstructor();
    if (!RecognitionCtor) {
      setError('La reconnaissance vocale du navigateur n’est pas disponible sur cet appareil.');
      return;
    }

    setError(null);
    setShowWebSpeechFallback(false);
    setSettingsOpen(false);
    clearInterSentenceTimer();
    sequenceAdvanceTokenRef.current += 1;
    if (audioRef.current) {
      audioRef.current.pause();
      setIsPlaying(false);
    }

    const recognition = new RecognitionCtor();
    recognition.lang = 'en-US';
    recognition.continuous = false;
    recognition.interimResults = false;
    recognition.maxAlternatives = 1;

    let finalTranscript = '';

    recognition.onresult = (event) => {
      const parts: string[] = [];
      for (let i = 0; i < event.results.length; i += 1) {
        const transcript = event.results[i]?.[0]?.transcript?.trim();
        if (transcript) parts.push(transcript);
      }
      finalTranscript = parts.join(' ').trim();
    };

    recognition.onerror = (event) => {
      setIsWebSpeechListening(false);
      speechRecognitionRef.current = null;
      if (event.error === 'not-allowed' || event.error === 'service-not-allowed') {
        setError('Accès au microphone refusé pour la reconnaissance vocale du navigateur.');
      } else if (event.error === 'no-speech') {
        setError('Aucune parole détectée. Parlez clairement en anglais puis réessayez.');
      } else if (event.error !== 'aborted') {
        setError('Impossible de capturer votre voix avec le navigateur. Réessayez.');
      }
    };

    recognition.onend = () => {
      setIsWebSpeechListening(false);
      speechRecognitionRef.current = null;
      if (finalTranscript.length >= 2) {
        practiceEndAtRef.current = Date.now();
        void sendPracticePayload({
          expression: cleanedExpr,
          speaker,
          textAttempt: finalTranscript,
        });
      }
    };

    speechRecognitionRef.current = recognition;
    setIsWebSpeechListening(true);
    try {
      recognition.start();
    } catch {
      setIsWebSpeechListening(false);
      speechRecognitionRef.current = null;
      setError('Impossible de démarrer la reconnaissance vocale du navigateur.');
    }
  };

  const handleToggleRecording = async () => {
    if (isLoading || isCorrecting || loadingSentenceIndex !== null) return;

    if (isWebSpeechListening) {
      startWebSpeechPractice();
      return;
    }

    if (isRecording) {
      const recorder = mediaRecorderRef.current;
      practiceEndAtRef.current = Date.now();
      setIsRecording(false);
      if (recordingTimerRef.current !== null) {
        window.clearInterval(recordingTimerRef.current);
        recordingTimerRef.current = null;
      }
      if (recorder && recorder.state !== 'inactive') {
        setIsCorrecting(true);
        window.setTimeout(() => {
          if (recorder.state !== 'inactive') {
            recorder.stop();
          } else {
            stopActiveRecorderStream();
            setIsCorrecting(false);
          }
        }, 250);
      } else {
        stopActiveRecorderStream();
      }
      return;
    }

    const cleanedExpr = expression.trim().replace(/\s+/g, ' ');
    if (cleanedExpr.length < 1) {
      setError('Veuillez d’abord saisir le mot ou l’expression à pratiquer.');
      return;
    }

    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
      if (getSpeechRecognitionConstructor()) {
        startWebSpeechPractice();
        return;
      }
      setError('Le microphone n’est pas disponible sur cet appareil.');
      return;
    }

    setError(null);
    setShowWebSpeechFallback(false);
    setSettingsOpen(false);
    clearInterSentenceTimer();
    sequenceAdvanceTokenRef.current += 1;
    if (audioRef.current) {
      audioRef.current.pause();
      setIsPlaying(false);
    }

    try {
      let stream: MediaStream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          audio: {
            sampleRate: 16000,
            channelCount: 1,
            echoCancellation: false,
            noiseSuppression: true,
            autoGainControl: true,
          },
        });
      } catch {
        stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      }
      mediaStreamRef.current = stream;

      const candidates = [
        'audio/webm;codecs=opus',
        'audio/webm',
        'audio/mp4',
        'audio/ogg;codecs=opus',
      ];
      const preferredMime = candidates.find((type) => MediaRecorder.isTypeSupported(type));
      let recorder: MediaRecorder;
      try {
        recorder = preferredMime
          ? new MediaRecorder(stream, { mimeType: preferredMime, audioBitsPerSecond: 128000 })
          : new MediaRecorder(stream, { audioBitsPerSecond: 128000 });
      } catch {
        recorder = preferredMime
          ? new MediaRecorder(stream, { mimeType: preferredMime })
          : new MediaRecorder(stream);
      }

      audioChunksRef.current = [];
      recordingStatsRef.current = {
        startedAt: Date.now(),
        analyzedFrames: 0,
        peakRms: 0,
        peakSample: 0,
        speechFrames: 0,
      };

      try {
        const AudioCtx =
          window.AudioContext ||
          (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
        if (AudioCtx) {
          const ctx = new AudioCtx();
          audioContextRef.current = ctx;
          if (ctx.state === 'suspended') {
            void ctx.resume().catch(() => {
              // Ignore resume restriction
            });
          }
          const source = ctx.createMediaStreamSource(stream);
          const analyser = ctx.createAnalyser();
          analyser.fftSize = 1024;
          source.connect(analyser);
          const sampleBuffer = new Float32Array(analyser.fftSize);

          voiceMonitorTimerRef.current = window.setInterval(() => {
            if (ctx.state !== 'running') return;
            analyser.getFloatTimeDomainData(sampleBuffer);
            let sumSquares = 0;
            let framePeak = 0;
            for (let i = 0; i < sampleBuffer.length; i += 1) {
              const s = sampleBuffer[i];
              const abs = Math.abs(s);
              sumSquares += s * s;
              if (abs > framePeak) framePeak = abs;
            }
            const rms = Math.sqrt(sumSquares / sampleBuffer.length);
            const stats = recordingStatsRef.current;
            stats.analyzedFrames += 1;
            if (rms > stats.peakRms) stats.peakRms = rms;
            if (framePeak > stats.peakSample) stats.peakSample = framePeak;
            if (rms >= 0.014 || framePeak >= 0.04) {
              stats.speechFrames += 1;
            }
          }, 80);
        }
      } catch {
        // Continue with server-side silence detection if Web Audio API is unavailable
      }

      recorder.ondataavailable = (event) => {
        if (event.data && event.data.size > 0) {
          audioChunksRef.current.push(event.data);
        }
      };

      recorder.onstop = () => {
        const mimeType = recorder.mimeType || preferredMime || 'audio/webm';
        const blob = new Blob(audioChunksRef.current, { type: mimeType });
        const stats = { ...recordingStatsRef.current };
        const elapsedMs = Date.now() - stats.startedAt;
        audioChunksRef.current = [];
        stopActiveRecorderStream();

        if (elapsedMs < 700 || blob.size < 512) {
          setIsCorrecting(false);
          setError('Enregistrement trop court. Parlez en anglais pendant au moins une seconde avant d’arrêter.');
          return;
        }
        if (
          stats.analyzedFrames >= 3 &&
          stats.speechFrames === 0 &&
          stats.peakRms < 0.012 &&
          stats.peakSample < 0.035
        ) {
          setIsCorrecting(false);
          setError('Aucun son détecté. Parlez clairement en anglais près du micro avant d’arrêter.');
          return;
        }
        void submitPracticeAttempt(blob);
      };

      mediaRecorderRef.current = recorder;
      setRecordingSeconds(0);
      setIsRecording(true);
      recorder.start();

      recordingTimerRef.current = window.setInterval(() => {
        setRecordingSeconds((prev) => {
          const next = prev + 1;
          if (next >= 45 && mediaRecorderRef.current?.state === 'recording') {
            setIsRecording(false);
            mediaRecorderRef.current.stop();
          }
          return next;
        });
      }, 1000);
    } catch {
      stopActiveRecorderStream();
      setIsRecording(false);
      setError('Accès au microphone refusé. Veuillez autoriser le micro pour pratiquer à l’oral.');
    }
  };

  const handleDeleteHistoryItem = (entryId: string) => {
    const uid = authUser?.uid;
    setHistoryItems((prev) => {
      const next = prev.filter((item) => item.id !== entryId);
      saveLocalHistory(uid, next);
      return next;
    });
    if (uid) {
      void deleteCloudPracticeEntry(uid, entryId).catch(() => {
        // Ignore non-blocking cloud delete failure
      });
    }
  };

  const handleClearHistory = () => {
    const uid = authUser?.uid;
    const ids = historyItems.map((item) => item.id);
    setHistoryItems([]);
    saveLocalHistory(uid, []);
    if (uid && ids.length > 0) {
      void clearCloudPracticeHistory(uid, ids).catch(() => {
        // Ignore non-blocking cloud clear failure
      });
    }
  };

  const handleGoogleSyncToggle = async () => {
    if (authBusy) return;
    setAuthBusy(true);
    setError(null);
    setAuthError(null);
    try {
      if (authUser) {
        await signOutUser();
      } else {
        await signInWithGoogle();
      }
    } catch (err) {
      const code = typeof err === 'object' && err && 'code' in err ? String((err as { code?: string }).code) : '';
      if (code !== 'auth/popup-closed-by-user' && code !== 'auth/cancelled-popup-request') {
        const host = typeof window !== 'undefined' ? window.location.hostname : '';
        let msg = code
          ? `Connexion Google impossible pour le moment (${code}).`
          : 'Connexion Google impossible pour le moment.';
        if (code === 'auth/unauthorized-domain') {
          msg = `Domaine non autorisé dans Firebase (${host || 'aperçu'}). Ajoutez ce domaine dans Firebase Console → Authentication → Settings → Authorized domains.`;
        } else if (code === 'auth/popup-blocked') {
          msg = 'La fenêtre Google a été bloquée par le navigateur. Autorisez les pop-ups pour ce site puis réessayez.';
        } else if (code === 'auth/operation-not-allowed') {
          msg = 'La connexion Google n’est pas activée dans Firebase Console (Authentication → Sign-in method → Google).';
        } else if (code === 'auth/network-request-failed') {
          msg = 'Erreur réseau lors de la connexion Google. Vérifiez votre connexion puis réessayez.';
        }
        setAuthError(msg);
        setError(msg);
      }
    } finally {
      setAuthBusy(false);
    }
  };

  const handleAdminStatusChange = async (targetUid: string, nextStatus: AccessStatus) => {
    if (!isAdmin || !authUser || adminActionUid) return;
    setAdminActionUid(targetUid);
    setError(null);
    try {
      await updateUserAccessStatus(targetUid, nextStatus, authUser.email || ADMIN_EMAIL);
    } catch {
      setError('Impossible de mettre à jour le statut de cet utilisateur.');
    } finally {
      setAdminActionUid(null);
    }
  };

  const handleAdminDeleteRequest = async (targetUid: string) => {
    if (!isAdmin || !authUser || targetUid === authUser.uid || adminActionUid) return;
    setAdminActionUid(targetUid);
    setError(null);
    try {
      await deleteAccessRequestRecord(targetUid);
    } catch {
      setError('Impossible de supprimer cette demande.');
    } finally {
      setAdminActionUid(null);
    }
  };

  const handleTogglePlayAll = async () => {
    const audio = audioRef.current;
    if (!audio || sentences.length === 0) return;

    setError(null);
    if (isPlaying && (playMode === 'full' || playMode === 'sequence')) {
      clearInterSentenceTimer();
      sequenceAdvanceTokenRef.current += 1;
      audio.pause();
      setIsPlaying(false);
      return;
    }

    if (fullAudioBase64) {
      if (playMode === 'full' && audio.src === fullAudioBase64 && audio.currentTime > 0) {
        try {
          audio.playbackRate = playbackRate;
          await audio.play();
          setIsPlaying(true);
          return;
        } catch {
          // Fall back to fresh play
        }
      }
      await playAudioSource(fullAudioBase64, 'full', null, true);
      return;
    }

    const startIdx = activeIndex ?? 0;
    const target = startIdx < sentences.length ? startIdx : 0;
    const targetSentence = sentences[target];
    if (!targetSentence) return;

    const currentSpeed = playbackRateRef.current;
    const cachedItem = sentenceCacheRef.current.get(
      buildSentenceCacheKey(loadedSpeaker, targetSentence.text, currentSpeed)
    );
    const matchingSentenceSrc =
      targetSentence.audioBase64 &&
      targetSentence.cachedSpeaker === loadedSpeaker &&
      targetSentence.cachedSpeed === currentSpeed
        ? targetSentence.audioBase64
        : undefined;
    let src = cachedItem?.audioBase64 || matchingSentenceSrc;

    if (!src) {
      try {
        const fetched = await fetchSentenceAudio(targetSentence.text, loadedSpeaker, currentSpeed);
        attachSentenceAudio(target, targetSentence.text, fetched, loadedSpeaker, currentSpeed);
        src = fetched.audioBase64;
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Erreur lors de la lecture audio.');
        return;
      }
    }

    if (playMode === 'sequence' && audio.src === src && audio.currentTime > 0) {
      try {
        audio.playbackRate = playbackRate;
        await audio.play();
        setIsPlaying(true);
        return;
      } catch {
        // Fall back to fresh play
      }
    }

    sequenceAdvanceTokenRef.current += 1;
    await playAudioSource(src, 'sequence', target, true);
  };

  const handleRestartAll = async () => {
    if (sentences.length === 0) return;
    setError(null);
    sequenceAdvanceTokenRef.current += 1;
    if (fullAudioBase64) {
      await playAudioSource(fullAudioBase64, 'full', null, true);
      return;
    }
    const firstSentence = sentences[0];
    if (!firstSentence) return;
    const currentSpeed = playbackRateRef.current;
    const cachedFirst = sentenceCacheRef.current.get(
      buildSentenceCacheKey(loadedSpeaker, firstSentence.text, currentSpeed)
    );
    const matchingFirstSrc =
      firstSentence.audioBase64 &&
      firstSentence.cachedSpeaker === loadedSpeaker &&
      firstSentence.cachedSpeed === currentSpeed
        ? firstSentence.audioBase64
        : undefined;
    const firstSrc = cachedFirst?.audioBase64 || matchingFirstSrc;
    if (firstSrc) {
      await playAudioSource(firstSrc, 'sequence', 0, true);
    } else {
      try {
        const fetched = await fetchSentenceAudio(firstSentence.text, loadedSpeaker, currentSpeed);
        attachSentenceAudio(0, firstSentence.text, fetched, loadedSpeaker, currentSpeed);
        await playAudioSource(fetched.audioBase64, 'sequence', 0, true);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Erreur lors de la lecture audio.');
      }
    }
  };

  const handleSentenceAction = async (index: number) => {
    const audio = audioRef.current;
    const item = sentences[index];
    if (!audio || !item || isLoading || loadingSentenceIndex !== null) return;

    setError(null);
    clearInterSentenceTimer();
    sequenceAdvanceTokenRef.current += 1;

    if (activeIndex === index && isPlaying) {
      audio.pause();
      setIsPlaying(false);
      return;
    }

    const currentSpeed = playbackRateRef.current;
    const sentenceKey = buildSentenceCacheKey(loadedSpeaker, item.text, currentSpeed);
    const matchingItemSrc =
      item.audioBase64 &&
      item.cachedSpeaker === loadedSpeaker &&
      item.cachedSpeed === currentSpeed
        ? item.audioBase64
        : undefined;
    const existingSrc = sentenceCacheRef.current.get(sentenceKey)?.audioBase64 || matchingItemSrc;

    if (existingSrc) {
      await playAudioSource(existingSrc, 'single', index, true);
      return;
    }

    setLoadingSentenceIndex(index);
    try {
      const fetched = await fetchSentenceAudio(item.text, loadedSpeaker, currentSpeed);
      attachSentenceAudio(index, item.text, fetched, loadedSpeaker, currentSpeed);
      await playAudioSource(fetched.audioBase64, 'single', index, true);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Erreur lors de la lecture de la phrase.');
    } finally {
      setLoadingSentenceIndex(null);
    }
  };

  const handleAudioEnded = () => {
    const currentIdx = activeIndexRef.current;
    if (currentIdx !== null) {
      markSentenceHeard(currentIdx);
    }

    if (playModeRef.current === 'single' || playModeRef.current === 'full') {
      setIsPlaying(false);
      setCurrentTime(0);
      return;
    }

    const list = sentencesRef.current;
    const nextIdx = (currentIdx ?? 0) + 1;
    if (nextIdx >= list.length) {
      setIsPlaying(false);
      setCurrentTime(0);
      return;
    }

    const sessionId = prefetchSessionRef.current;
    const advanceToken = sequenceAdvanceTokenRef.current;

    const scheduleNextPlay = (src: string) => {
      clearInterSentenceTimer();
      interSentenceTimerRef.current = window.setTimeout(() => {
        interSentenceTimerRef.current = null;
        if (
          prefetchSessionRef.current !== sessionId ||
          sequenceAdvanceTokenRef.current !== advanceToken ||
          playModeRef.current !== 'sequence'
        ) {
          return;
        }
        void playAudioSource(src, 'sequence', nextIdx, true);
      }, 200);
    };

    const nextSentence = list[nextIdx];
    const ctx = activeLessonContextRef.current;
    const currentSpeed = playbackRateRef.current;
    const matchingNextSrc =
      nextSentence?.audioBase64 &&
      nextSentence.cachedSpeaker === ctx.speaker &&
      nextSentence.cachedSpeed === currentSpeed
        ? nextSentence.audioBase64
        : undefined;
    const nextSrc =
      sentenceCacheRef.current.get(
        buildSentenceCacheKey(ctx.speaker, nextSentence?.text || '', currentSpeed)
      )?.audioBase64 || matchingNextSrc;

    if (nextSrc) {
      scheduleNextPlay(nextSrc);
      return;
    }

    if (!nextSentence) {
      setIsPlaying(false);
      setCurrentTime(0);
      return;
    }

    void fetchSentenceAudio(nextSentence.text, ctx.speaker, currentSpeed)
      .then((fetched) => {
        if (
          prefetchSessionRef.current !== sessionId ||
          sequenceAdvanceTokenRef.current !== advanceToken ||
          playModeRef.current !== 'sequence'
        ) {
          return;
        }
        attachSentenceAudio(nextIdx, nextSentence.text, fetched, ctx.speaker, currentSpeed);
        scheduleNextPlay(fetched.audioBase64);
      })
      .catch(() => {
        if (
          prefetchSessionRef.current === sessionId &&
          sequenceAdvanceTokenRef.current === advanceToken
        ) {
          setIsPlaying(false);
          setCurrentTime(0);
        }
      });
  };

  const activeSpeakerOption =
    SPEAKER_OPTIONS.find((opt) => opt.id === speaker) ?? SPEAKER_OPTIONS[0];
  const loadedSpeakerOption =
    SPEAKER_OPTIONS.find((opt) => opt.id === loadedSpeaker) ?? SPEAKER_OPTIONS[0];
  const totalSentences = sentences.length;

  const singleFraction = duration > 0 ? Math.min(1, currentTime / duration) : 0;
  const overallProgress =
    playMode === 'sequence' && totalSentences > 0 && activeIndex !== null
      ? Math.min(100, ((activeIndex + singleFraction) / totalSentences) * 100)
      : singleFraction * 100;

  const isGlobalPlaying = isPlaying && (playMode === 'full' || playMode === 'sequence');
  const pendingRequestsCount = accessRequests.filter((item) => item.status === 'pending').length;
  const managedRequests = accessRequests.filter(
    (item) => item.uid !== authUser?.uid && item.email.toLowerCase() !== ADMIN_EMAIL
  );

  return (
    <div className="min-h-dvh flex flex-col bg-[#F7F8FA] text-slate-900 pb-safe">
      <header className="h-16 bg-white border-b border-slate-200 shrink-0">
        <div className="max-w-2xl mx-auto h-full px-4 sm:px-6 flex items-center justify-between gap-2">
          <div className="min-w-0">
            <span className="font-display text-lg font-semibold tracking-tight text-slate-900 block truncate">
              Expression Coach
            </span>
          </div>

          {authUser && isAccessApproved && (
            <div className="flex items-center gap-2 shrink-0">
              {isAdmin && (
                <button
                  type="button"
                  onClick={() => {
                    setAdminOpen((prev) => !prev);
                    setSettingsOpen(false);
                    setKeysOpen(false);
                  }}
                  aria-expanded={adminOpen}
                  aria-controls="coach-admin-panel"
                  className={`min-h-[42px] px-3 rounded-xl border text-xs font-semibold flex items-center gap-1.5 transition-colors whitespace-nowrap shrink-0 ${
                    adminOpen
                      ? 'border-blue-600 bg-blue-50 text-blue-700'
                      : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                  }`}
                >
                  <ShieldCheck className="w-4 h-4 shrink-0" />
                  <span>
                    Admin{pendingRequestsCount > 0 ? ` (${pendingRequestsCount})` : ''}
                  </span>
                </button>
              )}

              <button
                type="button"
                onClick={() => {
                  setKeysOpen((prev) => !prev);
                  setSettingsOpen(false);
                  setAdminOpen(false);
                }}
                aria-expanded={keysOpen}
                aria-controls="coach-keys-panel"
                className={`min-h-[42px] px-3 rounded-xl border text-xs font-medium flex items-center gap-1.5 transition-colors whitespace-nowrap shrink-0 ${
                  keysOpen
                    ? 'border-blue-600 bg-blue-50 text-blue-700'
                    : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                }`}
              >
                <KeyRound className="w-4 h-4 shrink-0" />
                <span className="hidden sm:inline">Mes clés API</span>
              </button>

              <button
                type="button"
                onClick={() => {
                  setSettingsOpen((prev) => !prev);
                  setAdminOpen(false);
                  setKeysOpen(false);
                }}
                aria-expanded={settingsOpen}
                aria-controls="coach-settings-panel"
                className={`min-h-[42px] px-3 rounded-xl border text-xs font-medium flex items-center gap-1.5 transition-colors whitespace-nowrap shrink-0 ${
                  settingsOpen
                    ? 'border-blue-600 bg-blue-50 text-blue-700'
                    : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                }`}
              >
                {settingsOpen ? (
                  <X className="w-4 h-4 shrink-0" />
                ) : (
                  <SlidersHorizontal className="w-4 h-4 shrink-0" />
                )}
                <span className="hidden sm:inline">Paramètres · {activeSpeakerOption.name}</span>
                <span className="sm:hidden">{activeSpeakerOption.name}</span>
              </button>
            </div>
          )}
        </div>
      </header>

      <main className="flex-1 max-w-2xl w-full mx-auto px-4 sm:px-6 py-5 sm:py-8 flex flex-col gap-5 justify-start">
        {!authReady || (authUser && !isAdmin && accessLoading) ? (
          <section className="bg-white border border-slate-200 rounded-2xl p-6 text-center space-y-3 my-auto">
            <Loader2 className="w-6 h-6 animate-spin text-blue-600 mx-auto" />
            <p className="text-sm font-medium text-slate-700">
              Vérification de votre accès en cours...
            </p>
          </section>
        ) : !authUser ? (
          <section
            aria-label="Connexion requise"
            className="bg-white border border-slate-200 rounded-2xl p-6 sm:p-7 space-y-4 my-auto"
          >
            <div className="space-y-1.5">
              <h1 className="font-display text-xl font-semibold text-slate-900">
                Connexion requise
              </h1>
              <p className="text-sm text-slate-600 leading-relaxed">
                Connectez-vous avec votre email Google pour utiliser Expression Coach. Chaque nouvel utilisateur doit être accepté par l’administrateur.
              </p>
            </div>

            <button
              type="button"
              disabled={authBusy}
              onClick={() => void handleGoogleSyncToggle()}
              className="w-full min-h-[48px] px-5 py-2.5 rounded-xl bg-blue-600 hover:bg-blue-700 text-white text-sm font-semibold transition-colors flex items-center justify-center gap-2.5 disabled:opacity-50"
            >
              {authBusy ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin shrink-0" />
                  <span>Connexion en cours...</span>
                </>
              ) : (
                <>
                  <LogIn className="w-4 h-4 shrink-0" />
                  <span>Se connecter avec mon email Google</span>
                </>
              )}
            </button>

            {authError && (
              <p
                role="alert"
                className="text-xs text-red-700 bg-red-50 border border-red-200 rounded-xl px-3.5 py-2.5"
              >
                {authError}
              </p>
            )}
          </section>
        ) : !isAccessApproved ? (
          <section
            aria-label="Autorisation d'accès"
            className="bg-white border border-slate-200 rounded-2xl p-6 sm:p-7 space-y-4 my-auto"
          >
            <div className="flex items-start gap-3">
              {accessStatus === 'rejected' ? (
                <UserX className="w-6 h-6 text-red-600 shrink-0 mt-0.5" />
              ) : (
                <Clock className="w-6 h-6 text-amber-600 shrink-0 mt-0.5" />
              )}
              <div className="min-w-0 space-y-1.5">
                <h1 className="font-display text-lg font-semibold text-slate-900">
                  {accessStatus === 'rejected'
                    ? 'Accès refusé'
                    : 'Demande en attente d’approbation'}
                </h1>
                <p className="text-xs font-medium text-slate-500 break-all">
                  Compte connecté : {authUser.email}
                </p>
                <p className="text-sm text-slate-600 leading-relaxed">
                  {accessStatus === 'rejected'
                    ? 'Votre accès à l’application n’a pas été autorisé par l’administrateur.'
                    : 'Votre demande d’accès a bien été envoyée à l’administrateur. Cette page s’ouvrira automatiquement dès que votre compte sera accepté.'}
                </p>
              </div>
            </div>

            {authError && (
              <p
                role="alert"
                className="text-xs text-red-700 bg-red-50 border border-red-200 rounded-xl px-3.5 py-2.5"
              >
                {authError}
              </p>
            )}

            <button
              type="button"
              disabled={authBusy}
              onClick={() => void handleGoogleSyncToggle()}
              className="w-full min-h-[44px] px-4 py-2 rounded-xl border border-slate-200 bg-slate-50 hover:bg-slate-100 text-slate-700 text-sm font-medium flex items-center justify-center gap-2 transition-colors disabled:opacity-50"
            >
              <LogOut className="w-4 h-4 shrink-0" />
              <span>Se déconnecter</span>
            </button>
          </section>
        ) : (
          <>
            {keysOpen && (
              <section
                id="coach-keys-panel"
                aria-label="Mes clés API"
                className="bg-white border border-slate-200 rounded-2xl p-4 sm:p-5 space-y-4"
              >
                <div className="space-y-1">
                  <h2 className="text-sm font-semibold text-slate-900 flex items-center gap-1.5">
                    <KeyRound className="w-4 h-4 text-blue-600 shrink-0" />
                    <span>Mes clés API personnelles</span>
                  </h2>
                  <p className="text-xs text-slate-500 leading-relaxed">
                    Chaque compte utilise ses propres clés gratuites : vos limites ne sont jamais partagées avec les autres.
                    Vos clés ne sont visibles que par vous. Ajoutez au minimum Gemini ou Groq.
                  </p>
                </div>

                {!keysLoaded ? (
                  <div className="flex items-center gap-2 text-xs text-slate-500">
                    <Loader2 className="w-4 h-4 animate-spin" />
                    <span>Chargement de vos clés...</span>
                  </div>
                ) : (
                  <div className="space-y-3">
                    {API_KEY_FIELDS.map((field) => {
                      const test = keyTests[field.id];
                      const value = keyDrafts[field.id] || '';
                      return (
                        <div key={field.id} className="space-y-1.5">
                          <label
                            htmlFor={`key-${field.id}`}
                            className="text-xs font-semibold text-slate-800 flex items-center gap-1.5 flex-wrap"
                          >
                            <span>{field.label}</span>
                            {field.required && (
                              <span className="text-[10px] font-medium text-blue-700 bg-blue-50 px-1.5 py-0.5 rounded">
                                recommandé
                              </span>
                            )}
                          </label>
                          <div className="flex items-center gap-2">
                            <input
                              id={`key-${field.id}`}
                              type="password"
                              autoComplete="off"
                              spellCheck={false}
                              value={value}
                              onChange={(e) => {
                                setKeyDrafts((prev) => ({ ...prev, [field.id]: e.target.value }));
                                setKeyTests((prev) => ({ ...prev, [field.id]: undefined }));
                              }}
                              placeholder="Collez votre clé ici"
                              className="flex-1 min-w-0 min-h-[42px] px-3 rounded-xl border border-slate-200 bg-white text-sm text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-500"
                            />
                            <button
                              type="button"
                              disabled={!value.trim() || test?.busy}
                              onClick={() => void handleTestKey(field.id)}
                              className="min-h-[42px] px-3 rounded-xl border border-slate-200 bg-slate-50 hover:bg-slate-100 text-xs font-semibold text-slate-700 disabled:opacity-50 shrink-0"
                            >
                              {test?.busy ? <Loader2 className="w-4 h-4 animate-spin" /> : 'Tester'}
                            </button>
                          </div>
                          {test?.message && (
                            <p className={`text-xs ${test.ok ? 'text-emerald-700' : 'text-red-600'}`}>
                              {test.ok ? '✅' : '❌'} {test.message}
                            </p>
                          )}
                          <p className="text-[11px] text-slate-500 leading-relaxed">
                            {field.hint} Clé gratuite :{' '}
                            <a
                              href={field.url}
                              target="_blank"
                              rel="noopener noreferrer"
                              className="text-blue-700 underline"
                            >
                              {field.urlLabel}
                            </a>
                          </p>
                        </div>
                      );
                    })}

                    {keysMessage && (
                      <p className="text-xs font-medium text-slate-700 bg-slate-50 border border-slate-200 rounded-xl px-3 py-2">
                        {keysMessage}
                      </p>
                    )}

                    <button
                      type="button"
                      disabled={keysSaving}
                      onClick={() => void handleSaveKeys()}
                      className="w-full min-h-[44px] px-4 py-2 rounded-xl bg-blue-600 hover:bg-blue-700 text-white text-sm font-semibold flex items-center justify-center gap-2 disabled:opacity-50"
                    >
                      {keysSaving ? <Loader2 className="w-4 h-4 animate-spin" /> : <Check className="w-4 h-4" />}
                      <span>Enregistrer mes clés</span>
                    </button>
                  </div>
                )}
              </section>
            )}

            {isAdmin && adminOpen && (
              <section
                id="coach-admin-panel"
                aria-label="Panneau d'administration"
                className="bg-white border border-slate-200 rounded-2xl p-4 sm:p-5 space-y-4"
              >
                <div className="flex items-center justify-between gap-2 flex-wrap">
                  <div className="min-w-0">
                    <h2 className="text-sm font-semibold text-slate-900 flex items-center gap-1.5">
                      <ShieldCheck className="w-4 h-4 text-blue-600 shrink-0" />
                      <span>Panneau Admin</span>
                    </h2>
                    <p className="text-xs text-slate-500 truncate">{authUser.email}</p>
                  </div>
                  <span className="text-xs font-medium text-slate-600 bg-slate-100 px-2.5 py-1 rounded-lg">
                    {pendingRequestsCount} en attente · {managedRequests.length} total
                  </span>
                </div>

                {managedRequests.length === 0 ? (
                  <p className="text-xs text-slate-500 bg-slate-50 border border-slate-200 rounded-xl px-3.5 py-3">
                    Aucune demande d’utilisateur pour le moment. Lorsqu’une autre personne se connectera avec son email Google, elle apparaîtra ici pour validation.
                  </p>
                ) : (
                  <ul className="space-y-2 max-h-80 overflow-y-auto">
                    {managedRequests.map((reqItem) => {
                      const busy = adminActionUid === reqItem.uid;
                      return (
                        <li
                          key={reqItem.uid}
                          className="rounded-xl border border-slate-200 bg-slate-50/70 p-3 flex flex-col sm:flex-row sm:items-center justify-between gap-2.5 min-w-0"
                        >
                          <div className="min-w-0 space-y-0.5">
                            <div className="flex items-center gap-2 flex-wrap">
                              <span className="text-sm font-medium text-slate-900 truncate">
                                {reqItem.displayName || reqItem.email}
                              </span>
                              <span
                                className={`text-[11px] font-semibold px-2 py-0.5 rounded-md ${
                                  reqItem.status === 'approved'
                                    ? 'bg-emerald-100 text-emerald-800'
                                    : reqItem.status === 'rejected'
                                      ? 'bg-red-100 text-red-700'
                                      : 'bg-amber-100 text-amber-800'
                                }`}
                              >
                                {reqItem.status === 'approved'
                                  ? 'Approuvé'
                                  : reqItem.status === 'rejected'
                                    ? 'Refusé'
                                    : 'En attente'}
                              </span>
                            </div>
                            <p className="text-xs text-slate-500 break-all">{reqItem.email}</p>
                          </div>

                          <div className="flex items-center gap-1.5 shrink-0 self-end sm:self-center">
                            {reqItem.status !== 'approved' && (
                              <button
                                type="button"
                                disabled={busy}
                                onClick={() => void handleAdminStatusChange(reqItem.uid, 'approved')}
                                className="min-h-[36px] px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-700 text-white text-xs font-semibold flex items-center gap-1 disabled:opacity-50"
                              >
                                <Check className="w-3.5 h-3.5 shrink-0" />
                                <span>Accepter</span>
                              </button>
                            )}

                            {reqItem.status !== 'rejected' && (
                              <button
                                type="button"
                                disabled={busy}
                                onClick={() => void handleAdminStatusChange(reqItem.uid, 'rejected')}
                                className="min-h-[36px] px-3 py-1.5 rounded-lg border border-red-200 bg-white hover:bg-red-50 text-red-700 text-xs font-semibold flex items-center gap-1 disabled:opacity-50"
                              >
                                <X className="w-3.5 h-3.5 shrink-0" />
                                <span>{reqItem.status === 'approved' ? 'Révoquer' : 'Refuser'}</span>
                              </button>
                            )}

                            <button
                              type="button"
                              disabled={busy}
                              onClick={() => void handleAdminDeleteRequest(reqItem.uid)}
                              aria-label={`Supprimer ${reqItem.email}`}
                              className="min-h-[36px] min-w-[36px] rounded-lg border border-slate-200 bg-white hover:bg-red-50 hover:text-red-600 text-slate-500 flex items-center justify-center disabled:opacity-50"
                            >
                              <Trash2 className="w-3.5 h-3.5" />
                            </button>
                          </div>
                        </li>
                      );
                    })}
                  </ul>
                )}
              </section>
            )}

            {settingsOpen && (
              <section
                id="coach-settings-panel"
                aria-label="Paramètres de la voix"
                className="bg-white border border-slate-200 rounded-2xl p-5 space-y-4"
              >
                <button
                  type="button"
                  onClick={() => setSettingsOpen(false)}
                  className="min-h-[40px] -ml-1 px-2.5 rounded-lg flex items-center gap-1.5 text-sm font-semibold text-blue-700 hover:bg-blue-50 transition-colors"
                >
                  <ArrowLeft className="w-4 h-4 shrink-0" />
                  <span>Retour</span>
                </button>

                <div className="flex items-center justify-between gap-2">
                  <h2 className="text-sm font-semibold text-slate-900">
                    Voix du coach
                  </h2>
                  <span className="text-xs text-slate-500">Kokoro · Edge · Aura-2</span>
                </div>

            <div className="space-y-2">
              <label
                htmlFor="deepgram-voice-select"
                className="block text-xs font-medium text-slate-700"
              >
                Sélectionner une voix anglaise
              </label>
              <select
                id="deepgram-voice-select"
                disabled={isLoading}
                value={speaker}
                onChange={(e) => setSpeaker(e.target.value as CoachSpeakerId)}
                className="w-full min-h-[46px] rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-sm font-medium text-slate-900 focus:bg-white focus:border-blue-600 focus:outline-none disabled:opacity-50"
              >
                {SPEAKER_OPTIONS.map((opt) => (
                  <option key={opt.id} value={opt.id}>
                    {opt.name} — {opt.tag}, {opt.description} ({opt.id})
                  </option>
                ))}
              </select>
              <p className="text-xs text-slate-500">
                {activeSpeakerOption.name} · {activeSpeakerOption.tag}, {activeSpeakerOption.description}
              </p>
            </div>

            {(enginePrefs.auto || enginePrefs.voice === 'edge-neural') && (
              <div className="space-y-2">
                <label htmlFor="edge-voice-select" className="block text-xs font-medium text-slate-700">
                  Voix Edge
                </label>
                <select
                  id="edge-voice-select"
                  disabled={isLoading}
                  value={enginePrefs.preferredEdgeVoice}
                  onChange={(e) => updateEnginePrefs({ preferredEdgeVoice: e.target.value })}
                  className="w-full min-h-[46px] rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-sm font-medium text-slate-900 focus:bg-white focus:border-blue-600 focus:outline-none disabled:opacity-50"
                >
                  {EDGE_VOICE_OPTIONS.map((opt) => (
                    <option key={opt.id} value={opt.id}>
                      {opt.name} — {opt.tag}
                    </option>
                  ))}
                </select>
              </div>
            )}

            <div className="space-y-3 border-t border-slate-100 pt-4">
              <div className="flex items-center justify-between gap-3">
                <div className="min-w-0">
                  <h3 className="text-xs font-semibold text-slate-900">
                    Moteurs IA (Cerveau &amp; Voix)
                  </h3>
                  <p className="text-[11px] text-slate-500 leading-relaxed">
                    {enginePrefs.auto
                      ? 'Automatique : Gemini → Groq pour le cerveau ; Edge → Deepgram → Kokoro pour la voix.'
                      : 'Manuel : seuls les moteurs choisis ci-dessous sont utilisés.'}
                  </p>
                </div>
                <button
                  type="button"
                  role="switch"
                  aria-checked={enginePrefs.auto}
                  onClick={() => updateEnginePrefs({ auto: !enginePrefs.auto })}
                  className={`min-h-[40px] px-3 rounded-xl text-xs font-semibold border whitespace-nowrap shrink-0 transition-colors ${
                    enginePrefs.auto
                      ? 'bg-blue-600 border-blue-600 text-white'
                      : 'bg-white border-slate-200 text-slate-700 hover:bg-slate-50'
                  }`}
                >
                  {enginePrefs.auto ? 'Automatique activé' : 'Revenir en automatique'}
                </button>
              </div>

              <div className={enginePrefs.auto ? 'opacity-50' : ''}>
                <span className="block text-xs font-medium text-slate-700 mb-1.5">
                  Cerveau (explications et corrections)
                </span>
                <div
                  role="radiogroup"
                  aria-label="Cerveau"
                  className="grid grid-cols-3 gap-1 p-1 bg-slate-100 rounded-xl"
                >
                  {BRAIN_OPTIONS.map((opt) => {
                    const selected = !enginePrefs.auto && enginePrefs.brain === opt.id;
                    const missing = !userKeys[opt.key];
                    return (
                      <button
                        key={opt.id}
                        type="button"
                        role="radio"
                        aria-checked={selected}
                        onClick={() => updateEnginePrefs({ auto: false, brain: opt.id })}
                        className={`min-h-[52px] px-1.5 rounded-lg text-xs font-medium transition-colors ${
                          selected
                            ? 'bg-white text-slate-900 shadow-xs'
                            : 'text-slate-600 hover:text-slate-900'
                        }`}
                      >
                        <span className="block font-semibold">{opt.name}</span>
                        <span className={`block text-[10px] ${missing ? 'text-amber-600' : 'text-slate-500'}`}>
                          {missing ? 'clé manquante' : opt.hint}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className={enginePrefs.auto ? 'opacity-50' : ''}>
                <span className="block text-xs font-medium text-slate-700 mb-1.5">
                  Voix (lecture audio)
                </span>
                <div
                  role="radiogroup"
                  aria-label="Voix"
                  className="grid grid-cols-3 gap-1 p-1 bg-slate-100 rounded-xl"
                >
                  {VOICE_OPTIONS.map((opt) => {
                    const selected = !enginePrefs.auto && enginePrefs.voice === opt.id;
                    const missing = opt.key !== null && !userKeys[opt.key];
                    return (
                      <button
                        key={opt.id}
                        type="button"
                        role="radio"
                        aria-checked={selected}
                        onClick={() => updateEnginePrefs({ auto: false, voice: opt.id })}
                        className={`min-h-[52px] px-1.5 rounded-lg text-xs font-medium transition-colors ${
                          selected
                            ? 'bg-white text-slate-900 shadow-xs'
                            : 'text-slate-600 hover:text-slate-900'
                        }`}
                      >
                        <span className="block font-semibold">{opt.name}</span>
                        <span className={`block text-[10px] ${missing ? 'text-amber-600' : 'text-slate-500'}`}>
                          {missing ? 'clé manquante' : opt.hint}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>

            <div className="space-y-2 border-t border-slate-100 pt-4">
              <div className="flex items-center justify-between gap-2">
                <label
                  htmlFor="playback-speed-slider"
                  className="text-xs font-medium text-slate-700"
                >
                  Vitesse de lecture
                </label>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    aria-label="Ralentir de 0.01x"
                    disabled={playbackRate <= MIN_PLAYBACK_RATE}
                    onClick={() => setPlaybackRate((prev) => clampPlaybackRate(prev - PLAYBACK_RATE_STEP))}
                    className="min-h-[36px] min-w-[36px] rounded-lg border border-slate-200 bg-slate-50 hover:bg-slate-100 text-sm font-mono font-semibold text-slate-700 disabled:opacity-40"
                  >
                    −
                  </button>
                  <span className="min-w-[56px] text-center text-sm font-mono tabular-nums font-semibold text-blue-600">
                    {formatPlaybackRate(playbackRate)}
                  </span>
                  <button
                    type="button"
                    aria-label="Accélérer de 0.01x"
                    disabled={playbackRate >= MAX_PLAYBACK_RATE}
                    onClick={() => setPlaybackRate((prev) => clampPlaybackRate(prev + PLAYBACK_RATE_STEP))}
                    className="min-h-[36px] min-w-[36px] rounded-lg border border-slate-200 bg-slate-50 hover:bg-slate-100 text-sm font-mono font-semibold text-slate-700 disabled:opacity-40"
                  >
                    +
                  </button>
                  {playbackRate !== 1 && (
                    <button
                      type="button"
                      onClick={() => setPlaybackRate(1)}
                      className="ml-1 text-xs font-medium text-slate-500 hover:text-slate-900 underline underline-offset-2"
                    >
                      1x
                    </button>
                  )}
                </div>
              </div>

              <div className="pt-1">
                <div className="min-h-[44px] flex items-center">
                  <input
                    id="playback-speed-slider"
                    type="range"
                    min={MIN_PLAYBACK_RATE}
                    max={MAX_PLAYBACK_RATE}
                    step={PLAYBACK_RATE_STEP}
                    value={playbackRate}
                    aria-label="Vitesse de lecture"
                    onChange={(e) => setPlaybackRate(clampPlaybackRate(Number(e.target.value)))}
                    className="w-full h-1.5 rounded-full bg-slate-200 accent-blue-600 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 focus-visible:ring-offset-2"
                  />
                </div>

                <div className="flex items-center justify-between text-[11px] font-mono tabular-nums text-slate-400">
                  {SPEED_MARKS.map((mark) => (
                    <button
                      key={mark}
                      type="button"
                      onClick={() => setPlaybackRate(mark)}
                      className={`py-1 px-1 transition-colors ${
                        playbackRate === mark
                          ? 'text-blue-600 font-semibold'
                          : 'hover:text-slate-700'
                      }`}
                    >
                      {formatPlaybackRate(mark)}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <div className="space-y-3 border-t border-slate-100 pt-4">
              <div className="flex items-center justify-between gap-2 flex-wrap">
                <button
                  type="button"
                  aria-expanded={showHistory}
                  onClick={() => setShowHistory((prev) => !prev)}
                  className="min-h-[36px] flex items-center gap-2 text-left text-xs font-semibold text-slate-800 hover:text-blue-600 transition-colors"
                >
                  <History className="w-4 h-4 text-slate-500 shrink-0" />
                  <span>Historique ({historyItems.length})</span>
                  {showHistory ? (
                    <ChevronUp className="w-4 h-4 text-slate-400 shrink-0" />
                  ) : (
                    <ChevronDown className="w-4 h-4 text-slate-400 shrink-0" />
                  )}
                </button>

                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    disabled={authBusy}
                    onClick={() => void handleGoogleSyncToggle()}
                    className="min-h-[34px] max-w-[210px] px-2.5 py-1 rounded-lg border border-slate-200 bg-slate-50 hover:bg-slate-100 text-xs font-medium text-slate-700 flex items-center gap-1.5 whitespace-nowrap disabled:opacity-50"
                  >
                    <LogOut className="w-3.5 h-3.5 shrink-0" />
                    <span className="truncate">{authUser.email || 'Compte'} · Quitter</span>
                  </button>

                  {showHistory && historyItems.length > 0 && (
                    <button
                      type="button"
                      onClick={handleClearHistory}
                      aria-label="Effacer tout l'historique"
                      className="min-h-[34px] px-2.5 py-1 rounded-lg border border-slate-200 bg-white hover:bg-red-50 hover:text-red-700 hover:border-red-200 text-xs font-medium text-slate-600 flex items-center gap-1 whitespace-nowrap"
                    >
                      <Trash2 className="w-3.5 h-3.5 shrink-0" />
                      <span>Effacer</span>
                    </button>
                  )}
                </div>
              </div>

              {showHistory && (
                historyItems.length === 0 ? (
                  <p className="text-xs text-slate-500">
                    Aucun mot ou expression pratiqué pour le moment.
                  </p>
                ) : (
                  <ul className="space-y-1.5 max-h-56 overflow-y-auto">
                    {historyItems.map((item) => (
                      <li
                        key={item.id}
                        className="flex items-center justify-between gap-2 rounded-xl border border-slate-200 bg-slate-50/70 px-3 py-2"
                      >
                        <button
                          type="button"
                          disabled={isLoading || loadingSentenceIndex !== null}
                          onClick={() => void startExpressionLesson(item.expression)}
                          className="flex-1 min-w-0 text-left flex items-center justify-between gap-2 text-sm text-slate-800 hover:text-blue-700 disabled:opacity-50"
                        >
                          <span className="truncate font-medium">{item.expression}</span>
                          {item.practiceCount > 1 && (
                            <span className="text-[11px] font-mono tabular-nums text-slate-500 shrink-0">
                              {item.practiceCount}×
                            </span>
                          )}
                        </button>

                        <button
                          type="button"
                          onClick={() => handleDeleteHistoryItem(item.id)}
                          aria-label={`Supprimer ${item.expression}`}
                          className="min-h-[32px] min-w-[32px] rounded-lg text-slate-400 hover:text-red-600 hover:bg-red-50 flex items-center justify-center shrink-0"
                        >
                          <X className="w-3.5 h-3.5" />
                        </button>
                      </li>
                    ))}
                  </ul>
                )
              )}
            </div>

          </section>
        )}

        {/* BLOC 1 : Saisie et pratique orale avec correction audio */}
        {!settingsOpen && (
        <section
          aria-label="Pratiquer à l'oral"
          className="bg-white border border-slate-200 rounded-2xl p-5 sm:p-6 space-y-3"
        >
          <div className="space-y-2">
            <label
              htmlFor="expression-input"
              className="block text-sm font-semibold text-slate-900"
            >
              Expression anglaise ou mot de vocabulaire
            </label>
            <textarea
              id="expression-input"
              rows={2}
              maxLength={240}
              value={expression}
              onChange={(e) => setExpression(e.target.value)}
              placeholder="Ex : break the ice, I'm swamped, grateful..."
              className="w-full rounded-xl border border-slate-200 bg-slate-50 px-4 py-2.5 text-base text-slate-900 placeholder:text-slate-400 focus:bg-white focus:border-blue-600 focus:outline-none transition-colors resize-none"
            />
          </div>

          <div className="space-y-2">
            <button
              type="button"
              onClick={() => void handleToggleRecording()}
              disabled={
                isLoading ||
                isCorrecting ||
                loadingSentenceIndex !== null ||
                (!isRecording && expression.trim().length < 1)
              }
              className={`w-full min-h-[48px] px-5 py-2.5 rounded-xl text-white text-sm font-semibold active:scale-[0.99] transition-colors flex items-center justify-center gap-2.5 whitespace-nowrap focus-visible:outline-2 focus-visible:outline-offset-2 disabled:opacity-50 disabled:cursor-not-allowed ${
                isRecording
                  ? 'bg-red-600 hover:bg-red-700 focus-visible:outline-red-600'
                  : 'bg-blue-600 hover:bg-blue-700 focus-visible:outline-blue-600'
              }`}
            >
              {isCorrecting ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin shrink-0" />
                  <span>Analyse et correction audio...</span>
                </>
              ) : isRecording ? (
                <>
                  <Square className="w-4 h-4 fill-current shrink-0" />
                  <span>Arrêter et corriger ({formatTime(recordingSeconds)})</span>
                </>
              ) : isWebSpeechListening ? (
                <>
                  <Square className="w-4 h-4 fill-current shrink-0" />
                  <span>Écoute en direct (en-US)... Arrêter</span>
                </>
              ) : (
                <>
                  <Mic className="w-4 h-4 shrink-0" />
                  <span>Parler de ce mot / expression</span>
                </>
              )}
            </button>

            <div className="pt-0.5">
              <button
                type="button"
                onClick={() => void handleListenSubmit()}
                disabled={
                  isLoading ||
                  isCorrecting ||
                  isRecording ||
                  isWebSpeechListening ||
                  loadingSentenceIndex !== null ||
                  expression.trim().length < 1
                }
                className="min-h-[38px] px-3 py-1.5 rounded-xl border border-slate-200 bg-slate-50 hover:bg-slate-100 text-slate-700 text-xs font-medium transition-colors flex items-center gap-1.5 whitespace-nowrap disabled:opacity-50 disabled:cursor-not-allowed"
              >
                {isLoading ? (
                  <>
                    <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0" />
                    <span>Chargement...</span>
                  </>
                ) : (
                  <>
                    <Volume2 className="w-3.5 h-3.5 shrink-0" />
                    <span>Écouter le Coach</span>
                  </>
                )}
              </button>
            </div>
          </div>

          {error && (
            <div
              role="alert"
              className="text-xs text-red-700 bg-red-50 border border-red-200 rounded-xl px-3.5 py-2.5 space-y-2"
            >
              <p>{error}</p>
              {showWebSpeechFallback && (
                <button
                  type="button"
                  onClick={startWebSpeechPractice}
                  className="min-h-[36px] px-3 py-1.5 rounded-lg bg-white border border-red-200 text-red-800 hover:bg-red-100 text-xs font-semibold flex items-center gap-1.5"
                >
                  <Mic className="w-3.5 h-3.5 shrink-0" />
                  <span>Réessayer avec le micro navigateur (en-US)</span>
                </button>
              )}
            </div>
          )}
        </section>
        )}

        {/* BLOC 2 : Lecteur audio du coach (explication ou correction vocale) */}
        {sentences.length > 0 && (
          <section
            aria-label="Lecteur audio du coach"
            className="w-full min-w-0 overflow-hidden bg-white border border-slate-200 rounded-2xl p-4 sm:p-5 space-y-3"
          >
            <div className="min-w-0 space-y-1">
              <h2 className="text-xs font-medium text-slate-500 truncate">
                {loadedSessionType === 'correction' ? 'Correction · ' : ''}
                {loadedEngine === 'edge-neural'
                  ? EDGE_VOICE_OPTIONS.find((o) => o.id === enginePrefs.preferredEdgeVoice)?.name
                  : loadedSpeakerOption.name}{' '}
                ({formatVoiceEngineLabel(loadedEngine)}) · {formatPlaybackRate(playbackRate)}
              </h2>
              {loadedExpression && (
                <p className="font-display text-lg sm:text-xl font-semibold text-slate-900 leading-snug break-words">
                  “<StressText text={loadedExpression} marks={stressMarks} />”
                </p>
              )}
            </div>

            <div className="space-y-2.5 border-t border-slate-100 pt-3">
              <div className="flex items-center justify-between gap-2 text-xs font-mono tabular-nums text-slate-500">
                <span className="inline-flex items-center gap-2 min-w-0">
                  <span>
                    {playMode === 'sequence' && activeIndex !== null
                      ? `Phrase ${activeIndex + 1} / ${totalSentences}`
                      : playMode === 'single' && activeIndex !== null
                        ? `Phrase ${activeIndex + 1}`
                        : 'Audio du coach'}
                  </span>
                  {isAudioLoading && (
                    <span className="inline-flex items-center gap-1 font-sans font-medium text-blue-600">
                      <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0" />
                      <span>Audio loading...</span>
                    </span>
                  )}
                </span>
                <span>
                  {formatTime(currentTime)} / {formatTime(duration)}
                </span>
              </div>

              <div className="h-2 w-full bg-slate-100 rounded-full overflow-hidden">
                <div
                  className="h-full bg-blue-600 transition-transform duration-150 origin-left"
                  style={{ transform: `scaleX(${overallProgress / 100})` }}
                />
              </div>

              <div className="flex items-center gap-2 pt-0.5">
                <button
                  type="button"
                  onClick={() => void handleTogglePlayAll()}
                  aria-label={isGlobalPlaying ? 'Mettre en pause' : 'Tout écouter'}
                  className="flex-1 min-h-[44px] px-4 py-2 rounded-xl bg-slate-900 text-white text-sm font-medium hover:bg-slate-800 transition-colors flex items-center justify-center gap-2 whitespace-nowrap"
                >
                  {isGlobalPlaying ? (
                    <>
                      <Pause className="w-4 h-4 shrink-0" />
                      <span>Pause</span>
                    </>
                  ) : (
                    <>
                      <Play className="w-4 h-4 shrink-0" />
                      <span>Tout écouter</span>
                    </>
                  )}
                </button>

                <button
                  type="button"
                  onClick={() => void handleRestartAll()}
                  aria-label="Recommencer depuis le début"
                  className="min-h-[44px] min-w-[44px] px-3 rounded-xl border border-slate-200 bg-white text-slate-700 hover:bg-slate-50 transition-colors flex items-center justify-center gap-2 text-sm font-medium"
                >
                  <RotateCcw className="w-4 h-4 shrink-0" />
                  <span className="hidden sm:inline">Rejouer</span>
                </button>
              </div>
            </div>

            <div className="border-t border-slate-100 pt-2.5">
              <button
                type="button"
                aria-expanded={showTranscript}
                onClick={() => setShowTranscript((prev) => !prev)}
                className="w-full min-h-[40px] px-3 py-1.5 rounded-xl border border-slate-200 bg-slate-50/70 hover:bg-slate-100 transition-colors flex items-center justify-between gap-2 text-xs font-medium text-slate-700"
              >
                <span className="truncate">
                  {showTranscript
                    ? 'Masquer le texte'
                    : `Voir le texte (${totalSentences} phrases)`}
                </span>
                {showTranscript ? (
                  <ChevronUp className="w-4 h-4 text-slate-500 shrink-0" />
                ) : (
                  <ChevronDown className="w-4 h-4 text-slate-500 shrink-0" />
                )}
              </button>
            </div>

            {showTranscript && (
              <div className="space-y-2 pt-1 min-w-0">
                {loadedSessionType === 'correction' && loadedStudentTranscript && (
                  <p className="text-xs text-slate-600 bg-slate-50 border border-slate-200 rounded-xl px-3 py-2 break-words">
                    Votre réponse : « {loadedStudentTranscript} »
                  </p>
                )}
                <p className="text-xs text-slate-500">
                  <span className="font-bold text-blue-700 underline decoration-2 underline-offset-4">Souligné</span>{' '}
                  = syllabe accentuée : dites-la plus fort et plus longtemps.
                </p>
                <ul className="space-y-2">
                    {sentences.map((sentence, idx) => {
                      const isActive = activeIndex === idx;
                      const isNormalPlaying = isActive && isPlaying;
                      const isNormalLoading = loadingSentenceIndex === idx;
                      const wasHeard = heardIndices.has(idx);

                      return (
                        <li
                          key={`${idx}-${sentence.text.slice(0, 20)}`}
                          className={`rounded-xl border p-3 transition-colors flex flex-col sm:flex-row sm:items-center justify-between gap-2.5 min-w-0 ${
                            isActive
                              ? 'border-blue-300 bg-blue-50/50'
                              : 'border-slate-200 bg-slate-50/50'
                          }`}
                        >
                          <p className="text-sm leading-relaxed text-slate-800 flex-1 min-w-0 break-words">
                            <StressText text={sentence.text} marks={stressMarks} />
                          </p>

                          <button
                            type="button"
                            disabled={
                              isLoading ||
                              (loadingSentenceIndex !== null && !isNormalLoading)
                            }
                            onClick={() => void handleSentenceAction(idx)}
                            aria-label={
                              isNormalPlaying
                                ? `Mettre en pause la phrase ${idx + 1}`
                                : wasHeard
                                  ? `Rejouer la phrase ${idx + 1}`
                                  : `Écouter la phrase ${idx + 1}`
                            }
                            className={`min-h-[44px] min-w-[92px] px-3 py-2 rounded-xl text-xs font-semibold transition-colors flex items-center justify-center gap-1.5 whitespace-nowrap shrink-0 self-end sm:self-center disabled:opacity-50 ${
                              isNormalPlaying
                                ? 'bg-slate-900 text-white hover:bg-slate-800'
                                : 'bg-white border border-slate-200 text-slate-800 hover:bg-slate-100'
                            }`}
                          >
                            {isNormalLoading ? (
                              <>
                                <Loader2 className="w-4 h-4 animate-spin shrink-0" />
                                <span>Audio...</span>
                              </>
                            ) : isNormalPlaying ? (
                              <>
                                <Pause className="w-4 h-4 shrink-0" />
                                <span>Pause</span>
                              </>
                            ) : wasHeard ? (
                              <>
                                <RotateCcw className="w-4 h-4 shrink-0" />
                                <span>Rejouer</span>
                              </>
                            ) : (
                              <>
                                <Play className="w-4 h-4 shrink-0" />
                                <span>Écouter</span>
                              </>
                            )}
                          </button>
                        </li>
                      );
                    })}
                </ul>
              </div>
            )}
          </section>
        )}

        {practiceTimings && (
          <section
            aria-label="Timings"
            className="w-full min-w-0 bg-white border border-slate-200 rounded-2xl p-3.5 sm:p-4 space-y-2"
          >
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-xs font-semibold text-slate-700">Timings</h3>
              <button
                type="button"
                onClick={() => {
                  const lines = [
                    `(a) Groq transcription: ${typeof practiceTimings.transcriptionMs === 'number' ? `${practiceTimings.transcriptionMs} ms` : '—'}`,
                    `(b) Groq correction: ${typeof practiceTimings.correctionMs === 'number' ? `${practiceTimings.correctionMs} ms` : '—'}`,
                    `(c) Kokoro first audio: ${typeof practiceTimings.firstAudioMs === 'number' ? `${practiceTimings.firstAudioMs} ms` : '—'}`,
                    `(d) Total until first audio plays: ${typeof practiceTimings.totalMs === 'number' ? `${practiceTimings.totalMs} ms` : '—'}`,
                  ].join('\n');
                  const finishCopy = () => {
                    setTimingsCopied(true);
                    window.setTimeout(() => setTimingsCopied(false), 1800);
                  };
                  if (navigator.clipboard?.writeText) {
                    void navigator.clipboard.writeText(lines).then(finishCopy).catch(() => {
                      const ta = document.createElement('textarea');
                      ta.value = lines;
                      ta.style.position = 'fixed';
                      ta.style.opacity = '0';
                      document.body.appendChild(ta);
                      ta.select();
                      try {
                        document.execCommand('copy');
                        finishCopy();
                      } finally {
                        document.body.removeChild(ta);
                      }
                    });
                  } else {
                    const ta = document.createElement('textarea');
                    ta.value = lines;
                    ta.style.position = 'fixed';
                    ta.style.opacity = '0';
                    document.body.appendChild(ta);
                    ta.select();
                    try {
                      document.execCommand('copy');
                      finishCopy();
                    } finally {
                      document.body.removeChild(ta);
                    }
                  }
                }}
                className="min-h-[32px] px-2.5 py-1 rounded-lg border border-slate-200 bg-slate-50 hover:bg-slate-100 text-xs font-medium text-slate-700 inline-flex items-center gap-1.5 transition-colors"
              >
                {timingsCopied ? (
                  <>
                    <Check className="w-3.5 h-3.5 text-emerald-600 shrink-0" />
                    <span>Copied</span>
                  </>
                ) : (
                  <>
                    <Copy className="w-3.5 h-3.5 shrink-0" />
                    <span>Copy</span>
                  </>
                )}
              </button>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5 text-xs font-mono tabular-nums text-slate-600">
              <p>
                (a) Groq transcription:{' '}
                {typeof practiceTimings.transcriptionMs === 'number'
                  ? `${practiceTimings.transcriptionMs} ms`
                  : '...'}
              </p>
              <p>
                (b) Groq correction:{' '}
                {typeof practiceTimings.correctionMs === 'number'
                  ? `${practiceTimings.correctionMs} ms`
                  : '...'}
              </p>
              <p>
                (c) Kokoro first audio:{' '}
                {typeof practiceTimings.firstAudioMs === 'number'
                  ? `${practiceTimings.firstAudioMs} ms`
                  : '...'}
              </p>
              <p>
                (d) Total until first audio plays:{' '}
                {typeof practiceTimings.totalMs === 'number'
                  ? `${practiceTimings.totalMs} ms`
                  : '...'}
              </p>
            </div>
          </section>
        )}
          </>
        )}
      </main>

      <audio
        ref={audioRef}
        playsInline
        preload="auto"
        className="hidden"
        onLoadedMetadata={(e) => {
          const el = e.currentTarget;
          el.playbackRate = playbackRateRef.current;
          setDuration(Number.isFinite(el.duration) ? el.duration : 0);
        }}
        onPlay={(e) => {
          e.currentTarget.playbackRate = playbackRateRef.current;
        }}
        onTimeUpdate={(e) => {
          setCurrentTime(e.currentTarget.currentTime);
        }}
        onEnded={handleAudioEnded}
        onError={() => {
          if (audioRef.current?.getAttribute('src')) {
            setIsPlaying(false);
            setError('Erreur lors de la lecture de cet extrait audio.');
          }
        }}
      />
    </div>
  );
}
