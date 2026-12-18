import { useCallback, useEffect, useRef, useState } from 'react';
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
  MoreHorizontal,
  Pause,
  Play,
  RotateCcw,
  Settings,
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
  | 'M1'
  | 'M2'
  | 'M3'
  | 'M4'
  | 'M5'
  | 'F1'
  | 'F2'
  | 'F3'
  | 'F4'
  | 'F5'
  | 'aura-2-apollo-en'
  | 'aura-2-thalia-en';
type VoiceEngine = 'edge-neural' | 'kokoro';
type BrainEngineChoice = 'auto' | 'gemini' | 'groq';
type VoiceEngineChoice = 'auto' | 'edge-neural' | 'kokoro';

interface EnginePrefs {
  brain: BrainEngineChoice;
  voice: VoiceEngineChoice;
}

const ENGINE_PREFS_STORAGE_KEY = 'expression_coach_engine_prefs';

function readSavedEnginePrefs(): EnginePrefs {
  try {
    const raw = window.localStorage.getItem(ENGINE_PREFS_STORAGE_KEY);
    if (!raw) return { brain: 'auto', voice: 'auto' };
    const parsed = JSON.parse(raw) as Partial<EnginePrefs>;
    const brain: BrainEngineChoice =
      parsed.brain === 'gemini' || parsed.brain === 'groq' ? parsed.brain : 'auto';
    const voice: VoiceEngineChoice =
      parsed.voice === 'edge-neural' || parsed.voice === 'kokoro'
        ? parsed.voice
        : 'auto';
    return { brain, voice };
  } catch {
    return { brain: 'auto', voice: 'auto' };
  }
}

const BRAIN_ENGINE_OPTIONS: ReadonlyArray<{
  value: BrainEngineChoice;
  label: string;
}> = [
  { value: 'auto', label: 'Automatique' },
  { value: 'gemini', label: 'Gemini (ROOD)' },
  { value: 'groq', label: 'Groq (KALHALHA)' },
];

const VOICE_ENGINE_OPTIONS: ReadonlyArray<{
  value: VoiceEngineChoice;
  label: string;
}> = [
  { value: 'auto', label: 'Automatique' },
  { value: 'kokoro', label: 'Kokoro (MYSTRALSON)' },
  { value: 'edge-neural', label: 'Edge (SHANA)' },
];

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
  sttEngineUsed?: 'groq' | 'gemini';
  sttFallbackReason?: string;
  error?: string;
  sttFallbackSuggested?: boolean;
  timings?: {
    serverUploadMs?: number;
    groqWhisperMs?: number;
    fallbackMs?: number;
    transcriptionMs?: number;
    correctionMs?: number;
    serverProcessingMs?: number;
  };
}

interface PracticeTimings {
  uploadMs?: number;
  groqWhisperMs?: number;
  fallbackMs?: number;
  sttEngineUsed?: 'groq' | 'gemini' | 'browser';
  sttFallbackReason?: string;
  audioSizeKb?: number;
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
  if (engine === 'kokoro') return 'MYSTRALSON';
  return 'SHANA';
}

const DEFAULT_SPEAKER: CoachSpeakerId = 'M1';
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
    id: 'M1',
    name: 'COICOU',
    tag: 'Male',
    description: 'Warm, Clear & Balanced',
  },
  {
    id: 'M2',
    name: 'VESTA',
    tag: 'Male',
    description: 'Deep, Calm & Steady',
  },
  {
    id: 'M3',
    name: 'LEADER',
    tag: 'Male',
    description: 'Bright & Natural',
  },
  {
    id: 'M4',
    name: 'LOMA',
    tag: 'Male',
    description: 'Smooth & Friendly',
  },
  {
    id: 'M5',
    name: 'WINI',
    tag: 'Male',
    description: 'Rich & Expressive',
  },
  {
    id: 'aura-2-apollo-en',
    name: 'GUENSO',
    tag: 'Male',
    description: 'Warm, Casual & Friendly',
  },
  {
    id: 'F1',
    name: 'ROSE',
    tag: 'Female',
    description: 'Warm, Clear & Natural',
  },
  {
    id: 'F2',
    name: 'NAHO',
    tag: 'Female',
    description: 'Soft & Gentle',
  },
  {
    id: 'F3',
    name: 'ESTHER',
    tag: 'Female',
    description: 'Bright & Expressive',
  },
  {
    id: 'F4',
    name: 'MONIA',
    tag: 'Female',
    description: 'Calm & Articulate',
  },
  {
    id: 'F5',
    name: 'SEMA',
    tag: 'Female',
    description: 'Crisp & Confident',
  },
  {
    id: 'aura-2-thalia-en',
    name: 'MET.M',
    tag: 'Female',
    description: 'Clear, Confident & Energetic',
  },
];

const SPEED_MARKS: readonly number[] = [0.5, 1, 1.5, 2];

const LEGACY_SPEAKER_MAP: Record<string, CoachSpeakerId> = {
  'aura-2-orion-en': 'M2',
  'aura-2-arcas-en': 'M3',
  'aura-2-andromeda-en': 'F2',
  'aura-2-asteria-en': 'F3',
  Ryan: 'M1',
  Vivian: 'F1',
  Serena: 'F2',
};

function readSavedSpeaker(): CoachSpeakerId {
  try {
    const saved =
      window.localStorage.getItem(SPEAKER_STORAGE_KEY) ||
      window.localStorage.getItem(LEGACY_SPEAKER_STORAGE_KEY);
    if (saved && SPEAKER_OPTIONS.some((opt) => opt.id === saved)) {
      return saved as CoachSpeakerId;
    }
    if (saved && saved in LEGACY_SPEAKER_MAP) {
      return LEGACY_SPEAKER_MAP[saved];
    }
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

function inferUploadExtension(mimeType: string): string {
  const clean = mimeType.toLowerCase();
  if (clean.includes('mp4') || clean.includes('m4a') || clean.includes('aac')) return 'm4a';
  if (clean.includes('ogg') || clean.includes('opus')) return 'ogg';
  if (clean.includes('wav')) return 'wav';
  if (clean.includes('mpeg') || clean.includes('mp3')) return 'mp3';
  return 'webm';
}

const CLAUSE_SPLIT_CONNECTORS = new Set([
  'and',
  'but',
  'so',
  'or',
  'because',
  'when',
  'while',
  'if',
  'unless',
  'until',
  'where',
  'which',
  'who',
  'that',
  'before',
  'after',
  'then',
  'since',
  'although',
  'though',
  'for',
  'with',
  'about',
  'without',
  'instead',
]);

function splitLongTextNatural(text: string, maxLen = 155): string[] {
  const trimmed = text.trim();
  if (trimmed.length <= maxLen) {
    return trimmed.length > 1 && /[A-Za-z0-9]/.test(trimmed) ? [trimmed] : [];
  }

  // 1. Try punctuation boundaries (, ;) and pack tiny fragments up to maxLen
  const punctParts = trimmed
    .split(/(?<=[,;])\s+/)
    .map((p) => p.trim())
    .filter((p) => p.length > 1 && /[A-Za-z0-9]/.test(p));

  if (punctParts.length > 1) {
    const packed: string[] = [];
    let current = '';
    for (const part of punctParts) {
      const candidate = current ? `${current} ${part}` : part;
      if (candidate.length <= maxLen) {
        current = candidate;
      } else {
        if (current) packed.push(current);
        current = part;
      }
    }
    if (current) packed.push(current);
    if (packed.length > 1 || packed[0].length < trimmed.length) {
      return packed.flatMap((chunk) =>
        chunk.length > maxLen ? splitLongTextNatural(chunk, maxLen) : [chunk]
      );
    }
  }

  // 2. No punctuation (or single overlong clause): split at a natural connector near midpoint
  const words = trimmed.split(/\s+/).filter(Boolean);
  if (words.length < 6) return [trimmed];

  const midChar = trimmed.length / 2;
  let charPos = 0;
  let bestConnectorIdx = -1;
  let bestConnectorDist = Infinity;
  let bestAnyIdx = -1;
  let bestAnyDist = Infinity;

  for (let i = 0; i < words.length; i += 1) {
    if (i >= 3 && i <= words.length - 3) {
      const leftLen = charPos - 1;
      const rightLen = trimmed.length - charPos;
      if (leftLen >= 22 && rightLen >= 22) {
        const dist = Math.abs(charPos - midChar);
        if (dist < bestAnyDist) {
          bestAnyDist = dist;
          bestAnyIdx = i;
        }
        const cleanWord = words[i].toLowerCase().replace(/[^a-z]/g, '');
        if (CLAUSE_SPLIT_CONNECTORS.has(cleanWord) && dist < bestConnectorDist) {
          bestConnectorDist = dist;
          bestConnectorIdx = i;
        }
      }
    }
    charPos += words[i].length + 1;
  }

  const splitIdx = bestConnectorIdx !== -1 ? bestConnectorIdx : bestAnyIdx;
  if (splitIdx === -1) return [trimmed];

  const left = words.slice(0, splitIdx).join(' ');
  const right = words.slice(splitIdx).join(' ');
  return [
    ...splitLongTextNatural(left, maxLen),
    ...splitLongTextNatural(right, maxLen),
  ];
}

function splitCoachingParagraphsToSentences(script: string): string[] {
  const cleaned = script.replace(/\r\n/g, '\n').replace(/\s+/g, ' ').trim();
  if (!cleaned) return [];

  const rawSentences = cleaned
    .replace(/\u2026/g, '...')
    .split(/(?<!\b\d)(?<!\.\.)(?<=[.!?])\s+/)
    .map((s) => s.trim())
    .filter((s) => s.length > 1 && /[A-Za-z0-9]/.test(s));

  const splitPieces: string[] = [];
  for (const sentence of rawSentences) {
    splitPieces.push(...splitLongTextNatural(sentence, 165));
  }

  // Shape chunks so chunk 0 gives ~9-10s of audio runway, chunk 1 synthesizes fast (~5s <= 115ch),
  // and chunks 2+ stay in the ~165ch sweet spot (~6s synth vs ~9-10s audio) so playback never outruns TTS.
  const chunks: string[] = [];
  let current = '';
  for (const piece of splitPieces) {
    const maxChunkLen = chunks.length === 0 ? 170 : chunks.length === 1 ? 115 : 165;
    if (!current) {
      current = piece;
    } else if (current.length + 1 + piece.length <= maxChunkLen) {
      current = `${current} ${piece}`;
    } else {
      chunks.push(current);
      current = piece;
    }
  }
  if (current) {
    chunks.push(current);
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
    label: 'ROOD',
    hint: 'Cerveau principal et transcription.',
    url: 'https://aistudio.google.com/apikey',
    urlLabel: 'aistudio.google.com/apikey',
    required: true,
  },
  {
    id: 'groq',
    label: 'KALHALHA',
    hint: 'Cerveau de secours rapide et transcription.',
    url: 'https://console.groq.com/keys',
    urlLabel: 'console.groq.com/keys',
    required: false,
  },
];

function buildRequestHeaders(
  keys: UserApiKeys,
  prefs: EnginePrefs = { brain: 'auto', voice: 'auto' }
): Record<string, string> {
  return {
    ...buildKeyHeaders(keys),
    'x-brain-engine': prefs.brain,
    'x-voice-engine': prefs.voice,
  };
}

function buildKeyHeaders(keys: UserApiKeys): Record<string, string> {
  const headers: Record<string, string> = {};
  if (keys.gemini) headers['x-user-gemini-key'] = keys.gemini;
  if (keys.groq) headers['x-user-groq-key'] = keys.groq;
  return headers;
}

export default function App() {
  const [expression, setExpression] = useState('');
  const [speaker, setSpeaker] = useState<CoachSpeakerId>(() => readSavedSpeaker());
  const [showTranscript, setShowTranscript] = useState(false);
  const [appLinkCopied, setAppLinkCopied] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [settingsTab, setSettingsTab] = useState<'voice' | 'keys'>('voice');
  const [openEngineInfo, setOpenEngineInfo] = useState<'brain' | 'voice' | null>(null);
  const [enginePrefs, setEnginePrefs] = useState<EnginePrefs>(() => readSavedEnginePrefs());
  const enginePrefsRef = useRef<EnginePrefs>(enginePrefs);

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
  const [busyRetryMessage, setBusyRetryMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const lastRetryActionRef = useRef<(() => Promise<void>) | null>(null);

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
  const [historyOpen, setHistoryOpen] = useState(false);
  const [historyMenuOpen, setHistoryMenuOpen] = useState(false);
  const [historyConfirmClear, setHistoryConfirmClear] = useState(false);
  const [confirmDeleteItemId, setConfirmDeleteItemId] = useState<string | null>(null);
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
  const warmedBrainKeysRef = useRef<string>('');
  const [isBrainWarming, setIsBrainWarming] = useState(false);
  const [keysLoaded, setKeysLoaded] = useState(false);
  const [keyDrafts, setKeyDrafts] = useState<UserApiKeys>({});
  const [keyTests, setKeyTests] = useState<
    Partial<Record<ApiKeyService, { busy: boolean; ok?: boolean; message?: string }>>
  >({});
  const [keysSaving, setKeysSaving] = useState(false);
  const [keysMessage, setKeysMessage] = useState<string | null>(null);

  const audioRef = useRef<HTMLAudioElement | null>(null);
  const audioSlot0Ref = useRef<HTMLAudioElement | null>(null);
  const audioSlot1Ref = useRef<HTMLAudioElement | null>(null);
  const activeSlotRef = useRef<0 | 1>(0);
  const blobUrlCacheRef = useRef<Map<string, string>>(new Map());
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

  useEffect(() => {
    enginePrefsRef.current = enginePrefs;
    try {
      window.localStorage.setItem(ENGINE_PREFS_STORAGE_KEY, JSON.stringify(enginePrefs));
    } catch {
      // Ignore storage write errors
    }
  }, [enginePrefs]);

  const updateBrainEngine = (brain: BrainEngineChoice) => {
    setEnginePrefs((prev) => {
      const next = { ...prev, brain };
      enginePrefsRef.current = next;
      return next;
    });
    lessonCacheRef.current.clear();
  };

  const updateVoiceEngine = (voice: VoiceEngineChoice) => {
    setEnginePrefs((prev) => {
      const next = { ...prev, voice };
      enginePrefsRef.current = next;
      return next;
    });
    lessonCacheRef.current.clear();
    sentenceCacheRef.current.clear();
  };

  const isAdmin = isAdminUser(authUser);
  const isAccessApproved = Boolean(authUser && (isAdmin || accessStatus === 'approved'));

  useEffect(() => {
    // Keep server HTTP connection + Kokoro TTS warm immediately when the app opens
    void fetch('/api/warmup', { cache: 'no-store' }).catch(() => {
      // Ignore silent warmup error
    });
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
        if (!loaded.gemini && !loaded.groq) {
          setSettingsTab('keys');
          setSettingsOpen(true);
        }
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

  useEffect(() => {
    const groqTail = userKeys.groq ? userKeys.groq.slice(-6) : '';
    const geminiTail = userKeys.gemini ? userKeys.gemini.slice(-6) : '';
    if (!groqTail && !geminiTail) {
      setIsBrainWarming(false);
      return;
    }
    const fingerprint = `${groqTail}::${geminiTail}`;
    if (warmedBrainKeysRef.current === fingerprint) return;
    warmedBrainKeysRef.current = fingerprint;

    let active = true;
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), 12000);
    setIsBrainWarming(true);
    void fetch('/api/brain-warmup', {
      method: 'POST',
      headers: buildRequestHeaders(userKeys, enginePrefsRef.current),
      signal: controller.signal,
    })
      .catch(() => {
        // Ignore silent startup model check error
      })
      .finally(() => {
        window.clearTimeout(timer);
        if (active) setIsBrainWarming(false);
      });

    return () => {
      active = false;
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [userKeys]);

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

  const toPlayableAudioUrl = useCallback((rawSrc: string): string => {
    if (!rawSrc.startsWith('data:audio/')) return rawSrc;
    const cached = blobUrlCacheRef.current.get(rawSrc);
    if (cached) return cached;
    try {
      const commaIdx = rawSrc.indexOf(',');
      if (commaIdx < 0) return rawSrc;
      const meta = rawSrc.slice(5, commaIdx);
      const mimeType = meta.split(';')[0] || 'audio/wav';
      const base64Data = rawSrc.slice(commaIdx + 1);
      const binary = window.atob(base64Data);
      const bytes = new Uint8Array(binary.length);
      for (let i = 0; i < binary.length; i += 1) {
        bytes[i] = binary.charCodeAt(i);
      }
      const objectUrl = URL.createObjectURL(new Blob([bytes], { type: mimeType }));
      if (blobUrlCacheRef.current.size >= 120) {
        const oldestKey = blobUrlCacheRef.current.keys().next().value;
        if (oldestKey !== undefined) {
          const oldestUrl = blobUrlCacheRef.current.get(oldestKey);
          blobUrlCacheRef.current.delete(oldestKey);
          if (oldestUrl) URL.revokeObjectURL(oldestUrl);
        }
      }
      blobUrlCacheRef.current.set(rawSrc, objectUrl);
      return objectUrl;
    } catch {
      return rawSrc;
    }
  }, []);

  const getStandbySlot = useCallback((): { slot: 0 | 1; el: HTMLAudioElement | null } => {
    const nextSlot: 0 | 1 = activeSlotRef.current === 0 ? 1 : 0;
    return {
      slot: nextSlot,
      el: nextSlot === 0 ? audioSlot0Ref.current : audioSlot1Ref.current,
    };
  }, []);

  const preloadStandbyAudio = useCallback(
    (rawSrc?: string) => {
      if (!rawSrc || (!rawSrc.startsWith('data:audio/') && !rawSrc.startsWith('https://'))) return;
      const { el } = getStandbySlot();
      if (!el || el.dataset.rawSrc === rawSrc) return;
      el.dataset.rawSrc = rawSrc;
      el.src = toPlayableAudioUrl(rawSrc);
      el.defaultPlaybackRate = playbackRateRef.current;
      el.playbackRate = playbackRateRef.current;
      el.load();
    },
    [getStandbySlot, toPlayableAudioUrl]
  );

  useEffect(() => {
    const blobCache = blobUrlCacheRef.current;
    return () => {
      clearInterSentenceTimer();
      stopActiveRecorderStream();
      for (const el of [audioSlot0Ref.current, audioSlot1Ref.current]) {
        if (el) {
          el.pause();
          el.removeAttribute('src');
        }
      }
      for (const objectUrl of blobCache.values()) {
        URL.revokeObjectURL(objectUrl);
      }
      blobCache.clear();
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

  const preloadNextInSequence = useCallback(
    (currentIndex: number | null) => {
      if (currentIndex === null || playModeRef.current !== 'sequence') return;
      const nextSentence = sentencesRef.current[currentIndex + 1];
      if (!nextSentence) return;
      const ctx = activeLessonContextRef.current;
      const currentSpeed = playbackRateRef.current;
      const matchingNextSrc =
        nextSentence.audioBase64 &&
        nextSentence.cachedSpeaker === ctx.speaker &&
        nextSentence.cachedSpeed === currentSpeed
          ? nextSentence.audioBase64
          : undefined;
      const nextSrc =
        sentenceCacheRef.current.get(
          buildSentenceCacheKey(ctx.speaker, nextSentence.text, currentSpeed)
        )?.audioBase64 || matchingNextSrc;
      if (nextSrc) {
        preloadStandbyAudio(nextSrc);
      }
    },
    [preloadStandbyAudio]
  );

  const playAudioSource = useCallback(
    async (
      src: string,
      mode: 'full' | 'sequence' | 'single',
      index: number | null,
      autoPlay: boolean
    ) => {
      const currentEl = audioRef.current ?? audioSlot0Ref.current;
      if (!currentEl) return;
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

      if (!currentEl.paused && !currentEl.ended) {
        currentEl.pause();
      }

      const standby = getStandbySlot();
      const canUsePreloadedStandby =
        Boolean(standby.el) &&
        standby.el?.dataset.rawSrc === src &&
        (standby.el?.readyState ?? 0) >= 2;

      const playableUrl = toPlayableAudioUrl(src);
      let targetEl = currentEl;
      let swappedToStandby = false;

      if (canUsePreloadedStandby && standby.el) {
        activeSlotRef.current = standby.slot;
        audioRef.current = standby.el;
        targetEl = standby.el;
        swappedToStandby = true;
        currentEl.dataset.rawSrc = '';
      } else {
        currentEl.dataset.rawSrc = src;
        currentEl.src = playableUrl;
      }

      targetEl.defaultPlaybackRate = playbackRateRef.current;
      targetEl.playbackRate = playbackRateRef.current;

      setCurrentTime(0);
      setDuration(Number.isFinite(targetEl.duration) ? targetEl.duration : 0);

      if (!autoPlay) {
        setIsPlaying(false);
        return;
      }

      try {
        try {
          await targetEl.play();
        } catch (firstErr) {
          const errName = firstErr instanceof Error ? firstErr.name : '';
          if (swappedToStandby && errName === 'NotAllowedError') {
            activeSlotRef.current = standby.slot === 0 ? 1 : 0;
            audioRef.current = currentEl;
            targetEl = currentEl;
            currentEl.dataset.rawSrc = src;
            currentEl.src = playableUrl;
            currentEl.defaultPlaybackRate = playbackRateRef.current;
            currentEl.playbackRate = playbackRateRef.current;
            await currentEl.play();
          } else {
            throw firstErr;
          }
        }
        targetEl.playbackRate = playbackRateRef.current;
        setIsPlaying(true);
        if (index !== null) {
          markSentenceHeard(index);
        }
        if (mode === 'sequence') {
          preloadNextInSequence(index);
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
    [clearInterSentenceTimer, getStandbySlot, markSentenceHeard, preloadNextInSequence, toPlayableAudioUrl]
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
        const requestOnce = async () => {
          const response = await fetch('/api/tts', {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json',
              ...buildRequestHeaders(userKeysRef.current, enginePrefsRef.current),
            },
            body: JSON.stringify({
              text,
              speaker: targetSpeaker,
              speed: targetSpeed,
            }),
          });

          const rawBody = await response.text();
          let payload: {
            audioBase64?: string;
            mimeType?: string;
            engine?: VoiceEngine;
            error?: string;
          } = {};
          try {
            payload = rawBody ? (JSON.parse(rawBody) as typeof payload) : {};
          } catch {
            payload = {};
          }
          return { response, payload };
        };

        let attempt = await requestOnce().catch(() => null);
        if (
          !attempt ||
          (!attempt.response.ok &&
            (attempt.response.status === 429 || attempt.response.status >= 500))
        ) {
          const waitMs =
            attempt?.response.status === 429 || attempt?.response.status === 503 ? 1200 : 450;
          await new Promise((r) => setTimeout(r, waitMs));
          attempt = await requestOnce();
        }

        const { response, payload } = attempt;
        if (!response.ok || !payload.audioBase64?.startsWith('data:audio/')) {
          const fallbackMsg = response.ok
            ? 'Réponse audio invalide reçue du serveur.'
            : `Impossible de synthétiser cette phrase (HTTP ${response.status}).`;
          throw new Error(payload.error || fallbackMsg);
        }

        const resolvedEngine: VoiceEngine =
          payload.engine === 'kokoro' ? 'kokoro' : 'edge-neural';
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
      if (playModeRef.current === 'sequence' && activeIndexRef.current === index - 1) {
        preloadStandbyAudio(audio.audioBase64);
      }
    },
    [preloadStandbyAudio]
  );

  const prefetchRemainingSentences = useCallback(
    (
      sessionId: number,
      sentenceTexts: string[],
      targetSpeaker: CoachSpeakerId,
      lessonCacheKey: string,
      lessonEngine: VoiceEngine,
      targetSpeed: number = playbackRateRef.current,
      bufferCount: number = sentenceTexts.length
    ): Promise<void> => {
      const targetReady = Math.min(sentenceTexts.length, Math.max(1, bufferCount));
      const attemptedIndices = new Set<number>([0]);
      let settledBuffer = false;
      let resolveBuffer!: () => void;
      const bufferPromise = new Promise<void>((resolve) => {
        resolveBuffer = resolve;
      });

      const checkBufferReady = () => {
        if (settledBuffer) return;
        if (prefetchSessionRef.current !== sessionId) {
          settledBuffer = true;
          resolveBuffer();
          return;
        }
        let allPrefixDone = true;
        for (let i = 0; i < targetReady; i += 1) {
          if (!sentencesRef.current[i]?.audioBase64 && !attemptedIndices.has(i)) {
            allPrefixDone = false;
            break;
          }
        }
        if (allPrefixDone) {
          settledBuffer = true;
          resolveBuffer();
        }
      };

      checkBufferReady();

      const attachAt = async (idx: number) => {
        if (idx >= sentenceTexts.length || prefetchSessionRef.current !== sessionId) return;
        const text = sentenceTexts[idx];
        try {
          const audio = await fetchSentenceAudio(text, targetSpeaker, targetSpeed);
          if (prefetchSessionRef.current !== sessionId) return;
          attachSentenceAudio(idx, text, audio, targetSpeaker, targetSpeed);
        } catch {
          // Keep silent during background prefetch; on-demand playback handles retries
        } finally {
          attemptedIndices.add(idx);
          checkBufferReady();
        }
      };

      // Use a single sequential worker for Kokoro so chunk 1 arrives as fast
      // as possible without queue contention; Edge neural scales safely with 2 workers.
      let nextCursor = 2;
      const runQueueWorker = async (startWithSecond: boolean) => {
        if (startWithSecond && sentenceTexts.length > 1) {
          await attachAt(1);
        }
        while (prefetchSessionRef.current === sessionId) {
          const idx = nextCursor;
          nextCursor += 1;
          if (idx >= sentenceTexts.length) return;
          await attachAt(idx);
        }
      };

      const workers =
        lessonEngine === 'edge-neural'
          ? [runQueueWorker(true), runQueueWorker(false)]
          : [runQueueWorker(true)];

      void Promise.all(workers).then(() => {
        if (!settledBuffer) {
          settledBuffer = true;
          resolveBuffer();
        }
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
      });

      return bufferPromise;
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
    if (isBrainWarming || isLoading || isCorrecting || isRecording || loadingSentenceIndex !== null)
      return;

    const cleaned = rawExpr.trim().replace(/\s+/g, ' ');
    if (cleaned.length < 1) {
      setError('Veuillez saisir une expression anglaise ou un mot de vocabulaire.');
      return;
    }

    setExpression(cleaned);
    setError(null);
    setBusyRetryMessage(null);
    lastRetryActionRef.current = () => startExpressionLesson(cleaned);
    setSettingsOpen(false);
    setHistoryOpen(false);
    setHistoryMenuOpen(false);
    setHistoryConfirmClear(false);
    setConfirmDeleteItemId(null);
    setAdminOpen(false);

    // Déverrouillage mobile dans le gestionnaire de clic utilisateur
    if (audioRef.current) {
      audioRef.current.playbackRate = playbackRateRef.current;
    }

    const cacheKey = `${speaker}::${cleaned.toLowerCase()}`;
    const cached = lessonCacheRef.current.get(cacheKey);
    if (cached) {
      lastRetryActionRef.current = null;
      recordPracticeEntry(cleaned, cached.speaker);
      await applyLessonPayload(cleaned, cached);
      return;
    }

    const sessionId = prefetchSessionRef.current + 1;
    prefetchSessionRef.current = sessionId;
    sequenceAdvanceTokenRef.current += 1;

    setIsLoading(true);
    try {
      const requestCoachScript = async () => {
        const response = await fetch('/api/coach-audio', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            ...buildRequestHeaders(userKeysRef.current, enginePrefsRef.current),
          },
          body: JSON.stringify({
            expression: cleaned,
            speaker,
            scriptOnly: true,
          }),
        });
        const rawBody = await response.text();
        let scriptPayload: CoachScriptPayload = {};
        try {
          scriptPayload = rawBody ? (JSON.parse(rawBody) as CoachScriptPayload) : {};
        } catch {
          scriptPayload = {};
        }
        return { response, scriptPayload };
      };

      let attempt = await requestCoachScript().catch(() => null);
      if (
        !attempt ||
        attempt.response.status === 429 ||
        attempt.response.status === 503 ||
        (!attempt.response.ok && attempt.response.status >= 500 && !attempt.scriptPayload.error)
      ) {
        const isBusyCode =
          attempt?.response.status === 429 || attempt?.response.status === 503;
        if (isBusyCode) {
          setBusyRetryMessage('Serveur occupé, nouvelle tentative en cours...');
        }
        await new Promise((r) => setTimeout(r, isBusyCode ? 1800 : 450));
        if (prefetchSessionRef.current !== sessionId) return;
        attempt = await requestCoachScript();
        setBusyRetryMessage(null);
      }

      const { response, scriptPayload } = attempt;
      if (!response.ok || typeof scriptPayload.script !== 'string') {
        throw new Error(
          scriptPayload.error ||
            `Le service vocal du coach est temporairement indisponible (HTTP ${response.status}).`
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

      setIsLoading(false);
      if (initialSentences.every((s) => Boolean(s.audioBase64))) {
        lessonCacheRef.current.set(cacheKey, {
          engine: firstAudio.engine,
          speaker: resolvedSpeaker,
          sentences: initialSentences,
        });
      } else {
        setIsAudioLoading(false);
        void prefetchRemainingSentences(
          sessionId,
          sentenceTexts,
          resolvedSpeaker,
          cacheKey,
          firstAudio.engine,
          activeSpeed
        );
      }

      lastRetryActionRef.current = null;
      await playAudioSource(firstAudio.audioBase64, 'sequence', 0, true);
    } catch (err) {
      setIsAudioLoading(false);
      setBusyRetryMessage(null);
      setError(err instanceof Error ? err.message : 'Erreur lors de la génération vocale.');
    } finally {
      setBusyRetryMessage(null);
      setIsAudioLoading(false);
      setIsLoading(false);
    }
  };

  const handleListenSubmit = async () => {
    await startExpressionLesson(expression);
  };

  const sendPracticePayload = async (
    bodyPayload:
      | { expression: string; speaker: CoachSpeakerId; audioBlob: Blob }
      | { expression: string; speaker: CoachSpeakerId; textAttempt: string }
  ) => {
    const cleanedExpr = bodyPayload.expression;
    const sessionId = prefetchSessionRef.current + 1;
    prefetchSessionRef.current = sessionId;
    sequenceAdvanceTokenRef.current += 1;

    setError(null);
    setBusyRetryMessage(null);
    lastRetryActionRef.current = () => sendPracticePayload(bodyPayload);
    setShowWebSpeechFallback(false);
    setSettingsOpen(false);
    setHistoryOpen(false);
    setAdminOpen(false);
    setIsCorrecting(true);
    setIsAudioLoading(false);

    if (audioRef.current) {
      audioRef.current.playbackRate = playbackRateRef.current;
    }

    try {
      const requestPracticeOnce = async () => {
        let fetchHeaders: Record<string, string> = buildRequestHeaders(
          userKeysRef.current,
          enginePrefsRef.current
        );
        let fetchBody: BodyInit;
        let sizeKb: number | undefined;

        if ('audioBlob' in bodyPayload) {
          sizeKb = Number((bodyPayload.audioBlob.size / 1024).toFixed(1));
          console.log(
            `[TIMING] audio_upload_size: ${sizeKb.toFixed(1)} KB (${bodyPayload.audioBlob.type || 'audio/webm'})`
          );
          const formData = new FormData();
          const ext = inferUploadExtension(bodyPayload.audioBlob.type || 'audio/webm');
          formData.append('audio', bodyPayload.audioBlob, `recording.${ext}`);
          formData.append('expression', cleanedExpr);
          formData.append('speaker', bodyPayload.speaker);
          fetchBody = formData;
        } else {
          fetchHeaders = { 'Content-Type': 'application/json', ...fetchHeaders };
          fetchBody = JSON.stringify(bodyPayload);
        }

        const fetchStartMs = Date.now();
        const response = await fetch('/api/practice-speaking', {
          method: 'POST',
          headers: fetchHeaders,
          body: fetchBody,
        });
        const rawBody = await response.text();
        const roundTripMs = Date.now() - fetchStartMs;
        let payload: CoachScriptPayload = {};
        try {
          payload = rawBody ? (JSON.parse(rawBody) as CoachScriptPayload) : {};
        } catch {
          payload = {};
        }
        return { response, payload, roundTripMs, audioSizeKb: sizeKb };
      };

      let practiceAttempt = await requestPracticeOnce().catch(() => null);
      if (
        !practiceAttempt ||
        practiceAttempt.response.status === 429 ||
        practiceAttempt.response.status === 503
      ) {
        const isBusyCode =
          practiceAttempt?.response.status === 429 ||
          practiceAttempt?.response.status === 503;
        if (isBusyCode) {
          setBusyRetryMessage('Serveur occupé, nouvelle tentative en cours...');
        }
        await new Promise((r) => setTimeout(r, isBusyCode ? 1600 : 500));
        if (prefetchSessionRef.current !== sessionId) return;
        practiceAttempt = await requestPracticeOnce();
        setBusyRetryMessage(null);
      }

      const { response, payload, roundTripMs, audioSizeKb } = practiceAttempt;
      if (!response.ok || typeof payload.script !== 'string') {
        if (response.status === 429 || payload.sttFallbackSuggested) {
          setShowWebSpeechFallback(Boolean(getSpeechRecognitionConstructor()));
        }
        throw new Error(
          payload.error ||
            `Service temporairement indisponible (${response.status}). Rechargez la page puis réessayez.`
        );
      }

      const serverProcMs = payload.timings?.serverProcessingMs ?? 0;
      const serverUpMs = payload.timings?.serverUploadMs ?? 0;
      const uploadMs =
        'audioBlob' in bodyPayload ? Math.max(serverUpMs, roundTripMs - serverProcMs) : 0;
      const groqWhisperMs = payload.timings?.groqWhisperMs ?? 0;
      const fallbackMs = payload.timings?.fallbackMs ?? 0;
      const correctionMs = payload.timings?.correctionMs;
      const sttEngineUsed: PracticeTimings['sttEngineUsed'] =
        'audioBlob' in bodyPayload ? payload.sttEngineUsed : 'browser';
      const sttFallbackReason = payload.sttFallbackReason;

      if ('audioBlob' in bodyPayload) {
        console.log(
          `[TIMING] (a1) upload_phone_to_server: ${uploadMs}ms (${audioSizeKb?.toFixed(1)} KB)`
        );
        console.log(`[TIMING] (a2) groq_whisper: ${groqWhisperMs}ms`);
        console.log(`[TIMING] (a3) stt_fallback: ${fallbackMs}ms`);
        console.log(
          `[TIMING] STT engine used: ${sttEngineUsed || 'groq'}${sttFallbackReason ? ` (${sttFallbackReason})` : ''}`
        );
      }
      if (typeof correctionMs === 'number') {
        console.log(`[TIMING] (b) groq_correction: ${correctionMs}ms`);
      }

      setTimingsCopied(false);
      setPracticeTimings({
        uploadMs,
        groqWhisperMs,
        fallbackMs,
        sttEngineUsed,
        sttFallbackReason,
        audioSizeKb,
        correctionMs,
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
      setLoadedEngine(firstAudio.engine);
      attachSentenceAudio(0, sentenceTexts[0], firstAudio, resolvedSpeaker, activeSpeed);

      const allSentencesCached =
        sentenceTexts.length <= 1 ||
        sentencesRef.current.every((s) => Boolean(s.audioBase64));

      setIsAudioLoading(false);
      if (!allSentencesCached) {
        void prefetchRemainingSentences(
          sessionId,
          sentenceTexts,
          resolvedSpeaker,
          '',
          firstAudio.engine,
          activeSpeed
        );
      }

      lastRetryActionRef.current = null;
      await playAudioSource(firstAudio.audioBase64, 'sequence', 0, true);
      if (practiceEndAtRef.current !== null) {
        const totalMs = Date.now() - practiceEndAtRef.current;
        console.log(`[TIMING] (d) total_end_to_first_audio_play: ${totalMs}ms`);
        setPracticeTimings((prev) => ({ ...prev, totalMs }));
        practiceEndAtRef.current = null;
      }
    } catch (err) {
      setIsAudioLoading(false);
      setBusyRetryMessage(null);
      practiceEndAtRef.current = null;
      setError(err instanceof Error ? err.message : 'Erreur lors de la correction vocale.');
    } finally {
      setBusyRetryMessage(null);
      setIsCorrecting(false);
    }
  };

  const submitPracticeAttempt = async (audioBlob: Blob) => {
    const cleanedExpr = expression.trim().replace(/\s+/g, ' ');
    if (cleanedExpr.length < 1) {
      setError('Veuillez d’abord saisir le mot ou l’expression à pratiquer.');
      return;
    }

    await sendPracticePayload({
      expression: cleanedExpr,
      speaker,
      audioBlob,
    });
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
    setHistoryOpen(false);
    setAdminOpen(false);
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
    setHistoryOpen(false);
    setAdminOpen(false);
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
        try {
          stream = await navigator.mediaDevices.getUserMedia({
            audio: { channelCount: 1 },
          });
        } catch {
          stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        }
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
          ? new MediaRecorder(stream, { mimeType: preferredMime, audioBitsPerSecond: 24000 })
          : new MediaRecorder(stream, { audioBitsPerSecond: 24000 });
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
          if (next >= 30 && mediaRecorderRef.current?.state === 'recording') {
            practiceEndAtRef.current = Date.now();
            setIsRecording(false);
            if (recordingTimerRef.current !== null) {
              window.clearInterval(recordingTimerRef.current);
              recordingTimerRef.current = null;
            }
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
    setHistoryConfirmClear(false);
    setHistoryMenuOpen(false);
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
      setIsAudioLoading(false);
      if (
        prefetchSessionRef.current !== sessionId ||
        sequenceAdvanceTokenRef.current !== advanceToken ||
        playModeRef.current !== 'sequence'
      ) {
        return;
      }
      void playAudioSource(src, 'sequence', nextIdx, true);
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

    setIsAudioLoading(true);
    void fetchSentenceAudio(nextSentence.text, ctx.speaker, currentSpeed)
      .then((fetched) => {
        if (
          prefetchSessionRef.current !== sessionId ||
          sequenceAdvanceTokenRef.current !== advanceToken ||
          playModeRef.current !== 'sequence'
        ) {
          setIsAudioLoading(false);
          return;
        }
        attachSentenceAudio(nextIdx, nextSentence.text, fetched, ctx.speaker, currentSpeed);
        scheduleNextPlay(fetched.audioBase64);
      })
      .catch(() => {
        setIsAudioLoading(false);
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
              HITS EXPRAVO
            </span>
          </div>

          {authUser && isAccessApproved && (
            <div className="flex items-center gap-1.5 shrink-0">
              {isAdmin && (
                <button
                  type="button"
                  onClick={() => {
                    setAdminOpen((prev) => !prev);
                    setSettingsOpen(false);
                    setHistoryOpen(false);
                  }}
                  aria-label="Administration"
                  title="Admin"
                  aria-expanded={adminOpen}
                  aria-controls="coach-admin-panel"
                  className={`relative min-h-[38px] min-w-[38px] px-2 rounded-xl border text-xs font-semibold flex items-center justify-center gap-1 transition-colors shrink-0 ${
                    adminOpen
                      ? 'border-blue-600 bg-blue-50 text-blue-700'
                      : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                  }`}
                >
                  <ShieldCheck className="w-4 h-4 shrink-0" />
                  {pendingRequestsCount > 0 && (
                    <span className="text-[11px] font-mono tabular-nums text-blue-700">
                      {pendingRequestsCount}
                    </span>
                  )}
                </button>
              )}

              <button
                type="button"
                onClick={() => {
                  setHistoryOpen((prev) => !prev);
                  setHistoryMenuOpen(false);
                  setHistoryConfirmClear(false);
                  setConfirmDeleteItemId(null);
                  setSettingsOpen(false);
                  setAdminOpen(false);
                }}
                aria-label="Historique"
                title="Historique"
                aria-expanded={historyOpen}
                aria-controls="coach-history-panel"
                className={`min-h-[38px] min-w-[38px] rounded-xl border flex items-center justify-center transition-colors shrink-0 ${
                  historyOpen
                    ? 'border-blue-600 bg-blue-50 text-blue-700'
                    : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                }`}
              >
                <History className="w-4 h-4 shrink-0" />
              </button>

              <button
                type="button"
                onClick={() => {
                  setSettingsOpen((prev) => !prev);
                  setHistoryOpen(false);
                  setAdminOpen(false);
                }}
                aria-label="Paramètres"
                title="Paramètres"
                aria-expanded={settingsOpen}
                aria-controls="coach-settings-panel"
                className={`relative min-h-[38px] min-w-[38px] rounded-xl border flex items-center justify-center transition-colors shrink-0 ${
                  settingsOpen
                    ? 'border-blue-600 bg-blue-50 text-blue-700'
                    : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                }`}
              >
                <Settings className="w-4 h-4 shrink-0" />
                {keysLoaded && !userKeys.gemini && !userKeys.groq && (
                  <span
                    aria-hidden="true"
                    className="absolute top-1.5 right-1.5 w-1.5 h-1.5 rounded-full bg-amber-500"
                  />
                )}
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
            {historyOpen && (
              <section
                id="coach-history-panel"
                aria-label="Historique"
                className="bg-white border border-slate-200 rounded-2xl p-5 space-y-4"
              >
                <div className="flex items-center justify-between gap-2">
                  <button
                    type="button"
                    onClick={() => {
                      setHistoryOpen(false);
                      setHistoryMenuOpen(false);
                      setHistoryConfirmClear(false);
                      setConfirmDeleteItemId(null);
                    }}
                    className="min-h-[40px] -ml-1 px-2.5 rounded-lg flex items-center gap-1.5 text-sm font-semibold text-blue-700 hover:bg-blue-50 transition-colors"
                  >
                    <ArrowLeft className="w-4 h-4 shrink-0" />
                    <span>Retour</span>
                  </button>

                  {historyItems.length > 0 && (
                    <div className="relative">
                      <button
                        type="button"
                        onClick={() => {
                          setHistoryMenuOpen((prev) => !prev);
                          setHistoryConfirmClear(false);
                        }}
                        aria-label="Options de l'historique"
                        aria-expanded={historyMenuOpen}
                        className={`min-h-[34px] min-w-[34px] rounded-lg border flex items-center justify-center transition-colors ${
                          historyMenuOpen
                            ? 'border-blue-600 bg-blue-50 text-blue-700'
                            : 'border-slate-200 bg-white text-slate-600 hover:bg-slate-50'
                        }`}
                      >
                        <MoreHorizontal className="w-4 h-4 shrink-0" />
                      </button>

                      {historyMenuOpen && (
                        <div className="absolute right-0 mt-1.5 z-20 min-w-[190px] rounded-xl border border-slate-200 bg-white shadow-lg p-2 space-y-2">
                          {!historyConfirmClear ? (
                            <button
                              type="button"
                              onClick={() => setHistoryConfirmClear(true)}
                              className="w-full min-h-[36px] px-2.5 py-1.5 rounded-lg text-left text-xs font-medium text-red-600 hover:bg-red-50 flex items-center gap-2 transition-colors"
                            >
                              <Trash2 className="w-3.5 h-3.5 shrink-0" />
                              <span>Effacer</span>
                            </button>
                          ) : (
                            <div className="p-1 space-y-2">
                              <p className="text-xs font-medium text-slate-700">
                                Effacer tout l’historique ?
                              </p>
                              <div className="flex items-center gap-1.5">
                                <button
                                  type="button"
                                  onClick={handleClearHistory}
                                  className="flex-1 min-h-[34px] px-2.5 py-1 rounded-lg bg-red-600 hover:bg-red-700 text-white text-xs font-semibold transition-colors"
                                >
                                  Oui
                                </button>
                                <button
                                  type="button"
                                  onClick={() => {
                                    setHistoryConfirmClear(false);
                                    setHistoryMenuOpen(false);
                                  }}
                                  className="flex-1 min-h-[34px] px-2.5 py-1 rounded-lg border border-slate-200 bg-slate-50 hover:bg-slate-100 text-slate-700 text-xs font-medium transition-colors"
                                >
                                  Annuler
                                </button>
                              </div>
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  )}
                </div>

                <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
                  <History className="w-4 h-4 text-slate-500 shrink-0" />
                  <span>{historyItems.length}</span>
                </div>

                {historyItems.length === 0 ? (
                  <p className="text-xs text-slate-500">
                    Aucun mot ou expression pratiqué pour le moment.
                  </p>
                ) : (
                  <ul className="space-y-1.5 max-h-80 overflow-y-auto">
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

                        {confirmDeleteItemId === item.id ? (
                          <div className="flex items-center gap-1 shrink-0">
                            <button
                              type="button"
                              onClick={() => {
                                handleDeleteHistoryItem(item.id);
                                setConfirmDeleteItemId(null);
                              }}
                              aria-label={`Confirmer la suppression de ${item.expression}`}
                              className="min-h-[32px] px-2.5 rounded-lg bg-red-600 hover:bg-red-700 text-white text-xs font-semibold transition-colors"
                            >
                              Oui
                            </button>
                            <button
                              type="button"
                              onClick={() => setConfirmDeleteItemId(null)}
                              aria-label="Annuler"
                              className="min-h-[32px] px-2 rounded-lg border border-slate-200 bg-white hover:bg-slate-100 text-slate-600 text-xs font-medium transition-colors"
                            >
                              Non
                            </button>
                          </div>
                        ) : (
                          <button
                            type="button"
                            onClick={() => setConfirmDeleteItemId(item.id)}
                            aria-label={`Supprimer ${item.expression}`}
                            className="min-h-[32px] min-w-[32px] rounded-lg text-slate-400 hover:text-red-600 hover:bg-red-50 flex items-center justify-center shrink-0"
                          >
                            <X className="w-3.5 h-3.5" />
                          </button>
                        )}
                      </li>
                    ))}
                  </ul>
                )}
              </section>
            )}

            {isAdmin && adminOpen && (
              <section
                id="coach-admin-panel"
                aria-label="Panneau d'administration"
                className="bg-white border border-slate-200 rounded-2xl p-4 sm:p-5 space-y-4"
              >
                <button
                  type="button"
                  onClick={() => setAdminOpen(false)}
                  className="min-h-[40px] -ml-1 px-2.5 rounded-lg flex items-center gap-1.5 text-sm font-semibold text-blue-700 hover:bg-blue-50 transition-colors"
                >
                  <ArrowLeft className="w-4 h-4 shrink-0" />
                  <span>Retour</span>
                </button>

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

                <div className="rounded-xl border border-blue-200 bg-blue-50 p-3.5 space-y-2.5">
                  <p className="text-xs font-semibold text-blue-900">Lien de l’app à partager</p>
                  <div className="flex items-center gap-2">
                    <input
                      readOnly
                      value={window.location.origin}
                      onFocus={(e) => e.currentTarget.select()}
                      className="min-w-0 flex-1 rounded-lg border border-blue-200 bg-white px-3 py-2 text-xs text-slate-900"
                    />
                    <button
                      type="button"
                      onClick={() => {
                        void navigator.clipboard
                          ?.writeText(window.location.origin)
                          .then(() => {
                            setAppLinkCopied(true);
                            window.setTimeout(() => setAppLinkCopied(false), 2000);
                          })
                          .catch(() => {});
                      }}
                      className="min-h-[36px] shrink-0 rounded-lg bg-blue-600 px-3 text-xs font-semibold text-white hover:bg-blue-700"
                    >
                      {appLinkCopied ? 'Copié ✓' : 'Copier'}
                    </button>
                  </div>
                  <ul className="space-y-1 text-xs text-slate-700">
                    <li>
                      <span className="font-semibold">Android :</span> ouvrir dans Chrome, puis « Installer l’application ».
                    </li>
                    <li>
                      <span className="font-semibold">iPhone :</span> ouvrir dans Safari, puis Partager → « Sur l’écran d’accueil ».
                    </li>
                    <li>Ensuite, validez la demande de la personne ci-dessous.</li>
                  </ul>
                </div>

                <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5 space-y-2">
                  <p className="text-xs font-semibold text-slate-900">Nom de domaine (optionnel)</p>
                  <p className="text-xs text-slate-700">
                    Un nom de domaine, par exemple « monsite.com », remplace l’adresse onrender.com dans le lien. Il s’achète une fois par an sur un site comme Namecheap, puis on le connecte à Render (Settings → Custom Domains).
                  </p>
                  <a
                    href="https://www.namecheap.com/"
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex min-h-[36px] items-center rounded-lg bg-slate-900 px-3 text-xs font-semibold text-white hover:bg-slate-700"
                  >
                    Ouvrir Namecheap
                  </a>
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
                aria-label="Paramètres"
                className="bg-white border border-slate-200 rounded-2xl p-5 space-y-4"
              >
                <div className="flex items-center justify-between gap-2">
                  <button
                    type="button"
                    onClick={() => setSettingsOpen(false)}
                    className="min-h-[40px] -ml-1 px-2.5 rounded-lg flex items-center gap-1.5 text-sm font-semibold text-blue-700 hover:bg-blue-50 transition-colors"
                  >
                    <ArrowLeft className="w-4 h-4 shrink-0" />
                    <span>Retour</span>
                  </button>

                  <button
                    type="button"
                    disabled={authBusy}
                    onClick={() => void handleGoogleSyncToggle()}
                    className="min-h-[34px] max-w-[200px] px-2.5 py-1 rounded-lg border border-slate-200 bg-slate-50 hover:bg-slate-100 text-xs font-medium text-slate-700 flex items-center gap-1.5 whitespace-nowrap disabled:opacity-50"
                  >
                    <LogOut className="w-3.5 h-3.5 shrink-0" />
                    <span className="truncate">{authUser.email || 'Compte'} · Quitter</span>
                  </button>
                </div>

                <div
                  role="tablist"
                  aria-label="Catégories de paramètres"
                  className="grid grid-cols-2 gap-1 p-1 bg-slate-100 rounded-xl"
                >
                  <button
                    type="button"
                    role="tab"
                    aria-selected={settingsTab === 'voice'}
                    onClick={() => setSettingsTab('voice')}
                    className={`min-h-[40px] px-3 rounded-lg text-xs font-semibold flex items-center justify-center gap-1.5 transition-colors ${
                      settingsTab === 'voice'
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    <SlidersHorizontal className="w-3.5 h-3.5 shrink-0" />
                    <span>Paramètres voix</span>
                  </button>

                  <button
                    type="button"
                    role="tab"
                    aria-selected={settingsTab === 'keys'}
                    onClick={() => setSettingsTab('keys')}
                    className={`min-h-[40px] px-3 rounded-lg text-xs font-semibold flex items-center justify-center gap-1.5 transition-colors ${
                      settingsTab === 'keys'
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    <KeyRound className="w-3.5 h-3.5 shrink-0" />
                    <span>Mes clés</span>
                    {keysLoaded && !userKeys.gemini && !userKeys.groq && (
                      <span
                        aria-hidden="true"
                        className="w-1.5 h-1.5 rounded-full bg-amber-500 shrink-0"
                      />
                    )}
                  </button>
                </div>

                {settingsTab === 'keys' ? (
                  <div className="space-y-4">
                    <div className="space-y-1">
                      <h2 className="text-sm font-semibold text-slate-900">
                        Mes clés API personnelles
                      </h2>
                      <p className="text-xs text-slate-500 leading-relaxed">
                        Chaque compte utilise ses propres clés gratuites : vos limites ne sont jamais partagées avec les autres.
                        Vos clés ne sont visibles que par vous. Ajoutez au minimum ROOD ou KALHALHA.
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
                  </div>
                ) : (
                  <div className="space-y-4">
                    <div className="flex items-center justify-between gap-2">
                      <h2 className="text-sm font-semibold text-slate-900">
                        Voix du coach
                      </h2>
                    </div>

            <div className="space-y-2">
              <label
                htmlFor="coach-voice-select"
                className="block text-xs font-medium text-slate-700"
              >
                Sélectionner une voix anglaise
              </label>
              <select
                id="coach-voice-select"
                disabled={isLoading}
                value={speaker}
                onChange={(e) => setSpeaker(e.target.value as CoachSpeakerId)}
                className="w-full min-h-[46px] rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-sm font-medium text-slate-900 focus:bg-white focus:border-blue-600 focus:outline-none disabled:opacity-50"
              >
                {SPEAKER_OPTIONS.map((opt) => (
                  <option key={opt.id} value={opt.id}>
                    {opt.name} — {opt.tag}, {opt.description}
                  </option>
                ))}
              </select>
              <p className="text-xs text-slate-500">
                {activeSpeakerOption.name} · {activeSpeakerOption.tag}, {activeSpeakerOption.description}
              </p>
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

            <div className="border-t border-slate-100 pt-4 space-y-2">
              <div className="rounded-xl border border-slate-200 bg-slate-50 overflow-hidden">
                <button
                  type="button"
                  aria-expanded={openEngineInfo === 'brain'}
                  onClick={() =>
                    setOpenEngineInfo((prev) => (prev === 'brain' ? null : 'brain'))
                  }
                  className="w-full min-h-[48px] px-3.5 py-2.5 flex items-center justify-between gap-2 text-left hover:bg-slate-100/70 transition-colors"
                >
                  <div className="min-w-0">
                    <p className="text-xs font-semibold text-slate-900">JELOVE-US</p>
                    <p className="text-[11px] text-slate-500">
                      Cerveau (explications et corrections)
                    </p>
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    <span className="text-[11px] font-medium text-emerald-700 bg-emerald-50 border border-emerald-200 rounded-md px-2 py-0.5">
                      {BRAIN_ENGINE_OPTIONS.find((o) => o.value === enginePrefs.brain)?.label ??
                        'Automatique'}
                    </span>
                    <ChevronDown
                      className={`w-4 h-4 text-slate-400 transition-transform ${
                        openEngineInfo === 'brain' ? 'rotate-180 text-slate-700' : ''
                      }`}
                    />
                  </div>
                </button>
                {openEngineInfo === 'brain' && (
                  <div className="px-3.5 pb-3.5 pt-2.5 border-t border-slate-200/80 bg-white space-y-2">
                    <div className="grid grid-cols-1 gap-1.5" role="radiogroup" aria-label="JELOVE-US Cerveau">
                      {BRAIN_ENGINE_OPTIONS.map((opt) => {
                        const selected = enginePrefs.brain === opt.value;
                        return (
                          <button
                            key={opt.value}
                            type="button"
                            role="radio"
                            aria-checked={selected}
                            onClick={() => updateBrainEngine(opt.value)}
                            className={`w-full min-h-[38px] px-3 py-1.5 rounded-lg border text-xs font-medium flex items-center justify-between transition-colors ${
                              selected
                                ? 'border-blue-600 bg-blue-50 text-blue-800 font-semibold'
                                : 'border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100'
                            }`}
                          >
                            <span>{opt.label}</span>
                            {selected && <Check className="w-3.5 h-3.5 text-blue-700 shrink-0" />}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}
              </div>

              <div className="rounded-xl border border-slate-200 bg-slate-50 overflow-hidden">
                <button
                  type="button"
                  aria-expanded={openEngineInfo === 'voice'}
                  onClick={() =>
                    setOpenEngineInfo((prev) => (prev === 'voice' ? null : 'voice'))
                  }
                  className="w-full min-h-[48px] px-3.5 py-2.5 flex items-center justify-between gap-2 text-left hover:bg-slate-100/70 transition-colors"
                >
                  <div className="min-w-0">
                    <p className="text-xs font-semibold text-slate-900">FED</p>
                    <p className="text-[11px] text-slate-500">Voix (lecture audio)</p>
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    <span className="text-[11px] font-medium text-emerald-700 bg-emerald-50 border border-emerald-200 rounded-md px-2 py-0.5">
                      {VOICE_ENGINE_OPTIONS.find((o) => o.value === enginePrefs.voice)?.label ??
                        'Automatique'}
                    </span>
                    <ChevronDown
                      className={`w-4 h-4 text-slate-400 transition-transform ${
                        openEngineInfo === 'voice' ? 'rotate-180 text-slate-700' : ''
                      }`}
                    />
                  </div>
                </button>
                {openEngineInfo === 'voice' && (
                  <div className="px-3.5 pb-3.5 pt-2.5 border-t border-slate-200/80 bg-white space-y-2">
                    <div className="grid grid-cols-1 gap-1.5" role="radiogroup" aria-label="FED Voix">
                      {VOICE_ENGINE_OPTIONS.map((opt) => {
                        const selected = enginePrefs.voice === opt.value;
                        return (
                          <button
                            key={opt.value}
                            type="button"
                            role="radio"
                            aria-checked={selected}
                            onClick={() => updateVoiceEngine(opt.value)}
                            className={`w-full min-h-[38px] px-3 py-1.5 rounded-lg border text-xs font-medium flex items-center justify-between transition-colors ${
                              selected
                                ? 'border-blue-600 bg-blue-50 text-blue-800 font-semibold'
                                : 'border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100'
                            }`}
                          >
                            <span>{opt.label}</span>
                            {selected && <Check className="w-3.5 h-3.5 text-blue-700 shrink-0" />}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}
              </div>
            </div>

                  </div>
                )}
              </section>
            )}

        {/* BLOC 1 : Saisie et pratique orale avec correction audio */}
        {!settingsOpen && !historyOpen && !adminOpen && (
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
              disabled={isBrainWarming}
              value={expression}
              onChange={(e) => setExpression(e.target.value)}
              placeholder={
                isBrainWarming
                  ? 'Vérification rapide des modèles en cours...'
                  : "Ex : break the ice, I'm swamped, grateful..."
              }
              className="w-full rounded-xl border border-slate-200 bg-slate-50 px-4 py-2.5 text-base text-slate-900 placeholder:text-slate-400 focus:bg-white focus:border-blue-600 focus:outline-none transition-colors resize-none disabled:opacity-60 disabled:bg-slate-100 disabled:cursor-not-allowed"
            />
            {isBrainWarming && (
              <div
                role="status"
                className="flex items-center gap-2 text-xs text-slate-600 pt-0.5"
              >
                <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0 text-blue-600" />
                <span>Vérification rapide des modèles disponibles...</span>
              </div>
            )}
          </div>

          <div className="space-y-2">
            <button
              type="button"
              onClick={() => void handleToggleRecording()}
              disabled={
                isBrainWarming ||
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
                  isBrainWarming ||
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

          {busyRetryMessage && !error && (
            <div
              role="status"
              className="text-xs text-amber-800 bg-amber-50 border border-amber-200 rounded-xl px-3.5 py-2.5 flex items-center gap-2"
            >
              <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0 text-amber-600" />
              <span>{busyRetryMessage}</span>
            </div>
          )}

          {error && (
            <div
              role="alert"
              className="text-xs text-red-700 bg-red-50 border border-red-200 rounded-xl px-3.5 py-2.5 space-y-2"
            >
              <p>{error}</p>
              <div className="flex flex-wrap items-center gap-2">
                {lastRetryActionRef.current && (
                  <button
                    type="button"
                    disabled={isLoading || isCorrecting}
                    onClick={() => {
                      const retry = lastRetryActionRef.current;
                      if (retry) void retry();
                    }}
                    className="min-h-[36px] px-3 py-1.5 rounded-lg bg-white border border-red-200 text-red-800 hover:bg-red-100 text-xs font-semibold flex items-center gap-1.5 disabled:opacity-50"
                  >
                    <RotateCcw className="w-3.5 h-3.5 shrink-0" />
                    <span>Réessayer</span>
                  </button>
                )}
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
            </div>
          )}
        </section>
        )}

        {/* BLOC 2 : Lecteur audio du coach (explication ou correction vocale) */}
        {!adminOpen && sentences.length > 0 && (
          <section
            aria-label="Lecteur audio du coach"
            className="w-full min-w-0 overflow-hidden bg-white border border-slate-200 rounded-2xl p-4 sm:p-5 space-y-3"
          >
            <div className="min-w-0 space-y-1">
              <h2 className="text-xs font-medium text-slate-500 truncate">
                {loadedSessionType === 'correction' ? 'Correction · ' : ''}
                {loadedSpeakerOption.name} ({formatVoiceEngineLabel(loadedEngine)}) · {formatPlaybackRate(playbackRate)}
              </h2>
              {loadedExpression && (
                <p className="font-display text-lg sm:text-xl font-semibold text-slate-900 leading-snug break-words">
                  “{loadedExpression}”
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
                            {sentence.text}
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
                    `(a1) Upload (phone -> server): ${typeof practiceTimings.uploadMs === 'number' ? `${practiceTimings.uploadMs} ms${typeof practiceTimings.audioSizeKb === 'number' ? ` (${practiceTimings.audioSizeKb.toFixed(1)} KB)` : ''}` : '—'}`,
                    `(a2) KALHALHA STT: ${typeof practiceTimings.groqWhisperMs === 'number' ? `${practiceTimings.groqWhisperMs} ms` : '—'}`,
                    `(a3) Fallback: ${typeof practiceTimings.fallbackMs === 'number' ? `${practiceTimings.fallbackMs} ms` : '—'}`,
                    `STT engine used: ${practiceTimings.sttEngineUsed === 'groq' ? 'KALHALHA' : practiceTimings.sttEngineUsed === 'gemini' ? 'ROOD' : practiceTimings.sttEngineUsed || '—'}${practiceTimings.sttFallbackReason ? ` (${practiceTimings.sttFallbackReason})` : ''}`,
                    `(b) KALHALHA correction: ${typeof practiceTimings.correctionMs === 'number' ? `${practiceTimings.correctionMs} ms` : '—'}`,
                    `(c) Voice first audio: ${typeof practiceTimings.firstAudioMs === 'number' ? `${practiceTimings.firstAudioMs} ms` : '—'}`,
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
                (a1) Upload (phone -&gt; server):{' '}
                {typeof practiceTimings.uploadMs === 'number'
                  ? `${practiceTimings.uploadMs} ms${typeof practiceTimings.audioSizeKb === 'number' ? ` (${practiceTimings.audioSizeKb.toFixed(1)} KB)` : ''}`
                  : '...'}
              </p>
              <p>
                (a2) KALHALHA STT:{' '}
                {typeof practiceTimings.groqWhisperMs === 'number'
                  ? `${practiceTimings.groqWhisperMs} ms`
                  : '...'}
              </p>
              <p>
                (a3) Fallback:{' '}
                {typeof practiceTimings.fallbackMs === 'number'
                  ? `${practiceTimings.fallbackMs} ms`
                  : '...'}
              </p>
              <p>
                STT engine used:{' '}
                {practiceTimings.sttEngineUsed === 'groq'
                  ? 'KALHALHA'
                  : practiceTimings.sttEngineUsed === 'gemini'
                    ? 'ROOD'
                    : practiceTimings.sttEngineUsed || '...'}
              </p>
              <p>
                (b) KALHALHA correction:{' '}
                {typeof practiceTimings.correctionMs === 'number'
                  ? `${practiceTimings.correctionMs} ms`
                  : '...'}
              </p>
              <p>
                (c) Voice first audio:{' '}
                {typeof practiceTimings.firstAudioMs === 'number'
                  ? `${practiceTimings.firstAudioMs} ms`
                  : '...'}
              </p>
              <p className="sm:col-span-2">
                (d) Total until first audio plays:{' '}
                {typeof practiceTimings.totalMs === 'number'
                  ? `${practiceTimings.totalMs} ms`
                  : '...'}
              </p>
              {practiceTimings.sttFallbackReason && (
                <p className="sm:col-span-2 text-amber-700">
                  Fallback trigger: {practiceTimings.sttFallbackReason}
                </p>
              )}
            </div>
          </section>
        )}
          </>
        )}
      </main>

      {([0, 1] as const).map((slot) => (
        <audio
          key={slot}
          data-slot={slot}
          ref={(el) => {
            if (slot === 0) {
              audioSlot0Ref.current = el;
              if (activeSlotRef.current === 0) audioRef.current = el;
            } else {
              audioSlot1Ref.current = el;
              if (activeSlotRef.current === 1) audioRef.current = el;
            }
          }}
          playsInline
          preload="auto"
          className="hidden"
          onLoadedMetadata={(e) => {
            if (Number(e.currentTarget.dataset.slot) !== activeSlotRef.current) return;
            const el = e.currentTarget;
            el.playbackRate = playbackRateRef.current;
            setDuration(Number.isFinite(el.duration) ? el.duration : 0);
          }}
          onPlay={(e) => {
            e.currentTarget.playbackRate = playbackRateRef.current;
          }}
          onTimeUpdate={(e) => {
            if (Number(e.currentTarget.dataset.slot) !== activeSlotRef.current) return;
            setCurrentTime(e.currentTarget.currentTime);
          }}
          onEnded={(e) => {
            if (Number(e.currentTarget.dataset.slot) !== activeSlotRef.current) return;
            handleAudioEnded();
          }}
          onError={(e) => {
            if (Number(e.currentTarget.dataset.slot) !== activeSlotRef.current) return;
            if (e.currentTarget.getAttribute('src')) {
              setIsPlaying(false);
              setError('Erreur lors de la lecture de cet extrait audio.');
            }
          }}
        />
      ))}
    </div>
  );
}
