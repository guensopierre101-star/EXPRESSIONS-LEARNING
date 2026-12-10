import { ALLOW_SERVER_KEYS, getRequestKey } from './userKeys.ts';

export type DeepgramAura2Model =
  | 'aura-2-thalia-en'
  | 'aura-2-orion-en'
  | 'aura-2-apollo-en'
  | 'aura-2-andromeda-en'
  | 'aura-2-arcas-en'
  | 'aura-2-asteria-en'
  | 'aura-2-helena-en';

export type DeepgramCoachSpeaker =
  | 'aura-2-thalia-en'
  | 'aura-2-orion-en'
  | 'aura-2-apollo-en'
  | 'aura-2-andromeda-en'
  | 'aura-2-arcas-en'
  | 'aura-2-asteria-en';

export const DEFAULT_DEEPGRAM_SPEAKER: DeepgramCoachSpeaker = 'aura-2-apollo-en';

const SPEAKER_TO_AURA2_MODEL: Record<string, DeepgramAura2Model> = {
  'aura-2-thalia-en': 'aura-2-thalia-en',
  'aura-2-orion-en': 'aura-2-orion-en',
  'aura-2-apollo-en': 'aura-2-apollo-en',
  'aura-2-andromeda-en': 'aura-2-andromeda-en',
  'aura-2-arcas-en': 'aura-2-arcas-en',
  'aura-2-asteria-en': 'aura-2-asteria-en',
  'aura-2-helena-en': 'aura-2-helena-en',
  Ryan: 'aura-2-apollo-en',
  Vivian: 'aura-2-thalia-en',
  Serena: 'aura-2-andromeda-en',
};

const LEGACY_TO_SPEAKER: Record<string, DeepgramCoachSpeaker> = {
  Ryan: 'aura-2-apollo-en',
  Vivian: 'aura-2-thalia-en',
  Serena: 'aura-2-andromeda-en',
};

const ALLOWED_DEEPGRAM_SPEAKERS: ReadonlySet<string> = new Set([
  'aura-2-thalia-en',
  'aura-2-orion-en',
  'aura-2-apollo-en',
  'aura-2-andromeda-en',
  'aura-2-arcas-en',
  'aura-2-asteria-en',
]);

const DEEPGRAM_SPEAK_URL = 'https://api.deepgram.com/v1/speak';
const MAX_DEEPGRAM_CACHE = 240;
const deepgramAudioCache = new Map<string, DeepgramSynthesisResult>();

export interface DeepgramSynthesisResult {
  audioBase64: string;
  mimeType: string;
  speaker: DeepgramCoachSpeaker;
  model: DeepgramAura2Model;
}

export function stripBracketedTags(text: string): string {
  return text
    .replace(/\[[^\]]*\]/g, ' ')
    .replace(/[*_`#]/g, '')
    .replace(/\s+([,.!?])/g, '$1')
    .replace(/\s{2,}/g, ' ')
    .trim();
}

export function resolveDeepgramSpeaker(raw: unknown): DeepgramCoachSpeaker {
  if (typeof raw !== 'string') return DEFAULT_DEEPGRAM_SPEAKER;
  const trimmed = raw.trim();
  if (ALLOWED_DEEPGRAM_SPEAKERS.has(trimmed)) {
    return trimmed as DeepgramCoachSpeaker;
  }
  if (trimmed in LEGACY_TO_SPEAKER) {
    return LEGACY_TO_SPEAKER[trimmed];
  }
  return DEFAULT_DEEPGRAM_SPEAKER;
}

export function mapSpeakerToAura2Model(speaker: DeepgramCoachSpeaker): DeepgramAura2Model {
  return SPEAKER_TO_AURA2_MODEL[speaker] ?? SPEAKER_TO_AURA2_MODEL[DEFAULT_DEEPGRAM_SPEAKER];
}

export function getDeepgramApiKey(): string | null {
  const ownKey = getRequestKey('deepgram');
  if (ownKey) return ownKey;
  if (!ALLOW_SERVER_KEYS) return null;
  const candidates = [
    process.env.DEEPGRAM_API_KEY,
    process.env.DEEPGRAM_KEY,
    process.env.DEEPGRAM,
    process.env.VITE_DEEPGRAM_API_KEY,
  ];
  for (const candidate of candidates) {
    if (!candidate) continue;
    let cleaned = candidate.trim().replace(/^["']|["']$/g, '').trim();
    cleaned = cleaned.replace(/^(DEEPGRAM_API_KEY|DEEPGRAM_KEY|DEEPGRAM)\s*=\s*/i, '');
    cleaned = cleaned.replace(/^(Token|Bearer)\s+/i, '');
    cleaned = cleaned.replace(/^["']|["']$/g, '').replace(/\s+/g, '');
    if (cleaned.length > 0) return cleaned;
  }
  return null;
}

export async function synthesizeWithDeepgramAura2(options: {
  text: string;
  speaker?: DeepgramCoachSpeaker;
  timeoutMs?: number;
}): Promise<DeepgramSynthesisResult> {
  const apiKey = getDeepgramApiKey();
  if (!apiKey) {
    throw new Error('Votre clé Deepgram n’est pas configurée (menu « Mes clés API »).');
  }

  const cleanText = stripBracketedTags(options.text).slice(0, 1900);
  if (!cleanText) {
    throw new Error('Texte vocal vide pour Deepgram Aura-2.');
  }

  const speaker = resolveDeepgramSpeaker(options.speaker);
  const model = mapSpeakerToAura2Model(speaker);
  const cacheKey = `${model}::${cleanText}`;

  const cached = deepgramAudioCache.get(cacheKey);
  if (cached) {
    return cached;
  }

  const timeoutMs = options.timeoutMs ?? 20000;
  const url = `${DEEPGRAM_SPEAK_URL}?model=${encodeURIComponent(model)}`;

  const response = await fetch(url, {
    method: 'POST',
    headers: {
      Authorization: `Token ${apiKey}`,
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ text: cleanText }),
    signal: AbortSignal.timeout(timeoutMs),
  });

  if (!response.ok) {
    const errText = await response.text().catch(() => '');
    const safeErr = errText.replace(/Token\s+[A-Za-z0-9._-]+/gi, 'Token ***').slice(0, 180);
    throw new Error(`Deepgram Aura-2 (${response.status}): ${safeErr || response.statusText}`);
  }

  const contentTypeHeader = (response.headers.get('content-type') || 'audio/mpeg')
    .split(';')[0]
    .trim()
    .toLowerCase();
  const mimeType = contentTypeHeader.startsWith('audio/') ? contentTypeHeader : 'audio/mpeg';

  const buffer = Buffer.from(await response.arrayBuffer());
  if (buffer.length < 128) {
    throw new Error('Flux audio Deepgram Aura-2 vide ou invalide.');
  }

  const result: DeepgramSynthesisResult = {
    audioBase64: `data:${mimeType};base64,${buffer.toString('base64')}`,
    mimeType,
    speaker,
    model,
  };

  if (deepgramAudioCache.size >= MAX_DEEPGRAM_CACHE) {
    const oldestKey = deepgramAudioCache.keys().next().value;
    if (oldestKey !== undefined) {
      deepgramAudioCache.delete(oldestKey);
    }
  }
  deepgramAudioCache.set(cacheKey, result);

  return result;
}
