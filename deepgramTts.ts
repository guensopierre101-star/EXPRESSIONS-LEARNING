import { ALLOW_SERVER_KEYS, getRequestKey } from './userKeys.ts';

export type DeepgramAura2Model =
  | 'aura-2-andromeda-en'
  | 'aura-2-arcas-en';

export type DeepgramCoachSpeaker =
  | 'aura-2-andromeda-en'
  | 'aura-2-arcas-en';

export const DEFAULT_DEEPGRAM_SPEAKER: DeepgramCoachSpeaker = 'aura-2-andromeda-en';

const SPEAKER_TO_AURA2_MODEL: Record<string, DeepgramAura2Model> = {
  'aura-2-andromeda-en': 'aura-2-andromeda-en',
  'aura-2-arcas-en': 'aura-2-arcas-en',
  af_bella: 'aura-2-andromeda-en',
  am_onyx: 'aura-2-arcas-en',
  'aura-2-thalia-en': 'aura-2-andromeda-en',
  'aura-2-asteria-en': 'aura-2-andromeda-en',
  'aura-2-apollo-en': 'aura-2-arcas-en',
  'aura-2-orion-en': 'aura-2-arcas-en',
  Ryan: 'aura-2-arcas-en',
  Vivian: 'aura-2-andromeda-en',
  Serena: 'aura-2-andromeda-en',
};

const LEGACY_TO_SPEAKER: Record<string, DeepgramCoachSpeaker> = {
  af_bella: 'aura-2-andromeda-en',
  am_onyx: 'aura-2-arcas-en',
  'aura-2-thalia-en': 'aura-2-andromeda-en',
  'aura-2-asteria-en': 'aura-2-andromeda-en',
  'aura-2-apollo-en': 'aura-2-arcas-en',
  'aura-2-orion-en': 'aura-2-arcas-en',
  Ryan: 'aura-2-arcas-en',
  Vivian: 'aura-2-andromeda-en',
  Serena: 'aura-2-andromeda-en',
};

const ALLOWED_DEEPGRAM_SPEAKERS: ReadonlySet<string> = new Set([
  'aura-2-andromeda-en',
  'aura-2-arcas-en',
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

const CLAUSE_BREAK_TIER1 = new Set([
  'and',
  'or',
  'but',
  'so',
  'because',
  'when',
  'while',
  'if',
  'unless',
  'until',
  'where',
  'which',
  'who',
  'before',
  'after',
  'during',
  'without',
  'instead',
  'about',
  'around',
  'through',
  'with',
  'from',
  'for',
  'into',
]);

const CLAUSE_BREAK_TIER2 = new Set(['that', 'in', 'on', 'at']);

function paceLongClause(clause: string): string {
  const words = clause.trim().split(/\s+/).filter(Boolean);
  if (words.length < 6) return clause.trim();

  const mid = Math.floor(words.length / 2);
  let bestIdx = -1;
  let bestDist = Infinity;

  for (let i = 3; i <= words.length - 2; i += 1) {
    const clean = words[i].toLowerCase().replace(/[^a-z]/g, '');
    if (CLAUSE_BREAK_TIER1.has(clean)) {
      const dist = Math.abs(i - mid);
      if (dist < bestDist) {
        bestDist = dist;
        bestIdx = i;
      }
    }
  }

  if (bestIdx === -1 && words.length >= 7) {
    for (let i = 3; i <= words.length - 2; i += 1) {
      const clean = words[i].toLowerCase().replace(/[^a-z]/g, '');
      if (CLAUSE_BREAK_TIER2.has(clean)) {
        const dist = Math.abs(i - mid);
        if (dist < bestDist) {
          bestDist = dist;
          bestIdx = i;
        }
      }
    }
  }

  if (bestIdx === -1 && words.length >= 8) {
    bestIdx = mid;
  }

  if (bestIdx === -1) return clause.trim();

  const left = paceLongClause(words.slice(0, bestIdx).join(' '));
  const right = paceLongClause(words.slice(bestIdx).join(' '));
  return `${left}, ${right}`;
}

export function prepareCalmCoachSpeechText(text: string): string {
  const base = stripBracketedTags(text);
  if (!base) return '';
  const withLabelPauses = base
    .replace(
      /\b(Expression|Vocabulary Word|Simple Meaning|Imagine This|Story 1|Story 2|Real-Life Examples|Example 1|Example 2|Simple explanation|When to Use It|Remember|You said|Grammar fixes|A better way to say this is|Here is a better way for you to say it|Another easy example is)\s*:\s*/gi,
      '$1... '
    )
    .replace(/:\s+/g, '... ')
    .replace(/;\s+/g, '... ')
    .replace(/\.{4,}/g, '...')
    .replace(/\s{2,}/g, ' ')
    .trim();

  return withLabelPauses
    .split(/(\.\.\.\s*|[,;:.!?]+\s*)/)
    .map((part, idx) => (idx % 2 === 0 ? paceLongClause(part) : part))
    .join('')
    .replace(/,\s*,+/g, ',')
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

  const cleanText = prepareCalmCoachSpeechText(options.text).slice(0, 1900);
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
