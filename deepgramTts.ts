import {
  prepareCalmCoachSpeechText,
  resolveCoachSpeaker,
} from './coachSpeechUtils.ts';
import type { CoachVoiceSpeaker } from './coachSpeechUtils.ts';

export type DeepgramVoiceId =
  | 'aura-2-apollo-en'
  | 'aura-2-orion-en'
  | 'aura-2-arcas-en'
  | 'aura-2-aries-en'
  | 'aura-2-orpheus-en'
  | 'aura-2-mars-en'
  | 'aura-2-thalia-en'
  | 'aura-2-andromeda-en'
  | 'aura-2-helena-en'
  | 'aura-2-asteria-en'
  | 'aura-2-harmonia-en'
  | 'aura-2-vesta-en';

export const DEFAULT_DEEPGRAM_VOICE: DeepgramVoiceId = 'aura-2-thalia-en';

export const ALLOWED_DEEPGRAM_VOICES: ReadonlySet<DeepgramVoiceId> = new Set<DeepgramVoiceId>([
  'aura-2-apollo-en',
  'aura-2-orion-en',
  'aura-2-arcas-en',
  'aura-2-aries-en',
  'aura-2-orpheus-en',
  'aura-2-mars-en',
  'aura-2-thalia-en',
  'aura-2-andromeda-en',
  'aura-2-helena-en',
  'aura-2-asteria-en',
  'aura-2-harmonia-en',
  'aura-2-vesta-en',
]);

const SPEAKER_ALIAS_TO_DEEPGRAM_VOICE: Record<string, DeepgramVoiceId> = {
  M1: 'aura-2-apollo-en',
  M2: 'aura-2-orion-en',
  M3: 'aura-2-arcas-en',
  M4: 'aura-2-aries-en',
  M5: 'aura-2-orpheus-en',
  'aura-2-apollo-en': 'aura-2-apollo-en',
  'aura-2-orion-en': 'aura-2-orion-en',
  'aura-2-arcas-en': 'aura-2-arcas-en',
  'aura-2-aries-en': 'aura-2-aries-en',
  'aura-2-orpheus-en': 'aura-2-orpheus-en',
  'aura-2-mars-en': 'aura-2-mars-en',
  F1: 'aura-2-thalia-en',
  F2: 'aura-2-andromeda-en',
  F3: 'aura-2-asteria-en',
  F4: 'aura-2-helena-en',
  F5: 'aura-2-harmonia-en',
  'aura-2-thalia-en': 'aura-2-thalia-en',
  'aura-2-andromeda-en': 'aura-2-andromeda-en',
  'aura-2-helena-en': 'aura-2-helena-en',
  'aura-2-asteria-en': 'aura-2-asteria-en',
  'aura-2-harmonia-en': 'aura-2-harmonia-en',
  'aura-2-vesta-en': 'aura-2-vesta-en',
};

const COACH_SPEAKER_TO_DEEPGRAM_VOICE: Record<CoachVoiceSpeaker, DeepgramVoiceId> = {
  'flux-kit-en': 'aura-2-apollo-en',
  'flux-haley-en': 'aura-2-thalia-en',
  'flux-sienna-en': 'aura-2-asteria-en',
};

export interface DeepgramSynthesisResult {
  audioBase64: string;
  mimeType: string;
  speaker: CoachVoiceSpeaker;
  voiceModel: DeepgramVoiceId;
}

export function resolveDeepgramVoice(
  rawSpeaker: string,
  speaker: CoachVoiceSpeaker,
  deepgramVoice?: string
): DeepgramVoiceId {
  const explicit = (deepgramVoice || '').trim().toLowerCase() as DeepgramVoiceId;
  if (explicit && ALLOWED_DEEPGRAM_VOICES.has(explicit)) {
    return explicit;
  }
  const key = rawSpeaker.trim();
  return (
    SPEAKER_ALIAS_TO_DEEPGRAM_VOICE[key] ||
    SPEAKER_ALIAS_TO_DEEPGRAM_VOICE[key.toUpperCase()] ||
    COACH_SPEAKER_TO_DEEPGRAM_VOICE[speaker] ||
    DEFAULT_DEEPGRAM_VOICE
  );
}

export async function synthesizeWithDeepgramTts(options: {
  apiKey: string;
  text: string;
  rawSpeaker?: string;
  speaker?: CoachVoiceSpeaker;
  deepgramVoice?: string;
  timeoutMs?: number;
}): Promise<DeepgramSynthesisResult> {
  const apiKey = options.apiKey.trim();
  if (!apiKey) {
    throw new Error('Clé Deepgram manquante.');
  }

  const cleanText = prepareCalmCoachSpeechText(options.text).slice(0, 1900);
  if (!cleanText || !/[A-Za-z0-9]/.test(cleanText)) {
    throw new Error('Texte vocal vide pour Deepgram TTS.');
  }

  const speaker = resolveCoachSpeaker(options.speaker ?? options.rawSpeaker);
  const voiceModel = resolveDeepgramVoice(
    options.rawSpeaker || '',
    speaker,
    options.deepgramVoice
  );
  const timeoutMs = Math.max(3000, Math.min(options.timeoutMs ?? 15000, 30000));

  const endpoint = `https://api.deepgram.com/v1/speak?model=${encodeURIComponent(voiceModel)}&encoding=mp3`;
  const response = await fetch(endpoint, {
    method: 'POST',
    headers: {
      Authorization: `Token ${apiKey}`,
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ text: cleanText }),
    signal: AbortSignal.timeout(timeoutMs),
  });

  if (!response.ok) {
    if (response.status === 401) {
      throw new Error('Clé Deepgram invalide ou expirée.');
    }
    if (response.status === 402) {
      throw new Error('Crédits Deepgram insuffisants.');
    }
    if (response.status === 429) {
      throw new Error('Deepgram (429): limite atteinte.');
    }
    throw new Error(`Deepgram TTS indisponible (HTTP ${response.status}).`);
  }

  const buffer = Buffer.from(await response.arrayBuffer());
  if (buffer.length < 128) {
    throw new Error('Flux audio Deepgram vide ou invalide.');
  }

  const headerType = (response.headers.get('content-type') || 'audio/mpeg')
    .split(';')[0]
    .trim()
    .toLowerCase();
  const mimeType = headerType.startsWith('audio/') ? headerType : 'audio/mpeg';

  return {
    audioBase64: `data:${mimeType};base64,${buffer.toString('base64')}`,
    mimeType,
    speaker,
    voiceModel,
  };
}
