import { AsyncLocalStorage } from 'node:async_hooks';
import type { NextFunction, Request, Response } from 'express';
import { ALLOWED_EDGE_VOICES, DEFAULT_EDGE_VOICE } from './edgeTts.ts';
import type { EdgeVoiceId } from './edgeTts.ts';
import { ALLOWED_DEEPGRAM_VOICES, DEFAULT_DEEPGRAM_VOICE } from './deepgramTts.ts';
import type { DeepgramVoiceId } from './deepgramTts.ts';

export type ApiKeyService = 'gemini' | 'groq';
export type RequestApiKeys = Partial<Record<ApiKeyService, string>>;

/** Moteur « Cerveau » (texte) et « Voix » choisis par l'utilisateur. 'auto' = ordre de secours automatique. */
export type BrainEngine = 'auto' | 'groq' | 'gemini';
export type VoiceEngineChoice =
  | 'auto'
  | 'edge-neural'
  | 'kokoro';

interface RequestContext {
  keys: RequestApiKeys;
  brain: BrainEngine;
  voice: VoiceEngineChoice;
  edgeVoice: EdgeVoiceId;
  deepgramKey: string | null;
  deepgramEnabled: boolean;
  deepgramVoice: DeepgramVoiceId;
  userScope: string | null;
}

const BRAIN_VALUES: readonly BrainEngine[] = ['auto', 'groq', 'gemini'];
const VOICE_VALUES: readonly VoiceEngineChoice[] = [
  'auto',
  'edge-neural',
  'kokoro',
];

export const API_KEY_SERVICES: readonly ApiKeyService[] = [
  'gemini',
  'groq',
];

const KEY_HEADERS: Record<ApiKeyService, string> = {
  gemini: 'x-user-gemini-key',
  groq: 'x-user-groq-key',
};

/**
 * Par défaut, les clés du serveur (variables d'environnement / Secrets) ne sont
 * JAMAIS utilisées : chaque utilisateur doit fournir ses propres clés.
 * Mettre ALLOW_SERVER_KEYS=true uniquement pour un usage strictement personnel
 * (par ex. en local) si vous voulez que le serveur retombe sur ses propres clés.
 */
export const ALLOW_SERVER_KEYS = process.env.ALLOW_SERVER_KEYS === 'true';

const store = new AsyncLocalStorage<RequestContext>();

const KEY_PATTERN = /^[A-Za-z0-9._~+/=-]{8,400}$/;

export function sanitizeUserKey(raw: unknown): string | null {
  if (typeof raw !== 'string') return null;
  let cleaned = raw.trim().replace(/^["']|["']$/g, '').trim();
  cleaned = cleaned.replace(/^(Bearer|Token)\s+/i, '');
  cleaned = cleaned.replace(/^["']|["']$/g, '').replace(/\s+/g, '');
  return KEY_PATTERN.test(cleaned) ? cleaned : null;
}

/**
 * À placer AVANT le handler d'une route /api qui appelle une IA
 * (et APRÈS multer pour les routes avec upload audio).
 * Lit les clés envoyées par le navigateur de l'utilisateur et les rend
 * disponibles uniquement pour la durée de cette requête.
 */
export function withUserKeys(req: Request, _res: Response, next: NextFunction): void {
  const keys: RequestApiKeys = {};
  for (const service of API_KEY_SERVICES) {
    const headerValue = req.headers[KEY_HEADERS[service]];
    const raw = Array.isArray(headerValue) ? headerValue[0] : headerValue;
    const cleaned = sanitizeUserKey(raw);
    if (cleaned) keys[service] = cleaned;
  }

  const brainRaw = req.headers['x-brain-engine'];
  const voiceRaw = req.headers['x-voice-engine'];
  const brainValue = (Array.isArray(brainRaw) ? brainRaw[0] : brainRaw) as BrainEngine | undefined;
  const voiceValue = (Array.isArray(voiceRaw) ? voiceRaw[0] : voiceRaw) as
    | VoiceEngineChoice
    | undefined;
  const brain = brainValue && BRAIN_VALUES.includes(brainValue) ? brainValue : 'auto';
  const voice = voiceValue && VOICE_VALUES.includes(voiceValue) ? voiceValue : 'auto';

  const edgeRaw = req.headers['x-edge-voice'];
  const edgeValue = (Array.isArray(edgeRaw) ? edgeRaw[0] : edgeRaw) as EdgeVoiceId | undefined;
  const edgeVoice = edgeValue && ALLOWED_EDGE_VOICES.has(edgeValue) ? edgeValue : DEFAULT_EDGE_VOICE;

  const dgKeyRaw = req.headers['x-user-deepgram-key'];
  const dgKey = sanitizeUserKey(Array.isArray(dgKeyRaw) ? dgKeyRaw[0] : dgKeyRaw);
  const dgEnabledRaw = req.headers['x-deepgram-enabled'];
  const dgEnabledFlag = (Array.isArray(dgEnabledRaw) ? dgEnabledRaw[0] : dgEnabledRaw) === 'true';
  const deepgramEnabled = dgEnabledFlag && Boolean(dgKey);

  const dgVoiceRaw = req.headers['x-deepgram-voice'];
  const dgVoiceValue = (Array.isArray(dgVoiceRaw) ? dgVoiceRaw[0] : dgVoiceRaw)
    ?.trim()
    .toLowerCase() as DeepgramVoiceId | undefined;
  const deepgramVoice =
    dgVoiceValue && ALLOWED_DEEPGRAM_VOICES.has(dgVoiceValue)
      ? dgVoiceValue
      : DEFAULT_DEEPGRAM_VOICE;

  const userScopeRaw = req.headers['x-user-scope'];
  const userScopeCandidate = (Array.isArray(userScopeRaw) ? userScopeRaw[0] : userScopeRaw)?.trim();
  const userScope =
    userScopeCandidate && /^[A-Za-z0-9_-]{4,128}$/.test(userScopeCandidate)
      ? userScopeCandidate
      : null;

  store.run(
    { keys, brain, voice, edgeVoice, deepgramKey: dgKey, deepgramEnabled, deepgramVoice, userScope },
    () => next()
  );
}

export function getRequestKey(service: ApiKeyService): string | null {
  return store.getStore()?.keys[service] ?? null;
}

export function getDeepgramKey(): string | null {
  return store.getStore()?.deepgramKey ?? null;
}

export function isDeepgramEnabled(): boolean {
  const ctx = store.getStore();
  return Boolean(ctx?.deepgramEnabled && ctx?.deepgramKey);
}

export function getPreferredBrain(): BrainEngine {
  return store.getStore()?.brain ?? 'auto';
}

export function getPreferredVoice(): VoiceEngineChoice {
  return store.getStore()?.voice ?? 'auto';
}

export function getPreferredEdgeVoice(): EdgeVoiceId {
  return store.getStore()?.edgeVoice ?? DEFAULT_EDGE_VOICE;
}

export function getPreferredDeepgramVoice(): DeepgramVoiceId {
  return store.getStore()?.deepgramVoice ?? DEFAULT_DEEPGRAM_VOICE;
}

/** Identifiant opaque facultatif pour isoler les caches/cooldowns serveur par utilisateur. Ne sert jamais à l'authentification. */
export function getUserScopeHint(): string | null {
  return store.getStore()?.userScope ?? null;
}

/** Vrai si ce moteur « Cerveau » peut être utilisé (mode auto = tous ; mode manuel = seulement celui choisi). */
export function brainAllows(engine: Exclude<BrainEngine, 'auto'>): boolean {
  const pref = getPreferredBrain();
  return pref === 'auto' || pref === engine;
}
