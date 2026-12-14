import { AsyncLocalStorage } from 'node:async_hooks';
import type { NextFunction, Request, Response } from 'express';
import { ALLOWED_EDGE_VOICES, DEFAULT_EDGE_VOICE } from './edgeTts.ts';
import type { EdgeVoiceId } from './edgeTts.ts';

export type ApiKeyService = 'gemini' | 'groq' | 'deepgram' | 'nvidia';
export type RequestApiKeys = Partial<Record<ApiKeyService, string>>;

/** Moteur « Cerveau » (texte) et « Voix » choisis par l'utilisateur. 'auto' = ordre de secours automatique. */
export type BrainEngine = 'auto' | 'groq' | 'gemini' | 'nvidia';
export type VoiceEngineChoice =
  | 'auto'
  | 'kokoro'
  | 'edge-neural'
  | 'deepgram-aura-2';

interface RequestContext {
  keys: RequestApiKeys;
  brain: BrainEngine;
  voice: VoiceEngineChoice;
  edgeVoice: EdgeVoiceId;
}

const BRAIN_VALUES: readonly BrainEngine[] = ['auto', 'groq', 'gemini', 'nvidia'];
const VOICE_VALUES: readonly VoiceEngineChoice[] = [
  'auto',
  'kokoro',
  'edge-neural',
  'deepgram-aura-2',
];

export const API_KEY_SERVICES: readonly ApiKeyService[] = [
  'gemini',
  'groq',
  'deepgram',
  'nvidia',
];

const KEY_HEADERS: Record<ApiKeyService, string> = {
  gemini: 'x-user-gemini-key',
  groq: 'x-user-groq-key',
  deepgram: 'x-user-deepgram-key',
  nvidia: 'x-user-nvidia-key',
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

  store.run({ keys, brain, voice, edgeVoice }, () => next());
}

export function getRequestKey(service: ApiKeyService): string | null {
  return store.getStore()?.keys[service] ?? null;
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

/** Vrai si ce moteur « Cerveau » peut être utilisé (mode auto = tous ; mode manuel = seulement celui choisi). */
export function brainAllows(engine: Exclude<BrainEngine, 'auto'>): boolean {
  const pref = getPreferredBrain();
  return pref === 'auto' || pref === engine;
}
