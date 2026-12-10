import { AsyncLocalStorage } from 'node:async_hooks';
import type { NextFunction, Request, Response } from 'express';

export type ApiKeyService = 'gemini' | 'groq' | 'deepgram' | 'nvidia';
export type RequestApiKeys = Partial<Record<ApiKeyService, string>>;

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

const store = new AsyncLocalStorage<RequestApiKeys>();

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
  store.run(keys, () => next());
}

export function getRequestKey(service: ApiKeyService): string | null {
  return store.getStore()?.[service] ?? null;
}
