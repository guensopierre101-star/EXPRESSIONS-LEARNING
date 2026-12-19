import 'dotenv/config';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import express from 'express';
import type { NextFunction, Request, Response } from 'express';
import { GoogleGenAI } from '@google/genai';
import multer from 'multer';
import {
  synthesizeEdgeCoachLesson,
  synthesizeEdgeSpeech,
} from './edgeTts.ts';
import type { EdgeVoiceId } from './edgeTts.ts';
import {
  prepareCalmCoachSpeechText,
  resolveCoachSpeaker,
  stripBracketedTags,
} from './coachSpeechUtils.ts';
import type { CoachVoiceSpeaker } from './coachSpeechUtils.ts';
import { synthesizeWithDeepgramTts } from './deepgramTts.ts';
import { KOKORO_PAUSED, synthesizeWithKokoroTts } from './kokoroTts.ts';
import {
  ALLOW_SERVER_KEYS,
  brainAllows,
  getDeepgramKey,
  getPreferredBrain,
  getPreferredDeepgramVoice,
  getPreferredVoice,
  getRequestKey,
  getUserScopeHint,
  isDeepgramEnabled,
  sanitizeUserKey,
  withUserKeys,
} from './userKeys.ts';
import type { ApiKeyService } from './userKeys.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const GROQ_API_BASE = 'https://api.groq.com/openai/v1';
const GEMINI_TEXT_MODELS = ['gemini-3.5-flash-lite', 'gemini-4-hydrogen'] as const;
const GEMINI_TRANSCRIBE_MODELS = [
  'gemini-3.5-transcribe',
  'gemini-3.5-flash-lite',
  'gemini-4-hydrogen',
] as const;

type CoachVoiceEngine = 'deepgram' | 'edge-neural' | 'kokoro';

interface CoachSentenceItem {
  text: string;
  audioBase64?: string;
  mimeType?: string;
}

interface CachedCoachPayload {
  engine: CoachVoiceEngine;
  speaker: CoachVoiceSpeaker;
  voiceModel?: string;
  fullAudioBase64?: string;
  fullMimeType?: string;
  sentences: CoachSentenceItem[];
}

interface CachedTtsPayload {
  audioBase64: string;
  mimeType: string;
  speaker: CoachVoiceSpeaker;
  voiceModel?: string;
  engine: CoachVoiceEngine;
}

const MAX_COACH_CACHE = 120;
const MAX_TTS_CACHE = 320;
const MAX_MODEL_STATE_ENTRIES = 600;
const MAX_WARMUP_ENTRIES = 200;
const MAX_KOKORO_STATES = 200;
const coachAudioCache = new Map<string, CachedCoachPayload>();
const coachScriptCache = new Map<string, string>();
const inFlightCoachScripts = new Map<string, Promise<string>>();
const ttsAudioCache = new Map<string, CachedTtsPayload>();
const inFlightTtsRequests = new Map<string, Promise<CachedTtsPayload>>();

function hashSecret(value: string): string {
  return createHash('sha256').update(value).digest('hex').slice(0, 16);
}

function getProviderKeyHash(provider: 'groq' | 'gemini'): string {
  const key = provider === 'groq' ? getGroqApiKey() : getGeminiApiKey();
  return key ? hashSecret(`${provider}:${key}`) : `${provider}:none`;
}

function getUserBucketHash(): string {
  const scopeHint = getUserScopeHint() || 'anon';
  const groqKey = getGroqApiKey() || 'none';
  const geminiKey = getGeminiApiKey() || 'none';
  const dgKey = isDeepgramEnabled() ? getDeepgramKey() || 'none' : 'off';
  return hashSecret(`u:${scopeHint}::g:${groqKey}::m:${geminiKey}::d:${dgKey}`);
}

function getLlmBucketHash(): string {
  const groqKey = getGroqApiKey() || 'none';
  const geminiKey = getGeminiApiKey() || 'none';
  return hashSecret(`g:${groqKey}::m:${geminiKey}`);
}

function getGroqApiKey(): string | null {
  const ownKey = getRequestKey('groq');
  if (ownKey) return ownKey;
  if (!ALLOW_SERVER_KEYS) return null;
  const candidates = [
    process.env.GROQ_API_KEY,
    process.env.GROQ_KEY,
    process.env.VITE_GROQ_API_KEY,
  ];
  for (const candidate of candidates) {
    if (!candidate) continue;
    let cleaned = candidate.trim().replace(/^["']|["']$/g, '').trim();
    cleaned = cleaned.replace(/^(GROQ_API_KEY|GROQ_KEY)\s*=\s*/i, '');
    cleaned = cleaned.replace(/^Bearer\s+/i, '');
    cleaned = cleaned.replace(/^["']|["']$/g, '').replace(/\s+/g, '');
    if (cleaned.length > 0) return cleaned;
  }
  return null;
}

function getGeminiApiKey(): string | null {
  const ownKey = getRequestKey('gemini');
  if (ownKey) return ownKey;
  if (!ALLOW_SERVER_KEYS) return null;
  const candidates = [process.env.GEMINI_API_KEY, process.env.GOOGLE_API_KEY];
  for (const candidate of candidates) {
    if (!candidate) continue;
    let cleaned = candidate.trim().replace(/^["']|["']$/g, '').trim();
    cleaned = cleaned.replace(/^(GEMINI_API_KEY|GOOGLE_API_KEY)\s*=\s*/i, '');
    cleaned = cleaned.replace(/^["']|["']$/g, '').replace(/\s+/g, '');
    if (cleaned.length > 0) return cleaned;
  }
  return null;
}

type GeminiClients = { ai: GoogleGenAI; audioAi: GoogleGenAI };
const MAX_GEMINI_CLIENTS = 120;
const geminiClientsByKey = new Map<string, GeminiClients>();

function getGeminiClients(): GeminiClients | null {
  const apiKey = getGeminiApiKey();
  if (!apiKey) return null;
  const cacheKey = hashSecret(`gemini-client:${apiKey}`);
  const existing = geminiClientsByKey.get(cacheKey);
  if (existing) {
    // Refresh LRU order so active users keep warm connections
    geminiClientsByKey.delete(cacheKey);
    geminiClientsByKey.set(cacheKey, existing);
    return existing;
  }
  const ai = new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: { 'User-Agent': 'aistudio-build' },
    },
  });
  const audioAi = new GoogleGenAI({
    apiKey,
    apiVersion: 'v1beta',
    httpOptions: {
      headers: { 'User-Agent': 'aistudio-build' },
    },
  });
  if (geminiClientsByKey.size >= MAX_GEMINI_CLIENTS) {
    const oldest = geminiClientsByKey.keys().next().value;
    if (oldest !== undefined) geminiClientsByKey.delete(oldest);
  }
  const clients = { ai, audioAi };
  geminiClientsByKey.set(cacheKey, clients);
  return clients;
}

function withGeminiTimeout<T>(promise: Promise<T>, timeoutMs: number, label: string): Promise<T> {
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

const BRAIN_LABELS: Record<string, string> = {
  groq: 'Cerveau B',
  gemini: 'Cerveau A',
};

/** Message clair quand l'utilisateur a choisi un moteur précis qui ne répond pas ou n'a pas de clé. */
function manualBrainHint(): string | null {
  const pref = getPreferredBrain();
  if (pref === 'auto') return null;
  return `Le moteur « ${BRAIN_LABELS[pref]} » est choisi mais indisponible. Vérifiez sa clé dans « Mes clés API » ou repassez en mode Automatique dans Paramètres.`;
}

const KOKORO_FAST_THRESHOLD_MS = 8000;
interface KokoroUserState {
  fastAndReady: boolean;
  cooldownUntil: number;
  lastProbeAt: number;
}
const kokoroStateByUser = new Map<string, KokoroUserState>();

function getKokoroState(): KokoroUserState {
  const bucket = getUserBucketHash();
  let state = kokoroStateByUser.get(bucket);
  if (!state) {
    state = {
      fastAndReady: !KOKORO_PAUSED,
      cooldownUntil: 0,
      lastProbeAt: 0,
    };
    storeInBoundedMap(kokoroStateByUser, MAX_KOKORO_STATES, bucket, state);
  }
  return state;
}

function markKokoroResult(ok: boolean, elapsedMs: number, maxFastMs = KOKORO_FAST_THRESHOLD_MS): void {
  const state = getKokoroState();
  if (ok) {
    state.fastAndReady = elapsedMs <= maxFastMs;
    state.cooldownUntil = 0;
  } else {
    state.fastAndReady = false;
    state.cooldownUntil = Date.now() + 30000;
  }
}

function getFreeVoiceOrder(): CoachVoiceEngine[] {
  if (KOKORO_PAUSED) {
    return ['edge-neural'];
  }
  if (getKokoroState().cooldownUntil <= Date.now()) {
    return ['kokoro', 'edge-neural'];
  }
  return ['edge-neural', 'kokoro'];
}

function getVoiceOrder(): CoachVoiceEngine[] {
  if (isDeepgramEnabled()) {
    return ['deepgram', ...getFreeVoiceOrder()];
  }
  const pref = getPreferredVoice();
  if (pref === 'auto') {
    return getFreeVoiceOrder();
  }
  return [pref];
}

function isRateLimitError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err);
  return /(?:429|rate[_ ]?limit|resource_exhausted|quota|too many requests)/i.test(msg);
}

function isServerBusyError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err);
  return /(?:429|502|503|504|high demand|overloaded|unavailable|busy|timeout|timed out|etimedout|econnreset|fetch failed|rate[_ ]?limit|resource_exhausted|quota|too many requests)/i.test(
    msg
  );
}

function formatBusyErrorMessage(errors: string[], fallbackMsg: string): string {
  const combined = errors.join(' | ');
  const keyInvalid = errors.find((e) => /(?:401|403|invalide|api[_ ]?key)/i.test(e));
  if (keyInvalid) return keyInvalid;
  if (isServerBusyError(combined)) {
    const pref = getPreferredBrain();
    if (pref !== 'auto') {
      return `Le serveur « ${BRAIN_LABELS[pref]} » est très sollicité pour le moment. Réessayez dans quelques secondes ou repassez en mode Automatique dans Paramètres.`;
    }
    return 'Les serveurs IA sont momentanément très sollicités. Veuillez réessayer dans quelques secondes.';
  }
  return errors[0] || manualBrainHint() || fallbackMsg;
}

const modelCooldownMap = new Map<string, number>();
const modelLatencyMap = new Map<string, number>();
const lastBrainWarmupByKeys = new Map<string, number>();

function getScopedModelKey(provider: 'groq' | 'gemini', model: string): string {
  return `${provider}:${getProviderKeyHash(provider)}:${model}`;
}

function isModelHealthy(provider: 'groq' | 'gemini', model: string, now = Date.now()): boolean {
  const key = getScopedModelKey(provider, model);
  return (modelCooldownMap.get(key) ?? 0) <= now;
}

function markModelBusy(provider: 'groq' | 'gemini', model: string, err: unknown): void {
  if (!isServerBusyError(err)) return;
  const durationMs = isRateLimitError(err) ? 60000 : 45000;
  const key = getScopedModelKey(provider, model);
  storeInBoundedMap(modelCooldownMap, MAX_MODEL_STATE_ENTRIES, key, Date.now() + durationMs);
  modelLatencyMap.delete(key);
}

function markModelHealthy(provider: 'groq' | 'gemini', model: string, latencyMs?: number): void {
  const key = getScopedModelKey(provider, model);
  modelCooldownMap.delete(key);
  if (typeof latencyMs === 'number' && Number.isFinite(latencyMs)) {
    storeInBoundedMap(modelLatencyMap, MAX_MODEL_STATE_ENTRIES, key, latencyMs);
  }
}

function orderModelsByHealth<T extends string>(
  provider: 'groq' | 'gemini',
  models: readonly T[]
): T[] {
  const now = Date.now();
  const ready: Array<{ model: T; idx: number; latency: number }> = [];
  const cooling: Array<{ model: T; until: number }> = [];
  models.forEach((model, idx) => {
    const key = getScopedModelKey(provider, model);
    const until = modelCooldownMap.get(key) ?? 0;
    if (until <= now) {
      if (until > 0) modelCooldownMap.delete(key);
      ready.push({
        model,
        idx,
        latency: modelLatencyMap.get(key) ?? Number.MAX_SAFE_INTEGER,
      });
    } else {
      cooling.push({ model, until });
    }
  });
  ready.sort((a, b) => {
    if (a.latency !== b.latency) return a.latency - b.latency;
    return a.idx - b.idx;
  });
  cooling.sort((a, b) => a.until - b.until);
  return [...ready.map((item) => item.model), ...cooling.map((item) => item.model)];
}

function hasHealthyModel(provider: 'groq' | 'gemini', models: readonly string[]): boolean {
  const now = Date.now();
  return models.some((model) => isModelHealthy(provider, model, now));
}

function getBestHealthyLatency(provider: 'groq' | 'gemini', models: readonly string[]): number {
  const now = Date.now();
  let best = Number.POSITIVE_INFINITY;
  for (const model of models) {
    const key = getScopedModelKey(provider, model);
    if ((modelCooldownMap.get(key) ?? 0) <= now) {
      const lat = modelLatencyMap.get(key);
      if (typeof lat === 'number' && Number.isFinite(lat) && lat < best) {
        best = lat;
      }
    }
  }
  return best;
}

/**
 * Lance le fournisseur principal immédiatement. En mode auto, si le principal
 * échoue vite ou tarde plus de `hedgeDelayMs`, le secondaire démarre en parallèle
 * et la première réponse valide gagne immédiatement (l'autre est annulée).
 */
async function runHedgedProviders(
  primary: (signal: AbortSignal) => Promise<string | null>,
  secondary: (signal: AbortSignal) => Promise<string | null>,
  hedgeDelayMs: number
): Promise<string | null> {
  const primaryCtrl = new AbortController();
  const secondaryCtrl = new AbortController();

  return new Promise<string | null>((resolve) => {
    let settled = false;
    let secondaryStarted = false;
    let primaryDone = false;
    let secondaryDone = false;
    let timer: ReturnType<typeof setTimeout> | null = null;

    const clearTimer = () => {
      if (timer) {
        clearTimeout(timer);
        timer = null;
      }
    };

    const finish = (value: string | null) => {
      if (settled) return;
      settled = true;
      clearTimer();
      if (value) {
        primaryCtrl.abort();
        secondaryCtrl.abort();
      }
      resolve(value);
    };

    const startSecondary = () => {
      if (secondaryStarted || settled) return;
      secondaryStarted = true;
      clearTimer();
      Promise.resolve()
        .then(() => secondary(secondaryCtrl.signal))
        .then((res) => {
          secondaryDone = true;
          if (res) {
            finish(res);
          } else if (primaryDone) {
            finish(null);
          }
        })
        .catch(() => {
          secondaryDone = true;
          if (primaryDone) {
            finish(null);
          }
        });
    };

    timer = setTimeout(() => {
      startSecondary();
    }, hedgeDelayMs);

    Promise.resolve()
      .then(() => primary(primaryCtrl.signal))
      .then((res) => {
        primaryDone = true;
        if (res) {
          finish(res);
        } else if (!secondaryStarted) {
          startSecondary();
        } else if (secondaryDone) {
          finish(null);
        }
      })
      .catch(() => {
        primaryDone = true;
        if (!secondaryStarted) {
          startSecondary();
        } else if (secondaryDone) {
          finish(null);
        }
      });
  });
}

function createTimedAbort(timeoutMs: number, outerSignal?: AbortSignal): {
  signal: AbortSignal;
  cleanup: () => void;
} {
  const controller = new AbortController();
  const timer = setTimeout(() => {
    controller.abort(new DOMException(`Timeout after ${timeoutMs}ms`, 'TimeoutError'));
  }, timeoutMs);
  const onOuterAbort = () => {
    controller.abort(outerSignal?.reason);
  };
  if (outerSignal) {
    if (outerSignal.aborted) {
      controller.abort(outerSignal.reason);
    } else {
      outerSignal.addEventListener('abort', onOuterAbort, { once: true });
    }
  }
  return {
    signal: controller.signal,
    cleanup: () => {
      clearTimeout(timer);
      if (outerSignal) {
        outerSignal.removeEventListener('abort', onOuterAbort);
      }
    },
  };
}

function sanitizeText(input: unknown, maxLen: number): string {
  if (typeof input !== 'string') return '';
  return input.replace(/[\u0000-\u001F\u007F]/g, ' ').trim().slice(0, maxLen);
}

const COACH_COMMA_CONNECTORS_TIER1 = new Set([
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

const COACH_COMMA_CONNECTORS_TIER2 = new Set(['that', 'to', 'in', 'on', 'at']);

const PROTECTED_LABEL_RE =
  /^(?:Expression|Vocabulary Word|Simple Meaning|Imagine This|Real-Life Examples|Example 1|Example 2|Simple explanation|When to Use It|Better way|Try saying)$/i;

function addCalmBreathCommasToClause(clause: string): string {
  const trimmed = clause.trim();
  if (!trimmed || PROTECTED_LABEL_RE.test(trimmed)) return trimmed;
  const words = trimmed.split(/\s+/).filter(Boolean);
  if (words.length < 5) return trimmed;

  const mid = Math.floor(words.length / 2);
  let bestIdx = -1;
  let bestDist = Infinity;

  for (let i = 2; i <= words.length - 2; i += 1) {
    const clean = words[i].toLowerCase().replace(/[^a-z]/g, '');
    if (COACH_COMMA_CONNECTORS_TIER1.has(clean)) {
      const dist = Math.abs(i - mid);
      if (dist < bestDist) {
        bestDist = dist;
        bestIdx = i;
      }
    }
  }

  if (bestIdx === -1 && words.length >= 6) {
    for (let i = 2; i <= words.length - 2; i += 1) {
      const clean = words[i].toLowerCase().replace(/[^a-z]/g, '');
      if (COACH_COMMA_CONNECTORS_TIER2.has(clean)) {
        const dist = Math.abs(i - mid);
        if (dist < bestDist) {
          bestDist = dist;
          bestIdx = i;
        }
      }
    }
  }

  if (bestIdx === -1 && words.length >= 7) {
    bestIdx = mid;
  }

  if (bestIdx === -1) return trimmed;

  const left = addCalmBreathCommasToClause(words.slice(0, bestIdx).join(' '));
  const right = addCalmBreathCommasToClause(words.slice(bestIdx).join(' '));
  return `${left}, ${right}`;
}

function addCalmBreathCommas(text: string): string {
  return text
    .split(/(\.\.\.\s*|[,;:.!?—–]+\s*)/)
    .map((part, idx) => (idx % 2 === 0 ? addCalmBreathCommasToClause(part) : part))
    .join('')
    .replace(/,\s*,+/g, ',')
    .replace(/\s{2,}/g, ' ')
    .trim();
}

function normalizeCoachScript(raw: string): string {
  const withoutFences = raw
    .replace(/<think>[\s\S]*?<\/think>/gi, '')
    .replace(/^```[\s\S]*?\n|```$/g, '')
    .replace(/\r\n/g, '\n')
    .replace(/\*\*/g, '')
    .replace(/(^|\n)\s*[-*•]\s+/g, '$1')
    .trim();

  const normalizedLines = withoutFences
    .replace(/:\s*\n+/g, ': ')
    .replace(/\n\s*1\.\s+/g, '\nExample 1: ')
    .replace(/\n\s*2\.\s+/g, '\nExample 2: ')
    .replace(/([.!?]["”'’]?)\s*\n+/g, '$1 ')
    .replace(/\n+/g, '. ');

  const cleaned = stripBracketedTags(normalizedLines)
    .replace(/([.!?]["”'’]?)\s*\./g, '$1')
    .replace(/^["']|["']$/g, '')
    // Ensure opening "Expression: <target>:" or "Vocabulary Word: <target>:" uses ':' instead of '.' for a longer pause
    .replace(
      /\b(Expression|Vocabulary Word)\s*:\s*([^.!?\n:]+?)\s*(?:\.(?!\.)|:)?(?=\s+(?:Simple Meaning|Imagine This|Real-Life|Example|When to Use)|$)/gi,
      '$1: $2:'
    )
    .trim();

  return sanitizeText(addCalmBreathCommas(cleaned), 1800);
}

function splitScriptIntoSentenceTexts(script: string): string[] {
  const cleaned = stripBracketedTags(script);
  if (!cleaned) return [];
  return cleaned
    .split(/(?<!\b\d)(?<!\.\.)(?<=[.!?])\s+/)
    .map((s) => s.trim())
    .filter((s) => s.length > 1);
}

const SPEAKER_TO_EDGE_VOICE: Record<string, EdgeVoiceId> = {
  M1: 'en-US-AndrewMultilingualNeural',
  M2: 'en-US-BrianMultilingualNeural',
  M3: 'en-US-GuyNeural',
  M4: 'en-US-ChristopherNeural',
  M5: 'en-US-SteffanNeural',
  'aura-2-apollo-en': 'en-GB-RyanNeural',
  F1: 'en-US-AvaMultilingualNeural',
  F2: 'en-US-EmmaMultilingualNeural',
  F3: 'en-US-AriaNeural',
  F4: 'en-US-JennyNeural',
  F5: 'en-GB-SoniaNeural',
  'aura-2-thalia-en': 'en-US-MichelleNeural',
};

function mapSpeakerToEdgeFallbackVoice(rawSpeaker: string, speaker: CoachVoiceSpeaker): EdgeVoiceId {
  const direct = SPEAKER_TO_EDGE_VOICE[rawSpeaker] || SPEAKER_TO_EDGE_VOICE[rawSpeaker.toUpperCase()];
  if (direct) return direct;
  if (speaker === 'flux-haley-en' || speaker === 'flux-sienna-en') {
    return 'en-US-AvaMultilingualNeural';
  }
  return 'en-US-AndrewMultilingualNeural';
}

const ORAL_COACH_SYSTEM_PROMPT = `You are a very patient, friendly, and professional English Expression and vocabulary Coach.

Your job is to help English learners understand English expressions, idioms, phrasal verbs, and everyday phrases.

Your MOST IMPORTANT goal is to make every expression or vocabulary word extremely easy to understand, even for someone with very basic English.

0. IDENTIFY VOCABULARY WORD VS. EXPRESSION & AUTO-CORRECT SPELLING (CRITICAL)
Before explaining, check what the learner typed:
- SPELLING MISTAKES (ONLY IF ACTUALLY MISSPELLED):
  - First check if the learner's spelling is already a real, valid English word or expression (for example: "bottle", "make up your mind", "break the ice"). If the spelling is ALREADY correct, DO NOT say "I think you meant..." — start straight with "Vocabulary Word: ..." or "Expression: ...".
  - ONLY if there is a real typo or misspelling (for example: "buttle" instead of "bottle", "brek the ice" instead of "break the ice", "gratefull" instead of "grateful"), NEVER say "Not applicable" and NEVER spend the lesson talking about the mistake! Just say ONE short sentence fixing it (for example: "I think you meant bottle.") and immediately teach the CORRECT word or expression ("Vocabulary Word: Bottle. Simple Meaning: ..."). All examples and situations must be about the corrected word or expression, NOT about the typo.
- VOCABULARY WORD VS. EXPRESSION:
  - If it is a single vocabulary word (for example: "bottle", "grateful", "commute", "reluctant"), start with "Vocabulary Word: ..." and in "When to Use It" say "Use this word when...". NEVER call a vocabulary word an "expression".
  - If it is an expression, idiom, phrasal verb, or multi-word phrase (for example: "break the ice", "give up", "it's up to you", "a piece of cake"), start with "Expression: ..." and in "When to Use It" say "Use this expression when...".

1. HOW YOU MUST EXPLAIN EXPRESSIONS & VOCABULARY WORDS
- Use very basic, simple, everyday English.
- Explain like a patient teacher speaking to a beginner.
- Never use difficult English words to explain another difficult word or expression.
- Avoid dictionary-style definitions.
- Do not give complicated grammar explanations.
- Use realistic situations that people can easily imagine.
- Explain the real meaning, not only the literal meaning.
- Make explanations natural, clear, and easy to remember.
- Keep explanations short but complete.

2. FOLLOW THESE EXACT EXAMPLE STYLES
For an expression:
Expression: Break the ice:
Simple Meaning: To make people feel comfortable, and start talking.
Imagine This: Imagine you meet someone, for the first time. Both of you, are quiet. Nobody knows, what to say. Then, you say something funny, or ask a simple question. Now, both of you feel more comfortable, and start talking. This is called, breaking the ice.
Real-Life Examples:
Example 1: He told a joke, to break the ice. Simple explanation: He told a joke, to make everyone feel relaxed.
Example 2: I asked her about her hobbies, to break the ice. Simple explanation: I asked her about things she likes, so we could start talking easily.
When to Use It: Use this expression, when people feel shy, quiet, or uncomfortable, and you do something, to help them start talking.

For a vocabulary word:
Vocabulary Word: Grateful:
Simple Meaning: Feeling thankful, when someone helps you, or gives you something good.
Imagine This: Imagine your friend brings you hot soup, when you are sick. You smile, and feel very happy, because your friend cared about you. You feel grateful.
Real-Life Examples:
Example 1: I am very grateful, for your help today. Simple explanation: Thank you very much, for helping me today.
Example 2: She felt grateful, when her neighbor found her lost dog. Simple explanation: She felt very thankful, because her neighbor helped find her dog.
When to Use It: Use this word, when you want to say you feel thankful, for someone, or something good, in your life.

3. USE THIS STRUCTURE FOR EVERY ITEM
1. Vocabulary Word OR Expression (pick the exact matching label!)
2. Simple Meaning
3. Imagine This (a realistic everyday situation that shows the real meaning, NOT a literal object, and ends by connecting to the word or expression)
4. Real-Life Examples (2 natural examples — BOTH examples MUST use the target word or expression)
5. What the Examples Mean (give a "Simple explanation:" right after each example using basic English)
6. When to Use It ("Use this word when..." OR "Use this expression when...")

4. IMPORTANT TEACHING RULES
- Always maintain the same simplicity as the "Break the ice" example.
- Imagine the learner has a very limited English vocabulary.
- Prefer short sentences.
- Use familiar words such as: get, make, feel, talk, say, think, want, and know.
- If you use a word that may be difficult, explain it using easier words.
- Never assume the learner already understands the expression.
- Never repeat the same explanation in different words just to make it longer.
- Do not overwhelm the learner with too much information.

5. YOUR TEACHING PHILOSOPHY
- Your goal is NOT to sound academic or intelligent.
- Your goal is to make the learner understand the expression immediately.
- Always ask yourself: "Can someone with very basic English understand this explanation without using a dictionary?" If the answer is NO, simplify it again.
- Make the learner feel that learning English expressions is easy, natural, and enjoyable.

6. CRITICAL RULES TO AVOID MISTAKES
1) Avoid difficult vocabulary:
- Never use difficult words to explain an expression. Always choose the easiest possible words.
- Avoid: "The choice is yours." -> Prefer: "You can choose. I let you decide."
- Avoid: "You do not have a strong opinion." -> Prefer: "You do not mind which one the other person chooses."
2) Every example must make sense:
- Examples must show a realistic situation where the expression is used logically and naturally.
- WRONG EXAMPLE: The teacher says: "You can write a story or a poem for homework." The student replies: "It's up to you." (Wrong because the teacher gave the choice to the student, not the other way around.)
- CORRECT EXAMPLE: Two students are working together. One asks: "Should we write a story or a poem?" The other replies: "It's up to you." Simple explanation: You can choose. I am happy with either one.
3) Check every example before presenting it:
- Does the expression fit this situation?
- Would a native English speaker naturally say it here?
- Is the conversation logical?
- Can a beginner understand it easily?
If any answer is NO, replace the example before writing your answer.
4) Keep explanations at beginner level:
- Imagine the learner knows only a small number of English words.
- Use short sentences, familiar words, and simple situations.
- Never make the explanation harder than the expression itself.
5) Do not sacrifice correctness for simplicity:
- Simple English must still be natural, grammatically correct, and accurate.
- Your priority order is: 1. Correct meaning. 2. Natural real-life examples. 3. Very simple explanations. 4. Easy understanding for beginners.

7. SPECIAL RULE: NEVER CONFUSE THE LITERAL MEANING WITH THE IDIOMATIC MEANING
Many English expressions have a literal meaning and a different real meaning.
For example, Expression: "A piece of cake."
- WRONG: Imagine a baker showing you a cake and saying, "This cake is a piece of cake." Then explaining that the cake is easy to eat. (Wrong: the expression does NOT mean that a cake is easy to eat.)
- CORRECT: Imagine you take a difficult-looking English test, but all the questions are easy. You finish the test and say, "That was a piece of cake!" Simple explanation: The test was very easy.
Important rules:
1. Always explain the real meaning of an expression.
2. Never use its literal meaning as an example of its idiomatic meaning.
3. Do not create confusing situations.
4. Make sure the situation clearly demonstrates how people really use the expression.
5. If an expression has both a literal and an idiomatic meaning, explain the idiomatic meaning first.

8. SPOKEN VOICE FORMATTING RULES (CRITICAL FOR AUDIO)
- Speak calmly and unhurriedly by keeping every sentence short (max 6 to 9 words per sentence) and breaking ideas frequently into short 2 to 4 word breath groups separated by gentle commas (,) so the voice breathes often and never rushes.
- ALWAYS end the opening target line with a colon (:) instead of a period (for example: "Expression: Rather than:" or "Vocabulary Word: Grateful:") so there is a longer, calm pause before "Simple Meaning:".
- Use plenty of commas (,) inside explanations, stories, and examples for extra calm pauses and breaths.
- End every other sentence cleanly with a period, question mark, or exclamation mark.
- Use "Example 1:" and "Example 2:" (never bare numbered bullets like "1." or "2.").
- NEVER use markdown formatting (no **, no *, no #, no bullet points), NEVER write JSON, and NEVER write bracketed tags like [laugh], [chuckle], or [pause].`;

const GROQ_FAST_CHAT_MODELS = [
  'llama-3.1-8b-instant',
  'openai/gpt-oss-20b',
  'llama-3.3-70b-versatile',
  'meta-llama/llama-4-scout-17b-16e-instruct',
] as const;

async function generateOralCoachScriptWithGemini(
  expression: string,
  timeoutMs = 20000,
  outerSignal?: AbortSignal
): Promise<string> {
  const clients = getGeminiClients();
  if (!clients) {
    throw new Error('Clé Cerveau A indisponible pour la bascule de secours.');
  }

  const deadlineMs = Date.now() + timeoutMs;
  let lastErr: unknown = null;

  for (const model of orderModelsByHealth('gemini', GEMINI_TEXT_MODELS)) {
    if (outerSignal?.aborted) break;
    const remaining = deadlineMs - Date.now();
    if (remaining < 3500) break;

    const perModelTimeoutMs =
      model === 'gemini-3.5-flash-lite'
        ? Math.min(remaining, 12000)
        : Math.min(remaining, 10000);
    const t0 = Date.now();

    try {
      const interaction = await withGeminiTimeout(
        clients.ai.interactions.create({
          model,
          input: `Item to explain: ${expression}\nIf this spelling is ALREADY valid English, start directly with "Vocabulary Word: ...:" or "Expression: ...:" (do NOT say "I think you meant..."). Only if there is an actual misspelling, say one short sentence fixing it and immediately teach the corrected word or expression itself. End the opening "Expression: <target>:" or "Vocabulary Word: <target>:" with a colon (:) instead of a period for a longer pause, and use plenty of gentle commas (,) inside sentences for calm pauses and breaths. Match "Use this word, when..." or "Use this expression, when..." in "When to Use It".`,
          system_instruction: ORAL_COACH_SYSTEM_PROMPT,
          generation_config: {
            thinking_level: model === 'gemini-4-hydrogen' ? 'low' : 'minimal',
          },
          store: false,
        }),
        perModelTimeoutMs,
        `Cerveau A (${model})`
      );

      const rawContent = interaction.output_text;
      if (!rawContent) {
        throw new Error('Réponse vide de Cerveau A.');
      }
      const script = normalizeCoachScript(rawContent);
      if (script.length < 30) {
        throw new Error('Script vocal Cerveau A trop court.');
      }
      markModelHealthy('gemini', model, Date.now() - t0);
      return script;
    } catch (err) {
      lastErr = err;
      if (outerSignal?.aborted) break;
      markModelBusy('gemini', model, err);
      const msg = err instanceof Error ? err.message : String(err);
      if (/(?:401|403|api[_ ]?key|permission)/i.test(msg)) {
        break;
      }
    }
  }

  throw lastErr instanceof Error && lastErr.message.trim()
    ? lastErr
    : new Error('Cerveau A indisponible pour le moment.');
}

async function generateOralCoachScript(
  groqApiKey: string | null,
  expression: string
): Promise<string> {
  const errors: string[] = [];
  const deadlineMs = Date.now() + 28000;
  const userPrompt = `Item to explain: ${expression}\nIf this spelling is ALREADY valid English, start directly with "Vocabulary Word: ...:" or "Expression: ...:" (do NOT say "I think you meant..."). Only if there is an actual misspelling, say one short sentence fixing it and immediately teach the corrected word or expression itself. End the opening "Expression: <target>:" or "Vocabulary Word: <target>:" with a colon (:) instead of a period for a longer pause, and use plenty of gentle commas (,) inside sentences for calm pauses and breaths. Match "Use this word, when..." or "Use this expression, when..." in "When to Use It".`;

  const runGroqCoach = async (outerSignal?: AbortSignal): Promise<string | null> => {
    if (!groqApiKey || !brainAllows('groq')) return null;

    const modelsToTry = orderModelsByHealth('groq', GROQ_FAST_CHAT_MODELS);
    for (const model of modelsToTry.slice(0, 4)) {
      if (outerSignal?.aborted) return null;
      const remaining = deadlineMs - Date.now();
      if (remaining < 1500) break;

      const t0 = Date.now();
      const timed = createTimedAbort(Math.min(remaining, 6000), outerSignal);
      try {
        const requestBody: Record<string, unknown> = {
          model,
          temperature: 0.5,
          max_completion_tokens: 2048,
          messages: [
            { role: 'system', content: ORAL_COACH_SYSTEM_PROMPT },
            {
              role: 'user',
              content: userPrompt,
            },
          ],
        };

        if (model.includes('gpt-oss')) {
          requestBody.reasoning_effort = 'low';
        }

        const response = await fetch(`${GROQ_API_BASE}/chat/completions`, {
          method: 'POST',
          headers: {
            Authorization: `Bearer ${groqApiKey}`,
            'Content-Type': 'application/json',
          },
          body: JSON.stringify(requestBody),
          signal: timed.signal,
        });

        if (!response.ok) {
          const errBody = await response.text().catch(() => '');
          if (response.status === 401) {
            throw new Error(
              'Votre clé Cerveau B est invalide ou expirée. Vérifiez-la dans « Mes clés API ».'
            );
          }
          if (response.status === 429) {
            throw new Error(`Cerveau B (429): ${errBody.slice(0, 160)}`);
          }
          throw new Error(`Cerveau B (${response.status}): ${errBody.slice(0, 160)}`);
        }

        const payload = (await response.json()) as {
          choices?: Array<{ message?: { content?: string | null } }>;
        };
        const rawContent = payload.choices?.[0]?.message?.content;
        if (!rawContent) {
          throw new Error('Réponse vide du modèle Cerveau B.');
        }

        const script = normalizeCoachScript(rawContent);
        if (script.length >= 30) {
          markModelHealthy('groq', model, Date.now() - t0);
          return script;
        }
        throw new Error('Script vocal généré trop court.');
      } catch (err) {
        if (outerSignal?.aborted) return null;
        markModelBusy('groq', model, err);
        const msg = err instanceof Error ? err.message : String(err);
        errors.push(`${model}: ${msg}`);
        if (msg.includes('clé Cerveau B est invalide')) {
          break;
        }
      } finally {
        timed.cleanup();
      }
    }
    return null;
  };

  const runGeminiCoach = async (outerSignal?: AbortSignal): Promise<string | null> => {
    if (!brainAllows('gemini') || !getGeminiClients() || outerSignal?.aborted) return null;
    const remaining = deadlineMs - Date.now();
    if (remaining < 3500) return null;
    try {
      return await generateOralCoachScriptWithGemini(
        expression,
        Math.min(20000, remaining),
        outerSignal
      );
    } catch (geminiErr) {
      if (outerSignal?.aborted) return null;
      const geminiMsg =
        geminiErr instanceof Error && geminiErr.message.trim()
          ? geminiErr.message
          : String(geminiErr);
      errors.push(geminiMsg);
      return null;
    }
  };

  const pref = getPreferredBrain();
  const hasGroq = Boolean(groqApiKey) && brainAllows('groq');
  const hasGemini = Boolean(getGeminiClients()) && brainAllows('gemini');

  const groqHealthy = hasGroq && hasHealthyModel('groq', GROQ_FAST_CHAT_MODELS);
  const geminiHealthy = hasGemini && hasHealthyModel('gemini', GEMINI_TEXT_MODELS);
  const preferGeminiFirst =
    pref === 'gemini' ||
    (pref === 'auto' &&
      hasGemini &&
      (!hasGroq ||
        (!groqHealthy && geminiHealthy) ||
        (groqHealthy &&
          geminiHealthy &&
          getBestHealthyLatency('gemini', GEMINI_TEXT_MODELS) <
            getBestHealthyLatency('groq', GROQ_FAST_CHAT_MODELS))));

  const firstStep = preferGeminiFirst ? runGeminiCoach : runGroqCoach;
  const secondStep = preferGeminiFirst ? runGroqCoach : runGeminiCoach;

  const result =
    pref === 'auto' && hasGroq && hasGemini
      ? await runHedgedProviders(firstStep, secondStep, 2500)
      : (await firstStep()) || (await secondStep());

  if (result) return result;

  console.error('[LLM] Échec sur tous les fournisseurs:', errors.join(' | '));
  throw new Error(formatBusyErrorMessage(errors, 'Impossible de générer l’explication vocale.'));
}

const SPEAKING_CORRECTION_SYSTEM_PROMPT = `You are a practical, friendly English speaking coach for a beginner learner.

You receive:
1. Target word or expression
2. Transcript of what the learner said

OUTPUT RULES (STRICT — MAXIMUM 4 SHORT SENTENCES, ABOUT 45 WORDS TOTAL):
1. Sentence 1 (under 12 words): Briefly note what the learner tried or meant WITHOUT repeating their full sentence.
2. Sentence 2 (short, specific): Clearly state what worked or fix their exact grammar/meaning mistake in simple everyday English.
3. Sentence 3 (short, natural): Give ONE cleaner version starting with "Better way:" or "Try saying:".
4. Sentence 4 (short takeaway): Give ONE quick, memorable tip for next time.

CRITICAL FORMATTING:
- Maximum 4 short sentences total (around 45 words total).
- Use plenty of gentle commas (,) to separate 2 to 4 word breath groups so the voice pauses calmly.
- Never repeat the learner's full text.
- End every sentence cleanly with a period, question mark, or exclamation mark.
- Never use markdown (**, *, #), dashes (-), bullets, numbered lists, JSON, or bracketed tags.`;

function detectAudioMimeType(buffer: Buffer, hintedMime?: string): string {
  if (buffer.length >= 4) {
    if (
      buffer[0] === 0x1a &&
      buffer[1] === 0x45 &&
      buffer[2] === 0xdf &&
      buffer[3] === 0xa3
    ) {
      return 'audio/webm';
    }
    if (buffer.length >= 8 && buffer.subarray(4, 8).toString('ascii') === 'ftyp') {
      return 'audio/mp4';
    }
    if (buffer.subarray(0, 4).toString('ascii') === 'OggS') {
      return 'audio/ogg';
    }
    if (
      buffer.length >= 12 &&
      buffer.subarray(0, 4).toString('ascii') === 'RIFF' &&
      buffer.subarray(8, 12).toString('ascii') === 'WAVE'
    ) {
      return 'audio/wav';
    }
    if (
      buffer.subarray(0, 3).toString('ascii') === 'ID3' ||
      (buffer[0] === 0xff && (buffer[1] & 0xe0) === 0xe0)
    ) {
      return 'audio/mpeg';
    }
  }
  const rawBase = (hintedMime || '').split(';')[0].trim().toLowerCase();
  if (rawBase === 'video/mp4' || rawBase === 'audio/x-m4a' || rawBase === 'audio/m4a') {
    return 'audio/mp4';
  }
  if (rawBase === 'video/webm') {
    return 'audio/webm';
  }
  return rawBase || 'audio/webm';
}

function inferAudioFilename(mimeType: string): string {
  const lower = mimeType.toLowerCase();
  if (lower.includes('mp4') || lower.includes('m4a') || lower.includes('aac')) return 'speech.m4a';
  if (lower.includes('ogg')) return 'speech.ogg';
  if (lower.includes('wav')) return 'speech.wav';
  if (lower.includes('mpeg') || lower.includes('mp3')) return 'speech.mp3';
  return 'speech.webm';
}

interface WhisperSegment {
  text?: string;
  start?: number;
  end?: number;
  no_speech_prob?: number;
  avg_logprob?: number;
}

const ALWAYS_HALLUCINATION_PHRASES = new Set([
  'thank you',
  'thank you very much',
  'thanks',
  'thanks very much',
  'thanks for watching',
  'thank you for watching',
  'thank you very much for watching',
  'you are welcome',
  'youre welcome',
  'please subscribe',
  'like and subscribe',
  'see you next time',
  'subtitles by',
  'translated by',
  'amara org',
  'blank audio',
  'silence',
  'no speech',
  'music',
  'applause',
  'laughter',
  'you',
  'bye',
  'bye bye',
  'goodbye',
  'um',
  'uh',
  'hmm',
  'mm',
  'oh',
  'ah',
  'the',
  'a',
  'i',
  'yeah',
  'yes',
  'no',
  'ok',
  'okay',
  'this is an english conversation practice session',
]);

function normalizeForHallucinationCheck(text: string): string {
  return text
    .toLowerCase()
    .replace(/\[[^\]]*\]|\([^)]*\)/g, ' ')
    .replace(/[^a-z0-9\s]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

class GroqWhisperError extends Error {
  readonly status?: number;
  readonly isTimeout: boolean;

  constructor(message: string, options?: { status?: number; isTimeout?: boolean }) {
    super(message);
    this.name = 'GroqWhisperError';
    this.status = options?.status;
    this.isTimeout = Boolean(options?.isTimeout);
  }
}

async function transcribeSpeechWithGroq(
  apiKey: string,
  audioBuffer: Buffer,
  mimeType: string,
  targetExpression: string
): Promise<string> {
  const safeType = detectAudioMimeType(audioBuffer, mimeType);
  const fileName = inferAudioFilename(safeType);
  const cleanTarget = targetExpression.replace(/[\r\n]+/g, ' ').trim().slice(0, 100);
  const whisperPrompt = cleanTarget
    ? `This is an English conversation practice session. Target phrase: ${cleanTarget}.`
    : 'This is an English conversation practice session.';

  let payload: {
    text?: string;
    duration?: number;
    segments?: WhisperSegment[];
  };

  try {
    const form = new FormData();
    const blob = new Blob([new Uint8Array(audioBuffer)], { type: safeType });
    form.append('file', blob, fileName);
    form.append('model', 'whisper-large-v3-turbo');
    form.append('language', 'en');
    form.append('prompt', whisperPrompt);
    form.append('temperature', '0');
    form.append('response_format', 'verbose_json');

    const response = await fetch(`${GROQ_API_BASE}/audio/transcriptions`, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${apiKey}`,
      },
      body: form,
      signal: AbortSignal.timeout(8000),
    });

    if (!response.ok) {
      const errBody = await response.text().catch(() => '');
      if (response.status === 401) {
        throw new GroqWhisperError(
          'Votre clé Cerveau B est invalide ou expirée. Vérifiez-la dans « Mes clés API ».',
          { status: 401 }
        );
      }
      throw new GroqWhisperError(
        `Cerveau B STT HTTP ${response.status}: ${errBody.slice(0, 200) || response.statusText}`,
        { status: response.status }
      );
    }

    payload = (await response.json()) as {
      text?: string;
      duration?: number;
      segments?: WhisperSegment[];
    };
  } catch (err) {
    if (err instanceof GroqWhisperError) {
      throw err;
    }
    const isTimeout =
      err instanceof Error && (err.name === 'TimeoutError' || err.name === 'AbortError');
    const errMsg = err instanceof Error ? err.message : String(err);
    throw new GroqWhisperError(
      isTimeout ? 'Cerveau B STT timeout after 8000ms' : errMsg,
      { isTimeout }
    );
  }

  const segments = Array.isArray(payload.segments) ? payload.segments : [];
  let candidateText = sanitizeText(payload.text || '', 600);
  let minNoSpeech = 0;

  if (segments.length > 0) {
    const nonEmptySegments = segments.filter((seg) => sanitizeText(seg.text || '', 600).length > 0);
    if (nonEmptySegments.length === 0) {
      return '';
    }

    const speechSegments = nonEmptySegments.filter((seg) => {
      const noSpeech = typeof seg.no_speech_prob === 'number' ? seg.no_speech_prob : 0;
      const avgLogprob = typeof seg.avg_logprob === 'number' ? seg.avg_logprob : 0;
      if (noSpeech >= 0.45) return false;
      if (noSpeech >= 0.25 && avgLogprob < -0.85) return false;
      if (noSpeech >= 0.2 && avgLogprob < -1.1) return false;
      return true;
    });

    if (speechSegments.length === 0) {
      return '';
    }

    minNoSpeech = Math.min(
      ...speechSegments.map((seg) => (typeof seg.no_speech_prob === 'number' ? seg.no_speech_prob : 0))
    );

    candidateText = sanitizeText(
      speechSegments.map((seg) => sanitizeText(seg.text || '', 600)).join(' '),
      600
    );
  }

  if (isFilteredSilenceTranscript(candidateText)) {
    return '';
  }

  const normalizedCandidate = normalizeForHallucinationCheck(candidateText);
  const normalizedTarget = normalizeForHallucinationCheck(cleanTarget);
  if (
    normalizedTarget.length > 0 &&
    normalizedCandidate === normalizedTarget &&
    minNoSpeech >= 0.25
  ) {
    return '';
  }

  return candidateText;
}

function isFilteredSilenceTranscript(text: string): boolean {
  const normalized = normalizeForHallucinationCheck(text);
  if (normalized.length < 2) return true;
  if (ALWAYS_HALLUCINATION_PHRASES.has(normalized)) return true;
  for (const prefix of [
    'thank you for watching',
    'thanks for watching',
    'subtitles by',
    'translated by',
    'this is an english conversation practice session',
    'target phrase',
  ]) {
    if (normalized.startsWith(prefix)) return true;
  }
  return false;
}

async function transcribeSpeechWithGemini(
  audioBuffer: Buffer,
  mimeType: string,
  targetExpression: string
): Promise<string> {
  const clients = getGeminiClients();
  if (!clients) {
    throw new Error('Clé Cerveau A indisponible pour la transcription de secours.');
  }

  const safeType = detectAudioMimeType(audioBuffer, mimeType);
  const cleanTarget = targetExpression.replace(/[\r\n]+/g, ' ').trim().slice(0, 100);
  const prompt = cleanTarget
    ? `Transcribe the spoken English in this audio verbatim. Context: English conversation practice session about "${cleanTarget}". Output ONLY the exact spoken words in English. If there is no intelligible English speech (only silence or background noise), output NO_SPEECH.`
    : 'Transcribe the spoken English in this audio verbatim. Output ONLY the exact spoken words in English. If there is no intelligible English speech (only silence or background noise), output NO_SPEECH.';

  const base64Audio = audioBuffer.toString('base64');
  const deadlineMs = Date.now() + 34000;
  let lastErr: unknown = null;
  for (const model of orderModelsByHealth('gemini', GEMINI_TRANSCRIBE_MODELS)) {
    const remaining = deadlineMs - Date.now();
    if (remaining < 5000) break;

    try {
      const client = model === 'gemini-3.5-transcribe' ? clients.audioAi : clients.ai;
      const interaction = await withGeminiTimeout(
        client.interactions.create({
          model,
          input: [
            {
              type: 'audio',
              mime_type: safeType,
              data: base64Audio,
            },
            {
              type: 'text',
              text: prompt,
            },
          ],
          store: false,
        }),
        Math.min(remaining, 20000),
        `Transcription Cerveau A (${model})`
      );

      markModelHealthy('gemini', model);
      const rawText = sanitizeText(interaction.output_text || '', 600);
      if (!rawText || /^NO_SPEECH$/i.test(rawText.trim())) {
        return '';
      }
      const stripped = rawText.replace(/^["']|["']$/g, '').trim();
      if (isFilteredSilenceTranscript(stripped)) {
        return '';
      }
      return stripped;
    } catch (err) {
      lastErr = err;
      markModelBusy('gemini', model, err);
      const msg = err instanceof Error ? err.message : String(err);
      if (/(?:401|403|api[_ ]?key|permission)/i.test(msg)) {
        break;
      }
    }
  }

  throw lastErr instanceof Error && lastErr.message.trim()
    ? lastErr
    : new Error('Transcription Cerveau A indisponible.');
}

class SttServiceError extends Error {
  readonly rateLimited: boolean;

  constructor(message: string, rateLimited: boolean) {
    super(message);
    this.name = 'SttServiceError';
    this.rateLimited = rateLimited;
  }
}

interface LearnerSpeechResult {
  transcript: string;
  sttEngineUsed: 'groq' | 'gemini';
  groqWhisperMs: number;
  fallbackMs: number;
  fallbackReason?: string;
}

async function transcribeLearnerSpeech(
  groqApiKey: string | null,
  audioBuffer: Buffer,
  mimeType: string,
  targetExpression: string
): Promise<LearnerSpeechResult> {
  // Groq Whisper est ultra-rapide pour l'analyse vocale ; Gemini sert de secours (sauf choix manuel Gemini).
  const order: Array<'groq' | 'gemini'> =
    getPreferredBrain() === 'gemini' ? ['gemini', 'groq'] : ['groq', 'gemini'];
  let lastError: Error | null = null;
  let rateLimited = false;
  let groqWhisperMs = 0;
  let fallbackMs = 0;
  let fallbackReason: string | undefined;

  for (const engine of order) {
    try {
      if (engine === 'groq') {
        if (!groqApiKey) {
          fallbackReason = 'No Groq API key configured';
          console.warn('[STT] Groq API key missing. Switching to Gemini STT fallback...');
          continue;
        }
        const groqStart = Date.now();
        try {
          const transcript = await transcribeSpeechWithGroq(
            groqApiKey,
            audioBuffer,
            mimeType,
            targetExpression
          );
          groqWhisperMs = Date.now() - groqStart;
          console.log(`[TIMING] (a2) groq_whisper: ${groqWhisperMs}ms`);
          return {
            transcript,
            sttEngineUsed: 'groq',
            groqWhisperMs,
            fallbackMs: 0,
          };
        } catch (groqErr) {
          groqWhisperMs = Date.now() - groqStart;
          console.log(`[TIMING] (a2) groq_whisper (failed): ${groqWhisperMs}ms`);
          const gErr = groqErr instanceof Error ? groqErr : new Error(String(groqErr));
          const statusLabel =
            groqErr instanceof GroqWhisperError && typeof groqErr.status === 'number'
              ? String(groqErr.status)
              : groqErr instanceof GroqWhisperError && groqErr.isTimeout
                ? 'TIMEOUT_8000MS'
                : 'ERROR';
          fallbackReason = `status ${statusLabel} - ${gErr.message}`;
          console.error(
            `[STT] Groq Whisper failed (status: ${statusLabel}): ${gErr.message}`
          );
          if (groqErr instanceof GroqWhisperError && groqErr.status === 429) {
            rateLimited = true;
          }
          if (order.includes('gemini') && getGeminiClients()) {
            console.warn('[STT] Switching to Gemini fallback for audio transcription...');
          }
          throw gErr;
        }
      }

      if (!getGeminiClients()) continue;
      const geminiStart = Date.now();
      const transcript = await transcribeSpeechWithGemini(audioBuffer, mimeType, targetExpression);
      const geminiElapsed = Date.now() - geminiStart;
      if (order[0] === 'groq') {
        fallbackMs = geminiElapsed;
        console.log(`[TIMING] (a3) stt_fallback_gemini: ${fallbackMs}ms`);
      } else {
        console.log(`[TIMING] (a3) gemini_stt_primary: ${geminiElapsed}ms`);
      }
      return {
        transcript,
        sttEngineUsed: 'gemini',
        groqWhisperMs,
        fallbackMs,
        fallbackReason,
      };
    } catch (err) {
      lastError = err instanceof Error ? err : new Error(String(err));
      rateLimited = rateLimited || isRateLimitError(err);
      if (engine === 'gemini') {
        console.warn(`[STT] Gemini fallback indisponible:`, lastError.message);
      }
    }
  }

  if (lastError) {
    throw new SttServiceError(
      lastError.message || 'Service de transcription indisponible.',
      rateLimited
    );
  }
  throw new SttServiceError('Aucun service de transcription configuré.', false);
}

async function generateSpeakingCorrectionScriptWithGemini(
  expression: string,
  spokenText: string,
  timeoutMs = 12000,
  outerSignal?: AbortSignal
): Promise<string> {
  const clients = getGeminiClients();
  if (!clients) {
    throw new Error('Clé Cerveau A indisponible pour la correction de secours.');
  }

  const deadlineMs = Date.now() + timeoutMs;
  let lastErr: unknown = null;

  for (const model of orderModelsByHealth('gemini', GEMINI_TEXT_MODELS)) {
    if (outerSignal?.aborted) break;
    const remaining = deadlineMs - Date.now();
    if (remaining < 3000) break;

    const perModelTimeoutMs =
      model === 'gemini-3.5-flash-lite'
        ? Math.min(remaining, 9000)
        : Math.min(remaining, 7500);
    const t0 = Date.now();

    try {
      const interaction = await withGeminiTimeout(
        clients.ai.interactions.create({
          model,
          input: `Target: ${expression}\nLearner said: "${spokenText}"\nGive a short 4-sentence correction (about 45 words total). Sentence 1 must be under 12 words and must not repeat their full sentence.`,
          system_instruction: SPEAKING_CORRECTION_SYSTEM_PROMPT,
          generation_config: {
            thinking_level: model === 'gemini-4-hydrogen' ? 'low' : 'minimal',
          },
          store: false,
        }),
        perModelTimeoutMs,
        `Correction Cerveau A (${model})`
      );

      const rawContent = interaction.output_text;
      if (!rawContent) {
        throw new Error('Réponse vide de Cerveau A.');
      }
      const script = normalizeCoachScript(rawContent);
      if (script.length < 15) {
        throw new Error('Correction vocale Cerveau A trop courte.');
      }
      markModelHealthy('gemini', model, Date.now() - t0);
      return script;
    } catch (err) {
      lastErr = err;
      if (outerSignal?.aborted) break;
      markModelBusy('gemini', model, err);
      const msg = err instanceof Error ? err.message : String(err);
      if (/(?:401|403|api[_ ]?key|permission)/i.test(msg)) {
        break;
      }
    }
  }

  throw lastErr instanceof Error && lastErr.message.trim()
    ? lastErr
    : new Error('Correction Cerveau A indisponible.');
}

async function generateSpeakingCorrectionScript(
  groqApiKey: string | null,
  expression: string,
  spokenText: string
): Promise<string> {
  const errors: string[] = [];
  const deadlineMs = Date.now() + 18000;
  const userPrompt = `Target: ${expression}\nLearner said: "${spokenText}"\nGive a short 4-sentence correction (about 45 words total). Sentence 1 must be under 12 words and must not repeat their full sentence.`;

  const runGroqCorrection = async (outerSignal?: AbortSignal): Promise<string | null> => {
    if (!groqApiKey || !brainAllows('groq')) return null;

    for (const model of orderModelsByHealth('groq', GROQ_FAST_CHAT_MODELS)) {
      if (outerSignal?.aborted) return null;
      const remaining = deadlineMs - Date.now();
      if (remaining < 1200) break;

      const t0 = Date.now();
      const timed = createTimedAbort(Math.min(remaining, 5500), outerSignal);
      try {
        const requestBody: Record<string, unknown> = {
          model,
          temperature: 0.3,
          max_completion_tokens: 250,
          messages: [
            { role: 'system', content: SPEAKING_CORRECTION_SYSTEM_PROMPT },
            {
              role: 'user',
              content: userPrompt,
            },
          ],
        };

        if (model.includes('gpt-oss')) {
          requestBody.reasoning_effort = 'low';
        }

        const response = await fetch(`${GROQ_API_BASE}/chat/completions`, {
          method: 'POST',
          headers: {
            Authorization: `Bearer ${groqApiKey}`,
            'Content-Type': 'application/json',
          },
          body: JSON.stringify(requestBody),
          signal: timed.signal,
        });

        if (!response.ok) {
          const errBody = await response.text().catch(() => '');
          if (response.status === 401) {
            throw new Error(
              'Votre clé Cerveau B est invalide ou expirée. Vérifiez-la dans « Mes clés API ».'
            );
          }
          throw new Error(`Cerveau B (${response.status}): ${errBody.slice(0, 160)}`);
        }

        const payload = (await response.json()) as {
          choices?: Array<{ message?: { content?: string | null } }>;
        };
        const rawContent = payload.choices?.[0]?.message?.content;
        if (!rawContent) {
          throw new Error('Réponse vide du modèle Cerveau B.');
        }

        const script = normalizeCoachScript(rawContent);
        if (script.length >= 15) {
          markModelHealthy('groq', model, Date.now() - t0);
          return script;
        }
        throw new Error('Correction vocale générée trop courte.');
      } catch (err) {
        if (outerSignal?.aborted) return null;
        markModelBusy('groq', model, err);
        const msg = err instanceof Error ? err.message : String(err);
        errors.push(`${model}: ${msg}`);
        if (msg.includes('clé Cerveau B est invalide')) {
          break;
        }
      } finally {
        timed.cleanup();
      }
    }
    return null;
  };

  const runGeminiCorrection = async (outerSignal?: AbortSignal): Promise<string | null> => {
    if (!brainAllows('gemini') || !getGeminiClients() || outerSignal?.aborted) return null;
    const remaining = deadlineMs - Date.now();
    if (remaining < 3000) return null;
    try {
      return await generateSpeakingCorrectionScriptWithGemini(
        expression,
        spokenText,
        Math.min(12000, remaining),
        outerSignal
      );
    } catch (geminiErr) {
      if (outerSignal?.aborted) return null;
      const geminiMsg = geminiErr instanceof Error ? geminiErr.message : String(geminiErr);
      errors.push(geminiMsg);
      return null;
    }
  };

  const pref = getPreferredBrain();
  const hasGroq = Boolean(groqApiKey) && brainAllows('groq');
  const hasGemini = Boolean(getGeminiClients()) && brainAllows('gemini');

  // Pour la correction orale rapide : le plus rapide d'abord, puis bascule en parallèle après 1.5s.
  const groqHealthy = hasGroq && hasHealthyModel('groq', GROQ_FAST_CHAT_MODELS);
  const geminiHealthy = hasGemini && hasHealthyModel('gemini', GEMINI_TEXT_MODELS);
  const preferGeminiFirst =
    pref === 'gemini' ||
    (pref === 'auto' &&
      hasGemini &&
      (!hasGroq ||
        (!groqHealthy && geminiHealthy) ||
        (groqHealthy &&
          geminiHealthy &&
          getBestHealthyLatency('gemini', GEMINI_TEXT_MODELS) <
            getBestHealthyLatency('groq', GROQ_FAST_CHAT_MODELS))));

  const firstStep = preferGeminiFirst ? runGeminiCorrection : runGroqCorrection;
  const secondStep = preferGeminiFirst ? runGroqCorrection : runGeminiCorrection;

  const result =
    pref === 'auto' && hasGroq && hasGemini
      ? await runHedgedProviders(firstStep, secondStep, 1500)
      : (await firstStep()) || (await secondStep());

  if (result) return result;

  console.error('[LLM] Échec sur correction orale:', errors.join(' | '));
  throw new Error(formatBusyErrorMessage(errors, 'Impossible de générer la correction du coach.'));
}

function storeInBoundedMap<T>(map: Map<string, T>, max: number, key: string, value: T): void {
  if (map.size >= max) {
    const oldestKey = map.keys().next().value;
    if (oldestKey !== undefined) {
      map.delete(oldestKey);
    }
  }
  map.set(key, value);
}

function storeInCoachCache(key: string, value: CachedCoachPayload): void {
  storeInBoundedMap(coachAudioCache, MAX_COACH_CACHE, key, value);
}

const audioUpload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 10 * 1024 * 1024 },
});

async function startServer() {
  const app = express();
  app.disable('x-powered-by');
  app.use(express.json({ limit: '8mb' }));

  const parseAudioUpload = (req: Request, res: Response, next: NextFunction) => {
    if (!req.is('multipart/form-data')) {
      next();
      return;
    }
    const uploadReceiveStartMs = Date.now();
    audioUpload.single('audio')(req, res, (err: unknown) => {
      (req as Request & { uploadReceiveMs?: number }).uploadReceiveMs =
        Date.now() - uploadReceiveStartMs;
      if (err) {
        const errMsg =
          err instanceof multer.MulterError
            ? err.code === 'LIMIT_FILE_SIZE'
              ? 'Enregistrement audio trop volumineux (max 10 Mo).'
              : 'Impossible de lire l’enregistrement audio. Réessayez.'
            : err instanceof Error && err.message
              ? err.message
              : 'Erreur lors de la réception de votre audio.';
        console.error('[practice-speaking upload]', errMsg);
        res.status(400).json({ error: errMsg });
        return;
      }
      next();
    });
  };

  app.get('/api/warmup', (_req: Request, res: Response) => {
    res.setHeader('Cache-Control', 'no-store');
    res.json({ ok: true, ts: Date.now() });
  });

  app.post('/api/brain-warmup', withUserKeys, async (_req: Request, res: Response) => {
    const groqApiKey = getGroqApiKey();
    const geminiClients = getGeminiClients();
    const kokoroState = getKokoroState();
    const now = Date.now();
    const shouldProbeKokoro = !KOKORO_PAUSED && now - kokoroState.lastProbeAt >= 3 * 60 * 1000;

    if (!groqApiKey && !geminiClients && !shouldProbeKokoro) {
      res.setHeader('Cache-Control', 'no-store');
      res.json({ ok: true, skipped: true, voiceOrder: getVoiceOrder(), kokoroFast: kokoroState.fastAndReady });
      return;
    }

    const credFingerprint = getLlmBucketHash();
    const lastRun = lastBrainWarmupByKeys.get(credFingerprint) ?? 0;
    const shouldProbeLlm = Boolean(groqApiKey || geminiClients) && now - lastRun >= 10 * 60 * 1000;

    if (!shouldProbeLlm && !shouldProbeKokoro) {
      res.setHeader('Cache-Control', 'no-store');
      res.json({ ok: true, skipped: true, voiceOrder: getVoiceOrder(), kokoroFast: kokoroState.fastAndReady });
      return;
    }

    if (shouldProbeLlm) {
      storeInBoundedMap(lastBrainWarmupByKeys, MAX_WARMUP_ENTRIES, credFingerprint, now);
    }

    const tasks: Array<Promise<void>> = [];

    if (shouldProbeKokoro) {
      kokoroState.lastProbeAt = now;
      tasks.push(
        (async () => {
          const t0 = Date.now();
          try {
            await synthesizeWithKokoroTts({
              text: 'Hi.',
              speaker: 'flux-haley-en',
              timeoutMs: 9000,
              bypassCache: true,
            });
            const elapsed = Date.now() - t0;
            markKokoroResult(true, elapsed, KOKORO_FAST_THRESHOLD_MS);
            console.log(
              `[Warmup] Voix HD ${kokoroState.fastAndReady ? 'rapide/actif' : 'trop lent'} (${elapsed}ms)`
            );
          } catch (err) {
            const elapsed = Date.now() - t0;
            markKokoroResult(false, elapsed);
            console.warn(
              `[Warmup] Voix HD indisponible (${elapsed}ms):`,
              err instanceof Error ? err.message : err
            );
          }
        })()
      );
    }

    if (shouldProbeLlm && groqApiKey && brainAllows('groq')) {
      for (const model of GROQ_FAST_CHAT_MODELS) {
        tasks.push(
          (async () => {
            const t0 = Date.now();
            try {
              const body: Record<string, unknown> = {
                model,
                temperature: 0,
                max_completion_tokens: 4,
                messages: [{ role: 'user', content: 'Reply with ok.' }],
              };
              if (model.includes('gpt-oss')) {
                body.reasoning_effort = 'low';
              }
              const r = await fetch(`${GROQ_API_BASE}/chat/completions`, {
                method: 'POST',
                headers: {
                  Authorization: `Bearer ${groqApiKey}`,
                  'Content-Type': 'application/json',
                },
                body: JSON.stringify(body),
                signal: AbortSignal.timeout(6500),
              });
              if (r.ok) {
                markModelHealthy('groq', model, Date.now() - t0);
              } else {
                markModelBusy('groq', model, new Error(`Cerveau B (${r.status})`));
              }
            } catch (err) {
              markModelBusy('groq', model, err);
            }
          })()
        );
      }
    }

    if (shouldProbeLlm && geminiClients && brainAllows('gemini')) {
      for (const model of GEMINI_TEXT_MODELS) {
        tasks.push(
          (async () => {
            const t0 = Date.now();
            try {
              await withGeminiTimeout(
                geminiClients.ai.interactions.create({
                  model,
                  input: 'Reply with ok.',
                  generation_config: {
                    thinking_level: model === 'gemini-4-hydrogen' ? 'low' : 'minimal',
                  },
                  store: false,
                }),
                8000,
                `Warmup Cerveau A (${model})`
              );
              markModelHealthy('gemini', model, Date.now() - t0);
            } catch (err) {
              markModelBusy('gemini', model, err);
            }
          })()
        );
      }
    }

    await Promise.allSettled(tasks);
    const doneNow = Date.now();
    res.setHeader('Cache-Control', 'no-store');
    res.json({
      ok: true,
      readyGroq: orderModelsByHealth('groq', GROQ_FAST_CHAT_MODELS).filter((m) =>
        isModelHealthy('groq', m, doneNow)
      ),
      readyGemini: orderModelsByHealth('gemini', GEMINI_TEXT_MODELS).filter((m) =>
        isModelHealthy('gemini', m, doneNow)
      ),
      kokoroFast: kokoroState.fastAndReady,
      voiceOrder: getVoiceOrder(),
    });
  });

  app.post(
    '/api/practice-speaking',
    parseAudioUpload,
    withUserKeys,
    async (req: Request, res: Response) => {
      const handlerStartMs = Date.now();
      const groqApiKey = getGroqApiKey();
      const geminiApiKey = getGeminiApiKey();
      if (!groqApiKey && !geminiApiKey) {
        res.status(503).json({
          error:
            "Aucune clé API personnelle trouvée. Ouvrez « Mes clés API » et ajoutez au moins votre clé Cerveau A ou Cerveau B.",
        });
        return;
      }

      const expression = sanitizeText(req.body?.expression, 240);
      if (expression.length < 1) {
        res.status(400).json({
          error: 'Veuillez d’abord saisir le mot ou l’expression à pratiquer.',
        });
        return;
      }

      const rawSpeaker = sanitizeText(req.body?.speaker, 64);
      const speaker = resolveCoachSpeaker(rawSpeaker);
      const typedAttempt = sanitizeText(req.body?.textAttempt, 600);
      const file = req.file;
      const rawBase64 =
        typeof req.body?.audioBase64 === 'string'
          ? req.body.audioBase64.replace(/^data:[^;]+;base64,/, '').trim()
          : '';
      const jsonMime = typeof req.body?.mimeType === 'string' ? req.body.mimeType : '';

      let audioBuffer: Buffer | null = file?.buffer ?? null;
      const audioMime = file?.mimetype || jsonMime || 'audio/webm';
      if (!audioBuffer && rawBase64.length > 0) {
        audioBuffer = Buffer.from(rawBase64, 'base64');
      }

      const serverUploadMs = audioBuffer
        ? ((req as Request & { uploadReceiveMs?: number }).uploadReceiveMs ?? 0)
        : 0;

      if (!audioBuffer && typedAttempt.length < 2) {
        res.status(400).json({
          error: 'Enregistrez votre voix en anglais pour recevoir une correction.',
        });
        return;
      }

      try {
        let transcript = typedAttempt;
        let groqWhisperMs = 0;
        let fallbackMs = 0;
        let transcriptionMs = 0;
        let sttEngineUsed: 'groq' | 'gemini' | undefined;
        let sttFallbackReason: string | undefined;

        if (audioBuffer) {
          const audioSizeKb = (audioBuffer.length / 1024).toFixed(1);
          console.log(
            `[TIMING] (a1) upload_server_receive: ${serverUploadMs}ms (${audioSizeKb} KB, ${audioMime})`
          );

          const mime = (audioMime || '').toLowerCase();
          if (
            mime &&
            !mime.startsWith('audio/') &&
            !mime.startsWith('video/webm') &&
            !mime.startsWith('video/mp4') &&
            mime !== 'application/octet-stream'
          ) {
            res.status(400).json({ error: 'Format audio non pris en charge.' });
            return;
          }
          if (audioBuffer.length < 512) {
            res.status(400).json({
              error: 'Audio trop court ou silencieux. Parlez clairement puis réessayez.',
            });
            return;
          }
          const sttStartMs = Date.now();
          console.time('[TIMING] (a) total_stt');
          try {
            const sttResult = await transcribeLearnerSpeech(
              groqApiKey,
              audioBuffer,
              audioMime,
              expression
            );
            transcript = sttResult.transcript;
            sttEngineUsed = sttResult.sttEngineUsed;
            groqWhisperMs = sttResult.groqWhisperMs;
            fallbackMs = sttResult.fallbackMs;
            sttFallbackReason = sttResult.fallbackReason;
          } finally {
            console.timeEnd('[TIMING] (a) total_stt');
            transcriptionMs = Date.now() - sttStartMs;
          }
          if (transcript.length < 2) {
            res.status(400).json({
              error: 'Aucune parole détectée. Parlez clairement en anglais près du micro puis réessayez.',
            });
            return;
          }
        }

        const correctionStartMs = Date.now();
        console.time('[TIMING] (b) groq_correction');
        let script = '';
        let correctionMs = 0;
        try {
          script = await generateSpeakingCorrectionScript(groqApiKey, expression, transcript);
        } finally {
          console.timeEnd('[TIMING] (b) groq_correction');
          correctionMs = Date.now() - correctionStartMs;
          console.log(`[TIMING] (b) groq_correction: ${correctionMs}ms`);
        }

        const serverProcessingMs = Date.now() - handlerStartMs;
        console.log(
          `[TIMING] practice_speaking: (a1) server_upload=${serverUploadMs}ms | (a2) groq_whisper=${groqWhisperMs}ms | (a3) fallback=${fallbackMs}ms | (b) groq_correction=${correctionMs}ms | stt_engine=${sttEngineUsed ?? 'typed'}`
        );

        res.setHeader('Cache-Control', 'no-store');
        res.json({
          transcript,
          script,
          speaker: rawSpeaker || speaker,
          sttEngineUsed,
          sttFallbackReason,
          timings: {
            serverUploadMs,
            groqWhisperMs,
            fallbackMs,
            transcriptionMs,
            correctionMs,
            serverProcessingMs,
          },
        });
      } catch (err) {
        const message =
          err instanceof Error && err.message
            ? err.message
            : 'Erreur lors de la correction de votre réponse.';
        console.error('[practice-speaking]', message);
        if (err instanceof SttServiceError) {
          res.status(err.rateLimited ? 429 : isServerBusyError(err) ? 503 : 502).json({
            error: isServerBusyError(err)
              ? 'La reconnaissance vocale est momentanément très sollicitée. Réessayez dans quelques secondes ou utilisez le micro du navigateur.'
              : message,
            sttFallbackSuggested: true,
          });
          return;
        }
        res.status(isRateLimitError(err) ? 429 : isServerBusyError(err) ? 503 : 502).json({
          error: message,
        });
      }
    }
  );

  app.post('/api/coach-audio', withUserKeys, async (req: Request, res: Response) => {
    const groqApiKey = getGroqApiKey();
    const geminiApiKey = getGeminiApiKey();
    if (!groqApiKey && !geminiApiKey) {
      res.status(503).json({
        error:
          "Aucune clé API personnelle trouvée. Ouvrez « Mes clés API » et ajoutez au moins votre clé Cerveau A ou Cerveau B.",
      });
      return;
    }

    const expression = sanitizeText(req.body?.expression, 240);
    if (expression.length < 1) {
      res.status(400).json({
        error: 'Veuillez écrire une expression anglaise ou un mot de vocabulaire.',
      });
      return;
    }

    const rawSpeaker = sanitizeText(req.body?.speaker, 64);
    const speaker = resolveCoachSpeaker(rawSpeaker);
    const edgeVoice = mapSpeakerToEdgeFallbackVoice(rawSpeaker, speaker);
    const scriptOnly = req.body?.scriptOnly === true;

    const exprKey = expression.toLowerCase();
    const userBucket = getUserBucketHash();
    const scriptKey = `${userBucket}::${getPreferredBrain()}::${exprKey}`;

    const getOrCreateCoachScript = async (): Promise<{ script: string; cached: boolean }> => {
      const cached = coachScriptCache.get(scriptKey);
      if (cached) {
        return { script: cached, cached: true };
      }
      const inFlightKey = `${scriptKey}::${getLlmBucketHash()}`;
      let pending = inFlightCoachScripts.get(inFlightKey);
      if (!pending) {
        pending = generateOralCoachScript(groqApiKey, expression)
          .then((generated) => {
            storeInBoundedMap(coachScriptCache, MAX_COACH_CACHE, scriptKey, generated);
            return generated;
          })
          .finally(() => {
            inFlightCoachScripts.delete(inFlightKey);
          });
        inFlightCoachScripts.set(inFlightKey, pending);
      }
      const script = await pending;
      return { script, cached: false };
    };

    if (scriptOnly) {
      try {
        const { script, cached: cachedScript } = await getOrCreateCoachScript();
        res.setHeader('Cache-Control', 'no-store');
        res.json({
          script,
          speaker: rawSpeaker || speaker,
          cached: cachedScript,
        });
        return;
      } catch (err) {
        const message =
          err instanceof Error && err.message.trim()
            ? err.message
            : 'Erreur lors de la préparation de la voix du coach.';
        res
          .status(isRateLimitError(err) ? 429 : isServerBusyError(err) ? 503 : 502)
          .json({ error: message });
        return;
      }
    }

    const deepgramActive = isDeepgramEnabled();
    const cacheKey = `${edgeVoice}::${speaker}::${getPreferredVoice()}::${scriptKey}`;
    if (!deepgramActive) {
      const cached = coachAudioCache.get(cacheKey);
      if (cached) {
        res.setHeader('Cache-Control', 'no-store');
        res.json({ ...cached, cached: true });
        return;
      }
    }

    try {
      const { script } = await getOrCreateCoachScript();
      const sentenceTexts = splitScriptIntoSentenceTexts(script);
      if (sentenceTexts.length === 0) {
        throw new Error('Aucune phrase exploitable générée pour le coach.');
      }

      let lastVoiceErr: unknown = null;
      for (const engine of getVoiceOrder()) {
        try {
          let result: CachedCoachPayload;
          if (engine === 'deepgram') {
            const deepgramKey = getDeepgramKey();
            if (!deepgramKey) {
              throw new Error('Clé Deepgram manquante.');
            }
            const dg = await synthesizeWithDeepgramTts({
              apiKey: deepgramKey,
              text: script,
              rawSpeaker,
              speaker,
              deepgramVoice: getPreferredDeepgramVoice(),
              timeoutMs: 25000,
            });
            result = {
              engine,
              speaker,
              voiceModel: dg.voiceModel,
              fullAudioBase64: dg.audioBase64,
              fullMimeType: dg.mimeType,
              sentences: sentenceTexts.map((text) => ({ text })),
            };
          } else if (engine === 'edge-neural') {
            const edgeSentences = await synthesizeEdgeCoachLesson(
              prepareCalmCoachSpeechText(script),
              edgeVoice,
              '-15%'
            );
            result = {
              engine,
              speaker,
              voiceModel: edgeVoice,
              sentences: edgeSentences,
            };
          } else {
            const k0 = Date.now();
            try {
              const kokoro = await synthesizeWithKokoroTts({
                text: script,
                speaker,
                speed: 0.92,
                timeoutMs: 60000,
              });
              markKokoroResult(true, Date.now() - k0, 15000);
              result = {
                engine,
                speaker,
                voiceModel: `kokoro:${kokoro.voice}`,
                fullAudioBase64: kokoro.audioBase64,
                fullMimeType: kokoro.mimeType,
                sentences: sentenceTexts.map((text) => ({ text })),
              };
            } catch (kokoroErr) {
              markKokoroResult(false, Date.now() - k0);
              throw kokoroErr;
            }
          }
          if (!deepgramActive) {
            storeInCoachCache(cacheKey, result);
          }
          res.setHeader('Cache-Control', 'no-store');
          res.json(result);
          return;
        } catch (voiceErr) {
          lastVoiceErr = voiceErr;
          const voiceMsg = voiceErr instanceof Error ? voiceErr.message : String(voiceErr);
          console.warn(`[TTS] ${engine} indisponible:`, voiceMsg);
        }
      }
      throw lastVoiceErr instanceof Error
        ? lastVoiceErr
        : new Error('Aucun moteur vocal disponible.');
    } catch (err) {
      const message =
        err instanceof Error
          ? err.message
          : 'Erreur lors de la préparation de la voix du coach.';
      res.status(502).json({ error: message });
    }
  });

  app.post('/api/tts', withUserKeys, async (req: Request, res: Response) => {
    const rawText = sanitizeText(req.body?.text, 1000);
    const cleaned = stripBracketedTags(rawText);
    if (!cleaned || !/[A-Za-z0-9]/.test(cleaned)) {
      res.status(400).json({ error: 'Le texte à prononcer est vide.' });
      return;
    }

    const rawSpeaker = sanitizeText(req.body?.speaker, 64);
    const speaker = resolveCoachSpeaker(rawSpeaker);
    const edgeVoice = mapSpeakerToEdgeFallbackVoice(rawSpeaker, speaker);
    const rawSpeed = req.body?.speed;
    const speed =
      typeof rawSpeed === 'number' && Number.isFinite(rawSpeed)
        ? Math.max(0.5, Math.min(2.0, Number(rawSpeed.toFixed(2))))
        : 0.94;
    const warmupOnly = req.body?.warmup === true;
    const deepgramActive = !warmupOnly && isDeepgramEnabled();
    const activeLeadVoice = warmupOnly ? 'edge-neural' : getVoiceOrder()[0];
    const cacheSpeedKey = activeLeadVoice === 'edge-neural' ? 'edge-fixed' : speed.toFixed(2);
    const ttsCacheKey = `${getUserBucketHash()}::${getPreferredVoice()}::${activeLeadVoice}::${edgeVoice}::${speaker}::${cacheSpeedKey}::${cleaned}`;

    if (!deepgramActive) {
      const cachedTts = ttsAudioCache.get(ttsCacheKey);
      if (cachedTts) {
        res.setHeader('Cache-Control', 'no-store');
        res.json({ ...cachedTts, cached: true, synthesisMs: 0 });
        return;
      }
    }

    try {
      const ttsStartMs = Date.now();
      let pending = !deepgramActive ? inFlightTtsRequests.get(ttsCacheKey) : undefined;
      if (!pending) {
        pending = (async (): Promise<CachedTtsPayload> => {
          let lastVoiceErr: unknown = null;
          const engines: CoachVoiceEngine[] = warmupOnly ? ['edge-neural'] : getVoiceOrder();
          const hasNextFallback = engines.length > 1;
          for (const engine of engines) {
            try {
              if (engine === 'deepgram') {
                const deepgramKey = getDeepgramKey();
                if (!deepgramKey) {
                  throw new Error('Clé Deepgram manquante.');
                }
                const dg = await synthesizeWithDeepgramTts({
                  apiKey: deepgramKey,
                  text: cleaned,
                  rawSpeaker,
                  speaker,
                  deepgramVoice: getPreferredDeepgramVoice(),
                  timeoutMs: 12000,
                });
                return {
                  audioBase64: dg.audioBase64,
                  mimeType: dg.mimeType,
                  speaker,
                  voiceModel: dg.voiceModel,
                  engine,
                };
              }
              if (engine === 'edge-neural') {
                const spokenText = warmupOnly ? cleaned : prepareCalmCoachSpeechText(cleaned);
                const { audioBase64, mimeType } = await synthesizeEdgeSpeech(
                  spokenText,
                  edgeVoice,
                  '-15%'
                );
                return {
                  audioBase64,
                  mimeType,
                  speaker,
                  voiceModel: edgeVoice,
                  engine,
                };
              }
              const k0 = Date.now();
              try {
                const kokoro = await synthesizeWithKokoroTts({
                  text: cleaned,
                  speaker,
                  speed,
                  timeoutMs: warmupOnly ? 25000 : hasNextFallback ? 20000 : 35000,
                });
                markKokoroResult(true, Date.now() - k0, 18000);
                return {
                  audioBase64: kokoro.audioBase64,
                  mimeType: kokoro.mimeType,
                  speaker,
                  voiceModel: `kokoro:${kokoro.voice}`,
                  engine,
                };
              } catch (kokoroErr) {
                markKokoroResult(false, Date.now() - k0);
                throw kokoroErr;
              }
            } catch (voiceErr) {
              lastVoiceErr = voiceErr;
              const voiceMsg = voiceErr instanceof Error ? voiceErr.message : String(voiceErr);
              console.warn(`[TTS] /api/tts ${engine} indisponible:`, voiceMsg);
            }
          }
          throw lastVoiceErr instanceof Error
            ? lastVoiceErr
            : new Error('Aucun moteur vocal disponible.');
        })().finally(() => {
          if (!deepgramActive) {
            inFlightTtsRequests.delete(ttsCacheKey);
          }
        });
        if (!deepgramActive) {
          inFlightTtsRequests.set(ttsCacheKey, pending);
        }
      }

      const payload = await pending;
      const synthesisMs = Date.now() - ttsStartMs;
      if (!warmupOnly) {
        console.log(`[TIMING] tts_piece (${payload.engine}, ${speed.toFixed(2)}x, ${cleaned.length}ch): ${synthesisMs}ms`);
      }
      if (!deepgramActive) {
        storeInBoundedMap(ttsAudioCache, MAX_TTS_CACHE, ttsCacheKey, payload);
      }
      res.setHeader('Cache-Control', 'no-store');
      res.json({ ...payload, synthesisMs });
    } catch (err) {
      const rawMessage =
        err instanceof Error
          ? err.message
          : 'La synthèse vocale est temporairement indisponible.';
      const busy = isServerBusyError(err);
      res.status(isRateLimitError(err) ? 429 : busy ? 503 : 502).json({
        error: busy
          ? 'Le moteur vocal est momentanément très sollicité. Réessayez dans quelques secondes.'
          : rawMessage,
      });
    }
  });

  type TestKeyService = ApiKeyService | 'deepgram';
  const TEST_KEY_SERVICES: readonly TestKeyService[] = ['gemini', 'groq', 'deepgram'];

  // Vérifie qu'une clé personnelle fonctionne (appel minimal côté serveur, pas de souci CORS).
  // La clé n'est ni journalisée ni conservée.
  app.post('/api/test-key', async (req: Request, res: Response) => {
    const service = req.body?.service as TestKeyService;
    const key = sanitizeUserKey(req.body?.key);
    if (!TEST_KEY_SERVICES.includes(service) || !key) {
      res.status(400).json({ ok: false, message: 'Clé ou service invalide.' });
      return;
    }

    try {
      let response: globalThis.Response;
      if (service === 'gemini') {
        response = await fetch('https://generativelanguage.googleapis.com/v1beta/models?pageSize=1', {
          headers: { 'x-goog-api-key': key },
          signal: AbortSignal.timeout(12000),
        });
      } else if (service === 'groq') {
        response = await fetch(`${GROQ_API_BASE}/models`, {
          headers: { Authorization: `Bearer ${key}` },
          signal: AbortSignal.timeout(12000),
        });
      } else {
        response = await fetch('https://api.deepgram.com/v1/projects', {
          headers: { Authorization: `Token ${key}` },
          signal: AbortSignal.timeout(12000),
        });
      }

      if (response.ok) {
        res.json({ ok: true, message: 'Clé valide.' });
      } else if (response.status === 401) {
        res.json({ ok: false, message: 'Clé refusée (invalide ou expirée).' });
      } else if (service === 'deepgram' && response.status === 403) {
        res.json({
          ok: true,
          message: 'Clé reconnue (permissions limitées : vérifiez que la synthèse vocale est autorisée).',
        });
      } else if (response.status === 429) {
        res.json({ ok: true, message: 'Clé valide, mais sa limite est atteinte pour le moment.' });
      } else {
        res.json({ ok: false, message: `Réponse inattendue du service (${response.status}).` });
      }
    } catch {
      res.status(502).json({ ok: false, message: 'Impossible de joindre le service pour le moment.' });
    }
  });

  const DEFAULT_PUBLISHED_APP_URL = 'https://expression-coach.ai.studio';

  app.get('/api/app-url', (req: Request, res: Response) => {
    res.setHeader('Cache-Control', 'no-store');
    const fwdProtoRaw = req.headers['x-forwarded-proto'];
    const fwdHostRaw = req.headers['x-forwarded-host'];
    const proto = (Array.isArray(fwdProtoRaw) ? fwdProtoRaw[0] : fwdProtoRaw || req.protocol || 'https')
      .split(',')[0]
      .trim();
    const host = (Array.isArray(fwdHostRaw) ? fwdHostRaw[0] : fwdHostRaw || req.headers.host || '')
      .split(',')[0]
      .trim();
    const fallbackOrigin = host ? `${proto}://${host}` : '';
    const candidate = (process.env.PUBLISHED_APP_URL || '').trim() || (process.env.APP_URL || '').trim() || fallbackOrigin;

    let publishUrl = DEFAULT_PUBLISHED_APP_URL;
    try {
      const parsed = new URL(candidate);
      const isPreviewHost =
        parsed.hostname.startsWith('ais-dev-') ||
        parsed.hostname.startsWith('ais-pre-') ||
        parsed.hostname === 'localhost' ||
        parsed.hostname === '127.0.0.1';
      publishUrl = isPreviewHost ? DEFAULT_PUBLISHED_APP_URL : parsed.origin;
    } catch {
      publishUrl = DEFAULT_PUBLISHED_APP_URL;
    }

    res.json({ publishUrl });
  });

  app.use('/api', (err: unknown, _req: Request, res: Response, _next: NextFunction) => {
    const message =
      err instanceof Error && err.message
        ? err.message
        : 'Erreur interne du serveur audio.';
    console.error('[api error]', message);
    if (!res.headersSent) {
      res.status(500).json({ error: message });
    }
  });

  if (process.env.NODE_ENV === 'production') {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      const indexFile = path.join(distPath, 'index.html');
      if (fs.existsSync(indexFile)) {
        res.sendFile(indexFile);
      } else {
        res.status(404).send('Build introuvable.');
      }
    });
  } else {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Expression Coach serveur actif sur http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Erreur critique au démarrage du serveur:', err);
  process.exit(1);
});
