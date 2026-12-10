import 'dotenv/config';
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
  resolveDeepgramSpeaker,
  stripBracketedTags,
  synthesizeWithDeepgramAura2,
} from './deepgramTts.ts';
import type { DeepgramCoachSpeaker } from './deepgramTts.ts';
import {
  ALLOW_SERVER_KEYS,
  brainAllows,
  getPreferredBrain,
  getPreferredVoice,
  getRequestKey,
  sanitizeUserKey,
  withUserKeys,
} from './userKeys.ts';
import type { ApiKeyService } from './userKeys.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const GROQ_API_BASE = 'https://api.groq.com/openai/v1';
const NVIDIA_API_BASE = 'https://integrate.api.nvidia.com/v1';
const NVIDIA_NIM_MODELS = ['deepseek-ai/deepseek-v3.2', 'meta/llama-3.1-8b-instruct'] as const;
// Les modèles Gemini changent vite : on essaie dans l'ordre et on retient celui qui répond.
// Surcharge possible via GEMINI_TEXT_MODEL / GEMINI_TTS_MODEL (variables d'environnement).
function uniqueModels(list: Array<string | undefined>): string[] {
  return [...new Set(list.map((m) => (m || '').trim()).filter(Boolean))];
}
const GEMINI_TEXT_MODELS = uniqueModels([
  process.env.GEMINI_TEXT_MODEL,
  'gemini-3.5-flash-lite',
  'gemini-2.5-flash-lite',
]);
const GEMINI_TTS_MODELS = uniqueModels([
  process.env.GEMINI_TTS_MODEL,
  'gemini-3.8-flash-lite-tts',
  'gemini-3.8-flash-tts',
  'gemini-2.5-flash-preview-tts',
]);

type CoachVoiceEngine = 'deepgram-aura-2' | 'gemini-audio' | 'edge-neural';

interface CoachSentenceItem {
  text: string;
  audioBase64?: string;
  mimeType?: string;
}

interface CachedCoachPayload {
  engine: CoachVoiceEngine;
  speaker: DeepgramCoachSpeaker;
  voiceModel?: string;
  fullAudioBase64?: string;
  fullMimeType?: string;
  sentences: CoachSentenceItem[];
}

interface CachedTtsPayload {
  audioBase64: string;
  mimeType: string;
  speaker: DeepgramCoachSpeaker;
  voiceModel?: string;
  engine: CoachVoiceEngine;
}

const MAX_COACH_CACHE = 80;
const MAX_TTS_CACHE = 240;
const coachAudioCache = new Map<string, CachedCoachPayload>();
const coachScriptCache = new Map<string, string>();
const ttsAudioCache = new Map<string, CachedTtsPayload>();
const inFlightTtsRequests = new Map<string, Promise<CachedTtsPayload>>();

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

function getNvidiaApiKey(): string | null {
  const ownKey = getRequestKey('nvidia');
  if (ownKey) return ownKey;
  if (!ALLOW_SERVER_KEYS) return null;
  const candidates = [
    process.env.NVIDIA_API_KEY,
    process.env.NVIDIA_NIM_API_KEY,
    process.env.NVAPI_KEY,
  ];
  for (const candidate of candidates) {
    if (!candidate) continue;
    let cleaned = candidate.trim().replace(/^["']|["']$/g, '').trim();
    cleaned = cleaned.replace(/^(NVIDIA_API_KEY|NVIDIA_NIM_API_KEY|NVAPI_KEY)\s*=\s*/i, '');
    cleaned = cleaned.replace(/^Bearer\s+/i, '');
    cleaned = cleaned.replace(/^["']|["']$/g, '').replace(/\s+/g, '');
    if (cleaned.length > 0) return cleaned;
  }
  return null;
}

type GeminiClients = { ai: GoogleGenAI; ttsAi: GoogleGenAI };
const MAX_GEMINI_CLIENTS = 40;
const geminiClientsByKey = new Map<string, GeminiClients>();

function getGeminiClients(): GeminiClients | null {
  const apiKey = getGeminiApiKey();
  if (!apiKey) return null;
  const existing = geminiClientsByKey.get(apiKey);
  if (existing) return existing;
  const ai = new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: { 'User-Agent': 'aistudio-build' },
    },
  });
  const ttsAi = new GoogleGenAI({
    apiKey,
    httpOptions: {
      apiVersion: 'v1beta',
      headers: { 'User-Agent': 'aistudio-build' },
    },
  });
  if (geminiClientsByKey.size >= MAX_GEMINI_CLIENTS) {
    const oldest = geminiClientsByKey.keys().next().value;
    if (oldest !== undefined) geminiClientsByKey.delete(oldest);
  }
  const clients = { ai, ttsAi };
  geminiClientsByKey.set(apiKey, clients);
  return clients;
}

type GeminiGenerateParams = Omit<
  Parameters<GoogleGenAI['models']['generateContent']>[0],
  'model'
>;
const workingGeminiModels = new Map<'text' | 'tts', string>();

function isModelUnavailableError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err);
  return /\b404\b|NOT_FOUND|no longer available|is not found|not supported for generateContent/i.test(msg);
}

async function generateWithGeminiModels(
  ai: GoogleGenAI,
  kind: 'text' | 'tts',
  models: readonly string[],
  params: GeminiGenerateParams
) {
  const remembered = workingGeminiModels.get(kind);
  const ordered = remembered ? [remembered, ...models.filter((m) => m !== remembered)] : [...models];
  let lastErr: unknown = null;
  for (const model of ordered) {
    try {
      const response = await ai.models.generateContent({ ...params, model });
      workingGeminiModels.set(kind, model);
      return { response, model };
    } catch (err) {
      lastErr = err;
      if (!isModelUnavailableError(err)) throw err;
      console.warn(`[Gemini] modèle ${model} indisponible, essai du suivant.`);
    }
  }
  throw lastErr instanceof Error ? lastErr : new Error('Aucun modèle Gemini disponible.');
}

const BRAIN_LABELS: Record<string, string> = {
  groq: 'Groq',
  gemini: 'Gemini',
  nvidia: 'NVIDIA NIM',
};

/** Message clair quand l'utilisateur a choisi un moteur précis qui ne répond pas ou n'a pas de clé. */
function manualBrainHint(): string | null {
  const pref = getPreferredBrain();
  if (pref === 'auto') return null;
  return `Le moteur « ${BRAIN_LABELS[pref]} » est choisi mais indisponible. Vérifiez sa clé dans « Mes clés API » ou repassez en mode Automatique dans Paramètres.`;
}

function getVoiceOrder(): CoachVoiceEngine[] {
  const pref = getPreferredVoice();
  return pref === 'auto' ? ['deepgram-aura-2', 'gemini-audio', 'edge-neural'] : [pref];
}

function isRateLimitError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err);
  return /(?:429|rate[_ ]?limit|resource_exhausted|quota|too many requests)/i.test(msg);
}

function sanitizeText(input: unknown, maxLen: number): string {
  if (typeof input !== 'string') return '';
  return input.replace(/[\u0000-\u001F\u007F]/g, ' ').trim().slice(0, maxLen);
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
    .trim();

  return sanitizeText(cleaned, 1800);
}

function splitScriptIntoSentenceTexts(script: string): string[] {
  const cleaned = stripBracketedTags(script);
  if (!cleaned) return [];
  return cleaned
    .split(/(?<!\b\d)(?<=[.!?])\s+/)
    .map((s) => s.trim())
    .filter((s) => s.length > 1);
}

function mapSpeakerToEdgeFallbackVoice(speaker: DeepgramCoachSpeaker): EdgeVoiceId {
  if (
    speaker === 'aura-2-thalia-en' ||
    speaker === 'aura-2-andromeda-en' ||
    speaker === 'aura-2-asteria-en'
  ) {
    return 'en-US-AvaMultilingualNeural';
  }
  return 'en-US-AndrewMultilingualNeural';
}

function mapSpeakerToGeminiVoice(speaker: DeepgramCoachSpeaker): 'Kore' | 'Puck' {
  if (
    speaker === 'aura-2-thalia-en' ||
    speaker === 'aura-2-andromeda-en' ||
    speaker === 'aura-2-asteria-en'
  ) {
    return 'Kore';
  }
  return 'Puck';
}

function wrapPcmAsWavIfNeeded(
  audioBuffer: Buffer,
  rawMimeType: string
): { buffer: Buffer; mimeType: string } {
  const lower = (rawMimeType || '').toLowerCase();
  if (
    audioBuffer.length >= 12 &&
    audioBuffer.subarray(0, 4).toString('ascii') === 'RIFF' &&
    audioBuffer.subarray(8, 12).toString('ascii') === 'WAVE'
  ) {
    return { buffer: audioBuffer, mimeType: 'audio/wav' };
  }
  if (lower.startsWith('audio/mpeg') || lower.startsWith('audio/mp3')) {
    return { buffer: audioBuffer, mimeType: 'audio/mpeg' };
  }
  if (lower.startsWith('audio/ogg')) {
    return { buffer: audioBuffer, mimeType: 'audio/ogg' };
  }

  const rateMatch = lower.match(/rate=(\d+)/);
  const sampleRate = rateMatch ? Math.max(8000, Math.min(48000, Number(rateMatch[1]))) : 24000;
  const numChannels = 1;
  const bitsPerSample = 16;
  const byteRate = sampleRate * numChannels * (bitsPerSample / 8);
  const blockAlign = numChannels * (bitsPerSample / 8);
  const dataSize = audioBuffer.length;

  const header = Buffer.alloc(44);
  header.write('RIFF', 0, 'ascii');
  header.writeUInt32LE(36 + dataSize, 4);
  header.write('WAVE', 8, 'ascii');
  header.write('fmt ', 12, 'ascii');
  header.writeUInt32LE(16, 16);
  header.writeUInt16LE(1, 20);
  header.writeUInt16LE(numChannels, 22);
  header.writeUInt32LE(sampleRate, 24);
  header.writeUInt32LE(byteRate, 28);
  header.writeUInt16LE(blockAlign, 32);
  header.writeUInt16LE(bitsPerSample, 34);
  header.write('data', 36, 'ascii');
  header.writeUInt32LE(dataSize, 40);

  return {
    buffer: Buffer.concat([header, audioBuffer]),
    mimeType: 'audio/wav',
  };
}

async function synthesizeWithGeminiAudio(
  text: string,
  speaker: DeepgramCoachSpeaker
): Promise<{ audioBase64: string; mimeType: string; voiceModel: string }> {
  const clients = getGeminiClients();
  if (!clients) {
    throw new Error('Votre clé Gemini n’est pas configurée (menu « Mes clés API »).');
  }

  const cleanText = stripBracketedTags(text).slice(0, 1900);
  if (!cleanText) {
    throw new Error('Texte vocal vide pour Gemini Audio.');
  }

  const voiceName = mapSpeakerToGeminiVoice(speaker);
  const ttsContents = `Read the following English text aloud naturally, clearly, and calmly, word for word, without adding, skipping, or changing any words:\n\n${cleanText}`;
  // Deux formes de configuration vocale existent selon la génération du modèle TTS.
  const speechConfigs = [
    { voiceConfig: { prebuiltVoiceConfig: { voiceName } } },
    { voiceConfig: { voice: voiceName } },
  ];
  let response: Awaited<ReturnType<typeof generateWithGeminiModels>>['response'] | null = null;
  let ttsModel = GEMINI_TTS_MODELS[0];
  let ttsError: unknown = null;
  for (const speechConfig of speechConfigs) {
    try {
      const result = await generateWithGeminiModels(clients.ttsAi, 'tts', GEMINI_TTS_MODELS, {
        contents: ttsContents,
        config: {
          responseModalities: ['AUDIO'],
          speechConfig: speechConfig as never,
        },
      });
      response = result.response;
      ttsModel = result.model;
      break;
    } catch (err) {
      ttsError = err;
    }
  }
  if (!response) {
    throw ttsError instanceof Error ? ttsError : new Error('Gemini Audio indisponible.');
  }

  const parts = response.candidates?.[0]?.content?.parts ?? [];
  const audioPart = parts.find(
    (part) => part.inlineData?.data && part.inlineData.data.length > 0
  );
  const inlineData = audioPart?.inlineData;
  if (!inlineData?.data) {
    throw new Error('Aucun flux audio retourné par Gemini.');
  }

  const rawBuffer = Buffer.from(inlineData.data, 'base64');
  if (rawBuffer.length < 128) {
    throw new Error('Flux audio Gemini vide ou invalide.');
  }

  const wrapped = wrapPcmAsWavIfNeeded(rawBuffer, inlineData.mimeType || 'audio/L16;rate=24000');
  return {
    audioBase64: `data:${wrapped.mimeType};base64,${wrapped.buffer.toString('base64')}`,
    mimeType: wrapped.mimeType,
    voiceModel: `${ttsModel}:${voiceName}`,
  };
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
Expression: Break the ice.
Simple Meaning: To make people feel comfortable and start talking.
Imagine This: Imagine you meet someone for the first time. Both of you are quiet. Nobody knows what to say. Then, you say something funny or ask a simple question. Now, both of you feel more comfortable and start talking. This is called breaking the ice.
Real-Life Examples:
Example 1: He told a joke to break the ice. Simple explanation: He told a joke to make everyone feel relaxed.
Example 2: I asked her about her hobbies to break the ice. Simple explanation: I asked her about things she likes so we could start talking easily.
When to Use It: Use this expression when people feel shy, quiet, or uncomfortable, and you do something to help them start talking.

For a vocabulary word:
Vocabulary Word: Grateful.
Simple Meaning: Feeling thankful when someone helps you or gives you something good.
Imagine This: Imagine your friend brings you hot soup when you are sick. You smile and feel very happy because your friend cared about you. You feel grateful.
Real-Life Examples:
Example 1: I am very grateful for your help today. Simple explanation: Thank you very much for helping me today.
Example 2: She felt grateful when her neighbor found her lost dog. Simple explanation: She felt very thankful because her neighbor helped find her dog.
When to Use It: Use this word when you want to say you feel thankful for someone or something good in your life.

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
- Speak calmly and unhurriedly by keeping every sentence short (max 6 to 9 words per sentence) and breaking longer ideas into short 3 to 5 word thought groups separated by gentle commas (,) or short pauses (...).
- Put a brief pause after section openings (for example: "Simple Meaning...", "Imagine This...", "Example 1...", "When to Use It...") so the voice breathes calmly between sections and articulates every word clearly instead of rushing.
- End every sentence cleanly with a period, question mark, or exclamation mark.
- Use "Example 1:" and "Example 2:" (never bare numbered bullets like "1." or "2.").
- NEVER use markdown formatting (no **, no *, no #, no bullet points), NEVER write JSON, and NEVER write bracketed tags like [laugh], [chuckle], or [pause].`;

let cachedGroqModels: { models: string[]; expiresAt: number } | null = null;

async function getAvailableGroqChatModels(apiKey: string): Promise<string[]> {
  if (cachedGroqModels && Date.now() < cachedGroqModels.expiresAt) {
    return cachedGroqModels.models;
  }

  const preferredOrder = [
    'llama-3.1-8b-instant',
    'openai/gpt-oss-20b',
    'llama-3.3-70b-versatile',
    'meta-llama/llama-4-scout-17b-16e-instruct',
    'meta-llama/llama-4-maverick-17b-128e-instruct',
    'qwen/qwen3-32b',
    'openai/gpt-oss-120b',
  ];

  try {
    const res = await fetch(`${GROQ_API_BASE}/models`, {
      headers: { Authorization: `Bearer ${apiKey}` },
      signal: AbortSignal.timeout(10000),
    });
    if (res.ok) {
      const json = (await res.json()) as { data?: Array<{ id?: string }> };
      const allIds = (json.data || [])
        .map((m) => m.id || '')
        .filter(
          (id) =>
            id.length > 0 &&
            !id.includes('whisper') &&
            !id.includes('guard') &&
            !id.includes('tts') &&
            !id.includes('orpheus') &&
            !id.includes('safeguard')
        );

      if (allIds.length > 0) {
        const ordered = [
          ...preferredOrder.filter((id) => allIds.includes(id)),
          ...allIds.filter((id) => !preferredOrder.includes(id)),
        ];
        cachedGroqModels = {
          models: ordered,
          expiresAt: Date.now() + 5 * 60 * 1000,
        };
        return ordered;
      }
    }
  } catch {
    // Fall back to static list if /models fails
  }

  return ['llama-3.1-8b-instant', 'openai/gpt-oss-20b'];
}

async function generateOralCoachScriptWithGemini(expression: string): Promise<string> {
  const clients = getGeminiClients();
  if (!clients) {
    throw new Error('Clé Gemini indisponible pour la bascule de secours.');
  }
  const { response } = await generateWithGeminiModels(clients.ai, 'text', GEMINI_TEXT_MODELS, {
    contents: `Item to explain: ${expression}\nIf this spelling is ALREADY valid English, start directly with "Vocabulary Word: ..." or "Expression: ..." (do NOT say "I think you meant..."). Only if there is an actual misspelling, say one short sentence fixing it and immediately teach the corrected word or expression itself. Match "Use this word when..." or "Use this expression when..." in "When to Use It".`,
    config: {
      systemInstruction: ORAL_COACH_SYSTEM_PROMPT,
      temperature: 0.5,
      maxOutputTokens: 2048,
    },
  });

  const rawContent = response.text;
  if (!rawContent) {
    throw new Error('Réponse vide de Gemini.');
  }
  const script = normalizeCoachScript(rawContent);
  if (script.length < 30) {
    throw new Error('Script vocal Gemini trop court.');
  }
  return script;
}

async function generateCoachTextWithNvidiaNim(
  apiKey: string,
  systemPrompt: string,
  userPrompt: string,
  temperature: number,
  maxTokens: number,
  minLength: number
): Promise<string> {
  const errors: string[] = [];

  for (const model of NVIDIA_NIM_MODELS) {
    try {
      const response = await fetch(`${NVIDIA_API_BASE}/chat/completions`, {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${apiKey}`,
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          model,
          temperature,
          max_tokens: maxTokens,
          messages: [
            { role: 'system', content: systemPrompt },
            { role: 'user', content: userPrompt },
          ],
        }),
        signal: AbortSignal.timeout(25000),
      });

      if (!response.ok) {
        const errBody = await response.text().catch(() => '');
        if (response.status === 401 || response.status === 403) {
          throw new Error(
            'Votre clé NVIDIA NIM est invalide ou expirée. Vérifiez-la dans « Mes clés API ».'
          );
        }
        throw new Error(`NVIDIA NIM (${response.status}): ${errBody.slice(0, 160)}`);
      }

      const payload = (await response.json()) as {
        choices?: Array<{ message?: { content?: string | null } }>;
      };
      const rawContent = payload.choices?.[0]?.message?.content;
      if (!rawContent) {
        throw new Error('Réponse vide du modèle NVIDIA NIM.');
      }

      const script = normalizeCoachScript(rawContent);
      if (script.length >= minLength) {
        return script;
      }
      throw new Error('Réponse NVIDIA NIM trop courte.');
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      errors.push(`${model}: ${msg}`);
      if (msg.includes('clé NVIDIA NIM est invalide')) {
        break;
      }
    }
  }

  throw new Error(errors[0] || 'Impossible de générer la réponse avec NVIDIA NIM.');
}

async function generateOralCoachScript(
  groqApiKey: string | null,
  expression: string
): Promise<string> {
  const errors: string[] = [];
  const userPrompt = `Item to explain: ${expression}\nIf this spelling is ALREADY valid English, start directly with "Vocabulary Word: ..." or "Expression: ..." (do NOT say "I think you meant..."). Only if there is an actual misspelling, say one short sentence fixing it and immediately teach the corrected word or expression itself. Match "Use this word when..." or "Use this expression when..." in "When to Use It".`;

  if (groqApiKey && brainAllows('groq')) {
    const modelsToTry = await getAvailableGroqChatModels(groqApiKey);

    for (const model of modelsToTry.slice(0, 4)) {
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
          signal: AbortSignal.timeout(20000),
        });

        if (!response.ok) {
          const errBody = await response.text().catch(() => '');
          if (response.status === 401) {
            throw new Error(
              'Votre clé Groq est invalide ou expirée. Vérifiez-la dans « Mes clés API ».'
            );
          }
          if (response.status === 429) {
            throw new Error(`Groq (429): ${errBody.slice(0, 160)}`);
          }
          throw new Error(`Groq (${response.status}): ${errBody.slice(0, 160)}`);
        }

        const payload = (await response.json()) as {
          choices?: Array<{ message?: { content?: string | null } }>;
        };
        const rawContent = payload.choices?.[0]?.message?.content;
        if (!rawContent) {
          throw new Error('Réponse vide du modèle Groq.');
        }

        const script = normalizeCoachScript(rawContent);
        if (script.length >= 30) {
          return script;
        }
        throw new Error('Script vocal généré trop court.');
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        errors.push(`${model}: ${msg}`);
        if (msg.includes('clé Groq est invalide') || isRateLimitError(msg)) {
          break;
        }
      }
    }
  }

  if (brainAllows('gemini') && getGeminiClients()) {
    try {
      if (errors.length > 0) {
        console.warn(
          '[LLM] Groq indisponible/saturé, bascule vers Gemini flash-lite:',
          errors.join(' | ')
        );
      }
      return await generateOralCoachScriptWithGemini(expression);
    } catch (geminiErr) {
      const geminiMsg = geminiErr instanceof Error ? geminiErr.message : String(geminiErr);
      errors.push(`gemini: ${geminiMsg}`);
    }
  }

  const nvidiaApiKey = getNvidiaApiKey();
  if (nvidiaApiKey && brainAllows('nvidia')) {
    try {
      console.warn(
        '[LLM] Groq et Gemini indisponibles/saturés, bascule vers NVIDIA NIM:',
        errors.join(' | ')
      );
      return await generateCoachTextWithNvidiaNim(
        nvidiaApiKey,
        ORAL_COACH_SYSTEM_PROMPT,
        userPrompt,
        0.5,
        2048,
        30
      );
    } catch (nvidiaErr) {
      const nvidiaMsg = nvidiaErr instanceof Error ? nvidiaErr.message : String(nvidiaErr);
      errors.push(`nvidia-nim: ${nvidiaMsg}`);
    }
  }

  console.error('[LLM] Échec sur tous les fournisseurs:', errors.join(' | '));
  throw new Error(errors[0] || manualBrainHint() || 'Impossible de générer l’explication vocale.');
}

const SPEAKING_CORRECTION_SYSTEM_PROMPT = `You are a patient, attentive, and practical English speaking coach for a beginner learner.

The learner is practicing speaking English by using or explaining a target word or expression.
You will receive:
1. Target word or expression
2. Text transcript of what the learner actually said

YOUR JOB (BE SPECIFIC, NEVER VAGUE):
1. Repeat What They Said:
   - Start with: "You said: ..." and repeat their exact words clearly so the feedback feels personal and direct.
2. Check Meaning & Accuracy Directly Against Their Words:
   - Do NOT give vague praise like just "Good try" or "Nice job" and stop there.
   - Directly inspect the words they used. Did they explain the true meaning, or did they confuse it with a literal meaning or another word? Did they use the target word or expression in the right place?
   - Explain clearly in simple English what worked in their sentence AND what sounded incomplete, confusing, or unnatural, naming the exact words from their sentence and giving the simple reason why.
3. Fix Grammar, Prepositions, and Word Choice Clearly:
   - If they made any grammar, tense, preposition, article, or word-order mistake (even small ones), point out the exact mistake and explain the fix simply (for example: "You said 'grateful to your help', but we say 'grateful for your help' because we use 'for' before the help someone gives us.").
   - Even if their meaning was right, show them how to make their exact idea sound smoother and more natural like a native speaker.
4. Give Clear Improved Sentences:
   - Give ONE clean, natural version of their own idea starting with: "A better way to say this is: ..."
   - Give ONE second everyday example using the target word or expression starting with: "Another easy example is: ..."
5. Practical Takeaway:
   - End with ONE short, memorable rule or reminder so they know how to use this word or expression confidently next time.

IMPORTANT RULES:
- Base your feedback ONLY on the words in the transcript. NEVER invent words they did not say.
- If a word in the transcript is clearly a slight sound-alike or speech-recognition slip for the target word (for example "brake" for "break", or "great full" for "grateful"), kindly acknowledge what they likely meant and give feedback on their intended sentence while gently noting the clear pronunciation if needed.
- Never be vague. Always connect your explanation directly to what the learner actually said.
- Keep every explanation in very easy, everyday English without academic grammar terms.

SPOKEN VOICE FORMATTING RULES (CRITICAL FOR AUDIO):
- Write ONLY smooth, natural spoken sentences and short paragraphs. NEVER use dashes (-), bullet points, or numbered lists.
- Keep sentences short and easy to listen to (about 6 to 11 words per sentence), using commas (,) or short pauses (...) so the voice speaks calmly and clearly.
- End every sentence cleanly with a period, question mark, or exclamation mark.
- NEVER use markdown formatting (no **, no *, no #, no bullet points), NEVER write JSON, and NEVER write bracketed tags like [laugh] or [pause].`;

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

  const form = new FormData();
  const blob = new Blob([new Uint8Array(audioBuffer)], { type: safeType });
  form.append('file', blob, fileName);
  form.append('model', 'whisper-large-v3');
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
    signal: AbortSignal.timeout(30000),
  });

  if (!response.ok) {
    const errBody = await response.text().catch(() => '');
    if (response.status === 401) {
      throw new Error(
        'Votre clé Groq est invalide ou expirée. Vérifiez-la dans « Mes clés API ».'
      );
    }
    throw new Error(`Groq Whisper (${response.status}): ${errBody.slice(0, 160)}`);
  }

  const payload = (await response.json()) as {
    text?: string;
    duration?: number;
    segments?: WhisperSegment[];
  };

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
    throw new Error('Clé Gemini indisponible pour la transcription de secours.');
  }

  const safeType = detectAudioMimeType(audioBuffer, mimeType);
  const cleanTarget = targetExpression.replace(/[\r\n]+/g, ' ').trim().slice(0, 100);
  const prompt = cleanTarget
    ? `Transcribe the spoken English in this audio verbatim. Context: English conversation practice session about "${cleanTarget}". Output ONLY the exact spoken words in English. If there is no intelligible English speech (only silence or background noise), output NO_SPEECH.`
    : 'Transcribe the spoken English in this audio verbatim. Output ONLY the exact spoken words in English. If there is no intelligible English speech (only silence or background noise), output NO_SPEECH.';

  const { response } = await generateWithGeminiModels(clients.ai, 'text', GEMINI_TEXT_MODELS, {
    contents: [
      {
        inlineData: {
          mimeType: safeType,
          data: audioBuffer.toString('base64'),
        },
      },
      prompt,
    ],
    config: {
      temperature: 0,
      maxOutputTokens: 300,
    },
  });

  const rawText = sanitizeText(response.text || '', 600);
  if (!rawText || /^NO_SPEECH$/i.test(rawText.trim())) {
    return '';
  }
  const stripped = rawText.replace(/^["']|["']$/g, '').trim();
  if (isFilteredSilenceTranscript(stripped)) {
    return '';
  }
  return stripped;
}

class SttServiceError extends Error {
  readonly rateLimited: boolean;

  constructor(message: string, rateLimited: boolean) {
    super(message);
    this.name = 'SttServiceError';
    this.rateLimited = rateLimited;
  }
}

async function transcribeLearnerSpeech(
  groqApiKey: string | null,
  audioBuffer: Buffer,
  mimeType: string,
  targetExpression: string
): Promise<string> {
  // Groq Whisper et Gemini savent transcrire ; NVIDIA NIM ne transcrit pas.
  // Si l'utilisateur a choisi Gemini comme cerveau, on essaie Gemini d'abord.
  const order: Array<'groq' | 'gemini'> =
    getPreferredBrain() === 'gemini' ? ['gemini', 'groq'] : ['groq', 'gemini'];
  let lastError: Error | null = null;
  let rateLimited = false;

  for (const engine of order) {
    try {
      if (engine === 'groq') {
        if (!groqApiKey) continue;
        return await transcribeSpeechWithGroq(groqApiKey, audioBuffer, mimeType, targetExpression);
      }
      if (!getGeminiClients()) continue;
      return await transcribeSpeechWithGemini(audioBuffer, mimeType, targetExpression);
    } catch (err) {
      lastError = err instanceof Error ? err : new Error(String(err));
      rateLimited = rateLimited || isRateLimitError(err);
      console.warn(`[STT] ${engine} indisponible:`, lastError.message);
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
  spokenText: string
): Promise<string> {
  const clients = getGeminiClients();
  if (!clients) {
    throw new Error('Clé Gemini indisponible pour la correction de secours.');
  }

  const { response } = await generateWithGeminiModels(clients.ai, 'text', GEMINI_TEXT_MODELS, {
    contents: `Target word or expression: ${expression}\nWhat the learner said: "${spokenText}"\nAnalyze the learner's exact words thoroughly. Do NOT be vague: quote what they said, clearly explain whether their meaning and grammar work or need fixing (and why), give a natural improved version of their exact idea, plus one more everyday example and a clear takeaway.`,
    config: {
      systemInstruction: SPEAKING_CORRECTION_SYSTEM_PROMPT,
      temperature: 0.4,
      maxOutputTokens: 1536,
    },
  });

  const rawContent = response.text;
  if (!rawContent) {
    throw new Error('Réponse vide de Gemini.');
  }
  const script = normalizeCoachScript(rawContent);
  if (script.length < 20) {
    throw new Error('Correction vocale Gemini trop courte.');
  }
  return script;
}

async function generateSpeakingCorrectionScript(
  groqApiKey: string | null,
  expression: string,
  spokenText: string
): Promise<string> {
  const errors: string[] = [];
  const userPrompt = `Target word or expression: ${expression}\nWhat the learner said: "${spokenText}"\nAnalyze the learner's exact words thoroughly. Do NOT be vague: quote what they said, clearly explain whether their meaning and grammar work or need fixing (and why), give a natural improved version of their exact idea, plus one more everyday example and a clear takeaway.`;

  if (groqApiKey && brainAllows('groq')) {
    const modelsToTry = await getAvailableGroqChatModels(groqApiKey);

    for (const model of modelsToTry.slice(0, 4)) {
      try {
        const requestBody: Record<string, unknown> = {
          model,
          temperature: 0.4,
          max_completion_tokens: 1536,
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
          signal: AbortSignal.timeout(20000),
        });

        if (!response.ok) {
          const errBody = await response.text().catch(() => '');
          if (response.status === 401) {
            throw new Error(
              'Votre clé Groq est invalide ou expirée. Vérifiez-la dans « Mes clés API ».'
            );
          }
          throw new Error(`Groq (${response.status}): ${errBody.slice(0, 160)}`);
        }

        const payload = (await response.json()) as {
          choices?: Array<{ message?: { content?: string | null } }>;
        };
        const rawContent = payload.choices?.[0]?.message?.content;
        if (!rawContent) {
          throw new Error('Réponse vide du modèle Groq.');
        }

        const script = normalizeCoachScript(rawContent);
        if (script.length >= 20) {
          return script;
        }
        throw new Error('Correction vocale générée trop courte.');
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        errors.push(`${model}: ${msg}`);
        if (msg.includes('clé Groq est invalide') || isRateLimitError(msg)) {
          break;
        }
      }
    }
  }

  if (brainAllows('gemini') && getGeminiClients()) {
    try {
      if (errors.length > 0) {
        console.warn(
          '[LLM] Correction Groq indisponible/saturée, bascule vers Gemini flash-lite:',
          errors.join(' | ')
        );
      }
      return await generateSpeakingCorrectionScriptWithGemini(expression, spokenText);
    } catch (geminiErr) {
      const geminiMsg = geminiErr instanceof Error ? geminiErr.message : String(geminiErr);
      errors.push(`gemini: ${geminiMsg}`);
    }
  }

  const nvidiaApiKey = getNvidiaApiKey();
  if (nvidiaApiKey && brainAllows('nvidia')) {
    try {
      console.warn(
        '[LLM] Correction Groq et Gemini indisponibles/saturés, bascule vers NVIDIA NIM:',
        errors.join(' | ')
      );
      return await generateCoachTextWithNvidiaNim(
        nvidiaApiKey,
        SPEAKING_CORRECTION_SYSTEM_PROMPT,
        userPrompt,
        0.4,
        1536,
        20
      );
    } catch (nvidiaErr) {
      const nvidiaMsg = nvidiaErr instanceof Error ? nvidiaErr.message : String(nvidiaErr);
      errors.push(`nvidia-nim: ${nvidiaMsg}`);
    }
  }

  console.error('[LLM] Échec sur correction orale:', errors.join(' | '));
  throw new Error(errors[0] || manualBrainHint() || 'Impossible de générer la correction du coach.');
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
    audioUpload.single('audio')(req, res, (err: unknown) => {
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

  app.post(
    '/api/practice-speaking',
    parseAudioUpload,
    withUserKeys,
    async (req: Request, res: Response) => {
      const groqApiKey = getGroqApiKey();
      const geminiApiKey = getGeminiApiKey();
      const nvidiaApiKey = getNvidiaApiKey();
      if (!groqApiKey && !geminiApiKey && !nvidiaApiKey) {
        res.status(503).json({
          error:
            "Aucune clé API personnelle trouvée. Ouvrez « Mes clés API » et ajoutez au moins votre clé Gemini ou Groq.",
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

      const speaker = resolveDeepgramSpeaker(req.body?.speaker);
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

      if (!audioBuffer && typedAttempt.length < 2) {
        res.status(400).json({
          error: 'Enregistrez votre voix en anglais pour recevoir une correction.',
        });
        return;
      }

      try {
        let transcript = typedAttempt;
        if (audioBuffer) {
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
          transcript = await transcribeLearnerSpeech(
            groqApiKey,
            audioBuffer,
            audioMime,
            expression
          );
          if (transcript.length < 2) {
            res.status(400).json({
              error: 'Aucune parole détectée. Parlez clairement en anglais près du micro puis réessayez.',
            });
            return;
          }
        }

        const script = await generateSpeakingCorrectionScript(groqApiKey, expression, transcript);
        res.setHeader('Cache-Control', 'no-store');
        res.json({
          transcript,
          script,
          speaker,
        });
      } catch (err) {
        const message =
          err instanceof Error && err.message
            ? err.message
            : 'Erreur lors de la correction de votre réponse.';
        console.error('[practice-speaking]', message);
        if (err instanceof SttServiceError) {
          res.status(err.rateLimited ? 429 : 502).json({
            error: message,
            sttFallbackSuggested: true,
          });
          return;
        }
        res.status(isRateLimitError(err) ? 429 : 502).json({ error: message });
      }
    }
  );

  app.post('/api/coach-audio', withUserKeys, async (req: Request, res: Response) => {
    const groqApiKey = getGroqApiKey();
    const geminiApiKey = getGeminiApiKey();
    const nvidiaApiKey = getNvidiaApiKey();
    if (!groqApiKey && !geminiApiKey && !nvidiaApiKey) {
      res.status(503).json({
        error:
          "Aucune clé API personnelle trouvée. Ouvrez « Mes clés API » et ajoutez au moins votre clé Gemini ou Groq.",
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

    const speaker = resolveDeepgramSpeaker(req.body?.speaker);
    const scriptOnly = req.body?.scriptOnly === true;

    const exprKey = expression.toLowerCase();
    const scriptKey = `${getPreferredBrain()}::${exprKey}`;

    if (scriptOnly) {
      try {
        let script = coachScriptCache.get(scriptKey);
        let cachedScript = true;
        if (!script) {
          cachedScript = false;
          script = await generateOralCoachScript(groqApiKey, expression);
          storeInBoundedMap(coachScriptCache, MAX_COACH_CACHE, scriptKey, script);
        }
        res.setHeader('Cache-Control', 'no-store');
        res.json({
          script,
          speaker,
          cached: cachedScript,
        });
        return;
      } catch (err) {
        const message =
          err instanceof Error
            ? err.message
            : 'Erreur lors de la préparation de la voix du coach.';
        res.status(isRateLimitError(err) ? 429 : 502).json({ error: message });
        return;
      }
    }

    const cacheKey = `${speaker}::${getPreferredVoice()}::${scriptKey}`;
    const cached = coachAudioCache.get(cacheKey);
    if (cached) {
      res.setHeader('Cache-Control', 'no-store');
      res.json({ ...cached, cached: true });
      return;
    }

    try {
      let script = coachScriptCache.get(scriptKey);
      if (!script) {
        script = await generateOralCoachScript(groqApiKey, expression);
        storeInBoundedMap(coachScriptCache, MAX_COACH_CACHE, scriptKey, script);
      }
      const sentenceTexts = splitScriptIntoSentenceTexts(script);
      if (sentenceTexts.length === 0) {
        throw new Error('Aucune phrase exploitable générée pour le coach.');
      }

      let lastVoiceErr: unknown = null;
      for (const engine of getVoiceOrder()) {
        try {
          let result: CachedCoachPayload;
          if (engine === 'deepgram-aura-2') {
            const dg = await synthesizeWithDeepgramAura2({
              text: script,
              speaker,
              timeoutMs: 25000,
            });
            result = {
              engine,
              speaker,
              voiceModel: dg.model,
              fullAudioBase64: dg.audioBase64,
              fullMimeType: dg.mimeType,
              sentences: sentenceTexts.map((text) => ({ text })),
            };
          } else if (engine === 'gemini-audio') {
            const geminiAudio = await synthesizeWithGeminiAudio(script, speaker);
            result = {
              engine,
              speaker,
              voiceModel: geminiAudio.voiceModel,
              fullAudioBase64: geminiAudio.audioBase64,
              fullMimeType: geminiAudio.mimeType,
              sentences: sentenceTexts.map((text) => ({ text })),
            };
          } else {
            const edgeVoice = mapSpeakerToEdgeFallbackVoice(speaker);
            const edgeSentences = await synthesizeEdgeCoachLesson(script, edgeVoice, '+0%');
            if (edgeSentences.length === 0) {
              throw new Error('Aucun flux audio retourné par le moteur vocal Edge.');
            }
            result = {
              engine,
              speaker,
              voiceModel: edgeVoice,
              sentences: edgeSentences,
            };
          }
          storeInCoachCache(cacheKey, result);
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
    if (!cleaned) {
      res.status(400).json({ error: 'Le texte à prononcer est vide.' });
      return;
    }

    const speaker = resolveDeepgramSpeaker(req.body?.speaker);
    const ttsCacheKey = `${getPreferredVoice()}::${speaker}::${cleaned}`;

    const cachedTts = ttsAudioCache.get(ttsCacheKey);
    if (cachedTts) {
      res.setHeader('Cache-Control', 'no-store');
      res.json({ ...cachedTts, cached: true });
      return;
    }

    try {
      let pending = inFlightTtsRequests.get(ttsCacheKey);
      if (!pending) {
        pending = (async (): Promise<CachedTtsPayload> => {
          let lastVoiceErr: unknown = null;
          for (const engine of getVoiceOrder()) {
            try {
              if (engine === 'deepgram-aura-2') {
                const dg = await synthesizeWithDeepgramAura2({
                  text: cleaned,
                  speaker,
                  timeoutMs: 20000,
                });
                return {
                  audioBase64: dg.audioBase64,
                  mimeType: dg.mimeType,
                  speaker,
                  voiceModel: dg.model,
                  engine,
                };
              }
              if (engine === 'gemini-audio') {
                const geminiAudio = await synthesizeWithGeminiAudio(cleaned, speaker);
                return {
                  audioBase64: geminiAudio.audioBase64,
                  mimeType: geminiAudio.mimeType,
                  speaker,
                  voiceModel: geminiAudio.voiceModel,
                  engine,
                };
              }
              const edgeVoice = mapSpeakerToEdgeFallbackVoice(speaker);
              const { audioBase64, mimeType } = await synthesizeEdgeSpeech(cleaned, edgeVoice, '+0%');
              return {
                audioBase64,
                mimeType,
                speaker,
                voiceModel: edgeVoice,
                engine,
              };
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
          inFlightTtsRequests.delete(ttsCacheKey);
        });
        inFlightTtsRequests.set(ttsCacheKey, pending);
      }

      const payload = await pending;
      storeInBoundedMap(ttsAudioCache, MAX_TTS_CACHE, ttsCacheKey, payload);
      res.setHeader('Cache-Control', 'no-store');
      res.json(payload);
    } catch (err) {
      const message =
        err instanceof Error
          ? err.message
          : 'La synthèse vocale est temporairement indisponible.';
      res.status(502).json({ error: message });
    }
  });

  const TEST_KEY_SERVICES: readonly ApiKeyService[] = ['gemini', 'groq', 'deepgram', 'nvidia'];

  // Vérifie qu'une clé personnelle fonctionne (appel minimal côté serveur, pas de souci CORS).
  // La clé n'est ni journalisée ni conservée.
  app.post('/api/test-key', async (req: Request, res: Response) => {
    const service = req.body?.service as ApiKeyService;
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
      } else if (service === 'deepgram') {
        response = await fetch('https://api.deepgram.com/v1/auth/token', {
          headers: { Authorization: `Token ${key}` },
          signal: AbortSignal.timeout(12000),
        });
      } else {
        response = await fetch(`${NVIDIA_API_BASE}/chat/completions`, {
          method: 'POST',
          headers: { Authorization: `Bearer ${key}`, 'Content-Type': 'application/json' },
          body: JSON.stringify({
            model: 'meta/llama-3.1-8b-instruct',
            messages: [{ role: 'user', content: 'Hi' }],
            max_tokens: 1,
          }),
          signal: AbortSignal.timeout(20000),
        });
      }

      if (response.ok) {
        res.json({ ok: true, message: 'Clé valide.' });
      } else if (response.status === 401) {
        res.json({ ok: false, message: 'Clé refusée (invalide ou expirée).' });
      } else if (response.status === 403 && service === 'deepgram') {
        res.json({ ok: true, message: 'Clé reconnue (droits limités).' });
      } else if (response.status === 429) {
        res.json({ ok: true, message: 'Clé valide, mais sa limite gratuite est atteinte pour le moment.' });
      } else {
        res.json({ ok: false, message: `Réponse inattendue du service (${response.status}).` });
      }
    } catch {
      res.status(502).json({ ok: false, message: 'Impossible de joindre le service pour le moment.' });
    }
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
