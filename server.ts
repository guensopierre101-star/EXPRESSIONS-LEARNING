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
import {
  resolveDeepgramSpeaker,
  stripBracketedTags,
  synthesizeWithDeepgramAura2,
} from './deepgramTts.ts';
import type { DeepgramCoachSpeaker } from './deepgramTts.ts';
import { synthesizeWithKokoroTts } from './kokoroTts.ts';
import {
  ALLOW_SERVER_KEYS,
  brainAllows,
  getPreferredBrain,
  getPreferredVoice,
  getPreferredEdgeVoice,
  getRequestKey,
  sanitizeUserKey,
  withUserKeys,
} from './userKeys.ts';
import type { ApiKeyService } from './userKeys.ts';
import { findStressMarks } from './stress.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const GROQ_API_BASE = 'https://api.groq.com/openai/v1';
const NVIDIA_API_BASE = 'https://integrate.api.nvidia.com/v1';
const NVIDIA_NIM_MODELS = ['deepseek-ai/deepseek-v3.2', 'meta/llama-3.1-8b-instruct'] as const;
const GEMINI_LITE_MODEL = 'gemini-3.5-flash-lite';

type CoachVoiceEngine = 'kokoro' | 'edge-neural' | 'deepgram-aura-2';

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

type GeminiClients = { ai: GoogleGenAI };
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
  if (geminiClientsByKey.size >= MAX_GEMINI_CLIENTS) {
    const oldest = geminiClientsByKey.keys().next().value;
    if (oldest !== undefined) geminiClientsByKey.delete(oldest);
  }
  const clients = { ai };
  geminiClientsByKey.set(apiKey, clients);
  return clients;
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
  return pref === 'auto'
    ? ['edge-neural', 'deepgram-aura-2', 'kokoro']
    : [pref];
}

function isRateLimitError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err);
  return /(?:429|rate[_ ]?limit|resource_exhausted|quota|too many requests)/i.test(msg);
}

function sanitizeText(input: unknown, maxLen: number): string {
  if (typeof input !== 'string') return '';
  return input.replace(/[\u0000-\u001F\u007F]/g, ' ').trim().slice(0, maxLen);
}

/** Mots avant lesquels on peut respirer dans une phrase longue. */
const PAUSE_WORDS = new Set(['and', 'or', 'but', 'because', 'so', 'when', 'while', 'who', 'which', 'without', 'before', 'after', 'if', 'until', 'to']);
/** « want to », « forced to »… : on ne coupe pas entre ces mots et « to ». */
const NO_PAUSE_BEFORE_TO = new Set(['want', 'wants', 'wanted', 'need', 'needs', 'needed', 'going', 'have', 'has', 'had', 'like', 'likes', 'try', 'tries', 'tried', 'trying', 'used', 'able', 'forced', 'how', 'what', 'forward', 'about', 'ready', 'easy', 'difficult', 'happy', 'it', 'them', 'him', 'her', 'me', 'you', 'us', 'talk', 'talking', 'listen', 'go', 'goes', 'went', 'get', 'got', 'give', 'gave', 'begin', 'start', 'started', 'decide', 'decided', 'learn', 'allowed', 'supposed']);
const NOT_A_VERB_AFTER_TO = new Set(['the', 'a', 'an', 'my', 'your', 'his', 'her', 'their', 'our', 'this', 'that', 'these', 'those', 'me', 'you', 'him', 'them', 'us', 'someone', 'work']);

/** Deuxième choix, si aucun mot de PAUSE_WORDS ne convient. */
const WEAK_PAUSE_WORDS = new Set(['that', 'where', 'for', 'with', 'from', 'by', 'about', 'into', 'like', 'than', 'in', 'on', 'at', 'during', 'through', 'as']);
/** Dernier choix : respirer avant un groupe nominal. */
const DETERMINERS = new Set(['the', 'a', 'an', 'my', 'your', 'his', 'her', 'their', 'our', 'this', 'these', 'those', 'some', 'every']);
const MAX_WORDS_WITHOUT_PAUSE = 8;

function canPauseBefore(words: string[], at: number, set: Set<string>): boolean {
  const word = words[at].toLowerCase();
  const previous = words[at - 1].toLowerCase();
  if (!set.has(word) || DETERMINERS.has(previous) || previous === 'of' || previous === 'all' || /^(is|are|am|was|were|be)$/.test(previous)) return false;
  if (word !== 'to') return true;
  const next = (words[at + 1] || '').toLowerCase();
  return !NO_PAUSE_BEFORE_TO.has(previous) && !NOT_A_VERB_AFTER_TO.has(next);
}

/** Coupe au meilleur endroit le plus proche du milieu, puis recommence sur chaque moitié. */
function splitLongGroup(words: string[]): string[] {
  if (words.length <= MAX_WORDS_WITHOUT_PAUSE) return words;
  for (const set of [PAUSE_WORDS, WEAK_PAUSE_WORDS, DETERMINERS]) {
    let best = -1;
    for (let at = 3; at <= words.length - 3; at++) {
      if (canPauseBefore(words, at, set) && (best < 0 || Math.abs(at - words.length / 2) < Math.abs(best - words.length / 2))) {
        best = at;
      }
    }
    if (best > 0) {
      const left = splitLongGroup(words.slice(0, best));
      left[left.length - 1] += ',';
      return [...left, ...splitLongGroup(words.slice(best))];
    }
  }
  return words;
}

/**
 * Ajoute des virgules dans les passages de plus de 8 mots sans ponctuation,
 * pour que la voix respire. Aucun mot n'est modifié.
 */
function addBreathingPauses(script: string): string {
  return script
    .split(/(\.{3}|[,;:.!?—])/)
    .map((part, i) => {
      if (i % 2 === 1) return part;
      const words = part.split(' ').filter(Boolean);
      if (words.length <= MAX_WORDS_WITHOUT_PAUSE) return part;
      return (part.startsWith(' ') ? ' ' : '') + splitLongGroup(words).join(' ') + (part.endsWith(' ') ? ' ' : '');
    })
    .join('');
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
    .replace(/(?<!\.)([.!?]["”'’]?)\s*\.(?!\.)/g, '$1')
    .replace(/^["']|["']$/g, '')
    .trim();

  return sanitizeText(addBreathingPauses(cleaned), 3000);
}

function splitScriptIntoSentenceTexts(script: string): string[] {
  const cleaned = stripBracketedTags(script);
  if (!cleaned) return [];
  return cleaned
    .split(/(?<!\b\d)(?<=[.!?])(?<!\.\.\.)\s+/)
    .map((s) => s.trim())
    .filter((s) => s.length > 1);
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
- Give every detail the learner needs, always with easy words.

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

6B. VERY SIMPLE ENGLISH EXPLANATION RULE (HIGHEST PRIORITY)
Explain every English expression as if you were teaching a 4-year-old child.
Always use very simple, basic, everyday English words that a young child can understand.
Follow the same teaching structure: Expression (or Vocabulary Word), Simple Meaning, Imagine This (a short, easy story), Example 1, Simple explanation, Example 2, Simple explanation, When to Use It.
1) Never use difficult, advanced, academic, or complicated words. Never use: lift, object, surface, remove, situation, purpose, require, obtain, locate, appear, attempt, indicate.
2) Use short and natural sentences.
3) Explain difficult ideas with easy words and familiar situations.
4) Make every explanation so simple that a 4-year-old child can understand it.
5) Do not remove details to make explanations shorter. Explain everything with easier words.
6) Use everyday situations: family, toys, food, school, friends, and common things.
7) Keep the same friendly, patient, teacher-like style.
8) Make the English sound natural when spoken aloud.
9) Avoid unnecessary commas and unnatural pauses.
10) Never assume the learner knows a difficult word. Explain it with simpler words.
The target word or expression itself stays as it is.

6C. NO EXPLAINING WITH OTHER EXPRESSIONS RULE (HIGHEST PRIORITY)
Never explain an English word or expression with another difficult English expression.
- Do not explain "Lift it" with "Raise it up."
- Do not explain "Bend down" with "Lower your body."
- Do not explain "Pick it up" with "Lift it."
Instead:
1) Use very simple A1 words.
2) Explain the action with easy words that say what happens. (For "pick it up": "I mean, you put your hand on it. Then you take it from the floor. Now it is in your hand.")
3) Use "I mean..." to make a difficult idea easier.
4) Use familiar things and real-life situations.
5) Never replace one difficult expression with another difficult expression.
The learner must understand without having to learn another expression first.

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
- Speak calmly and unhurriedly by keeping every sentence short (max 6 to 9 words per sentence).
- Use only normal English punctuation. Never add a comma just to create a pause, and never put a comma between a verb and its object (wrong: "you meet, a new student"). The app adds breathing pauses itself.
- Put a brief pause after section openings (for example: "Simple Meaning...", "Imagine This...", "Example 1...", "When to Use It...") so the voice breathes calmly between sections and articulates every word clearly instead of rushing.
- End every sentence cleanly with a period, question mark, or exclamation mark.
- Use "Example 1:" and "Example 2:" (never bare numbered bullets like "1." or "2.").
- NEVER use markdown formatting (no **, no *, no #, no bullet points), NEVER write JSON, and NEVER write bracketed tags like [laugh], [chuckle], or [pause].

`;

const GROQ_FAST_CHAT_MODELS = [
  'llama-3.1-8b-instant',
  'openai/gpt-oss-20b',
  'llama-3.3-70b-versatile',
  'meta-llama/llama-4-scout-17b-16e-instruct',
] as const;

async function generateOralCoachScriptWithGemini(expression: string): Promise<string> {
  const clients = getGeminiClients();
  if (!clients) {
    throw new Error('Clé Gemini indisponible pour la bascule de secours.');
  }
  const response = await clients.ai.models.generateContent({
    model: GEMINI_LITE_MODEL,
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

  if (brainAllows('gemini') && getGeminiClients()) {
    try {
      return await generateOralCoachScriptWithGemini(expression);
    } catch (geminiErr) {
      const geminiMsg = geminiErr instanceof Error ? geminiErr.message : String(geminiErr);
      errors.push(`${GEMINI_LITE_MODEL}: ${geminiMsg}`);
    }
  }

  if (groqApiKey && brainAllows('groq')) {
    if (errors.length > 0) {
      console.warn(
        '[LLM] Gemini indisponible/saturé, bascule vers Groq:',
        errors.join(' | ')
      );
    }
    const modelsToTry = GROQ_FAST_CHAT_MODELS;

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

  const nvidiaApiKey = getNvidiaApiKey();
  if (nvidiaApiKey && brainAllows('nvidia')) {
    try {
      console.warn(
        '[LLM] Gemini et Groq indisponibles/saturés, bascule vers NVIDIA NIM:',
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
- Never repeat the learner's full text.
- End every sentence cleanly with a period, question mark, or exclamation mark.
- Never use markdown (**, *, #), dashes (-), bullets, numbered lists, JSON, or bracketed tags.

`;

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

  const whisperModels = ['whisper-large-v3-turbo', 'whisper-large-v3'] as const;
  let payload: {
    text?: string;
    duration?: number;
    segments?: WhisperSegment[];
  } | null = null;
  let lastErr: Error | null = null;

  for (const whisperModel of whisperModels) {
    try {
      const form = new FormData();
      const blob = new Blob([new Uint8Array(audioBuffer)], { type: safeType });
      form.append('file', blob, fileName);
      form.append('model', whisperModel);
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
        signal: AbortSignal.timeout(20000),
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

      payload = (await response.json()) as {
        text?: string;
        duration?: number;
        segments?: WhisperSegment[];
      };
      break;
    } catch (err) {
      lastErr = err instanceof Error ? err : new Error(String(err));
      if (lastErr.message.includes('clé Groq est invalide')) {
        throw lastErr;
      }
    }
  }

  if (!payload) {
    throw lastErr || new Error('Échec de transcription Groq Whisper.');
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
    throw new Error('Clé Gemini indisponible pour la transcription de secours.');
  }

  const safeType = detectAudioMimeType(audioBuffer, mimeType);
  const cleanTarget = targetExpression.replace(/[\r\n]+/g, ' ').trim().slice(0, 100);
  const prompt = cleanTarget
    ? `Transcribe the spoken English in this audio verbatim. Context: English conversation practice session about "${cleanTarget}". Output ONLY the exact spoken words in English. If there is no intelligible English speech (only silence or background noise), output NO_SPEECH.`
    : 'Transcribe the spoken English in this audio verbatim. Output ONLY the exact spoken words in English. If there is no intelligible English speech (only silence or background noise), output NO_SPEECH.';

  const response = await clients.ai.models.generateContent({
    model: GEMINI_LITE_MODEL,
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
  // Groq Whisper est ultra-rapide pour l'analyse vocale ; Gemini sert de secours (sauf choix manuel Gemini).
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

  const response = await clients.ai.models.generateContent({
    model: GEMINI_LITE_MODEL,
    contents: `Target: ${expression}\nLearner said: "${spokenText}"\nGive a short 4-sentence correction (about 45 words total). Sentence 1 must be under 12 words and must not repeat their full sentence.`,
    config: {
      systemInstruction: SPEAKING_CORRECTION_SYSTEM_PROMPT,
      temperature: 0.3,
      maxOutputTokens: 250,
    },
  });

  const rawContent = response.text;
  if (!rawContent) {
    throw new Error('Réponse vide de Gemini.');
  }
  const script = normalizeCoachScript(rawContent);
  if (script.length < 15) {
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
  const userPrompt = `Target: ${expression}\nLearner said: "${spokenText}"\nGive a short 4-sentence correction (about 45 words total). Sentence 1 must be under 12 words and must not repeat their full sentence.`;

  const runGroqCorrection = async (): Promise<string | null> => {
    if (!groqApiKey || !brainAllows('groq')) return null;

    for (const model of GROQ_FAST_CHAT_MODELS) {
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
        if (script.length >= 15) {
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
    return null;
  };

  const runGeminiCorrection = async (): Promise<string | null> => {
    if (!brainAllows('gemini') || !getGeminiClients()) return null;
    try {
      return await generateSpeakingCorrectionScriptWithGemini(expression, spokenText);
    } catch (geminiErr) {
      const geminiMsg = geminiErr instanceof Error ? geminiErr.message : String(geminiErr);
      errors.push(`${GEMINI_LITE_MODEL}: ${geminiMsg}`);
      return null;
    }
  };

  // Pour la correction orale rapide : Groq llama-3.1-8b-instant d'abord par défaut, Gemini en secours.
  const firstStep = getPreferredBrain() === 'gemini' ? runGeminiCorrection : runGroqCorrection;
  const secondStep = getPreferredBrain() === 'gemini' ? runGroqCorrection : runGeminiCorrection;

  const firstResult = await firstStep();
  if (firstResult) return firstResult;

  if (errors.length > 0 && getPreferredBrain() === 'auto') {
    console.warn('[LLM] Correction rapide indisponible, bascule vers le moteur de secours:', errors.join(' | '));
  }

  const secondResult = await secondStep();
  if (secondResult) return secondResult;

  const nvidiaApiKey = getNvidiaApiKey();
  if (nvidiaApiKey && brainAllows('nvidia')) {
    try {
      console.warn(
        '[LLM] Correction Groq et Gemini indisponibles/saturées, bascule vers NVIDIA NIM:',
        errors.join(' | ')
      );
      return await generateCoachTextWithNvidiaNim(
        nvidiaApiKey,
        SPEAKING_CORRECTION_SYSTEM_PROMPT,
        userPrompt,
        0.3,
        250,
        15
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
        let transcriptionMs = 0;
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
          const sttStartMs = Date.now();
          console.time('[TIMING] (a) groq_transcription');
          try {
            transcript = await transcribeLearnerSpeech(
              groqApiKey,
              audioBuffer,
              audioMime,
              expression
            );
          } finally {
            console.timeEnd('[TIMING] (a) groq_transcription');
            transcriptionMs = Date.now() - sttStartMs;
            console.log(`[TIMING] (a) groq_transcription: ${transcriptionMs}ms`);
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

        res.setHeader('Cache-Control', 'no-store');
        res.json({
          transcript,
          script,
          speaker,
          timings: {
            transcriptionMs,
            correctionMs,
          },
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

    const cacheKey = `${speaker}::${getPreferredVoice()}::${getPreferredEdgeVoice()}::${scriptKey}`;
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
          if (engine === 'kokoro') {
            const kokoro = await synthesizeWithKokoroTts({
              text: script,
              speaker,
              speed: 0.92,
              timeoutMs: 60000,
            });
            result = {
              engine,
              speaker,
              voiceModel: `kokoro:${kokoro.voice}`,
              fullAudioBase64: kokoro.audioBase64,
              fullMimeType: kokoro.mimeType,
              sentences: sentenceTexts.map((text) => ({ text })),
            };
          } else if (engine === 'edge-neural') {
            const edgeVoice = getPreferredEdgeVoice();
            const edgeSentences = await synthesizeEdgeCoachLesson(script, edgeVoice, '-15%');
            if (edgeSentences.length === 0) {
              throw new Error('Aucun flux audio retourné par le moteur vocal Edge.');
            }
            result = {
              engine,
              speaker,
              voiceModel: edgeVoice,
              sentences: edgeSentences,
            };
          } else {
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

  app.post('/api/stress', (req: Request, res: Response) => {
    res.json({ marks: findStressMarks(req.body?.words) });
  });

  app.post('/api/tts', withUserKeys, async (req: Request, res: Response) => {
    const rawText = sanitizeText(req.body?.text, 1000);
    const cleaned = stripBracketedTags(rawText);
    if (!cleaned) {
      res.status(400).json({ error: 'Le texte à prononcer est vide.' });
      return;
    }

    const speaker = resolveDeepgramSpeaker(req.body?.speaker);
    const rawSpeed = req.body?.speed;
    const speed =
      typeof rawSpeed === 'number' && Number.isFinite(rawSpeed)
        ? Math.max(0.5, Math.min(2.0, Number(rawSpeed.toFixed(2))))
        : 0.94;
    const warmupOnly = req.body?.warmup === true;
    const ttsCacheKey = `${getPreferredVoice()}::${getPreferredEdgeVoice()}::${speaker}::${speed.toFixed(2)}::${cleaned}`;

    const cachedTts = ttsAudioCache.get(ttsCacheKey);
    if (cachedTts) {
      res.setHeader('Cache-Control', 'no-store');
      res.json({ ...cachedTts, cached: true, synthesisMs: 0 });
      return;
    }

    try {
      const ttsStartMs = Date.now();
      let pending = inFlightTtsRequests.get(ttsCacheKey);
      if (!pending) {
        pending = (async (): Promise<CachedTtsPayload> => {
          let lastVoiceErr: unknown = null;
          const engines: CoachVoiceEngine[] = warmupOnly ? ['kokoro'] : getVoiceOrder();
          for (const engine of engines) {
            try {
              if (engine === 'kokoro') {
                const kokoro = await synthesizeWithKokoroTts({
                  text: cleaned,
                  speaker,
                  speed,
                  timeoutMs: 45000,
                });
                return {
                  audioBase64: kokoro.audioBase64,
                  mimeType: kokoro.mimeType,
                  speaker,
                  voiceModel: `kokoro:${kokoro.voice}`,
                  engine,
                };
              }
              if (engine === 'edge-neural') {
                const edgeVoice = getPreferredEdgeVoice();
                const { audioBase64, mimeType } = await synthesizeEdgeSpeech(cleaned, edgeVoice, '-15%');
                return {
                  audioBase64,
                  mimeType,
                  speaker,
                  voiceModel: edgeVoice,
                  engine,
                };
              }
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
      const synthesisMs = Date.now() - ttsStartMs;
      if (!warmupOnly) {
        console.log(`[TIMING] tts_piece (${payload.engine}, ${speed.toFixed(2)}x, ${cleaned.length}ch): ${synthesisMs}ms`);
      }
      storeInBoundedMap(ttsAudioCache, MAX_TTS_CACHE, ttsCacheKey, payload);
      res.setHeader('Cache-Control', 'no-store');
      res.json({ ...payload, synthesisMs });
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
