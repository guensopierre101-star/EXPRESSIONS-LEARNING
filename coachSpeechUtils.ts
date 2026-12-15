export type CoachVoiceSpeaker =
  | 'flux-haley-en'
  | 'flux-kit-en'
  | 'flux-sienna-en';

export const DEFAULT_COACH_SPEAKER: CoachVoiceSpeaker = 'flux-haley-en';

const LEGACY_TO_SPEAKER: Record<string, CoachVoiceSpeaker> = {
  'aura-2-andromeda-en': 'flux-haley-en',
  'aura-2-arcas-en': 'flux-kit-en',
  af_bella: 'flux-haley-en',
  am_onyx: 'flux-kit-en',
  'aura-2-thalia-en': 'flux-haley-en',
  'aura-2-asteria-en': 'flux-sienna-en',
  'aura-2-apollo-en': 'flux-kit-en',
  'aura-2-orion-en': 'flux-kit-en',
  Ryan: 'flux-kit-en',
  Vivian: 'flux-haley-en',
  Serena: 'flux-sienna-en',
};

export const ALLOWED_COACH_SPEAKERS: ReadonlySet<string> = new Set([
  'flux-haley-en',
  'flux-kit-en',
  'flux-sienna-en',
]);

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

export function resolveCoachSpeaker(raw: unknown): CoachVoiceSpeaker {
  if (typeof raw !== 'string') return DEFAULT_COACH_SPEAKER;
  const trimmed = raw.trim();
  if (ALLOWED_COACH_SPEAKERS.has(trimmed)) {
    return trimmed as CoachVoiceSpeaker;
  }
  if (trimmed in LEGACY_TO_SPEAKER) {
    return LEGACY_TO_SPEAKER[trimmed];
  }
  if (/^F[1-5]$/i.test(trimmed)) {
    return 'flux-haley-en';
  }
  if (/^M[1-5]$/i.test(trimmed)) {
    return 'flux-kit-en';
  }
  if (/^(?:af_|bf_)/.test(trimmed)) {
    return 'flux-haley-en';
  }
  if (/^(?:am_|bm_)/.test(trimmed)) {
    return 'flux-kit-en';
  }
  if (/(?:Ava|Emma|Aria|Jenny|Sonia)/i.test(trimmed)) {
    return 'flux-haley-en';
  }
  if (/(?:Andrew|Brian|Guy|Ryan)/i.test(trimmed)) {
    return 'flux-kit-en';
  }
  return DEFAULT_COACH_SPEAKER;
}
