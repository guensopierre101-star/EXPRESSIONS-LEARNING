import { dictionary } from 'cmu-pronouncing-dictionary';

export type StressRange = [start: number, end: number];

/** Groupes de voyelles écrits, sans les lettres muettes les plus courantes. */
function vowelGroups(word: string): StressRange[] {
  const groups: StressRange[] = [];
  const pattern = /[aeiouy]+/g;
  // Un « y » en début de mot est une consonne (yellow).
  pattern.lastIndex = word.startsWith('y') ? 1 : 0;
  for (let m = pattern.exec(word); m; m = pattern.exec(word)) {
    groups.push([m.index, m.index + m[0].length]);
  }
  return groups;
}

/**
 * Position de la voyelle accentuée d'un mot d'au moins deux syllabes.
 * Renvoie null en cas de doute : mieux vaut ne rien marquer que marquer faux.
 */
export function findStress(rawWord: string): StressRange | null {
  const word = rawWord.toLowerCase();
  if (!Object.hasOwn(dictionary, word)) return null;
  const vowels = dictionary[word].split(' ').filter((p) => /\d$/.test(p));
  const stressed = vowels.findIndex((p) => p.endsWith('1'));
  if (vowels.length < 2 || stressed < 0) return null;

  const groups = vowelGroups(word);
  const dropAt = (index: number) => {
    const at = groups.findIndex(([start, end]) => start === index && end === index + 1);
    if (at >= 0 && groups.length > vowels.length) groups.splice(at, 1);
  };
  if (/[^aeiouy]e$/.test(word) && !/[^aeiouy]le$/.test(word)) dropAt(word.length - 1); // make
  if (/[^aeiouytd]ed$/.test(word)) dropAt(word.length - 2); // worked
  if (/[^aeiouy]es$/.test(word)) dropAt(word.length - 2); // makes
  // « e » muet avant un suffixe : careful, lovely, something
  for (const m of word.matchAll(/[^aeiouy](e)(?=(ful|ly|ment|ness|less|thing)s?$)/g)) dropAt(m.index + 1);

  return groups.length === vowels.length ? groups[stressed] : null;
}

export function findStressMarks(words: unknown): Record<string, StressRange> {
  const marks: Record<string, StressRange> = {};
  if (!Array.isArray(words)) return marks;
  for (const word of words.slice(0, 600)) {
    if (typeof word !== 'string' || word.length > 40) continue;
    const range = findStress(word);
    if (range) marks[word.toLowerCase()] = range;
  }
  return marks;
}
