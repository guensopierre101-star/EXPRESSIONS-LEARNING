import { parentPort } from 'node:worker_threads';
import { pipeline } from '@huggingface/transformers';

const SUPERTONIC_MODEL_ID = 'open-world-group/Supertonic-3-ONNX';
const ALLOWED_VOICES = new Set([
  'M1',
  'M2',
  'M3',
  'M4',
  'M5',
  'F1',
  'F2',
  'F3',
  'F4',
  'F5',
]);

let ttsPromise = null;
const voiceEmbeddingPromises = new Map();

function getSupertonicTts() {
  if (!ttsPromise) {
    ttsPromise = pipeline('text-to-speech', SUPERTONIC_MODEL_ID, {
      device: 'cpu',
      dtype: {
        text_encoder: 'fp32',
        latent_denoiser: 'q8',
        voice_decoder: 'fp32',
      },
    }).catch((err) => {
      ttsPromise = null;
      throw err;
    });
  }
  return ttsPromise;
}

function getVoiceEmbedding(voice) {
  const safeVoice = ALLOWED_VOICES.has(voice) ? voice : 'M1';
  let pending = voiceEmbeddingPromises.get(safeVoice);
  if (!pending) {
    const url = `https://huggingface.co/${SUPERTONIC_MODEL_ID}/resolve/main/voices/${safeVoice}.bin`;
    pending = fetch(url)
      .then(async (res) => {
        if (!res.ok) {
          throw new Error(`Impossible de charger la voix Supertonic ${safeVoice} (${res.status}).`);
        }
        const buf = await res.arrayBuffer();
        return new Float32Array(buf);
      })
      .catch((err) => {
        voiceEmbeddingPromises.delete(safeVoice);
        throw err;
      });
    voiceEmbeddingPromises.set(safeVoice, pending);
  }
  return pending;
}

const BREATH_CONNECTORS_TIER1 = new Set([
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
const BREATH_CONNECTORS_TIER2 = new Set(['that', 'to', 'in', 'on', 'at']);
const SKIP_COMMA_LABEL_RE =
  /^(?:Expression|Vocabulary Word|Simple Meaning|Imagine This|Real-Life Examples|Example 1|Example 2|Simple explanation|When to Use It|Better way|Try saying)$/i;

function addBreathCommasToClause(clause) {
  const trimmed = clause.trim();
  if (!trimmed || SKIP_COMMA_LABEL_RE.test(trimmed)) return trimmed;
  const words = trimmed.split(/\s+/).filter(Boolean);
  if (words.length < 5) return trimmed;

  const mid = Math.floor(words.length / 2);
  let bestIdx = -1;
  let bestDist = Infinity;

  for (let i = 2; i <= words.length - 2; i += 1) {
    const clean = words[i].toLowerCase().replace(/[^a-z]/g, '');
    if (BREATH_CONNECTORS_TIER1.has(clean)) {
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
      if (BREATH_CONNECTORS_TIER2.has(clean)) {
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

  const left = addBreathCommasToClause(words.slice(0, bestIdx).join(' '));
  const right = addBreathCommasToClause(words.slice(bestIdx).join(' '));
  return `${left}, ${right}`;
}

function addBreathCommas(text) {
  return text
    .split(/(\.\.\.\s*|[,;:.!?—–]+\s*)/)
    .map((part, idx) => (idx % 2 === 0 ? addBreathCommasToClause(part) : part))
    .join('')
    .replace(/,\s*,+/g, ',')
    .replace(/\s{2,}/g, ' ')
    .trim();
}

function prepareSupertonicText(rawText) {
  const normalized = String(rawText || '')
    .replace(/\u2026/g, '...')
    .replace(/<[^>]*>/g, ' ')
    .replace(/\[[^\]]*\]/g, ' ')
    .replace(/[*_`#]/g, '')
    .replace(/;\s+/g, ', ')
    .replace(/\s+([,.!?])/g, '$1')
    .replace(/\s{2,}/g, ' ')
    .trim();
  return addBreathCommas(normalized);
}

function splitSupertonicChunks(text, maxChars = 260) {
  if (text.length <= maxChars) return [text];
  const words = text.split(/\s+/).filter(Boolean);
  const chunks = [];
  let current = '';
  for (const w of words) {
    const next = current ? `${current} ${w}` : w;
    if (next.length <= maxChars) {
      current = next;
    } else {
      if (current) chunks.push(current);
      current = w;
    }
  }
  if (current) chunks.push(current);
  return chunks;
}

const PAUSE_DELIMITER_RE =
  /(\.{3,}|\s*[—–]\s*|\s+--\s+|(?<!https?):(?=\s|$)|\s+-\s+)/g;

function buildSupertonicSegments(prepared) {
  const tokens = prepared.split(PAUSE_DELIMITER_RE);
  const segments = [];
  let prevRawText = '';

  for (let i = 0; i < tokens.length; i += 2) {
    let chunkText = (tokens[i] || '').trim();
    const delim = tokens[i + 1] || '';
    if (!chunkText || !/[A-Za-z0-9]/.test(chunkText)) {
      if (segments.length > 0 && /[!?]/.test(chunkText)) {
        const last = segments[segments.length - 1];
        const mark = chunkText.match(/[!?]+/)?.[0] || '';
        if (mark) {
          last.text = last.text.replace(/[,.]+$/, '') + mark;
        }
      }
      continue;
    }

    const rawForPrevCheck = chunkText;
    let pauseAfterMs = 0;
    if (/^\.{3,}$/.test(delim)) {
      pauseAfterMs = 480;
      if (!/[,.!?]$/.test(chunkText)) chunkText += ',';
    } else if (/^\s*[—–]\s*$|^\s+--\s+$/.test(delim)) {
      pauseAfterMs = 340;
      if (!/[,.!?]$/.test(chunkText)) chunkText += ',';
    } else if (delim === ':') {
      const isOpeningTargetPhrase = /^(?:Expression|Vocabulary Word)$/i.test(prevRawText);
      const isSectionLabel = SKIP_COMMA_LABEL_RE.test(rawForPrevCheck);
      pauseAfterMs = isOpeningTargetPhrase ? 520 : isSectionLabel ? 260 : 320;
      if (!/[.!?:,]$/.test(chunkText)) chunkText += '.';
    } else if (/^\s+-\s+$/.test(delim)) {
      pauseAfterMs = 170;
      if (!/[,.!?]$/.test(chunkText)) chunkText += ',';
    }

    prevRawText = rawForPrevCheck;

    const subChunks = splitSupertonicChunks(chunkText, 260);
    for (let s = 0; s < subChunks.length; s += 1) {
      segments.push({
        text: subChunks[s],
        pauseAfterMs: s === subChunks.length - 1 ? pauseAfterMs : 0,
      });
    }
  }

  if (segments.length > 0) {
    segments[segments.length - 1].pauseAfterMs = 0;
  }
  return segments;
}

function encodePcm16Wav(samples, sampleRate) {
  const numSamples = samples.length;
  const dataByteLength = numSamples * 2;
  const buffer = new ArrayBuffer(44 + dataByteLength);
  const view = new DataView(buffer);

  const writeAscii = (offset, str) => {
    for (let i = 0; i < str.length; i += 1) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeAscii(0, 'RIFF');
  view.setUint32(4, 36 + dataByteLength, true);
  writeAscii(8, 'WAVE');
  writeAscii(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeAscii(36, 'data');
  view.setUint32(40, dataByteLength, true);

  let offset = 44;
  for (let i = 0; i < numSamples; i += 1) {
    const clamped = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
    offset += 2;
  }

  return new Uint8Array(buffer);
}

function trimSegmentSamples(rawSamples, sampleRate) {
  const len = rawSamples.length;
  if (len === 0) return new Float32Array(Math.round(sampleRate * 0.04));

  const findBounds = (threshold) => {
    let start = 0;
    let end = len - 1;
    while (start < len && Math.abs(rawSamples[start]) <= threshold) start += 1;
    while (end > start && Math.abs(rawSamples[end]) <= threshold) end -= 1;
    return [start, end];
  };

  let [start, end] = findBounds(0.003);
  if (start >= end) [start, end] = findBounds(0.001);
  if (start >= end) return rawSamples;

  const prePad = Math.round(sampleRate * 0.014);
  const postPad = Math.round(sampleRate * 0.032);
  const sliceStart = Math.max(0, start - prePad);
  const sliceEnd = Math.min(len, end + 1 + postPad);
  const trimmed = rawSamples.slice(sliceStart, sliceEnd);

  const fadeSamples = Math.min(Math.round(sampleRate * 0.006), Math.floor(trimmed.length / 4));
  for (let i = 0; i < fadeSamples; i += 1) {
    const gain = i / fadeSamples;
    trimmed[i] *= gain;
    trimmed[trimmed.length - 1 - i] *= gain;
  }

  return trimmed;
}

function concatFloat32(parts) {
  if (parts.length === 1) return parts[0];
  let total = 0;
  for (const p of parts) total += p.length;
  const out = new Float32Array(total);
  let offset = 0;
  for (const p of parts) {
    out.set(p, offset);
    offset += p.length;
  }
  return out;
}

if (parentPort) {
  parentPort.on('message', async (msg) => {
    const { id, cleanText, voice, speed } = msg || {};
    try {
      const prepared = prepareSupertonicText(cleanText);
      if (!prepared || !/[A-Za-z0-9]/.test(prepared)) {
        throw new Error('Texte vocal vide pour Supertonic 3.');
      }

      const safeVoice = ALLOWED_VOICES.has(voice) ? voice : 'M1';
      const [tts, speakerEmbeddings] = await Promise.all([
        getSupertonicTts(),
        getVoiceEmbedding(safeVoice),
      ]);

      const segments = buildSupertonicSegments(prepared);
      if (segments.length === 0) {
        throw new Error('Texte vocal vide pour Supertonic 3.');
      }
      const t0 = Date.now();
      const audioParts = [];
      let sampleRate = 44100;
      const safeSpeed =
        typeof speed === 'number' && Number.isFinite(speed)
          ? Math.max(0.8, Math.min(1.25, speed))
          : 0.86;

      for (const seg of segments) {
        const result = await tts(`<en>${seg.text}</en>`, {
          speaker_embeddings: speakerEmbeddings,
          num_inference_steps: 6,
          speed: safeSpeed,
        });
        const segSr = result?.sampling_rate || sampleRate;
        sampleRate = segSr;
        if (result?.audio?.length) {
          audioParts.push(trimSegmentSamples(result.audio, segSr));
          if (seg.pauseAfterMs > 0) {
            audioParts.push(new Float32Array(Math.round(segSr * (seg.pauseAfterMs / 1000))));
          }
        }
      }

      const combined = concatFloat32(audioParts);
      const wavUint8 = encodePcm16Wav(combined, sampleRate);
      const sec = ((Date.now() - t0) / 1000).toFixed(2);
      console.log(
        `[Supertonic 3] Generated in ${sec}s (${safeVoice}, ${safeSpeed}x, ${segments.length}seg, ${sampleRate}Hz): "${prepared.slice(0, 48)}"`
      );
      parentPort.postMessage({ id, ok: true, wavBytes: wavUint8 }, [wavUint8.buffer]);
    } catch (err) {
      parentPort.postMessage({
        id,
        ok: false,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  });
}
