import { randomBytes } from 'node:crypto';
import WebSocket from 'ws';

export type EdgeVoiceId =
  | 'en-US-AndrewMultilingualNeural'
  | 'en-US-BrianMultilingualNeural'
  | 'en-US-GuyNeural'
  | 'en-US-ChristopherNeural'
  | 'en-US-SteffanNeural'
  | 'en-GB-RyanNeural'
  | 'en-US-AvaMultilingualNeural'
  | 'en-US-EmmaMultilingualNeural'
  | 'en-US-AriaNeural'
  | 'en-US-JennyNeural'
  | 'en-US-MichelleNeural'
  | 'en-GB-SoniaNeural';

type InternalEdgeVoiceId =
  | EdgeVoiceId
  | 'en-US-AndrewNeural'
  | 'en-US-AvaNeural';

export const DEFAULT_EDGE_VOICE: EdgeVoiceId = 'en-US-AndrewMultilingualNeural';

export const ALLOWED_EDGE_VOICES: ReadonlySet<EdgeVoiceId> = new Set([
  'en-US-AndrewMultilingualNeural',
  'en-US-BrianMultilingualNeural',
  'en-US-GuyNeural',
  'en-US-ChristopherNeural',
  'en-US-SteffanNeural',
  'en-GB-RyanNeural',
  'en-US-AvaMultilingualNeural',
  'en-US-EmmaMultilingualNeural',
  'en-US-AriaNeural',
  'en-US-JennyNeural',
  'en-US-MichelleNeural',
  'en-GB-SoniaNeural',
]);

export interface EdgeSentenceAudio {
  text: string;
  audioBase64: string;
  mimeType: 'audio/mpeg';
}

interface SentenceBoundaryMark {
  offsetTicks: number;
  durationTicks: number;
  text: string;
}

const BASE_URL = 'speech.platform.bing.com/consumer/speech/synthesize/readaloud';
const TRUSTED_CLIENT_TOKEN = '6A5AA1D4EAFF4E9FB37E23D68491D6F4';
const WSS_URL = `wss://${BASE_URL}/edge/v1?TrustedClientToken=${TRUSTED_CLIENT_TOKEN}`;
const CHROMIUM_FULL_VERSION = '143.0.3650.75';
const CHROMIUM_MAJOR_VERSION = '143';
const SEC_MS_GEC_VERSION = `2-${CHROMIUM_FULL_VERSION}`;
const WIN_EPOCH = 11644473600;

// audio-24khz-48kbitrate-mono-mp3 constants: 6000 bytes/sec, 144 bytes per 24ms MP3 frame
const TICKS_PER_SECOND = 10_000_000;
const MP3_BYTES_PER_SECOND = 6_000;
const MP3_FRAME_BYTES = 144;

const SHA256_INITIAL = [
  0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
  0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];
const SHA256_STATE = [
  0xfd9fbea2, 0x91243ce7, 0xbe499094, 0xcd2e1e0a,
  0x6c006f49, 0x04bd35ab, 0xfeb0a7e4, 0x03effbd2,
];
const SHA256_SCHEDULE = [
  0xeb24bf9e, 0x1558691f, 0xa0c09ee2, 0x0cfa32ba,
  0xa622ee8c, 0xd1dd9491, 0xc0dd25a0, 0xf9e70ab6,
  0xf0c31573, 0x7058ce4e, 0x7188e606, 0x00e5ab33,
  0xd258b060, 0x72766564,
];
const SHA256_ROUND_CONSTANTS = [
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];
const SHA256_ADJUSTMENT = 0xc9dc06a7;
const SHA256_BLOCK_CONSTANTS = [
  ...SHA256_ROUND_CONSTANTS.slice(0, 14),
  SHA256_ADJUSTMENT,
  ...SHA256_ROUND_CONSTANTS.slice(15),
];
const SHA256_SIGMA0_ADJUSTMENT = 0x059c0b80;
const SHA256_SIGMA1_ADJUSTMENT = 0x000b92c0;

const CS64_COEFFICIENTS: ReadonlyArray<readonly [number, number]> = [
  [0xe82e91b1, 0xb32700d0],
  [0x44de24c6, 0x88dff51d],
  [0x3beb65bc, 0x29514038],
  [0xc89c5933, 0xb328cbdf],
  [0x8d1ec211, 0xd405b4d5],
  [0x314ef5d5, 0x26e55f3c],
  [0xe92491b1, 0x607801c6],
  [0xf0a5b9d5, 0x82b2c1fb],
  [0x06064cf3, 0xfa51a3da],
  [0xda79fa60, 0x207cc464],
  [0xbed20560, 0x3c3c74f3],
  [0x89f9c9f8, 0xd2d14b61],
  [0x35fa38c6, 0xbb04a2c1],
  [0xcb49e3c6, 0xc5626167],
];
const CS64_FACTOR = 0x82893933;
const CS64_ADJUSTMENT0 = 0xf2f90b1a;
const CS64_ADJUSTMENT1 = 0x0b1a0000;

let clockSkewSeconds = 0;

function rotr32(v: number, n: number): number {
  return ((v >>> n) | (v << (32 - n))) >>> 0;
}

function rol16(v: number): number {
  return ((v << 16) | (v >>> 16)) >>> 0;
}

function sigma0(v: number): number {
  return (rotr32(v, 7) ^ rotr32(v, 18) ^ (v >>> 3)) >>> 0;
}

function sigma1(v: number): number {
  return (rotr32(v, 17) ^ rotr32(v, 19) ^ (v >>> 10)) >>> 0;
}

function expandSha256Schedule(words: number[], firstWord = 16): void {
  for (let i = firstWord; i < 64; i++) {
    words.push(
      (sigma1(words[i - 2]) + words[i - 7] + sigma0(words[i - 15]) + words[i - 16]) >>> 0
    );
  }
}

function sha256Rounds(state: number[], words: number[], firstRound = 0): number[] {
  let [a, b, c, d, e, f, g, h] = state;
  const constants = firstRound === 14 ? SHA256_BLOCK_CONSTANTS : SHA256_ROUND_CONSTANTS;
  for (let i = firstRound; i < 64; i++) {
    const s1 = (rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25)) >>> 0;
    const ch = ((e & f) ^ (~e & g)) >>> 0;
    const t1 = (h + s1 + ch + constants[i] + words[i]) >>> 0;
    const s0 = (rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22)) >>> 0;
    const maj = ((a & b) ^ (a & c) ^ (b & c)) >>> 0;
    const t2 = (s0 + maj) >>> 0;
    h = g;
    g = f;
    f = e;
    e = (d + t1) >>> 0;
    d = c;
    c = b;
    b = a;
    a = (t1 + t2) >>> 0;
  }
  return [a, b, c, d, e, f, g, h];
}

function sha256Init(head7: Buffer): number[] {
  const words = new Array<number>(14).fill(0);
  words.push((head7[0] << 16) | (head7[1] << 8) | head7[2]);
  words.push(((head7[3] << 24) | (head7[4] << 16) | (head7[5] << 8) | head7[6]) >>> 0);
  for (let i = 16; i < 30; i++) {
    let val = SHA256_SCHEDULE[i - 16];
    if (i - 2 >= 14) {
      val =
        (val +
          (i === 16
            ? sigma1(words[i - 2]) ^ SHA256_SIGMA1_ADJUSTMENT
            : sigma1(words[i - 2]))) >>>
        0;
    }
    if (i - 7 >= 14) {
      val = (val + words[i - 7]) >>> 0;
    }
    if (i - 15 >= 14) {
      val =
        (val +
          (i === 29
            ? sigma0(words[i - 15]) ^ SHA256_SIGMA0_ADJUSTMENT
            : sigma0(words[i - 15]))) >>>
        0;
    }
    words.push(val >>> 0);
  }
  words.push(
    (sigma1(words[28]) +
      words[23] +
      sigma0(words[15]) +
      words[14] +
      SHA256_ADJUSTMENT -
      SHA256_ROUND_CONSTANTS[14]) >>>
      0
  );
  expandSha256Schedule(words, 31);
  const working = sha256Rounds(SHA256_STATE, words, 14);
  return SHA256_INITIAL.map((x, i) => (x + working[i]) >>> 0);
}

function sha256Digest(data: Buffer): Buffer {
  const length = 57 + data.length;
  const zeroPadLen = (55 - (length % 64) + 64) % 64;
  const padded = Buffer.alloc(data.length - 7 + 1 + zeroPadLen + 8);
  data.subarray(7).copy(padded, 0);
  padded[data.length - 7] = 0x80;
  padded.writeBigUInt64BE(BigInt(length) * 8n, padded.length - 8);

  let state = sha256Init(data.subarray(0, 7));
  for (let off = 0; off < padded.length; off += 64) {
    const words: number[] = [];
    for (let j = 0; j < 16; j++) {
      words.push(padded.readUInt32BE(off + j * 4));
    }
    expandSha256Schedule(words, 16);
    const working = sha256Rounds(state, words, 0);
    state = state.map((x, i) => (x + working[i]) >>> 0);
  }
  const out = Buffer.alloc(32);
  for (let i = 0; i < 8; i++) {
    out.writeUInt32BE(state[i], i * 4);
  }
  return out;
}

function wordsLe4Even(data: Buffer): number[] {
  const rem = data.length % 4;
  const padLen = rem === 0 ? 0 : 4 - rem;
  const padded = Buffer.concat([data, Buffer.alloc(padLen)]);
  const words: number[] = [];
  for (let i = 0; i < padded.length; i += 4) {
    words.push(padded.readUInt32LE(i));
  }
  if (words.length % 2 === 1) {
    words.push(0);
  }
  return words;
}

function cs64Digest(data: Buffer, digest: Buffer): [number, number] {
  const keyA = (digest.readUInt32LE(0) | 1) >>> 0;
  const keyB = (digest.readUInt32LE(4) | 1) >>> 0;
  const factors = [
    Math.imul(keyA, CS64_FACTOR) >>> 0,
    Math.imul(keyB, CS64_FACTOR) >>> 0,
  ];
  const terms = CS64_COEFFICIENTS.map(([coeff], idx) => Math.imul(coeff, factors[idx % 2]) >>> 0);
  const offsets = CS64_COEFFICIENTS.map(([, offset]) => offset >>> 0);

  const prefixed = Buffer.concat([Buffer.from([0]), data]);
  const wList = wordsLe4Even(prefixed);
  for (let idx = 0; idx < wList.length; idx++) {
    const word = wList[idx];
    let term = Math.imul(word, idx % 2 === 0 ? keyA : keyB) >>> 0;
    let offset = Math.imul(rol16(word), idx % 2 === 0 ? 0xef0569fb : 0xc31713db) >>> 0;
    if (idx === 0) {
      term = (term + (Math.imul(CS64_ADJUSTMENT0, factors[0]) >>> 0)) >>> 0;
      offset = (offset + CS64_ADJUSTMENT1) >>> 0;
    }
    terms.push(term);
    offsets.push(offset);
  }

  let swapAcc = 0;
  let swapLast = 0;
  let state = 0;
  let acc = 0;
  for (let idx = 0; idx < terms.length; idx += 2) {
    const x = terms[idx];
    const y = terms[idx + 1];

    let t = rol16((offsets[idx] + x) >>> 0);
    let q = Math.imul(t, 0x76f50f34) >>> 0;
    swapAcc = (swapAcc + ((Math.imul(rol16(q), 0xc3efea97) + q) >>> 0)) >>> 0;

    t = rol16((offsets[idx + 1] + y) >>> 0);
    q = Math.imul(t, 0x1881ce3c) >>> 0;
    swapLast = (Math.imul(rol16(q), 0x35bd1ec9) + q) >>> 0;
    swapAcc = (swapAcc + swapLast) >>> 0;

    state = (Math.imul(state, keyA) + x) >>> 0;
    state = Math.imul(rol16(state), 0xcf98b111) >>> 0;
    state = Math.imul(rol16(state), 0x87085b9f) >>> 0;
    state = Math.imul(rol16(state), 0x12ceb96d) >>> 0;
    state = Math.imul(rol16(state), 0x257e1d83) >>> 0;
    acc = (acc + state) >>> 0;

    t = (Math.imul(state, keyB) + y) >>> 0;
    t = Math.imul(rol16(t), 0xa27416f5) >>> 0;
    t = Math.imul(rol16(t), 0xd38396ff) >>> 0;
    state = Math.imul(rol16(Math.imul(rol16(t), 0x7c932b89) >>> 0), 0xbfa49f69) >>> 0;
    acc = (acc + state) >>> 0;
  }

  return [(swapLast ^ state) >>> 0, (swapAcc ^ acc) >>> 0];
}

export function generateSecMsGecV2(): string {
  const nowSec = Date.now() / 1000 + clockSkewSeconds;
  let ticks = Math.floor(nowSec) + WIN_EPOCH;
  ticks -= ticks % 300;
  const ticks100ns = BigInt(ticks) * 10000000n;
  const strToHash = Buffer.from(`${ticks100ns}${TRUSTED_CLIENT_TOKEN}`, 'ascii');
  const digest = sha256Digest(strToHash);
  const [c0, c1] = cs64Digest(strToHash, digest);
  const csBuf = Buffer.alloc(8);
  csBuf.writeUInt32LE(c0, 0);
  csBuf.writeUInt32LE(c1, 4);
  return `${csBuf.toString('hex').toUpperCase()}-${digest.toString('hex').toUpperCase()}`;
}

function escapeXml(text: string): string {
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&apos;');
}

const UTC_DAYS = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'] as const;
const UTC_MONTHS = [
  'Jan',
  'Feb',
  'Mar',
  'Apr',
  'May',
  'Jun',
  'Jul',
  'Aug',
  'Sep',
  'Oct',
  'Nov',
  'Dec',
] as const;

function formatEdgeTimestamp(): string {
  const d = new Date();
  const day = UTC_DAYS[d.getUTCDay()];
  const month = UTC_MONTHS[d.getUTCMonth()];
  const dd = String(d.getUTCDate()).padStart(2, '0');
  const yyyy = d.getUTCFullYear();
  const hh = String(d.getUTCHours()).padStart(2, '0');
  const mm = String(d.getUTCMinutes()).padStart(2, '0');
  const ss = String(d.getUTCSeconds()).padStart(2, '0');
  return `${day} ${month} ${dd} ${yyyy} ${hh}:${mm}:${ss} GMT+0000 (Coordinated Universal Time)`;
}

function toCanonicalEdgeVoiceName(voice: InternalEdgeVoiceId): string {
  const match = /^([a-z]{2,})-([A-Z]{2,})-(.+Neural)$/.exec(voice);
  if (!match) return voice;
  const [, lang, region, name] = match;
  return `Microsoft Server Speech Text to Speech Voice (${lang}-${region}, ${name})`;
}

interface RawEdgeSynthesis {
  mp3Buffer: Buffer;
  boundaries: SentenceBoundaryMark[];
}

function sanitizeEdgeRate(rate?: string): string {
  if (typeof rate === 'string' && /^[+-]\d+%$/.test(rate.trim())) {
    return rate.trim();
  }
  return '+0%';
}

function synthesizeOnceWithBoundaries(
  text: string,
  voice: InternalEdgeVoiceId,
  timeoutMs = 25000,
  rate = '+0%'
): Promise<RawEdgeSynthesis> {
  return new Promise((resolve, reject) => {
    const connId = randomBytes(16).toString('hex');
    const reqId = randomBytes(16).toString('hex');
    const url = `${WSS_URL}&ConnectionId=${connId}&Sec-MS-GEC=${generateSecMsGecV2()}&Sec-MS-GEC-Version=${SEC_MS_GEC_VERSION}`;
    const muid = randomBytes(16).toString('hex').toUpperCase();
    const safeRate = sanitizeEdgeRate(rate);

    const ws = new WebSocket(url, {
      family: 4,
      perMessageDeflate: true,
      headers: {
        Pragma: 'no-cache',
        'Cache-Control': 'no-cache',
        Origin: 'chrome-extension://jdiccldimpdaibmpdkjnbmckianbfold',
        'Accept-Encoding': 'gzip, deflate, br, zstd',
        'Accept-Language': 'en-US,en;q=0.9',
        'User-Agent': `Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/${CHROMIUM_MAJOR_VERSION}.0.0.0 Safari/537.36 Edg/${CHROMIUM_MAJOR_VERSION}.0.0.0`,
        Cookie: `muid=${muid};`,
      },
      handshakeTimeout: 12000,
    });

    const audioChunks: Buffer[] = [];
    const boundaries: SentenceBoundaryMark[] = [];
    let settled = false;

    const finishError = (err: Error) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      try {
        ws.terminate();
      } catch {
        // Ignore terminate errors
      }
      reject(err);
    };

    const timer = setTimeout(() => {
      finishError(new Error('Délai dépassé lors de la synthèse vocale Edge Neural.'));
    }, timeoutMs);

    ws.on('unexpected-response', (_req, res) => {
      const serverDate = res.headers.date;
      if (res.statusCode === 403 && typeof serverDate === 'string') {
        const parsed = Date.parse(serverDate);
        if (Number.isFinite(parsed)) {
          const clientMs = Date.now() + clockSkewSeconds * 1000;
          clockSkewSeconds += (parsed - clientMs) / 1000;
        }
      }
      finishError(new Error(`Edge TTS HTTP ${res.statusCode ?? 'unknown'}`));
    });

    ws.on('error', (err) => {
      finishError(err instanceof Error ? err : new Error(String(err)));
    });

    ws.on('open', () => {
      const ts = formatEdgeTimestamp();
      const canonicalVoice = toCanonicalEdgeVoiceName(voice);
      const configMsg =
        `X-Timestamp:${ts}\r\n` +
        `Content-Type:application/json; charset=utf-8\r\n` +
        `Path:speech.config\r\n\r\n` +
        `{"context":{"synthesis":{"audio":{"metadataoptions":{"sentenceBoundaryEnabled":"true","wordBoundaryEnabled":"false"},"outputFormat":"audio-24khz-48kbitrate-mono-mp3"}}}}\r\n`;
      ws.send(configMsg);

      const escaped = escapeXml(text);
      const ssml =
        `<speak version='1.0' xmlns='http://www.w3.org/2001/10/synthesis' xml:lang='en-US'>` +
        `<voice name='${canonicalVoice}'>` +
        `<prosody pitch='+0Hz' rate='${safeRate}' volume='+0%'>${escaped}</prosody>` +
        `</voice></speak>`;
      const ssmlMsg =
        `X-RequestId:${reqId}\r\n` +
        `Content-Type:application/ssml+xml\r\n` +
        `X-Timestamp:${ts}Z\r\n` +
        `Path:ssml\r\n\r\n` +
        ssml;
      ws.send(ssmlMsg);
    });

    ws.on('message', (rawData: WebSocket.RawData, isBinary: boolean) => {
      const buf = Buffer.isBuffer(rawData)
        ? rawData
        : Array.isArray(rawData)
          ? Buffer.concat(rawData)
          : Buffer.from(rawData);

      if (!isBinary) {
        const textMsg = buf.toString('utf8');
        if (textMsg.includes('Path:audio.metadata')) {
          const bodyIdx = textMsg.indexOf('\r\n\r\n');
          if (bodyIdx !== -1) {
            try {
              const parsed = JSON.parse(textMsg.slice(bodyIdx + 4)) as {
                Metadata?: Array<{
                  Type?: string;
                  Data?: {
                    Offset?: number;
                    Duration?: number;
                    text?: { Text?: string };
                  };
                }>;
              };
              for (const item of parsed.Metadata || []) {
                if (
                  item.Type === 'SentenceBoundary' &&
                  typeof item.Data?.Offset === 'number' &&
                  typeof item.Data?.Duration === 'number' &&
                  typeof item.Data?.text?.Text === 'string'
                ) {
                  boundaries.push({
                    offsetTicks: item.Data.Offset,
                    durationTicks: item.Data.Duration,
                    text: item.Data.text.Text.trim(),
                  });
                }
              }
            } catch {
              // Ignore malformed metadata frame
            }
          }
        } else if (textMsg.includes('Path:turn.end')) {
          if (settled) return;
          settled = true;
          clearTimeout(timer);
          try {
            ws.close();
          } catch {
            // Ignore close errors
          }
          const combined = Buffer.concat(audioChunks);
          if (combined.length === 0) {
            reject(new Error('Aucun flux audio MP3 reçu de Edge TTS.'));
          } else {
            resolve({ mp3Buffer: combined, boundaries });
          }
        }
        return;
      }

      if (buf.length < 2) return;
      const headerLen = buf.readUInt16BE(0);
      if (2 + headerLen > buf.length) return;
      const headerStr = buf.subarray(2, 2 + headerLen).toString('utf8');
      if (headerStr.includes('Path:audio') && headerStr.includes('Content-Type:audio/mpeg')) {
        const audioData = buf.subarray(2 + headerLen);
        if (audioData.length > 0) {
          audioChunks.push(audioData);
        }
      }
    });

    ws.on('close', (code, reason) => {
      if (!settled) {
        const combined = Buffer.concat(audioChunks);
        settled = true;
        clearTimeout(timer);
        if (combined.length > 0) {
          resolve({ mp3Buffer: combined, boundaries });
        } else {
          const reasonText = reason ? reason.toString('utf8').trim() : '';
          reject(
            new Error(
              `Connexion Edge TTS fermée avant la réception de l’audio (code ${code}${reasonText ? `: ${reasonText}` : ''}).`
            )
          );
        }
      }
    });
  });
}

function getVoiceAttemptSequence(
  preferred: EdgeVoiceId
): Array<{ voice: InternalEdgeVoiceId; timeoutMs: number }> {
  switch (preferred) {
    case 'en-US-AndrewMultilingualNeural':
      return [
        { voice: 'en-US-AndrewMultilingualNeural', timeoutMs: 10000 },
        { voice: 'en-US-AndrewNeural', timeoutMs: 10000 },
      ];
    case 'en-US-BrianMultilingualNeural':
    case 'en-US-GuyNeural':
    case 'en-US-ChristopherNeural':
    case 'en-US-SteffanNeural':
    case 'en-GB-RyanNeural':
      return [
        { voice: preferred, timeoutMs: 10000 },
        { voice: 'en-US-AndrewMultilingualNeural', timeoutMs: 10000 },
      ];
    case 'en-US-AvaMultilingualNeural':
      return [
        { voice: 'en-US-AvaMultilingualNeural', timeoutMs: 10000 },
        { voice: 'en-US-AvaNeural', timeoutMs: 10000 },
      ];
    case 'en-US-EmmaMultilingualNeural':
    case 'en-US-AriaNeural':
    case 'en-US-JennyNeural':
    case 'en-US-MichelleNeural':
    case 'en-GB-SoniaNeural':
      return [
        { voice: preferred, timeoutMs: 10000 },
        { voice: 'en-US-AvaMultilingualNeural', timeoutMs: 10000 },
      ];
  }
}

async function synthesizeWithFallback(
  text: string,
  preferredVoice: EdgeVoiceId,
  rate = '+0%'
): Promise<RawEdgeSynthesis> {
  const candidates = getVoiceAttemptSequence(preferredVoice);
  let lastError: unknown;

  for (let i = 0; i < candidates.length; i++) {
    const { voice: candidate, timeoutMs } = candidates[i];
    try {
      return await synthesizeOnceWithBoundaries(text, candidate, timeoutMs, rate);
    } catch (err) {
      lastError = err;
      const msg = err instanceof Error ? err.message : String(err);
      console.warn(`[EdgeTTS] Tentative ${i + 1}/${candidates.length} (${candidate}): ${msg}`);
      if (i < candidates.length - 1) {
        await new Promise((r) => setTimeout(r, 150 * (i + 1)));
      }
    }
  }

  throw lastError instanceof Error
    ? lastError
    : new Error('La synthèse vocale Edge Neural est temporairement indisponible.');
}

function snapTicksToMp3FrameByte(ticks: number, totalLength: number): number {
  const approxByte = Math.round((ticks * MP3_BYTES_PER_SECOND) / TICKS_PER_SECOND);
  const aligned = Math.round(approxByte / MP3_FRAME_BYTES) * MP3_FRAME_BYTES;
  return Math.max(0, Math.min(totalLength, aligned));
}

function sliceMp3BySentenceBoundaries(
  fullScript: string,
  mp3Buffer: Buffer,
  boundaries: SentenceBoundaryMark[]
): EdgeSentenceAudio[] {
  const validBoundaries = boundaries.filter((b) => b.text.length > 0);
  const canFrameSlice =
    validBoundaries.length > 1 && mp3Buffer.length >= MP3_FRAME_BYTES * 2;

  if (!canFrameSlice) {
    return [
      {
        text: fullScript,
        audioBase64: `data:audio/mpeg;base64,${mp3Buffer.toString('base64')}`,
        mimeType: 'audio/mpeg',
      },
    ];
  }

  const slices: EdgeSentenceAudio[] = [];
  for (let i = 0; i < validBoundaries.length; i++) {
    const current = validBoundaries[i];
    const startByte =
      i === 0 ? 0 : snapTicksToMp3FrameByte(current.offsetTicks, mp3Buffer.length);
    const endByte =
      i + 1 < validBoundaries.length
        ? snapTicksToMp3FrameByte(validBoundaries[i + 1].offsetTicks, mp3Buffer.length)
        : mp3Buffer.length;

    if (endByte > startByte) {
      const slice = mp3Buffer.subarray(startByte, endByte);
      if (slice.length >= MP3_FRAME_BYTES) {
        slices.push({
          text: current.text,
          audioBase64: `data:audio/mpeg;base64,${slice.toString('base64')}`,
          mimeType: 'audio/mpeg',
        });
      }
    }
  }

  if (slices.length === 0) {
    return [
      {
        text: fullScript,
        audioBase64: `data:audio/mpeg;base64,${mp3Buffer.toString('base64')}`,
        mimeType: 'audio/mpeg',
      },
    ];
  }

  return slices;
}

export async function synthesizeEdgeCoachLesson(
  script: string,
  voice: EdgeVoiceId = DEFAULT_EDGE_VOICE,
  rate = '+0%'
): Promise<EdgeSentenceAudio[]> {
  const safeVoice = ALLOWED_EDGE_VOICES.has(voice) ? voice : DEFAULT_EDGE_VOICE;
  const { mp3Buffer, boundaries } = await synthesizeWithFallback(script, safeVoice, rate);
  return sliceMp3BySentenceBoundaries(script, mp3Buffer, boundaries);
}

export async function synthesizeEdgeSpeech(
  text: string,
  voice: EdgeVoiceId = DEFAULT_EDGE_VOICE,
  rate = '+0%'
): Promise<{ audioBase64: string; mimeType: 'audio/mpeg' }> {
  const safeVoice = ALLOWED_EDGE_VOICES.has(voice) ? voice : DEFAULT_EDGE_VOICE;
  const { mp3Buffer } = await synthesizeWithFallback(text, safeVoice, rate);
  return {
    audioBase64: `data:audio/mpeg;base64,${mp3Buffer.toString('base64')}`,
    mimeType: 'audio/mpeg',
  };
}
