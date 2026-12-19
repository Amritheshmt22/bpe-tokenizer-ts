// A byte-level BPE tokenizer, written from scratch.
//
// Byte-pair encoding is a compression trick turned into a vocabulary: start
// with the 256 possible bytes, find the most frequent adjacent pair of symbols
// in the training text, replace every occurrence with a new symbol, and repeat
// until the vocabulary is the size you want. Encoding new text replays those
// merges in the order they were learned.
//
// Byte level matters: every possible input, including emoji and text in any
// script, is representable, so there is no "unknown token" case at all.

import { BYTE_TO_CHAR, fromByteChars, toByteChars } from "./bytes.js";
import { pretokenize } from "./pretokenize.js";

export interface Model {
  /** id -> token string. Ids 0..255 are the single bytes. */
  vocab: string[];
  /** Merge rules in the order they were learned, each a pair of token strings. */
  merges: Array<[string, string]>;
  /** Named special tokens and their ids, which encoding never splits. */
  specials: Record<string, number>;
}

export interface TrainOptions {
  /** Target vocabulary size, including the 256 byte tokens and any specials. */
  vocabSize: number;
  /** Special tokens to reserve, for example ["<|endoftext|>"]. */
  specials?: string[];
  /** Verbose progress reporting for a CLI. */
  onProgress?: (mergeIndex: number, pair: [string, string], count: number) => void;
}

interface Word {
  /** The chunk as an array of symbol strings. */
  symbols: string[];
  /** How many times this chunk occurs in the corpus. */
  count: number;
}

const PAIR_SEPARATOR = "\u0000";

function pairKey(a: string, b: string): string {
  return a + PAIR_SEPARATOR + b;
}

/** Every adjacent pair in a symbol sequence, as merge keys. */
function pairsOf(symbols: string[]): string[] {
  const out: string[] = [];
  for (let i = 0; i + 1 < symbols.length; i++) {
    out.push(pairKey(symbols[i]!, symbols[i + 1]!));
  }
  return out;
}

/** Applies one merge to a symbol sequence. */
function applyMerge(symbols: string[], a: string, b: string): string[] {
  const out: string[] = [];
  let i = 0;
  while (i < symbols.length) {
    if (i + 1 < symbols.length && symbols[i] === a && symbols[i + 1] === b) {
      out.push(a + b);
      i += 2;
    } else {
      out.push(symbols[i]!);
      i++;
    }
  }
  return out;
}

export class BPETokenizer {
  private readonly vocab: string[];
  private readonly tokenToId: Map<string, number>;
  private readonly merges: Array<[string, string]>;
  private readonly mergeRanks: Map<string, number>;
  private readonly specials: Record<string, number>;
  private readonly specialPattern: RegExp | null;

  constructor(model: Model) {
    this.vocab = [...model.vocab];
    this.merges = model.merges.map(([a, b]) => [a, b] as [string, string]);
    this.specials = { ...model.specials };

    this.tokenToId = new Map();
    for (let id = 0; id < this.vocab.length; id++) {
      this.tokenToId.set(this.vocab[id]!, id);
    }
    // Special tokens get ids too, and must be resolvable when decoding.
    for (const [token, id] of Object.entries(this.specials)) {
      this.tokenToId.set(token, id);
      this.vocab[id] = token;
    }

    this.mergeRanks = new Map();
    for (let i = 0; i < this.merges.length; i++) {
      const [a, b] = this.merges[i]!;
      this.mergeRanks.set(pairKey(a, b), i);
    }

    // One alternation of the special tokens, longest first so a longer special
    // is never shadowed by a shorter one that is a prefix of it.
    const names = Object.keys(this.specials).sort((x, y) => y.length - x.length);
    this.specialPattern =
      names.length === 0
        ? null
        : new RegExp(`(${names.map(escapeRegExp).join("|")})`, "gu");
  }

  /** Vocabulary size, including specials. */
  get size(): number {
    return this.vocab.length;
  }

  /** The model, ready to be serialised. */
  toModel(): Model {
    return {
      vocab: [...this.vocab],
      merges: this.merges.map(([a, b]) => [a, b] as [string, string]),
      specials: { ...this.specials },
    };
  }

  /** Encodes text to token ids. */
  encode(text: string): number[] {
    const ids: number[] = [];
    for (const segment of this.splitOnSpecials(text)) {
      const specialId = this.specials[segment];
      if (specialId !== undefined) {
        ids.push(specialId);
        continue;
      }
      for (const chunk of pretokenize(segment)) {
        for (const token of this.encodeChunk(toByteChars(chunk))) {
          const id = this.tokenToId.get(token);
          if (id === undefined) {
            throw new Error(`token not in vocabulary: ${JSON.stringify(token)}`);
          }
          ids.push(id);
        }
      }
    }
    return ids;
  }

  /** Decodes token ids back to text. */
  decode(ids: number[]): string {
    let chars = "";
    for (const id of ids) {
      const token = this.vocab[id];
      if (token === undefined) {
        throw new Error(`id not in vocabulary: ${id}`);
      }
      if (this.specials[token] === id) {
        // A special token is text, not bytes: it must not go through the byte
        // mapping on the way out.
        chars += `\u0000SPECIAL:${token}\u0000`;
        continue;
      }
      chars += token;
    }
    // Split the assembled string on the markers so specials survive intact.
    return chars
      .split(/\u0000SPECIAL:(.*?)\u0000/su)
      .map((part, i) => (i % 2 === 1 ? part : fromByteChars(part)))
      .join("");
  }

  /**
   * Applies learned merges to one chunk. This is a greedy replay: repeatedly
   * merge the pair with the lowest rank (learned earliest) until no learned
   * pair is left. Doing it by rank rather than "try every merge in order" is
   * what makes it produce the same tokens training produced.
   */
  private encodeChunk(chars: string): string[] {
    let symbols = [...chars];
    while (symbols.length > 1) {
      let bestRank = Infinity;
      let bestA = "";
      let bestB = "";
      for (let i = 0; i + 1 < symbols.length; i++) {
        const a = symbols[i]!;
        const b = symbols[i + 1]!;
        const rank = this.mergeRanks.get(pairKey(a, b));
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestA = a;
          bestB = b;
        }
      }
      if (bestRank === Infinity) break;
      symbols = applyMerge(symbols, bestA, bestB);
    }
    return symbols;
  }

  /** Splits text into runs of ordinary text and single special tokens. */
  private splitOnSpecials(text: string): string[] {
    if (this.specialPattern === null) return [text];
    const out: string[] = [];
    let last = 0;
    for (const match of text.matchAll(this.specialPattern)) {
      const index = match.index ?? 0;
      if (index > last) out.push(text.slice(last, index));
      out.push(match[0]);
      last = index + match[0].length;
    }
    if (last < text.length) out.push(text.slice(last));
    return out.filter((s) => s !== "");
  }
}

function escapeRegExp(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/**
 * Trains a tokenizer on a corpus.
 *
 * The loop is the whole algorithm: count every adjacent pair weighted by how
 * often its word occurs, merge the winner, repeat. Counting with a map of
 * pair -> total is the part that makes it fast enough to be usable; recounting
 * from scratch each round would be quadratic in the corpus size.
 */
export function train(corpus: string, options: TrainOptions): BPETokenizer {
  const { vocabSize, specials = [], onProgress } = options;
  if (vocabSize < 256 + specials.length) {
    throw new Error(
      `vocabSize ${vocabSize} is below the 256 byte tokens plus ${specials.length} specials`,
    );
  }

  // Word frequencies: the same chunk seen a thousand times is one entry with
  // count 1000, which is what keeps pair counting cheap.
  const counts = new Map<string, number>();
  for (const chunk of pretokenize(corpus)) {
    counts.set(chunk, (counts.get(chunk) ?? 0) + 1);
  }
  const words: Word[] = [];
  for (const [chunk, count] of counts) {
    words.push({ symbols: [...toByteChars(chunk)], count });
  }

  const vocab: string[] = [...BYTE_TO_CHAR];
  const seen = new Set<string>(vocab);
  const merges: Array<[string, string]> = [];
  const targetMerges = vocabSize - 256 - specials.length;

  for (let step = 0; step < targetMerges; step++) {
    const pairCounts = new Map<string, number>();
    for (const word of words) {
      for (const key of pairsOf(word.symbols)) {
        pairCounts.set(key, (pairCounts.get(key) ?? 0) + word.count);
      }
    }
    if (pairCounts.size === 0) break;

    // Highest count wins; ties go to the pair that sorts first so training is
    // deterministic across runs and platforms.
    let bestKey = "";
    let bestCount = -1;
    for (const [key, count] of pairCounts) {
      if (count > bestCount || (count === bestCount && key < bestKey)) {
        bestKey = key;
        bestCount = count;
      }
    }
    if (bestCount < 2) break; // a pair seen once is not a pattern

    const [a, b] = bestKey.split(PAIR_SEPARATOR) as [string, string];
    const merged = a + b;
    merges.push([a, b]);
    if (!seen.has(merged)) {
      seen.add(merged);
      vocab.push(merged);
    }

    for (const word of words) {
      if (word.symbols.length > 1) word.symbols = applyMerge(word.symbols, a, b);
    }
    onProgress?.(step, [a, b], bestCount);
  }

  const specialMap: Record<string, number> = {};
  for (const token of specials) {
    specialMap[token] = vocab.length;
    vocab.push(token);
  }

  return new BPETokenizer({ vocab, merges, specials: specialMap });
}
