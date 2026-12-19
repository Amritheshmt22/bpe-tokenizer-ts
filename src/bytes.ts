// Byte-level tokenisation needs every one of the 256 byte values to be a
// printable character, because a token is a string and a raw byte like 0x00 or
// 0x0A would break JSON, logs and terminals. This is the same reversible
// mapping GPT-2 uses: printable bytes map to themselves, the rest are shifted
// into a private range above U+00A0.

const PRINTABLE_RANGES: Array<[number, number]> = [
  [0x21, 0x7e], // ! through ~
  [0xa1, 0xac], // inverted punctuation, fractions, etc.
  [0xae, 0xff], // the rest of Latin-1 except soft hyphen
];

/** Maps each byte 0..255 to a printable single character. */
export const BYTE_TO_CHAR: string[] = (() => {
  const table: string[] = new Array(256).fill("");
  const inRange: boolean[] = new Array(256).fill(false);
  for (const [lo, hi] of PRINTABLE_RANGES) {
    for (let b = lo; b <= hi; b++) inRange[b] = true;
  }
  let next = 0;
  for (let b = 0; b < 256; b++) {
    if (inRange[b]) {
      table[b] = String.fromCharCode(b);
    } else {
      table[b] = String.fromCharCode(256 + next);
      next++;
    }
  }
  return table;
})();

/** Reverse of BYTE_TO_CHAR: character code back to the original byte. */
export const CHAR_TO_BYTE: Map<string, number> = (() => {
  const m = new Map<string, number>();
  for (let b = 0; b < 256; b++) m.set(BYTE_TO_CHAR[b]!, b);
  return m;
})();

/** Encodes a string as its UTF-8 bytes, each rendered as one table character. */
export function toByteChars(text: string): string {
  const buf = Buffer.from(text, "utf8");
  let out = "";
  for (const byte of buf) out += BYTE_TO_CHAR[byte];
  return out;
}

/** Reverses toByteChars: table characters back to a real string. */
export function fromByteChars(chars: string): string {
  const bytes: number[] = [];
  for (const ch of chars) {
    const byte = CHAR_TO_BYTE.get(ch);
    if (byte === undefined) {
      throw new Error(`not a byte character: ${JSON.stringify(ch)}`);
    }
    bytes.push(byte);
  }
  return Buffer.from(bytes).toString("utf8");
}
