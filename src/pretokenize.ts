// Byte-pair encoding is applied to chunks, not to the whole text. If merges
// were free to cross any boundary, "the cat" would eventually learn "e c" as a
// token, which wastes vocabulary on phrase fragments and generalises badly.
// Splitting on word-ish boundaries first keeps merges inside words and
// punctuation runs, which is what every production tokenizer does.

// The pattern is the GPT-2 one: contractions, optional leading space plus
// letters, optional leading space plus digits, optional leading space plus
// other punctuation, then whitespace runs (a trailing newline stays attached to
// the end of a line rather than starting the next one).
const CHUNK = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

/** Splits text into the units BPE is allowed to merge inside. */
export function pretokenize(text: string): string[] {
  if (text === "") return [];
  const chunks = text.match(CHUNK);
  return chunks ?? [];
}
