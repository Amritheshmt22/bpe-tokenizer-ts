import assert from "node:assert/strict";
import { test } from "node:test";
import { pretokenize } from "../src/pretokenize.js";
import { BYTE_TO_CHAR, CHAR_TO_BYTE, fromByteChars, toByteChars } from "../src/bytes.js";

test("splits words and keeps the leading space with the word", () => {
  assert.deepEqual(pretokenize("hello world"), ["hello", " world"]);
});

test("separates digits from letters", () => {
  assert.deepEqual(pretokenize("abc123def"), ["abc", "123", "def"]);
});

test("keeps contractions together", () => {
  assert.deepEqual(pretokenize("it's a dog's life"), ["it", "'s", " a", " dog", "'s", " life"]);
});

test("puts punctuation in its own chunk", () => {
  assert.deepEqual(pretokenize("wait... what?!"), ["wait", "...", " what", "?!"]);
});

test("a trailing newline stays with the line it ends", () => {
  const chunks = pretokenize("one\ntwo\n");
  assert.deepEqual(chunks, ["one", "\n", "two", "\n"]);
});

test("empty text produces no chunks", () => {
  assert.deepEqual(pretokenize(""), []);
});

test("every byte maps to a printable character and back", () => {
  for (let b = 0; b < 256; b++) {
    const ch = BYTE_TO_CHAR[b]!;
    assert.equal(ch.length, 1);
    assert.equal(CHAR_TO_BYTE.get(ch), b);
    assert.ok(ch.charCodeAt(0) >= 0x21, `byte ${b} mapped to a control character`);
  }
});

test("byte characters round-trip arbitrary text", () => {
  for (const s of ["", "abc", "héllo", "नमस्ते", "🙂", "\u0000\u0001\u001f"]) {
    assert.equal(fromByteChars(toByteChars(s)), s);
  }
});

test("one character per UTF-8 byte", () => {
  assert.equal(toByteChars("é").length, 2); // two bytes in UTF-8
  assert.equal(toByteChars("🙂").length, 4);
});
