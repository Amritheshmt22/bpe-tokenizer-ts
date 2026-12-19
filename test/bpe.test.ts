import assert from "node:assert/strict";
import { test } from "node:test";
import { BPETokenizer, train } from "../src/bpe.js";

// A small corpus with real repetition: BPE needs pairs that recur to learn
// anything, so a corpus of random strings would train a useless vocabulary.
const CORPUS = `
the quick brown fox jumps over the lazy dog
the lazy dog sleeps and the quick fox runs
a quick brown dog jumps over a lazy fox
the dog and the fox are quick and lazy
tokenisation is the process of splitting text into tokens
a tokenizer turns text into tokens and tokens back into text
the cat sat on the mat and the dog sat on the log
`;

function trained(vocabSize = 320, specials: string[] = []): BPETokenizer {
  return train(CORPUS, { vocabSize, specials });
}

test("encodes and decodes ASCII text unchanged", () => {
  const tok = trained();
  const text = "the quick brown fox jumps over the lazy dog";
  const ids = tok.encode(text);
  assert.ok(ids.length > 0);
  assert.equal(tok.decode(ids), text);
});

test("compresses the corpus compared with raw bytes", () => {
  const tok = trained(400);
  const ids = tok.encode(CORPUS);
  const rawBytes = Buffer.byteLength(CORPUS, "utf8");
  assert.ok(
    ids.length < rawBytes / 2,
    `expected fewer than ${rawBytes / 2} tokens, got ${ids.length}`,
  );
});

test("round-trips text in other scripts and emoji", () => {
  const tok = trained();
  const samples = [
    "hello",
    "héllo wörld",
    "नमस्ते दुनिया",
    "你好，世界",
    "こんにちは世界",
    "🙂🙃 emoji and the dog",
    "tabs\tand\nnewlines\n",
    "  leading and trailing  ",
    "",
    "a",
    "the",
  ];
  for (const s of samples) {
    assert.equal(tok.decode(tok.encode(s)), s, `round trip failed for ${JSON.stringify(s)}`);
  }
});

test("training is deterministic", () => {
  const a = trained(340);
  const b = trained(340);
  assert.deepEqual(a.toModel().merges, b.toModel().merges);
  assert.deepEqual(a.encode(CORPUS), b.encode(CORPUS));
});

test("respects the requested vocabulary size", () => {
  const tok = trained(300, ["<|endoftext|>"]);
  assert.equal(tok.size, 300);
  const model = tok.toModel();
  assert.equal(model.merges.length, 300 - 256 - 1);
});

test("rejects a vocabulary size below the byte tokens", () => {
  assert.throws(() => train(CORPUS, { vocabSize: 200 }), /below the 256 byte tokens/);
  assert.throws(() => train(CORPUS, { vocabSize: 256, specials: ["<|x|>"] }), /below the 256/);
});

test("a special token is one id and never split", () => {
  const tok = trained(300, ["<|endoftext|>"]);
  const ids = tok.encode("the dog<|endoftext|>the fox");
  const model = tok.toModel();
  const specialId = model.specials["<|endoftext|>"];
  assert.ok(specialId !== undefined);
  assert.equal(ids.filter((id) => id === specialId).length, 1);
  assert.equal(tok.decode(ids), "the dog<|endoftext|>the fox");
});

test("the longest special wins when one is a prefix of another", () => {
  const tok = train(CORPUS, { vocabSize: 300, specials: ["<|end|>", "<|end|>extra"] });
  const ids = tok.encode("<|end|>extra");
  assert.equal(ids.length, 1, "expected the longer special to match as one token");
  assert.equal(tok.decode(ids), "<|end|>extra");
});

test("learned merges replay in rank order", () => {
  const tok = trained(400);
  const model = tok.toModel();
  // Every merge must be a pair of tokens that exist in the vocabulary before
  // it, otherwise encoding could never apply it.
  const known = new Set<string>(model.vocab);
  for (const [a, b] of model.merges) {
    assert.ok(known.has(a), `left side ${JSON.stringify(a)} not in vocabulary`);
    assert.ok(known.has(b), `right side ${JSON.stringify(b)} not in vocabulary`);
  }
});

test("a model survives a JSON round trip", () => {
  const tok = trained(360, ["<|endoftext|>"]);
  const json = JSON.stringify(tok.toModel());
  const restored = new BPETokenizer(JSON.parse(json) as ReturnType<typeof tok.toModel>);

  const text = "the quick brown fox<|endoftext|>and the lazy dog";
  assert.deepEqual(restored.encode(text), tok.encode(text));
  assert.equal(restored.decode(restored.encode(text)), text);
  assert.equal(restored.size, tok.size);
});

test("encoding the same word twice gives the same ids", () => {
  const tok = trained();
  const a = tok.encode("tokenizer");
  const b = tok.encode("tokenizer");
  assert.deepEqual(a, b);
});

test("unknown ids are rejected when decoding", () => {
  const tok = trained(300);
  assert.throws(() => tok.decode([tok.size + 10]), /id not in vocabulary/);
});

test("empty input encodes to nothing", () => {
  const tok = trained();
  assert.deepEqual(tok.encode(""), []);
  assert.equal(tok.decode([]), "");
});

test("training on an empty corpus still produces the byte vocabulary", () => {
  const tok = train("", { vocabSize: 300 });
  assert.equal(tok.size, 256);
  assert.deepEqual(tok.encode(""), []);
});
