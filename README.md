# bpe-tokenizer-ts

A byte-level BPE tokenizer written from scratch in TypeScript: train a
vocabulary on a corpus, encode text to token ids, decode ids back to text, save
the model as JSON. 23 tests with Node's built-in test runner. No runtime
dependencies.

This is the first stage of every language model pipeline. Text becomes numbers
here, and the choices made here decide what the model can and cannot see.

## Real output

Training on the 2.5 KB `corpus.txt` in this repo, vocabulary 512:

```
$ node dist/src/cli.js train --input corpus.txt --vocab 512 --out model.json
trained vocab=512 merges=256 in 39ms
corpus: 2492 bytes -> 902 tokens (2.76 bytes per token)
wrote model.json
```

Encoding and decoding:

```
$ node dist/src/cli.js encode --model model.json --text "the tokenizer learns merges"
{"text":"the tokenizer learns merges","ids":[116,258,330,349,453,373],"tokens":6}

$ node dist/src/cli.js decode --model model.json --ids 116,258,330,349,453
{"ids":[116,258,330,349,453],"text":"the tokenizer learns"}
```

What the pieces look like for a word it has seen and a word it has not:

```
$ node dist/src/cli.js demo --model model.json --text "byte pair encoding"
{
  "text": "byte pair encoding",
  "ids": [98, 316, 101, 351, 492],
  "pieces": ["b", "yt", "e", "Ġpair", "Ġencoding"],
  "roundtrip": "byte pair encoding"
}
```

`Ġ` is the space before a word, stored as one character by the byte mapping.
Round-tripping the whole corpus is exact, and text the tokenizer never saw still
encodes:

```
"नमस्ते" -> 18 tokens -> "नमस्ते"
"🙂🙃"    ->  8 tokens -> "🙂🙃"
"héllo"   ->  5 tokens -> "héllo"
""        ->  0 tokens -> ""
corpus roundtrip exact: true (2492 bytes -> 902 tokens)
```

## What it does

- **Trains** a byte-pair-encoding vocabulary: the 256 byte tokens, then the most
  frequent adjacent pairs merged one at a time until the vocabulary is the size
  you asked for.
- **Encodes** any text, in any script, with no unknown-token case, because the
  base vocabulary is every possible byte.
- **Decodes** ids back to the original text exactly, specials included.
- **Handles special tokens** such as `<|endoftext|>`: one id, never split, never
  confused with ordinary text.
- **Saves and loads** the model as plain JSON: a vocabulary array, an ordered
  merge list, and a specials map.
- **Pre-tokenises** on word-ish boundaries before merging, so a merge can never
  join two words into a phrase fragment.

## How it works

### The loop

```
vocabulary = 256 bytes
repeat until vocabulary is full:
    count every adjacent pair of symbols across the corpus, weighted by word frequency
    take the most frequent pair
    add its concatenation as a new symbol
    replace every occurrence of that pair with the new symbol
    record the merge, in order
```

Each round is one pass over a frequency table, not over the raw text: the corpus
is first collapsed into unique chunks with counts, so a word seen a thousand
times costs one entry. That is the difference between a tokenizer that trains in
milliseconds and one that takes minutes.

### Encoding replays merges by rank

The merge list is ordered by when it was learned, and encoding must respect that
order: a later merge may apply to the output of an earlier one. So for each
chunk the encoder repeatedly finds the *lowest-ranked* pair present and merges
it, until no learned pair is left.

```
"byte" -> b y t e
       -> b yt e        (merge y+t, learned earlier)
       -> b yt e        (no other learned pair applies)
```

That is why `byte` comes out as `["b", "yt", "e"]` rather than as one token: on
this small corpus the pair `y`+`t` was learned before anything that would have
covered the whole word.

### Byte level, so nothing is unrepresentable

A raw byte like `0x0A` cannot sit inside a token string, because tokens end up
in JSON, logs and terminals. The standard fix, and the one here, is to map the
256 byte values onto printable characters: printable bytes map to themselves,
the rest shift into a private range above `U+00A0`. Space becomes `Ġ`, a newline
becomes `Ċ`. Encoding is UTF-8 bytes to those characters; decoding is the
reverse. That single decision is why `नमस्ते` and `🙂` round-trip.

### Pre-tokenisation, and why it matters

Merges are applied inside chunks, not across the whole text. The chunk pattern
is the familiar one: contractions, optional space plus letters, optional space
plus digits, optional space plus punctuation, whitespace runs. Without it, a
vocabulary trained on English prose fills up with `"e t"`, `"d a"` and other
fragments that appear across word boundaries and generalise to nothing.

## Key files

| File | What is inside |
| --- | --- |
| `src/bytes.ts` | The 256-byte to printable-character mapping and its inverse. |
| `src/pretokenize.ts` | The chunk regex: where merges are allowed to happen. |
| `src/bpe.ts` | `train`, the `BPETokenizer` class, encode, decode, specials, `toModel`. |
| `src/cli.ts` | `train`, `encode`, `decode`, `demo` subcommands. |
| `corpus.txt` | The 2.5 KB training text used above, so the numbers are reproducible. |
| `test/bpe.test.ts` | 15 tests: round trips, determinism, vocab size, specials, JSON round trip. |
| `test/pretokenize.test.ts` | 8 tests: chunk boundaries, byte mapping, one character per byte. |

## How to run

Needs Node 20 or newer.

```bash
npm install        # typescript and @types/node only, for building
npm test           # builds, then runs 23 tests
```

Train on your own text:

```bash
npm run build
node dist/src/cli.js train --input corpus.txt --vocab 1024 --out model.json
node dist/src/cli.js encode --model model.json --text "hello world"
node dist/src/cli.js decode --model model.json --ids 104,101,108,108,111
node dist/src/cli.js demo --model model.json --text "hello world"
```

Use it as a library:

```ts
import { readFileSync } from "node:fs";
import { BPETokenizer, train, type Model } from "./dist/src/bpe.js";

const tok = train(readFileSync("corpus.txt", "utf8"), {
  vocabSize: 512,
  specials: ["<|endoftext|>"],
});
const ids = tok.encode("the tokenizer learns merges");
console.log(ids, tok.decode(ids));

const model: Model = JSON.parse(readFileSync("model.json", "utf8"));
const loaded = new BPETokenizer(model);
```

## What I learned

- **The frequency table is the whole performance story.** Counting pairs over
  unique chunks with counts instead of over every occurrence is the difference
  between a training loop that finishes in 39ms and one that takes minutes on
  the same corpus.
- **Merge order is not the same as merge list order at encode time.** Encoding
  has to pick the lowest-ranked applicable pair each step. Applying merges in
  list order produces different, longer token sequences for the same text, and
  the round trip still passes, so a test that only checks round trips would not
  catch it. The test that catches it is the one asserting every merge's operands
  already exist in the vocabulary.
- **Ties need a rule or training is not reproducible.** Two pairs with the same
  count can appear in any map order; breaking ties by the pair string makes the
  same corpus produce the same merges every run, which is what lets the
  determinism test exist at all.
- **A special token must be handled before tokenisation, not after.** If
  `<|endoftext|>` goes through the ordinary path it gets split into pieces and
  the model sees a boundary that was never meant to exist. It is matched first,
  as one unit, and decoded back as text rather than as bytes.
- **Byte level is what makes "unknown token" disappear.** Every input is bytes,
  and every byte is in the vocabulary, so there is no failure case to design for.
- **Two test-runner details cost me a cycle**: `node --test dist/test/` does not
  accept a bare directory in Node 22, and the compiled layout has to be
  `dist/test/*.test.js`. Small, but it is the difference between `npm test`
  working and not.

## Limits and next steps

- Training is single-threaded and O(merges x unique chunks). Fine for a few MB,
  slow for gigabytes; production trainers pre-tokenise to disk and shard.
- No byte-fallback for characters a model may want to treat atomically, and no
  vocabulary pruning for unused tokens.
- The chunk regex is a reasonable default, not tuned per language; scripts
  without spaces rely on the letter run and get long chunks.
- No BPE-dropout or other regularisation used in training-time augmentation.
- `decode` accepts any valid id and does not validate that a sequence is
  well-formed, because BPE sequences have no invalid states.
- Next steps: a parallel trainer, vocabulary pruning, a fast encoder using a
  trie over merge rules, and comparison against a reference tokenizer's output
  on a shared corpus.

## AI assistance

Built with an AI pair programmer (Instinct) writing code, tests and this README
alongside me. The design decisions (byte mapping, chunk boundaries, rank-ordered
merges, tie-breaking), the debugging of the test-runner path, and running the
training and the round-trip checks were done in the same session. Treat it as
AI-assisted work, not purely hand-written code.
