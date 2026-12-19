#!/usr/bin/env node
// Small CLI so the tokenizer can be tried without writing code.

import { readFileSync, writeFileSync } from "node:fs";
import { BPETokenizer, train, type Model } from "./bpe.js";

function usage(): never {
  console.error(`usage:
  cli train  --input corpus.txt --vocab 512 --out model.json [--special <|endoftext|>]
  cli encode --model model.json --text "hello world"
  cli decode --model model.json --ids 72,101,108
  cli demo   --model model.json --text "hello world"`);
  process.exit(2);
}

function arg(args: string[], name: string): string | undefined {
  const i = args.indexOf(`--${name}`);
  return i >= 0 ? args[i + 1] : undefined;
}

function main(): void {
  const [, , command, ...rest] = process.argv;
  switch (command) {
    case "train": {
      const input = arg(rest, "input");
      const vocab = Number(arg(rest, "vocab") ?? "512");
      const out = arg(rest, "out");
      if (!input || !out) usage();
      const corpus = readFileSync(input, "utf8");
      const special = arg(rest, "special");
      const started = Date.now();
      const tok = train(corpus, {
        vocabSize: vocab,
        specials: special ? [special] : [],
      });
      const model = tok.toModel();
      writeFileSync(out, JSON.stringify(model));
      const tokens = tok.encode(corpus).length;
      const bytes = Buffer.byteLength(corpus, "utf8");
      console.log(
        `trained vocab=${tok.size} merges=${model.merges.length} in ${Date.now() - started}ms`,
      );
      console.log(
        `corpus: ${bytes} bytes -> ${tokens} tokens (${(bytes / tokens).toFixed(2)} bytes per token)`,
      );
      console.log(`wrote ${out}`);
      return;
    }
    case "encode": {
      const model = load(arg(rest, "model"));
      const text = arg(rest, "text") ?? "";
      const tok = new BPETokenizer(model);
      const ids = tok.encode(text);
      console.log(JSON.stringify({ text, ids, tokens: ids.length }));
      return;
    }
    case "decode": {
      const model = load(arg(rest, "model"));
      const ids = (arg(rest, "ids") ?? "")
        .split(",")
        .filter((s) => s !== "")
        .map(Number);
      const tok = new BPETokenizer(model);
      console.log(JSON.stringify({ ids, text: tok.decode(ids) }));
      return;
    }
    case "demo": {
      const model = load(arg(rest, "model"));
      const text = arg(rest, "text") ?? "";
      const tok = new BPETokenizer(model);
      const ids = tok.encode(text);
      const pieces = ids.map((id) => tok.toModel().vocab[id]);
      console.log(JSON.stringify({ text, ids, pieces, roundtrip: tok.decode(ids) }, null, 2));
      return;
    }
    default:
      usage();
  }
}

function load(path: string | undefined): Model {
  if (!path) usage();
  return JSON.parse(readFileSync(path, "utf8")) as Model;
}

main();
