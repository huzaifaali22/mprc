# MPRC Engine — Rust Port

A from-scratch Rust port of D:\Archive's MPRC / Siliq-CRE backend: the discrete
Z256 hash-based retrieval engine, its WordNet-driven tokenizer, document
ingestion, and every root-level experiment/eval script. No HTTP server and no
frontend — this is a library (`mprc_engine_rs`) plus CLI binaries, matching the
"library + CLI, backend only" scope this port was built to.

The MiniLM/`sentence-transformers`-based engine (`mprc_faq_engine.py`) is
intentionally **not** ported — it needs a real neural network model (ONNX
runtime + downloaded weights), which was explicitly out of scope.

## Layout

| Python source | Rust equivalent |
|---|---|
| `mprc_engine/mprc_math.py` | `src/mprc_math.rs` |
| `mprc_engine/tokenizer.py` (NLTK PorterStemmer + WordNet) | `src/tokenizer.rs` + `src/porter.rs` + `src/wordnet.rs` |
| `mprc_engine/indexer.py` | `src/indexer.rs` |
| `mprc_engine/doc_indexer.py` / `doc_retriever.py` | `src/doc_indexer.rs` / `src/doc_retriever.rs` |
| `mprc_engine/stream_tagger.py` | `src/stream_tagger.rs` |
| `mprc_engine/diffusion_resolver.py` (+ ablation.py variants) | `src/diffusion_resolver.rs` |
| `mprc_engine/extractor.py` | `src/extractor.rs` |
| `mprc_engine/retriever.py` (`MPRCRetriever`) | `src/retriever.rs` |
| `mprc_engine/document_parser.py` | `src/document_parser.rs` |
| `cli.py` | `src/bin/cli.rs` |
| root `build_index.py` | `src/bin/build_index_root.rs` |
| `create_mock_data.py` | `src/bin/create_mock_data.rs` |
| `dump_faqs.py` | `src/bin/dump_faqs.rs` |
| `mprc_4d_engine.py` | `src/bin/mprc_4d_engine.rs` |
| `mprc_token_engine.py` | `src/bin/mprc_token_engine.rs` |
| `mprc_token_engine_v2.py` | `src/bin/mprc_token_engine_v2.rs` |
| `paper_eval/gen_data.py` | `src/bin/gen_data.rs` |
| `paper_eval/gen_queries.py` | `src/bin/gen_queries.rs` |
| `paper_eval/run_eval.py` | `src/bin/run_eval.rs` |
| `paper_eval/ablation.py` | `src/bin/ablation.rs` |
| `paper_eval/run_semantic_eval.py` | `src/bin/run_semantic_eval.rs` |

`api/main.py`'s three endpoints are exposed as CLI subcommands instead of an
HTTP server: `cli doc-upload`, `cli doc-query`, `cli doc-intents`.

## Building & running

```
cargo build --release
./target/release/cli.exe build --data "path/to/Agentix FAQ's.xlsx" --outdir . --config index_config.json
./target/release/cli.exe query "What are the timings of your Johar Town center/lab?"
./target/release/cli.exe test
./target/release/cli.exe doc-upload some.pdf
./target/release/cli.exe doc-query "some question"
```

Each `paper_eval` equivalent and root experiment script is its own binary
under `target/release/` (`run_eval`, `ablation`, `run_semantic_eval`,
`mprc_4d_engine`, `mprc_token_engine`, `mprc_token_engine_v2`, `gen_data`,
`gen_queries`, `build_index_root`, `create_mock_data`, `dump_faqs`).

## Verified against the Python originals

All of the following were cross-checked by running the Python code and this
Rust port on **identical freshly-built data** (the pre-existing
`index.siliq`/`faq_embeddings.parquet` in D:\Archive turned out to be stale —
built from different source data than the current `Agentix FAQ's.xlsx` — so
comparisons were done against fresh builds on both sides, not the stale files):

- `cli test` — identical tagged streams and resolved states.
- `paper_eval` self-retrieval / paraphrase-recovery: Porter stemmer NLTK-mode
  quirks (irregular-word pool, the `logi`→`log` rule, and the "ends in
  consonant" condition for step 1c that keeps "xray" from stemming to "xrai")
  were ported explicitly after a real test regression exposed the gap.
- `run_eval` (47 structured queries): **36/47**, bit-identical to Python on
  the same fresh data.
- `ablation` (3 resolver variants): **26/47, 36/47, 36/47**, bit-identical.
- `run_semantic_eval` (MPRCRetriever VSA search): **27/27 self-retrieval,
  32/32 paraphrase recovery**, bit-identical — this required implementing
  WordNet's `derivationally_related_forms()` pointer relation (the "+"
  pointer in `data.*`), not just same-synset lemma names.

## Known, deliberate simplifications

- **WordNet morphology**: `has_synsets()` does exact index-file lookup with no
  `morphy()`-style inflectional normalization (e.g. no automatic
  plural→singular retry before giving up). In practice this rarely matters
  because tokenizer.py's compound-splitter mostly tests raw substrings, not
  inflected forms.
- **No HTTP layer**: document upload/query/intents are CLI subcommands, not a
  server, per this port's explicit scope.
