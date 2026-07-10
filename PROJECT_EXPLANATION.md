# MPRC Engine (Rust) — Project Explanation

## 1. Ye Project Kya Hai (Overview)

Ye ek **from-scratch Rust port** hai ek pehle se maujood Python backend
(`D:\Archive`'s **MPRC / Siliq-CRE** system) ka. Ye ek **FAQ / document
retrieval engine** hai jo neural networks/embeddings ki bajaye ek custom
**deterministic, integer-only "topological hashing"** technique use karta
hai queries ko match karne ke liye.

Ye sirf ek **library (`mprc_engine_rs`) + CLI binaries** hai — koi HTTP
server ya frontend nahi hai (ye scope se bahar rakha gaya hai).

Do cheezein explicitly is port se bahar rakhi gayi hain:
- Koi HTTP/web server layer
- MiniLM/`sentence-transformers`-based neural engine (`mprc_faq_engine.py`) —
  kyunke usko ONNX runtime aur downloaded model weights chahiye hote hain.

**Package name:** `mprc_engine_rs` · **Rust edition:** 2021

---

## 2. Core Idea: "Z256 MPRC Ring Calculus"

Poore project ki bunyaad ek custom math scheme par hai, jo
[`src/mprc_math.rs`](src/mprc_math.rs) mein defined hai:

- **`TAU = 256`** — ek "ring" (circular number space) ka size, jaise ek clock
  ke 256 ghante hon.
- **4 "vacuum anchors"**: `[0, 64, 128, 192]` — ring ke 4 fixed reference
  points.
- **4 strides** — har text field/role ko ek alag prime-number "frequency"
  di jati hai taake alag roles collide na karein:
  - `STRIDE_X = 3` → Question
  - `STRIDE_Y = 5` → Answer
  - `STRIDE_U = 7` → Observer / quantum-walk
  - `STRIDE_W = 9` → Residue map

**Pipeline (har word ke liye):**
1. Word ko ek integer hash `theta` diya jata hai (`hash_word`).
2. `theta` ko stride se multiply karke ek "phase" milta hai
   (`theta * STRIDE_X`, wagera).
3. Us phase ko `get_4d_tensor()` se ek 4-dimensional integer vector mein map
   kiya jata hai (RoPE/rotary-position-embedding jaisa idea, lekin discrete
   integers ke sath, floats nahi).
4. Poore sentence/query ka combined "tensor" un sab word-tensors ka sum hota
   hai — ye ek crude bag-of-words "embedding" ban jata hai jo bilkul
   deterministic hai (no ML training/inference).
5. Matching queries vs stored FAQs ke darmiyan **ring distance**
   (`get_ring_distance`) ya tensor-distance compute karke ki jati hai —
   jitna kam distance, utna acha match.
6. `compute_adi4_centroid()` — multiple points ka ek "average position" ring
   par nikalta hai (4 anchors ka use karke), jo cluster-centroid jaisa
   concept hai different resolver variants mein.

Is approach ka fayda: koi model download nahi, koi GPU nahi, 100%
reproducible/bit-identical results — lekin trade-off ye hai ke ye
"semantic" matching sirf lexical/WordNet-based hai, true neural semantics
nahi.

---

## 3. High-Level Architecture

```
                       ┌─────────────────────┐
   FAQ Excel sheet ───▶│   indexer.rs         │──▶ index.siliq (zip)
  (Question/Answer)    │  (build_index)        │    ├─ unified_dict_metadata.parquet
                       └─────────────────────┘    ├─ unified_embeddings.parquet
                                                     └─ state_embeddings.parquet

   User query text ───▶ tokenizer.rs (+ porter.rs + wordnet.rs)
                              │
                              ▼
                    stream_tagger.rs  (finds matching "blocks"/entities in the query)
                              │
                              ▼
                 diffusion_resolver.rs  (resolves blocks into a structured "state" — e.g. which center/doctor/test was meant)
                              │
                              ▼
                     Final structured answer / templated response
```

Docs (PDF/DOCX/TXT/XLSX) ke liye ek parallel pipeline hai:
`document_parser.rs` → `doc_indexer.rs` (builds `documents.siliq`) →
`doc_retriever.rs` (query against ingested docs).

---

## 4. `src/` — Library Modules (`mprc_engine_rs`)

Sab modules [`src/lib.rs`](src/lib.rs) se export hote hain.

| File | Kaam |
|---|---|
| [`mprc_math.rs`](src/mprc_math.rs) | Z256 ring math: hashing, 4D tensors, ring-distance, centroid computation. Poore engine ki foundation. |
| [`tokenizer.rs`](src/tokenizer.rs) | Text ko clean karta hai, stopwords remove karta hai, WordNet ke zariye concatenated compound words split karta hai (jaise "bloodtest" → "blood"+"test"), aur Porter stemming apply karta hai. |
| [`porter.rs`](src/porter.rs) | Classic Porter (1980) stemming algorithm — hand-ported taake `nltk.stem.PorterStemmer` ke bilkul same rules follow ho (irregular-word quirks included). |
| [`wordnet.rs`](src/wordnet.rs) | Princeton WordNet ki raw database files (`data/wordnet/index.*`, `data.*`) ka minimal reader — `synsets()` lookup aur `derivationally_related_forms()` (synonym expansion) ke liye. |
| [`parquet_io.rs`](src/parquet_io.rs) | Generic typed-column Parquet reader/writer (sirf Int64/Utf8 columns support karta hai) — har module isko use karta hai data store/load karne ke liye. |
| [`xlsx_io.rs`](src/xlsx_io.rs) | FAQ Excel sheet (`Question:` / `Answer:` / `ExternalRef:` tagged rows) parse karta hai. |
| [`document_parser.rs`](src/document_parser.rs) | PDF/DOCX/TXT/XLSX files se paragraphs extract karta hai (document ingestion ke liye). |
| [`siliq.rs`](src/siliq.rs) | `.siliq` files handle karta hai — ye plain zip archives hain jinke andar parquet/json files hoti hain (jaise `index.siliq`, `documents.siliq`). Extract/package/cleanup helpers. |
| [`indexer.rs`](src/indexer.rs) | FAQ + reference tables (centers/doctors/tests) ko index karke `index.siliq` banata hai — ye "unified dictionary" + composite tensors compute karta hai. |
| [`doc_indexer.rs`](src/doc_indexer.rs) | Uploaded documents (PDF etc.) ko chunk karke `documents.siliq` mein embeddings ke sath store karta hai. |
| [`stream_tagger.rs`](src/stream_tagger.rs) | Query text ko scan karke usme entities/intents identify karta hai ("blocks") — matched dictionary items with scores. |
| [`extractor.rs`](src/extractor.rs) | Matched query aur template ke darmiyan token-alignment se "slots"/variables extract karta hai (jaise query se center-name nikalna). |
| [`diffusion_resolver.rs`](src/diffusion_resolver.rs) | Tagged blocks ko ek final structured "state" mein resolve karta hai — reference tables (centers/doctors/tests) se lookup karke. Ismein 3 ablation variants bhi hain (`resolve`, `resolve_variant_a`, `resolve_variant_b`). |
| [`retriever.rs`](src/retriever.rs) | `MPRCRetriever` — IDF-weighted lexical search + ek "semantic" open-vocabulary VSA (Vector Symbolic Architecture) search mode, jo `run_semantic_eval` binary use karta hai. |
| [`doc_retriever.rs`](src/doc_retriever.rs) | Uploaded documents mein se relevant chunks retrieve karta hai query ke against. |
| [`pyfmt.rs`](src/pyfmt.rs) | `serde_json::Value` ko Python ke `repr(dict)` jaisa format karta hai, taake CLI output original Python scripts se match kare. |

---

## 5. `src/bin/` — CLI Binaries

Cargo.toml mein 11 binaries define hain. Har ek kisi na kisi original Python
script ka 1:1 port hai:

| Binary | Python Original | Kaam |
|---|---|---|
| **`cli`** | `cli.py` | **Main production CLI.** Subcommands: `build`, `query`, `test`, `doc-upload`, `doc-query`, `doc-intents`. |
| `build_index_root` | root `build_index.py` | FAQ-only index variant (koi unified dictionary/structured states nahi, sirf `faq_embeddings.parquet` + `faqs_metadata.parquet`). |
| `create_mock_data` | `create_mock_data.py` | Test/demo ke liye synthetic centers/doctors/tests data banata hai. |
| `dump_faqs` | `dump_faqs.py` | Excel se FAQs parse karke pehle 5 print karta hai (debug utility). |
| `mprc_4d_engine` | `mprc_4d_engine.py` | "Running 4D Tensor-level RoPE" retrieval experiment — har query token ko har stored token ke against tensor-distance se score karta hai (koi pre-filtering nahi). |
| `mprc_token_engine` | `mprc_token_engine.py` | "Token-level RoPE topology (KNN + votes)" — trigram-based hashing/voting retrieval. |
| `mprc_token_engine_v2` | `mprc_token_engine_v2.py` | v1 ka improved variant, different vote-aggregation. |
| `gen_data` | `paper_eval/gen_data.py` | Paper-evaluation ke liye synthetic reference database (seed=7) generate karta hai. |
| `gen_queries` | `paper_eval/gen_queries.py` | `paper_eval/queries.json` — structured eval queries with expected answers — generate karta hai. |
| `run_eval` | `paper_eval/run_eval.py` | 47 structured queries ke against accuracy + latency measure karta hai. |
| `ablation` | `paper_eval/ablation.py` | 3 resolver variants (Original/Variant A/Variant B) compare karta hai. |
| `run_semantic_eval` | `paper_eval/run_semantic_eval.py` | `MPRCRetriever` ka self-retrieval aur paraphrase-recovery accuracy test karta hai. |

> **Note:** `mprc_4d_engine.rs`, `mprc_token_engine.rs`,
> `mprc_token_engine_v2.rs`, `build_index_root.rs`, `dump_faqs.rs` mein
> ek hardcoded absolute path hai:
> `C:/Users/Huzaifa Ali/Downloads/Agentix FAQ's.xlsx` — ye original
> Python scripts ke experimental/local-only nature ko reflect karta hai,
> production `cli` binary mein aisa nahi hai (wo `--data` flag leta hai).

`src/main.rs` sirf default Cargo `Hello, world!` placeholder hai — asal
entry points `src/bin/*.rs` hain. (Ye vestigial hai, koi `[[bin]]` entry
nahi rakhta explicitly, lekin Cargo auto-detect karke ise bhi `mprc_engine_rs`
naam ki binary bana deta hai — ye system ka hissa nahi hai.)

Note: `src/diffusion_resolver.py` naam ki ek **Python file bhi `src/` ke
andar** maujood hai — ye compile nahi hoti (koi `mod` reference nahi),
sirf original Python resolver ko side-by-side reference ke taur par
rakha gaya hai porting comparison ke liye.

---

## 6. Data Files (Root Directory)

| File | Kya Hai |
|---|---|
| `index.siliq` | Main built index — zip archive containing `unified_dict_metadata.parquet`, `unified_embeddings.parquet`, `state_embeddings.parquet`, aur `synonyms.json` (indexer ke synonym-baking step se, jo WordNet + hardcoded lexical bridges se collision-safe synonyms generate karta hai). `cli build` isko banata hai. |
| `index_config.json` | `cli build` ke liye config — konsi reference tables (`centers_data.parquet`, `doctors_schedule.parquet`, `tests_data.parquet`) index mein shamil honi chahiye, aur unke tags/key-columns. |
| `centers_data.parquet` | Reference table: center names + timings. |
| `doctors_schedule.parquet` | Reference table: doctor names, locations, schedules. |
| `tests_data.parquet` | Reference table: test names + prices. |
| `faq_embeddings.parquet` | FAQ token-level embeddings (`build_index_root` / eval binaries use karte hain). |
| `faqs_metadata.parquet` | FAQ question/answer pairs metadata. |
| `tests_data.parquet` | (same as above) |

### `data/wordnet/`
Princeton WordNet ki **raw database files** (`data.adj`, `data.adv`,
`data.noun`, `data.verb` + corresponding `index.*` files) — `wordnet.rs`
inhe directly read karta hai (koi external WordNet library nahi).

### `paper_eval/`
`queries.json` — structured evaluation queries with `query`, `expected`
(dict of expected extracted fields), aur `category` (jaise
`"valid_center"`). `run_eval`, `ablation` binaries isko consume karte hain.

---

## 7. Usage

```bash
# Build
cargo build --release

# Naya index banayein FAQ Excel se
./target/release/cli.exe build --data "path/to/Agentix FAQ's.xlsx" --outdir . --config index_config.json

# Ek query poochein
./target/release/cli.exe query "What are the timings of your Johar Town center/lab?"

# Built-in test suite chalayein
./target/release/cli.exe test

# Document upload/query (PDF/DOCX/TXT/XLSX)
./target/release/cli.exe doc-upload some.pdf
./target/release/cli.exe doc-query "some question"
./target/release/cli.exe doc-intents

# Evaluation/experiment binaries
./target/release/run_eval.exe
./target/release/ablation.exe
./target/release/run_semantic_eval.exe
```

`api/main.py`'s teen HTTP endpoints (`/api/upload`, `/api/query`,
`/api/intents`) is port mein CLI subcommands ban gaye hain
(`doc-upload`, `doc-query`, `doc-intents`) — koi actual HTTP server nahi
hai.

---

## 8. Dependencies (Cargo.toml)

| Crate | Kaam |
|---|---|
| `csv` | CSV read/write |
| `serde` / `serde_json` | Serialization, JSON handling |
| `zip` | `.siliq` archive read/write |
| `parquet` + `arrow` | Parquet file I/O (columnar data storage) |
| `calamine` | Excel (`.xlsx`) reading |
| `rust_xlsxwriter` | Excel writing |
| `quick-xml` | DOCX internal XML parsing |
| `pdf-extract` | PDF text extraction |
| `rand` | Randomization (doc retriever sampling) |
| `regex` | Pattern matching |
| `indexmap` | Order-preserving hashmap (token engines) |

---

## 9. Verified Accuracy (vs. Python Original)

README ke mutabiq, Rust port ko fresh-built data par Python se cross-check
kiya gaya:

- `cli test` — Python ke bilkul identical tagged streams/resolved states.
- `run_eval` (47 structured queries): **36/47**, bit-identical to Python.
- `ablation` (3 resolver variants): **26/47, 36/47, 36/47**, bit-identical.
- `run_semantic_eval`: **27/27 self-retrieval**, **32/32 paraphrase
  recovery**, bit-identical (isme WordNet ka `derivationally_related_forms()`
  pointer relation implement karna zaroori tha).

## 10. Known Simplifications

- **WordNet morphology**: `has_synsets()` sirf exact index-file lookup karta
  hai, `morphy()`-style inflectional normalization (jaise plural→singular
  retry) nahi karta. Practically rarely matters kyunke tokenizer ka
  compound-splitter mostly raw substrings test karta hai.
- **No HTTP layer**: document upload/query/intents CLI subcommands hain,
  server nahi — ye is port ka explicit scope tha.
