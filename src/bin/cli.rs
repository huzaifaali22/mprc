// Ported from cli.py — the main production CLI (build / query / test).

use mprc_engine_rs::diffusion_resolver::TopologicalDiffusionResolver;
use mprc_engine_rs::doc_indexer::ingest_document;
use mprc_engine_rs::doc_retriever::DocumentRetriever;
use mprc_engine_rs::extractor::format_template;
use mprc_engine_rs::indexer::{build_index, IndexConfig};
use mprc_engine_rs::parquet_io;
use mprc_engine_rs::pyfmt::python_dict_repr;
use mprc_engine_rs::stream_tagger::TopologicalStreamTagger;
use mprc_engine_rs::wordnet::WordNet;
use std::collections::HashMap;
use std::env;
use std::process::exit;

fn get_flag(args: &[String], flag: &str) -> Option<String> {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).cloned()
}

fn value_to_str(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Array(arr) => arr.iter().map(value_to_str).collect::<Vec<_>>().join(", "),
        serde_json::Value::Null => String::new(),
        other => other.to_string(),
    }
}

/// Picks just the field the query actually asked about out of a fully
/// resolved reference-table row (e.g. doctors_data.parquet's whole record),
/// so "what is the fee of X" answers with the fee, not the entire row.
const FIELD_TEMPLATES: &[(&[&str], &str, &str)] = &[
    (&["fee", "price", "cost", "charge"], "fee", "The fee for {doctor_name} is {fee}."),
    (&["day", "days", "available", "schedule"], "days", "{doctor_name} is available on {days}."),
    (&["timing", "time", "hours"], "timing", "The timings for {doctor_name} are {timing}."),
    (&["speciality", "specialty", "expert", "expertise"], "specialty", "{doctor_name}'s specialty is {specialty}."),
];

fn resolve_field_answer(query_text: &str, state: &serde_json::Value) -> Option<String> {
    let serde_json::Value::Object(map) = state else { return None };
    let q = query_text.to_lowercase();

    let format_dict: HashMap<String, String> =
        map.iter().map(|(k, v)| (k.clone(), value_to_str(v))).collect();

    for (keywords, required_field, template) in FIELD_TEMPLATES {
        if keywords.iter().any(|kw| q.contains(kw)) && format_dict.contains_key(*required_field) {
            if let Ok(answer) = format_template(template, &format_dict) {
                return Some(answer);
            }
        }
    }
    None
}

/// Looks up a hash_word-derived timing_code in timing_codes.parquet and
/// returns its display text (e.g. "11" -> "7:00 AM - 12:00 AM").
fn lookup_timing_text(code: &str, data_dir: &str) -> Option<String> {
    let codes = parquet_io::read_parquet(&format!("{}/timing_codes.parquet", data_dir)).ok()?;
    for row in 0..codes.num_rows {
        if codes.row_str("timing_code", row) == code {
            return Some(codes.row_str("timing_text", row));
        }
    }
    None
}

/// Replaces a resolved state's raw timing code(s) with their translated
/// display text, so the printed DIFFUSION RESOLUTION state shows the actual
/// time instead of the opaque hash code. Handles every shape that shows up in
/// practice: branches' singular `timing_code` field (renamed to
/// `branch_timing`), doctors' `timings` list field (decoded in place, same
/// key), and services_data.parquet's singular `timing` string field (also
/// decoded in place) — all share the same timing_codes.parquet lookup.
fn translate_state_timing_code(state: &mut serde_json::Value, data_dir: &str) {
    let serde_json::Value::Object(map) = state else { return };

    if let Some(code) = map.get("timing_code").and_then(|v| v.as_str()).map(String::from) {
        if let Some(text) = lookup_timing_text(&code, data_dir) {
            map.remove("timing_code");
            map.insert("branch_timing".to_string(), serde_json::Value::String(text));
        }
    }

    if let Some(codes) = map.get("timings").and_then(|v| v.as_array()).cloned() {
        let decoded: Vec<serde_json::Value> = codes
            .iter()
            .filter_map(|v| v.as_i64())
            .map(|code| match lookup_timing_text(&code.to_string(), data_dir) {
                Some(text) => serde_json::Value::String(text),
                None => serde_json::Value::Number(code.into()),
            })
            .collect();
        map.insert("timings".to_string(), serde_json::Value::Array(decoded));
    }

    if let Some(code) = map.get("timing").and_then(|v| v.as_str()).map(String::from) {
        if let Some(text) = lookup_timing_text(&code, data_dir) {
            map.insert("timing".to_string(), serde_json::Value::String(text));
        }
    }
}

/// Maps a reference table's parquet filename (as named in a FAQ's own
/// `external_ref.reference_table`) to the `state_name` index_config.json
/// registered it under, so the matched FAQ can tell the diffusion resolver
/// exactly which state table is authoritative for its answer — instead of
/// the resolver having to guess among tables that tie on generic entity
/// overlap (e.g. a query mentioning both an unrelated test name and a city).
fn state_name_for_file(config_path: &str, filename: &str) -> Option<String> {
    let content = std::fs::read_to_string(config_path).ok()?;
    let config: IndexConfig = serde_json::from_str(&content).ok()?;
    config.reference_tables.into_iter().find(|t| t.file == filename).map(|t| t.state_name)
}

/// If the matched FAQ has an ExternalRef and the diffusion resolver found a
/// matching database row, fills the ExternalRef's response_template with
/// that row's values (mapping each lookup_column to its paired
/// target_column) — giving an answer like "The timings for Awan Town branch
/// are 7:00 AM - 11:00 PM." instead of the FAQ's generic static text.
fn render_dynamic_answer(state: &Option<serde_json::Value>, external_ref: &Option<String>, data_dir: &str) -> Option<String> {
    let state = state.as_ref()?;
    let ext_ref: serde_json::Value = serde_json::from_str(external_ref.as_ref()?).ok()?;
    let lookup_columns: Vec<String> = ext_ref.get("lookup_columns")?.as_array()?.iter().filter_map(|v| v.as_str().map(String::from)).collect();
    let target_columns: Vec<String> = ext_ref.get("target_columns")?.as_array()?.iter().filter_map(|v| v.as_str().map(String::from)).collect();
    let template = ext_ref.get("response_template")?.as_str()?;

    let serde_json::Value::Object(state_map) = state else { return None };
    let mut values: HashMap<String, String> = HashMap::new();
    for (k, v) in state_map {
        if let Some(s) = v.as_str() {
            values.insert(k.clone(), s.to_string());
        }
    }

    // Branches store a hash_word-derived timing_code instead of the repeated
    // raw timing text; translate it via timing_codes.parquet before filling
    // the template, so {branch_timing} still resolves to the display text.
    if let Some(code) = values.get("timing_code").cloned() {
        if let Some(text) = lookup_timing_text(&code, data_dir) {
            values.insert("branch_timing".to_string(), text);
        }
    }

    for (lookup_col, target_col) in lookup_columns.iter().zip(target_columns.iter()) {
        if let Some(v) = values.get(target_col).cloned() {
            values.insert(lookup_col.clone(), v);
        }
    }

    format_template(template, &values).ok()
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let wn = WordNet::load("data/wordnet");

    match args.get(1).map(String::as_str) {
        Some("build") => {
            let Some(data) = get_flag(&args, "--data") else {
                eprintln!("--data is required");
                exit(1);
            };
            let outdir = get_flag(&args, "--outdir").unwrap_or_else(|| ".".to_string());
            let config = get_flag(&args, "--config").unwrap_or_else(|| "index_config.json".to_string());

            println!("--- MPRC 4D ENGINE: UNIFIED INDEX BUILDER ---");
            if let Err(e) = build_index(&data, &outdir, &config, &wn) {
                eprintln!("Error: {}", e);
                exit(1);
            }
        }

        Some("query") => {
            let Some(text) = args.get(2).cloned() else {
                eprintln!("Usage: cli query \"<text>\"");
                exit(1);
            };
            let data = get_flag(&args, "--data").unwrap_or_else(|| ".".to_string());

            let tagger = match TopologicalStreamTagger::new(&data, &wn) {
                Ok(t) => t,
                Err(_) => {
                    println!("Error: Unified Parquet index not found in {}. Run 'build' first.", data);
                    exit(1);
                }
            };
            let resolver = match TopologicalDiffusionResolver::new(&data) {
                Ok(r) => r,
                Err(_) => {
                    println!("Error: Unified Parquet index not found in {}. Run 'build' first.", data);
                    exit(1);
                }
            };

            println!("\nRAW QUERY: '{}'", text);
            let blocks = tagger.search_blocks(&text, &wn);
            let tagged_stream = tagger.emit_tagged_stream(&text, &blocks);

            println!("\n--- TOPOLOGICAL NER STREAM ---");
            println!("{}", tagged_stream);

            // Determined before resolving diffusion state: if the matched
            // FAQ declares its own reference table, that's passed in as a
            // hint so the resolver doesn't have to guess among tables that
            // tie on generic entity overlap (see state_name_for_file).
            let faq_match = blocks
                .iter()
                .filter(|b| b.obj.type_ == "INTENT")
                .max_by(|a, b| a.score.partial_cmp(&b.score).unwrap());

            let config_path = get_flag(&args, "--config").unwrap_or_else(|| "index_config.json".to_string());
            let preferred_table = faq_match.and_then(|block| {
                let ext_ref: serde_json::Value = serde_json::from_str(block.obj.external_ref.as_ref()?).ok()?;
                let filename = ext_ref.get("reference_table")?.as_str()?;
                state_name_for_file(&config_path, filename)
            });

            println!("\n--- Classification ---");
            match faq_match.and_then(|block| block.obj.classification.clone()) {
                Some(c) => println!("{}", c),
                None => println!("(none)"),
            }

            println!("\n--- DIFFUSION RESOLUTION ---");
            let mut state = resolver.resolve_with_hint(&blocks, &wn, preferred_table.as_deref());
            if let Some(s) = &mut state {
                translate_state_timing_code(s, &data);
            }
            match &state {
                Some(s) => println!("-> Resonant Database State: {}", python_dict_repr(s)),
                None => println!("-> No dynamic state resolved."),
            }

            // Three answer strategies, tried in order of specificity:
            //  1. render_dynamic_answer: the matched FAQ's own external_ref
            //     response_template, filled from the resolved state (powers
            //     the branch-timing/x-ray/discount/vaccine/home-care FAQs).
            //  2. resolve_field_answer: keyword-driven single-field answers
            //     (fee/days/timing/specialty) off a generic resolved row.
            //  3. the matched FAQ's static raw_answer as a last resort.
            let answer = faq_match
                .and_then(|block| render_dynamic_answer(&state, &block.obj.external_ref, &data))
                .or_else(|| state.as_ref().and_then(|s| resolve_field_answer(&text, s)))
                .or_else(|| faq_match.and_then(|block| block.obj.raw_answer.clone()));

            if let Some(answer) = answer {
                println!("\n--- FAQ ANSWER ---");
                println!("{}", answer);
            }
        }

        Some("test") => {
            let data = get_flag(&args, "--data").unwrap_or_else(|| ".".to_string());

            let tagger = match TopologicalStreamTagger::new(&data, &wn) {
                Ok(t) => t,
                Err(_) => {
                    println!("Error: Unified Parquet index not found in {}. Run 'build' first.", data);
                    exit(1);
                }
            };
            let resolver = match TopologicalDiffusionResolver::new(&data) {
                Ok(r) => r,
                Err(_) => {
                    println!("Error: Unified Parquet index not found in {}. Run 'build' first.", data);
                    exit(1);
                }
            };

            println!("\n--- MPRC 4D ENGINE: DIFFUSION TEST SUITE ---");
            let queries = [
                "What are the timings of your Johar Town center/lab.",
                "Want to perform Ultrasound/ Are you doing in your lab? Doctor Smith at Johar Town?",
                "Can I get a Blood Test done by Doctor Khan at Gulberg?",
            ];

            for p in queries {
                println!("\nRAW QUERY: '{}'", p);
                let blocks = tagger.search_blocks(p, &wn);
                let tagged_stream = tagger.emit_tagged_stream(p, &blocks);
                println!("TAGGED   : '{}'", tagged_stream);

                if let Some(state) = resolver.resolve(&blocks, &wn) {
                    println!("DIFFUSED STATE -> {}", python_dict_repr(&state));
                }
            }
        }

        // The following three mirror api/main.py's /api/upload, /api/query,
        // /api/intents endpoints as CLI commands (no HTTP server, per scope).
        Some("doc-upload") => {
            let Some(file) = args.get(2).cloned() else {
                eprintln!("Usage: cli doc-upload <file> [--data .]");
                exit(1);
            };
            let data = get_flag(&args, "--data").unwrap_or_else(|| ".".to_string());
            match ingest_document(&file, &data, &wn) {
                Ok(n) => println!("Ingested {} paragraphs from {} into Siliq Ring.", n, file),
                Err(e) => {
                    eprintln!("Error: {}", e);
                    exit(1);
                }
            }
        }

        Some("doc-query") => {
            let Some(text) = args.get(2).cloned() else {
                eprintln!("Usage: cli doc-query \"<text>\" [--data .]");
                exit(1);
            };
            let data = get_flag(&args, "--data").unwrap_or_else(|| ".".to_string());
            match DocumentRetriever::new(&data, &wn) {
                Ok(retriever) => {
                    let results = retriever.retrieve(&text, &wn, 400);
                    if results.is_empty() {
                        println!("No results.");
                    }
                    for r in results {
                        println!("[{:.4}] {} :: {}", r.score, r.tag, r.text);
                    }
                }
                Err(e) => {
                    eprintln!("Error: {}", e);
                    exit(1);
                }
            }
        }

        Some("doc-intents") => {
            let data = get_flag(&args, "--data").unwrap_or_else(|| ".".to_string());
            match DocumentRetriever::new(&data, &wn) {
                Ok(retriever) => {
                    for c in retriever.get_topological_centroids(3) {
                        println!("[{}] {} :: {}", c.id, c.tag, c.text);
                    }
                }
                Err(e) => {
                    eprintln!("Error: {}", e);
                    exit(1);
                }
            }
        }

        _ => {
            println!("MPRC 4D RoPE Discrete Retrieval Engine (Rust)");
            println!("Usage:");
            println!("  cli build --data <path.xlsx> [--outdir .] [--config index_config.json]");
            println!("  cli query \"<text>\" [--data .]");
            println!("  cli test [--data .]");
            println!("  cli doc-upload <file> [--data .]");
            println!("  cli doc-query \"<text>\" [--data .]");
            println!("  cli doc-intents [--data .]");
        }
    }
}
