// Ported from cli.py — the main production CLI (build / query / test).

use mprc_engine_rs::diffusion_resolver::TopologicalDiffusionResolver;
use mprc_engine_rs::doc_indexer::ingest_document;
use mprc_engine_rs::doc_retriever::DocumentRetriever;
use mprc_engine_rs::extractor::format_template;
use mprc_engine_rs::indexer::build_index;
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

            println!("\n--- DIFFUSION RESOLUTION ---");
            let state = resolver.resolve(&blocks, &wn);
            match &state {
                Some(s) => println!("-> Resonant Database State: {}", python_dict_repr(s)),
                None => println!("-> No dynamic state resolved."),
            }

            let field_answer = state.as_ref().and_then(|s| resolve_field_answer(&text, s));
            if let Some(answer) = field_answer {
                println!("\n--- FAQ ANSWER ---");
                println!("{}", answer);
            } else {
                let faq_match = blocks
                    .iter()
                    .filter(|b| b.obj.type_ == "INTENT")
                    .max_by(|a, b| a.score.partial_cmp(&b.score).unwrap());
                if let Some(block) = faq_match {
                    if let Some(answer) = &block.obj.raw_answer {
                        println!("\n--- FAQ ANSWER ---");
                        println!("{}", answer);
                    }
                }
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
