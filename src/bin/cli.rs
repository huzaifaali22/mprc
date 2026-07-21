// Ported from cli.py — the main production CLI (build / query / test).

use mprc_engine_rs::diffusion_resolver::TopologicalDiffusionResolver;
use mprc_engine_rs::doc_indexer::ingest_document;
use mprc_engine_rs::doc_retriever::DocumentRetriever;
use mprc_engine_rs::indexer::build_index;
use mprc_engine_rs::pyfmt::python_dict_repr;
use mprc_engine_rs::stream_tagger::TopologicalStreamTagger;
use mprc_engine_rs::wordnet::WordNet;
use std::env;
use std::process::exit;

fn get_flag(args: &[String], flag: &str) -> Option<String> {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).cloned()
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

            let faq_match = blocks
                .iter()
                .filter(|b| b.obj.type_ == "INTENT")
                .max_by(|a, b| a.score.partial_cmp(&b.score).unwrap());
            if let Some(block) = faq_match {
                if let Some(classification) = &block.obj.classification {
                    println!("\n--- Classification ---");
                    println!("{}", classification);
                }
            }

            // Which section to show depends on whether the matched FAQ has an
            // external_ref: present -> the answer is data-driven, so show the
            // resolved state and hide the canned FAQ text; missing -> there's
            // no structured lookup behind it, so show the canned answer and
            // hide diffusion resolution. With no FAQ match at all there's no
            // canned answer to show either way, so diffusion resolution wins.
            let has_external_ref = faq_match
                .and_then(|b| b.obj.external_ref.as_deref())
                .map(|s| !s.trim().is_empty())
                .unwrap_or(false);

            if faq_match.is_none() || has_external_ref {
                println!("\n--- DIFFUSION RESOLUTION ---");
                match resolver.resolve(&blocks, &wn) {
                    Some(state) => println!("-> Resonant Database State: {}", python_dict_repr(&state)),
                    None => println!("-> No dynamic state resolved."),
                }
            } else if let Some(block) = faq_match {
                if let Some(answer) = &block.obj.raw_answer {
                    println!("\n--- FAQ ANSWER ---");
                    println!("{}", answer);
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
