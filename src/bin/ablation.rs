// Ported from paper_eval/ablation.py

use mprc_engine_rs::diffusion_resolver::TopologicalDiffusionResolver;
use mprc_engine_rs::stream_tagger::TopologicalStreamTagger;
use mprc_engine_rs::wordnet::WordNet;

fn is_correct(result: &Option<serde_json::Value>, expected: &serde_json::Value) -> bool {
    if expected.is_null() {
        return result.is_none();
    }
    let Some(result) = result else { return false };
    let serde_json::Value::Object(exp_map) = expected else { return false };
    exp_map.iter().all(|(k, v)| result.get(k) == Some(v))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let wn = WordNet::load("data/wordnet");
    let tagger = TopologicalStreamTagger::new(".", &wn)?;
    let resolver = TopologicalDiffusionResolver::new(".")?;

    let content = std::fs::read_to_string("paper_eval/queries.json")?;
    let queries: Vec<serde_json::Value> = serde_json::from_str(&content)?;

    println!("====================================");
    println!("      ABLATION STUDY ANALYSIS");
    println!("====================================");

    let variants: [(&str, fn(&TopologicalDiffusionResolver, &[mprc_engine_rs::stream_tagger::Block], &WordNet) -> Option<serde_json::Value>); 3] = [
        ("Variant A (Original argmin)", TopologicalDiffusionResolver::resolve_variant_a),
        ("Variant B (Lexical Only)", TopologicalDiffusionResolver::resolve_variant_b),
        ("Variant C (Full 3-Layer resolver)", TopologicalDiffusionResolver::resolve),
    ];

    for (name, resolve_fn) in variants {
        let mut correct = 0;
        for q in &queries {
            let query_text = q["query"].as_str().unwrap_or_default();
            let expected = &q["expected"];
            let blocks = tagger.search_blocks(query_text, &wn);
            let result = resolve_fn(&resolver, &blocks, &wn);
            if is_correct(&result, expected) {
                correct += 1;
            }
        }
        let pct = correct as f64 / queries.len() as f64 * 100.0;
        println!("{:<35}: {}/{} ({:.1}%)", name, correct, queries.len(), pct);
    }
    println!("====================================\n");

    Ok(())
}
