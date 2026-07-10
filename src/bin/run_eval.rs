// Ported from paper_eval/run_eval.py

use mprc_engine_rs::diffusion_resolver::TopologicalDiffusionResolver;
use mprc_engine_rs::stream_tagger::TopologicalStreamTagger;
use mprc_engine_rs::wordnet::WordNet;
use std::collections::HashMap;
use std::time::Instant;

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

    let mut correct_by_cat: HashMap<String, usize> = HashMap::new();
    let mut total_by_cat: HashMap<String, usize> = HashMap::new();
    let mut latencies: Vec<f64> = Vec::new();
    let mut cat_order: Vec<String> = Vec::new();

    for (idx, q) in queries.iter().enumerate() {
        let query_text = q["query"].as_str().unwrap_or_default();
        let expected = &q["expected"];
        let cat = q["category"].as_str().unwrap_or_default().to_string();

        if !total_by_cat.contains_key(&cat) {
            cat_order.push(cat.clone());
        }
        *total_by_cat.entry(cat.clone()).or_insert(0) += 1;

        let start = Instant::now();
        let blocks = tagger.search_blocks(query_text, &wn);
        let result = resolver.resolve(&blocks, &wn);
        let latency_ms = start.elapsed().as_secs_f64() * 1000.0;
        latencies.push(latency_ms);

        let ok = is_correct(&result, expected);
        if ok {
            *correct_by_cat.entry(cat.clone()).or_insert(0) += 1;
        } else {
            println!("FAILED query {} [{}]: '{}'", idx, cat, query_text);
            println!("  Expected: {}", expected);
            println!("  Got:      {:?}", result);
        }
    }

    println!("\n====================================");
    println!("      MPRC EVALUATION RESULTS");
    println!("====================================");

    let mut total_correct = 0;
    let mut total_queries = 0;
    for cat in &cat_order {
        let corr = *correct_by_cat.get(cat).unwrap_or(&0);
        let tot = *total_by_cat.get(cat).unwrap_or(&0);
        let pct = corr as f64 / tot as f64 * 100.0;
        println!("Category {:<15}: {}/{} ({:.1}%)", cat, corr, tot, pct);
        total_correct += corr;
        total_queries += tot;
    }

    let avg_latency = latencies.iter().sum::<f64>() / latencies.len() as f64;
    let overall_pct = total_correct as f64 / total_queries as f64 * 100.0;
    println!("------------------------------------");
    println!("Overall Accuracy : {}/{} ({:.1}%)", total_correct, total_queries, overall_pct);
    println!("Average Latency  : {:.2} ms/query", avg_latency);
    println!("====================================\n");

    Ok(())
}
