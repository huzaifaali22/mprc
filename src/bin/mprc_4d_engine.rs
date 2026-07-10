// Ported from mprc_4d_engine.py — "RUNNING 4D TENSOR-LEVEL RoPE": unlike the
// other engines, this one does NOT pre-filter by exact token_str match; it
// scores every query token against every stored token's 4D tensor distance.

use mprc_engine_rs::mprc_math::{get_4d_tensor, STRIDE_X, TAU};
use mprc_engine_rs::parquet_io::{self, Table};
use mprc_engine_rs::tokenizer::{get_tokens_simple, hash_word};
use std::collections::{HashMap, HashSet};

fn get_idf_energy(word: &str, doc_freqs: &HashMap<String, HashSet<i64>>, num_faqs: usize) -> f64 {
    let df = doc_freqs.get(word).map(|s| s.len()).unwrap_or(1);
    (num_faqs as f64 / df as f64).ln() + 1.0
}

fn mprc_retrieve(
    query_text: &str,
    embeddings: &Table,
    doc_freqs: &HashMap<String, HashSet<i64>>,
    num_faqs: usize,
    max_shift_dist: i64,
) -> usize {
    let tokens = get_tokens_simple(query_text);
    let mut votes = vec![0.0f64; num_faqs];

    for (n, word) in tokens.iter().enumerate() {
        let theta = hash_word(word);
        let theta_n = (theta + n as i64).rem_euclid(TAU);
        let sin_val = theta_n * STRIDE_X;
        let q_tensor = get_4d_tensor(sin_val);
        let word_energy = get_idf_energy(word, doc_freqs, num_faqs);

        for row in 0..embeddings.num_rows {
            let dist: i64 = (0..4)
                .map(|k| (embeddings.row_i64(&format!("q_sin_{}", k), row) - q_tensor[k]).abs())
                .sum();
            if dist <= max_shift_dist {
                let fid = embeddings.row_i64("faq_id", row) as usize;
                if fid < votes.len() {
                    let structural_alignment = (max_shift_dist - dist + 1) as f64;
                    votes[fid] += structural_alignment * word_energy;
                }
            }
        }
    }

    (0..num_faqs).max_by(|&a, &b| votes[a].partial_cmp(&votes[b]).unwrap()).unwrap_or(0)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let faqs_df = parquet_io::read_parquet("faqs_metadata.parquet")?;
    let num_faqs = faqs_df.num_rows;
    let embeddings = parquet_io::read_parquet("faq_embeddings.parquet")?;

    let mut doc_freqs: HashMap<String, HashSet<i64>> = HashMap::new();
    if let Some(tokens) = embeddings.get_utf8("token_str") {
        for (i, t) in tokens.iter().enumerate() {
            if let Some(t) = t {
                doc_freqs.entry(t.clone()).or_default().insert(embeddings.row_i64("faq_id", i));
            }
        }
    }

    println!("--- RUNNING 4D TENSOR-LEVEL RoPE ---");

    let mut hits = 0;
    for i in 0..num_faqs {
        let q = faqs_df.row_str("q", i);
        let a = faqs_df.row_str("a", i);
        let top = mprc_retrieve(&q, &embeddings, &doc_freqs, num_faqs, 15);
        if faqs_df.row_str("a", top) == a {
            hits += 1;
        }
    }
    println!("TEST 1 (Self-Retrieval): {}/{} Exact Matches", hits, num_faqs);

    let target_idx = (0..num_faqs).find(|&i| faqs_df.row_str("q", i).to_lowercase().contains("kidney"));
    if let Some(target_idx) = target_idx {
        let target_answer = faqs_df.row_str("a", target_idx);
        let paras = [
            "Could you please tell me which tests are done for the kidneys?",
            "which tests are done for kidney?",
            "what kidney tests do you offer",
            "tests for the kidneys please",
        ];

        println!("\nTEST 2 (Paraphrase Recovery)");
        for p in paras {
            let top = mprc_retrieve(p, &embeddings, &doc_freqs, num_faqs, 15);
            let found = faqs_df.row_str("a", top);
            let correct = found == target_answer;
            let preview: String = found.chars().take(20).collect();
            println!(
                "  Query: '{}' \n  -> {} (Found: {}...)",
                p,
                if correct { "CORRECT" } else { "WRONG" },
                preview
            );
        }
    } else {
        println!("Could not find target.");
    }

    Ok(())
}
