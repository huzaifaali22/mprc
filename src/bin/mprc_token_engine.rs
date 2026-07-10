// Ported from mprc_token_engine.py — "TOKEN-LEVEL RoPE TOPOLOGY (KNN+VOTES)"

use indexmap::IndexMap;
use mprc_engine_rs::mprc_math::{STRIDE_X, STRIDE_Y, TAU};
use mprc_engine_rs::tokenizer::{get_trigrams, hash_trigram};
use mprc_engine_rs::xlsx_io::{self, Faq};

const FAQ_XLSX_PATH: &str = "C:/Users/Huzaifa Ali/Downloads/Agentix FAQ's.xlsx";

fn mprc_retrieve(
    query_text: &str,
    sin_database: &IndexMap<i64, Vec<(usize, i64)>>,
    num_faqs: usize,
    k_tokens: usize,
    k_answers: usize,
) -> Vec<usize> {
    let trigrams = get_trigrams(query_text);
    let mut votes = vec![0.0f64; num_faqs];

    for (n, tg) in trigrams.iter().enumerate() {
        let theta = hash_trigram(tg);
        let theta_n = (theta + n as i64).rem_euclid(TAU);
        let sin_q = theta_n * STRIDE_X;

        let mut distances: Vec<(i64, usize)> = Vec::new();
        for (&sin_t, matches) in sin_database.iter() {
            let dist = (sin_q - sin_t).abs();
            for &(faq_id, _cos_t) in matches {
                distances.push((dist, faq_id));
            }
        }
        distances.sort_by_key(|d| d.0);

        for &(dist, faq_id) in distances.iter().take(k_tokens) {
            votes[faq_id] += 1.0 / (1.0 + dist as f64);
        }
    }

    let mut ranked: Vec<usize> = (0..num_faqs).collect();
    ranked.sort_by(|&a, &b| votes[b].partial_cmp(&votes[a]).unwrap());
    ranked.truncate(k_answers);
    ranked
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("1. Loading FAQs from Downloads...");
    let faqs: Vec<Faq> = xlsx_io::read_faqs(FAQ_XLSX_PATH)?;
    println!("Found {} QA pairs.", faqs.len());

    let mut sin_database: IndexMap<i64, Vec<(usize, i64)>> = IndexMap::new();
    for (faq_id, faq) in faqs.iter().enumerate() {
        let trigrams = get_trigrams(&faq.q);
        for (m, tg) in trigrams.iter().enumerate() {
            let theta = hash_trigram(tg);
            let theta_m = (theta + m as i64).rem_euclid(TAU);
            let sin_t = theta_m * STRIDE_X;
            let cos_t = theta_m * STRIDE_Y;
            sin_database.entry(sin_t).or_default().push((faq_id, cos_t));
        }
    }

    println!("\n--- RUNNING TOKEN-LEVEL RoPE TOPOLOGY (KNN+VOTES) ---");

    let mut hits = 0;
    for faq in &faqs {
        let top = mprc_retrieve(&faq.q, &sin_database, faqs.len(), 3, 1);
        if let Some(&id) = top.first() {
            if faqs[id].a == faq.a {
                hits += 1;
            }
        }
    }
    println!("TEST 1 (Self-Retrieval): {}/{} Exact Matches", hits, faqs.len());

    if let Some(target_idx) = faqs.iter().position(|f| f.q.to_lowercase().contains("kidney")) {
        let target_answer = faqs[target_idx].a.clone();
        let paras = [
            "Could you please tell me which tests are done for the kidneys?",
            "which tests are done for kidney?",
            "what kidney tests do you offer",
            "tests for the kidneys please",
        ];

        println!("\nTEST 2 (Paraphrase Recovery) Target Answer: '{}...'", &target_answer.chars().take(40).collect::<String>());
        for p in paras {
            let top = mprc_retrieve(p, &sin_database, faqs.len(), 3, 1);
            let found = top.first().map(|&id| faqs[id].a.clone()).unwrap_or_default();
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
