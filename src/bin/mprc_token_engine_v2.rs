// Ported from mprc_token_engine_v2.py

use indexmap::IndexMap;
use mprc_engine_rs::mprc_math::{STRIDE_X, TAU};
use mprc_engine_rs::tokenizer::{get_trigrams, hash_trigram};
use mprc_engine_rs::xlsx_io::{self, Faq};

const FAQ_XLSX_PATH: &str = "C:/Users/Huzaifa Ali/Downloads/Agentix FAQ's.xlsx";

fn mprc_retrieve(
    query_text: &str,
    sin_database: &IndexMap<i64, Vec<usize>>,
    num_faqs: usize,
    max_shift: i64,
    k_answers: usize,
) -> Vec<usize> {
    let trigrams = get_trigrams(query_text);
    let mut votes = vec![0.0f64; num_faqs];

    for (n, tg) in trigrams.iter().enumerate() {
        let theta = hash_trigram(tg);
        let theta_n = (theta + n as i64).rem_euclid(TAU);
        let sin_q = theta_n * STRIDE_X;

        for (&sin_t, matches) in sin_database.iter() {
            let dist = (sin_q - sin_t).abs();
            if dist <= max_shift {
                let energy = (max_shift - dist + 1) as f64;
                for &faq_id in matches {
                    votes[faq_id] += energy;
                }
            }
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

    let mut sin_database: IndexMap<i64, Vec<usize>> = IndexMap::new();
    for (faq_id, faq) in faqs.iter().enumerate() {
        let trigrams = get_trigrams(&faq.q);
        for (m, tg) in trigrams.iter().enumerate() {
            let theta = hash_trigram(tg);
            let theta_m = (theta + m as i64).rem_euclid(TAU);
            let sin_t = theta_m * STRIDE_X;
            sin_database.entry(sin_t).or_default().push(faq_id);
        }
    }

    let mut hits = 0;
    for faq in &faqs {
        let top = mprc_retrieve(&faq.q, &sin_database, faqs.len(), 15, 1);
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

        println!("\nTEST 2 (Paraphrase Recovery)");
        for p in paras {
            let top = mprc_retrieve(p, &sin_database, faqs.len(), 15, 1);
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
        println!("Could not find the 'kidney' question in the loaded Excel file.");
    }

    Ok(())
}
