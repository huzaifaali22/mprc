// Ported from mprc_engine/retriever.py (MPRCRetriever — IDF-weighted lexical
// search plus a VSA "semantic" open-vocabulary search mode).

use crate::extractor::TopologicalExtractor;
use crate::mprc_math::{get_4d_tensor, STRIDE_X, TAU};
use crate::parquet_io::{self, Table};
use crate::siliq;
use crate::tokenizer::{self, hash_word};
use crate::wordnet::WordNet;
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::path::Path;

#[derive(Clone)]
pub struct FaqRow {
    pub q: String,
    pub a: String,
    pub external_ref: Option<String>,
}

const ACTION_KEYWORDS: &[&str] = &[
    "done", "perform", "do", "timing", "time", "price", "cost", "rate", "book", "appointmnet",
    "schedule", "available", "status", "offer", "provide", "have", "get", "scan", "scans",
    "report", "reporting", "want", "need", "take", "provid", "know",
];

fn role_stride(role: &str) -> i64 {
    match role {
        "action" => 3,
        "test" => 5,
        "location" => 7,
        "consultant" => 9,
        _ => 11,
    }
}

pub struct MPRCRetriever {
    faqs: Vec<FaqRow>,
    embeddings: Table,
    token_index: HashMap<String, Vec<usize>>,
    idf_map: HashMap<String, f64>,
    token_roles: HashMap<String, String>,
    synonyms: HashMap<String, String>,
}

impl MPRCRetriever {
    pub fn new(data_dir: &str, wn: &WordNet) -> Result<Self, Box<dyn Error>> {
        let faqs_df = parquet_io::read_parquet(&format!("{}/faqs_metadata.parquet", data_dir))?;
        let mut faqs = Vec::new();
        for row in 0..faqs_df.num_rows {
            faqs.push(FaqRow {
                q: faqs_df.row_str("q", row),
                a: faqs_df.row_str("a", row),
                external_ref: faqs_df.get_utf8("external_ref").and_then(|v| v.get(row)).and_then(|o| o.clone()),
            });
        }
        let num_faqs = faqs.len();

        let embeddings = parquet_io::read_parquet(&format!("{}/faq_embeddings.parquet", data_dir))?;
        let mut token_index: HashMap<String, Vec<usize>> = HashMap::new();
        let mut token_faqids: HashMap<String, HashSet<i64>> = HashMap::new();
        if let Some(tokens) = embeddings.get_utf8("token_str") {
            for (i, t) in tokens.iter().enumerate() {
                if let Some(t) = t {
                    token_index.entry(t.clone()).or_default().push(i);
                    token_faqids
                        .entry(t.clone())
                        .or_default()
                        .insert(embeddings.row_i64("faq_id", i));
                }
            }
        }

        let idf_map: HashMap<String, f64> = token_faqids
            .iter()
            .map(|(w, ids)| (w.clone(), (num_faqs as f64 / ids.len() as f64).ln() + 1.0))
            .collect();

        // NOTE: mirrors retriever.py exactly, including its check for a *loose*
        // unified_dict_metadata.parquet file — which indexer.py's build_index
        // actually zips into index.siliq and deletes, so this branch is
        // typically a no-op unless that file was manually extracted.
        let mut token_roles: HashMap<String, String> = HashMap::new();
        let dict_path = format!("{}/unified_dict_metadata.parquet", data_dir);
        if Path::new(&dict_path).exists() {
            if let Ok(table) = parquet_io::read_parquet(&dict_path) {
                for row in 0..table.num_rows {
                    let tag = table.row_str("tag", row);
                    let text = table.row_str("text", row);
                    if !tag.is_empty() {
                        let role = tag.replace(['[', ']'], "").to_lowercase();
                        for tok in tokenizer::get_tokens(&text, wn) {
                            token_roles.insert(tok, role.clone());
                        }
                    }
                }
            }
        }

        let mut synonyms: HashMap<String, String> = HashMap::new();
        let synonyms_path = format!("{}/synonyms.json", data_dir);
        if Path::new(&synonyms_path).exists() {
            if let Ok(content) = std::fs::read_to_string(&synonyms_path) {
                synonyms = serde_json::from_str(&content).unwrap_or_default();
            }
        } else {
            let siliq_path = format!("{}/index.siliq", data_dir);
            if Path::new(&siliq_path).exists() {
                if let Some(bytes) = siliq::read_member_bytes(&siliq_path, "synonyms.json") {
                    if let Ok(content) = String::from_utf8(bytes) {
                        synonyms = serde_json::from_str(&content).unwrap_or_default();
                    }
                }
            }
        }

        Ok(MPRCRetriever {
            faqs,
            embeddings,
            token_index,
            idf_map,
            token_roles,
            synonyms,
        })
    }

    fn get_idf_energy(&self, word: &str) -> f64 {
        *self.idf_map.get(word).unwrap_or(&1.0)
    }

    fn resolve_dynamic(&self, fid: usize, query_text: &str, wn: &WordNet) -> FaqRow {
        let mut faq = self.faqs[fid].clone();
        if let Some(ext_ref_str) = self.faqs[fid].external_ref.clone() {
            if let Ok(ext_ref) = serde_json::from_str::<serde_json::Value>(&ext_ref_str) {
                let slots = TopologicalExtractor::extract_slots(query_text, &faq.q, &ext_ref, wn);
                if !slots.is_empty() {
                    if let Some(dynamic_ans) = TopologicalExtractor::resolve_dynamic_response(&slots, &ext_ref) {
                        faq.a = dynamic_ans;
                    }
                }
            }
        }
        faq
    }

    pub fn search(&self, query_text: &str, wn: &WordNet, max_positional_shift: i64, k_answers: usize) -> Vec<FaqRow> {
        let tokens = tokenizer::get_tokens(query_text, wn);
        let mut votes = vec![0.0f64; self.faqs.len()];
        let max_shift_dist = max_positional_shift * STRIDE_X;

        for (n, word) in tokens.iter().enumerate() {
            let Some(rows) = self.token_index.get(word) else {
                continue;
            };
            let theta = hash_word(word);
            let theta_n = (theta + n as i64).rem_euclid(TAU);
            let sin_val = theta_n * STRIDE_X;
            let q_tensor = get_4d_tensor(sin_val);
            let word_energy = self.get_idf_energy(word);

            for &i in rows {
                let dist: i64 = (0..4)
                    .map(|k| (self.embeddings.row_i64(&format!("q_sin_{}", k), i) - q_tensor[k]).abs())
                    .sum();
                if dist <= max_shift_dist {
                    let fid = self.embeddings.row_i64("faq_id", i) as usize;
                    if fid < votes.len() {
                        let structural_alignment = (max_shift_dist - dist + 1) as f64;
                        votes[fid] += structural_alignment * word_energy;
                    }
                }
            }
        }

        let mut ranked: Vec<usize> = (0..self.faqs.len()).collect();
        ranked.sort_by(|&a, &b| votes[b].partial_cmp(&votes[a]).unwrap());
        ranked.truncate(k_answers);
        ranked.into_iter().map(|fid| self.resolve_dynamic(fid, query_text, wn)).collect()
    }

    fn get_token_stride(&self, token: &str) -> i64 {
        let target = self.synonyms.get(token).cloned().unwrap_or_else(|| token.to_string());
        if ACTION_KEYWORDS.contains(&target.as_str()) {
            return 3;
        }
        let role = self.token_roles.get(&target).cloned().unwrap_or_else(|| "general".to_string());
        role_stride(&role)
    }

    fn bind_token(&self, token: &str) -> i64 {
        let target = self.synonyms.get(token).cloned().unwrap_or_else(|| token.to_string());
        let phase = hash_word(&target);
        let stride = self.get_token_stride(token);
        (phase * stride).rem_euclid(256)
    }

    fn compute_vsa_similarity(&self, q_tokens: &[String], f_tokens: &[String]) -> i64 {
        let f_bound: HashSet<i64> = f_tokens.iter().map(|t| self.bind_token(t)).collect();
        let mut total = 0i64;
        for q_tok in q_tokens {
            let q_ph = self.bind_token(q_tok);
            if f_bound.contains(&q_ph) {
                total += self.get_token_stride(q_tok);
            }
        }
        total
    }

    /// Retrieves answers by matching the query's VSA bound tokens to the
    /// exemplar FAQ bound tokens, weighted by role strides — open-vocabulary
    /// retrieval that doesn't require an exact positional hash match.
    pub fn search_semantic(&self, query_text: &str, wn: &WordNet, k_answers: usize) -> Vec<FaqRow> {
        let query_tokens = tokenizer::get_tokens(query_text, wn);
        if query_tokens.is_empty() {
            return self.faqs.iter().take(k_answers).cloned().collect();
        }

        let mut results: Vec<(i64, i64, usize)> = Vec::new();
        for (idx, faq) in self.faqs.iter().enumerate() {
            let faq_tokens = tokenizer::get_tokens(&faq.q, wn);
            let sim = self.compute_vsa_similarity(&query_tokens, &faq_tokens);
            let qset: HashSet<&String> = query_tokens.iter().collect();
            let fset: HashSet<&String> = faq_tokens.iter().collect();
            let overlap = qset.intersection(&fset).count() as i64;
            results.push((-sim, -overlap, idx));
        }
        results.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));

        results
            .into_iter()
            .take(k_answers)
            .map(|(_, _, idx)| self.resolve_dynamic(idx, query_text, wn))
            .collect()
    }
}
