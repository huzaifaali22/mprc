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

        // unified_dict_metadata.parquet normally only exists zipped inside
        // index.siliq (indexer.rs's build_index zips it and deletes the loose
        // copy), so fall back to extracting it from there when no loose file
        // is present — otherwise token_roles stays empty and every token gets
        // the "general" role stride, which lets generic wording overpower the
        // entity words that should drive VSA similarity.
        let mut token_roles: HashMap<String, String> = HashMap::new();
        let dict_path = format!("{}/unified_dict_metadata.parquet", data_dir);
        let dict_table = if Path::new(&dict_path).exists() {
            parquet_io::read_parquet(&dict_path).ok()
        } else {
            let siliq_path = format!("{}/index.siliq", data_dir);
            siliq::read_member_bytes(&siliq_path, "unified_dict_metadata.parquet").and_then(|bytes| {
                let tmp_path = std::env::temp_dir().join(format!("unified_dict_metadata_{}.parquet", std::process::id()));
                std::fs::write(&tmp_path, bytes).ok()?;
                let table = parquet_io::read_parquet(tmp_path.to_str()?).ok();
                let _ = std::fs::remove_file(&tmp_path);
                table
            })
        };
        if let Some(table) = dict_table {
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

    /// The trailing `bool` is `true` when `extract_slots` found at least one
    /// anchor word shared with the query (an "attempted" lookup, whether or
    /// not it ultimately found a matching row) — `false` means the query
    /// shared no anchor with this FAQ's template at all, i.e. no lookup was
    /// even attempted.
    fn resolve_dynamic(&self, fid: usize, query_text: &str) -> (FaqRow, HashMap<String, String>, bool) {
        let mut faq = self.faqs[fid].clone();
        let mut slots = HashMap::new();
        let mut anchored = false;
        if let Some(ext_ref_str) = self.faqs[fid].external_ref.clone() {
            if let Ok(ext_ref) = serde_json::from_str::<serde_json::Value>(&ext_ref_str) {
                if let Some(found_slots) = TopologicalExtractor::extract_slots(query_text, &faq.q, &ext_ref) {
                    anchored = true;
                    slots = found_slots;
                    if !slots.is_empty() {
                        if let Some(dynamic_ans) = TopologicalExtractor::resolve_dynamic_response(&slots, &ext_ref) {
                            faq.a = dynamic_ans;
                        }
                    }
                }
            }
        }
        (faq, slots, anchored)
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
        ranked.into_iter().map(|fid| self.resolve_dynamic(fid, query_text).0).collect()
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

    fn rank_semantic(&self, query_tokens: &[String], wn: &WordNet) -> Vec<usize> {
        let mut results: Vec<(i64, i64, i64, usize)> = Vec::new();
        for (idx, faq) in self.faqs.iter().enumerate() {
            let faq_tokens = tokenizer::get_tokens(&faq.q, wn);
            let sim = self.compute_vsa_similarity(query_tokens, &faq_tokens);
            let qset: HashSet<&String> = query_tokens.iter().collect();
            let fset: HashSet<&String> = faq_tokens.iter().collect();
            let overlap = qset.intersection(&fset).count() as i64;
            // On an exact (sim, overlap) tie, prefer the template with fewer
            // unmatched words — the more generic/closer overall match, rather
            // than an arbitrary lower FAQ id winning.
            let unmatched = faq_tokens.len() as i64 - overlap;
            results.push((-sim, -overlap, unmatched, idx));
        }
        results.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        results.into_iter().map(|(_, _, _, idx)| idx).collect()
    }

    /// Re-orders `ranked` so that, among the top few candidates, the first
    /// whose ExternalRef lookup actually succeeds comes first. A worked
    /// example baked into a template's own wording (e.g. "Johar Town" in
    /// "What are the timings of your Johar Town center/lab?") can outrank a
    /// more generic template purely on incidental word overlap (the query
    /// mentioning some other "... Town" branch); if that top pick's own
    /// reference-table lookup then fails, this falls through to the next
    /// candidate instead of surfacing the failure message.
    fn order_by_lookup_success(&self, ranked: Vec<usize>, query_text: &str) -> Vec<usize> {
        const PROBE_DEPTH: usize = 15;
        const LOOKUP_FAILED_PREFIX: &str = "I couldn't find information for";

        // A genuine failure for an ExternalRef-bearing FAQ is either:
        //  - no anchor word shared with the query at all (extract_slots
        //    returned None — nothing to align, not even attempted), or
        //  - an anchor WAS found and a slot extracted, but the
        //    reference-table lookup found no matching row (extractor.rs's
        //    own "couldn't find" fallback message).
        // A query that matches the template exactly (anchored, but with an
        // empty slot map because there's no gap left over) is NOT a failure
        // — it's the FAQ's own canonical example, so its static answer is
        // correct as-is.
        let failed = |idx: usize| -> bool {
            let (faq, _, anchored) = self.resolve_dynamic(idx, query_text);
            !anchored || faq.a.starts_with(LOOKUP_FAILED_PREFIX)
        };

        let Some(&top) = ranked.first() else { return ranked };
        if self.faqs[top].external_ref.is_none() || !failed(top) {
            // No lookup was attempted, or it succeeded — top pick stands.
            return ranked;
        }

        // Top pick has an ExternalRef but its lookup failed — search further
        // down, but only among other ExternalRef-bearing candidates, for the
        // first one whose lookup succeeds. Candidates with no ExternalRef at
        // all are skipped so we don't hijack an unrelated static FAQ that
        // happens to score similarly.
        for &idx in ranked.iter().skip(1).take(PROBE_DEPTH) {
            if self.faqs[idx].external_ref.is_some() && !failed(idx) {
                let mut ordered = vec![idx];
                ordered.extend(ranked.iter().copied().filter(|&i| i != idx));
                return ordered;
            }
        }
        ranked
    }

    /// Retrieves answers by matching the query's VSA bound tokens to the
    /// exemplar FAQ bound tokens, weighted by role strides — open-vocabulary
    /// retrieval that doesn't require an exact positional hash match.
    pub fn search_semantic(&self, query_text: &str, wn: &WordNet, k_answers: usize) -> Vec<FaqRow> {
        let query_tokens = tokenizer::get_tokens(query_text, wn);
        if query_tokens.is_empty() {
            return self.faqs.iter().take(k_answers).cloned().collect();
        }

        let ranked = self.rank_semantic(&query_tokens, wn);
        self.order_by_lookup_success(ranked, query_text)
            .into_iter()
            .take(k_answers)
            .map(|idx| self.resolve_dynamic(idx, query_text).0)
            .collect()
    }
}
