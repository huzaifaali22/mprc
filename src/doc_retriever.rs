// Ported from mprc_engine/doc_retriever.py

use crate::mprc_math::{get_4d_tensor, STRIDE_X, TAU};
use crate::parquet_io::{self, Table};
use crate::siliq;
use crate::tokenizer::{self, hash_word};
use crate::wordnet::WordNet;
use rand::seq::SliceRandom;
use std::collections::HashMap;
use std::error::Error;

pub struct DocChunk {
    pub text: String,
    pub tag: String,
}

pub struct DocumentRetriever {
    doc_dict: Vec<DocChunk>,
    embeddings: Table,
    obj_lengths: HashMap<i64, usize>,
    token_index: HashMap<String, Vec<usize>>,
}

pub struct RetrievedResult {
    pub text: String,
    pub tag: String,
    pub score: f64,
}

pub struct Centroid {
    pub id: i64,
    pub text: String,
    pub tag: String,
}

impl DocumentRetriever {
    pub fn new(data_dir: &str, wn: &WordNet) -> Result<Self, Box<dyn Error>> {
        let siliq_path = format!("{}/documents.siliq", data_dir);
        if !std::path::Path::new(&siliq_path).exists() {
            return Err("documents.siliq not found. Please upload a document first.".into());
        }

        let dict_tmp = siliq::extract_member(&siliq_path, "doc_dict_metadata.parquet")
            .ok_or("doc_dict_metadata.parquet missing from documents.siliq")?;
        let dict_table = parquet_io::read_parquet(&dict_tmp)?;
        let _ = std::fs::remove_file(&dict_tmp);

        let emb_tmp = siliq::extract_member(&siliq_path, "doc_embeddings.parquet")
            .ok_or("doc_embeddings.parquet missing from documents.siliq")?;
        let embeddings = parquet_io::read_parquet(&emb_tmp)?;
        let _ = std::fs::remove_file(&emb_tmp);

        let mut doc_dict = Vec::new();
        let mut obj_lengths = HashMap::new();
        for row in 0..dict_table.num_rows {
            let obj_id = dict_table.row_i64("obj_id", row);
            let text = dict_table.row_str("text", row);
            let tag = dict_table.row_str("tag", row);
            obj_lengths.insert(obj_id, tokenizer::get_tokens(&text, wn).len());
            doc_dict.push(DocChunk { text, tag });
        }

        let mut token_index: HashMap<String, Vec<usize>> = HashMap::new();
        if let Some(tokens) = embeddings.get_utf8("token_str") {
            for (i, t) in tokens.iter().enumerate() {
                if let Some(t) = t {
                    token_index.entry(t.clone()).or_default().push(i);
                }
            }
        }

        Ok(DocumentRetriever {
            doc_dict,
            embeddings,
            obj_lengths,
            token_index,
        })
    }

    pub fn retrieve(&self, query_text: &str, wn: &WordNet, max_positional_shift: i64) -> Vec<RetrievedResult> {
        let tokens = tokenizer::get_tokens(query_text, wn);
        if tokens.is_empty() {
            return Vec::new();
        }

        let num_objs = self.doc_dict.len();
        let mut votes: Vec<f64> = vec![0.0; num_objs];
        let max_shift_dist = max_positional_shift * STRIDE_X;

        for (n, word) in tokens.iter().enumerate() {
            let Some(row_indices) = self.token_index.get(word) else {
                continue;
            };

            let theta = hash_word(word);
            let theta_n = (theta + n as i64).rem_euclid(TAU);
            let sin_val = theta_n * STRIDE_X;
            let q_tensor = get_4d_tensor(sin_val);

            for &i in row_indices {
                let dist = (0..4)
                    .map(|k| (self.embeddings.row_i64(&format!("q_sin_{}", k), i) - q_tensor[k]).abs())
                    .sum::<i64>();
                if dist <= max_shift_dist {
                    let obj_id = self.embeddings.row_i64("obj_id", i) as usize;
                    if obj_id < num_objs {
                        votes[obj_id] += 1.0 / (1.0 + dist as f64);
                    }
                }
            }
        }

        let mut results: Vec<RetrievedResult> = Vec::new();
        for (obj_id, &score) in votes.iter().enumerate() {
            if score > 0.0 {
                results.push(RetrievedResult {
                    text: self.doc_dict[obj_id].text.clone(),
                    tag: self.doc_dict[obj_id].tag.clone(),
                    score,
                });
            }
        }

        results.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        results.truncate(5);
        results
    }

    pub fn get_topological_centroids(&self, top_k: usize) -> Vec<Centroid> {
        if self.doc_dict.is_empty() {
            return Vec::new();
        }

        let mut valid_objs: Vec<i64> = self
            .obj_lengths
            .iter()
            .filter(|(_, &len)| len > 15)
            .map(|(&id, _)| id)
            .collect();
        if valid_objs.is_empty() {
            valid_objs = self.obj_lengths.keys().copied().collect();
        }

        let valid_set: std::collections::HashSet<i64> = valid_objs.iter().copied().collect();
        let mut sums: HashMap<i64, [i64; 4]> = HashMap::new();
        let mut counts: HashMap<i64, i64> = HashMap::new();

        let num_rows = self.embeddings.num_rows;
        for row in 0..num_rows {
            let obj_id = self.embeddings.row_i64("obj_id", row);
            if !valid_set.contains(&obj_id) {
                continue;
            }
            let entry = sums.entry(obj_id).or_insert([0i64; 4]);
            for k in 0..4 {
                entry[k] += self.embeddings.row_i64(&format!("q_sin_{}", k), row);
            }
            *counts.entry(obj_id).or_insert(0) += 1;
        }

        let centroid_of = |id: i64| -> [f64; 4] {
            let s = sums.get(&id).copied().unwrap_or([0; 4]);
            let c = counts.get(&id).copied().unwrap_or(1).max(1);
            [s[0] as f64 / c as f64, s[1] as f64 / c as f64, s[2] as f64 / c as f64, s[3] as f64 / c as f64]
        };

        let mut sorted_objs = valid_objs.clone();
        sorted_objs.sort_by_key(|id| std::cmp::Reverse(*self.obj_lengths.get(id).unwrap_or(&0)));

        let pool_size = (sorted_objs.len() / 10).max(1);
        let seed_pool = &sorted_objs[..pool_size.min(sorted_objs.len())];

        let mut rng = rand::thread_rng();
        let mut selected: Vec<i64> = Vec::new();
        if let Some(&first) = seed_pool.choose(&mut rng) {
            selected.push(first);
        }

        while selected.len() < top_k.min(sums.len().max(1)) {
            let mut best_obj = None;
            let mut max_dist = -1.0f64;

            for &obj_id in &valid_objs {
                if selected.contains(&obj_id) {
                    continue;
                }
                let c1 = centroid_of(obj_id);
                let mut min_dist = f64::INFINITY;
                for &sel_id in &selected {
                    let c2 = centroid_of(sel_id);
                    let dist: f64 = (0..4).map(|k| (c1[k] - c2[k]).abs()).sum();
                    if dist < min_dist {
                        min_dist = dist;
                    }
                }
                if min_dist > max_dist {
                    max_dist = min_dist;
                    best_obj = Some(obj_id);
                }
            }

            match best_obj {
                Some(id) => selected.push(id),
                None => break,
            }
        }

        selected
            .into_iter()
            .map(|id| Centroid {
                id,
                text: self.doc_dict[id as usize].text.clone(),
                tag: self.doc_dict[id as usize].tag.clone(),
            })
            .collect()
    }
}
