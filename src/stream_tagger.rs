// Ported from mprc_engine/stream_tagger.py

use crate::mprc_math::{get_4d_tensor, STRIDE_X, TAU};
use crate::parquet_io::{self, Table};
use crate::siliq;
use crate::tokenizer::{self, hash_word};
use crate::wordnet::WordNet;
use std::collections::{HashMap, HashSet};
use std::error::Error;

#[derive(Clone)]
pub struct UnifiedEntry {
    pub obj_id: i64,
    pub text: String,
    pub tag: String,
    pub type_: String,
    pub raw_answer: Option<String>,
    pub classification: Option<String>,
    pub external_ref: Option<String>,
}

#[derive(Clone)]
pub struct Block {
    pub obj: UnifiedEntry,
    pub start_idx: usize,
    pub end_idx: usize,
    /// Index into the raw (whitespace-split) query text of the first word
    /// that matched this block — used for tag placement in
    /// `emit_tagged_stream`, independent of the entity's own stored text.
    pub raw_word_start: usize,
    pub score: f64,
}

pub struct TopologicalStreamTagger {
    unified_dict: Vec<UnifiedEntry>,
    embeddings: Table,
    obj_lengths: HashMap<i64, usize>,
    token_index: HashMap<String, Vec<usize>>,
}

impl TopologicalStreamTagger {
    pub fn new(data_dir: &str, wn: &WordNet) -> Result<Self, Box<dyn Error>> {
        let siliq_path = format!("{}/index.siliq", data_dir);
        if !std::path::Path::new(&siliq_path).exists() {
            return Err(format!("Database {} not found. Run indexer first.", siliq_path).into());
        }

        let dict_tmp = siliq::extract_member(&siliq_path, "unified_dict_metadata.parquet")
            .ok_or("unified_dict_metadata.parquet missing")?;
        let dict_table = parquet_io::read_parquet(&dict_tmp)?;
        let _ = std::fs::remove_file(&dict_tmp);

        let emb_tmp = siliq::extract_member(&siliq_path, "unified_embeddings.parquet")
            .ok_or("unified_embeddings.parquet missing")?;
        let embeddings = parquet_io::read_parquet(&emb_tmp)?;
        let _ = std::fs::remove_file(&emb_tmp);

        let mut unified_dict = Vec::new();
        let mut obj_lengths = HashMap::new();
        for row in 0..dict_table.num_rows {
            let entry = UnifiedEntry {
                obj_id: dict_table.row_i64("obj_id", row),
                text: dict_table.row_str("text", row),
                tag: dict_table.row_str("tag", row),
                type_: dict_table.row_str("type", row),
                raw_answer: dict_table.get_utf8("raw_answer").and_then(|v| v.get(row)).and_then(|o| o.clone()),
                classification: dict_table.get_utf8("classification").and_then(|v| v.get(row)).and_then(|o| o.clone()),
                external_ref: dict_table.get_utf8("external_ref").and_then(|v| v.get(row)).and_then(|o| o.clone()),
            };
            obj_lengths.insert(entry.obj_id, tokenizer::get_tokens(&entry.text, wn).len());
            unified_dict.push(entry);
        }

        let mut token_index: HashMap<String, Vec<usize>> = HashMap::new();
        if let Some(tokens) = embeddings.get_utf8("token_str") {
            for (i, t) in tokens.iter().enumerate() {
                if let Some(t) = t {
                    token_index.entry(t.clone()).or_default().push(i);
                }
            }
        }

        Ok(TopologicalStreamTagger {
            unified_dict,
            embeddings,
            obj_lengths,
            token_index,
        })
    }

    pub fn search_blocks(&self, query_text: &str, wn: &WordNet) -> Vec<Block> {
        self.search_blocks_shift(query_text, wn, 1000)
    }

    pub fn search_blocks_shift(&self, query_text: &str, wn: &WordNet, max_positional_shift: i64) -> Vec<Block> {
        let indexed_tokens = tokenizer::get_tokens_with_word_idx(query_text, wn);
        if indexed_tokens.is_empty() {
            return Vec::new();
        }
        let tokens: Vec<String> = indexed_tokens.iter().map(|(t, _)| t.clone()).collect();
        let raw_word_idx: Vec<usize> = indexed_tokens.iter().map(|(_, i)| *i).collect();

        let num_objs = self.unified_dict.len();
        let mut scores: Vec<f64> = vec![0.0; num_objs];
        let mut matched: Vec<HashSet<usize>> = vec![HashSet::new(); num_objs];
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
                        scores[obj_id] += 1.0;
                        matched[obj_id].insert(n);
                    }
                }
            }
        }

        let mut winning_blocks: Vec<Block> = Vec::new();
        for obj_id in 0..num_objs {
            let score = scores[obj_id];
            if score == 0.0 {
                continue;
            }
            let obj = &self.unified_dict[obj_id];
            let target_len = *self.obj_lengths.get(&obj.obj_id).unwrap_or(&0);
            let overlap_ratio = if target_len > 0 {
                matched[obj_id].len() as f64 / target_len as f64
            } else {
                0.0
            };

            let qualifies = (obj.type_ == "ENTITY" && overlap_ratio >= 0.99)
                || (obj.type_ == "INTENT" && overlap_ratio >= 0.3);

            if qualifies {
                let start_idx = *matched[obj_id].iter().min().unwrap();
                let end_idx = *matched[obj_id].iter().max().unwrap();
                winning_blocks.push(Block {
                    obj: obj.clone(),
                    start_idx,
                    end_idx,
                    raw_word_start: raw_word_idx[start_idx],
                    score,
                });
            }
        }

        winning_blocks.sort_by(|a, b| {
            let a_key = (a.obj.type_ == "ENTITY", a.score);
            let b_key = (b.obj.type_ == "ENTITY", b.score);
            b_key.partial_cmp(&a_key).unwrap()
        });

        let mut final_blocks: Vec<Block> = Vec::new();
        let mut covered_indices: HashSet<usize> = HashSet::new();

        for block in winning_blocks {
            let block_indices: HashSet<usize> = (block.start_idx..=block.end_idx).collect();
            if block.obj.type_ == "ENTITY" {
                if block_indices.is_disjoint(&covered_indices) {
                    covered_indices.extend(block_indices);
                    final_blocks.push(block);
                }
            } else if !final_blocks.iter().any(|b| b.obj.type_ == "INTENT") {
                final_blocks.push(block);
            }
        }

        final_blocks
    }

    pub fn emit_tagged_stream(&self, query_text: &str, blocks: &[Block]) -> String {
        let words: Vec<&str> = query_text.split_whitespace().collect();
        let mut prefixes: Vec<String> = vec![String::new(); words.len()];
        let mut intent_tag: Option<&str> = None;

        for block in blocks {
            if block.obj.type_ == "ENTITY" {
                if let Some(p) = prefixes.get_mut(block.raw_word_start) {
                    p.push_str(&block.obj.tag);
                }
            } else if block.obj.type_ == "INTENT" {
                intent_tag = Some(&block.obj.tag);
            }
        }

        let mut output = words
            .iter()
            .enumerate()
            .map(|(i, w)| format!("{}{}", prefixes[i], w))
            .collect::<Vec<_>>()
            .join(" ");

        if let Some(tag) = intent_tag {
            output = format!("{} {}", tag, output);
        }

        output
    }
}
