// Ported from mprc_engine/diffusion_resolver.py, plus the ablation-study
// resolver variants from paper_eval/ablation.py (VariantAResolver / VariantBResolver).

use crate::indexer::get_composite_tensor;
use crate::parquet_io;
use crate::siliq;
use crate::stream_tagger::{Block, UnifiedEntry};
use crate::wordnet::WordNet;
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::path::Path;

struct StateEntry {
    table_name: String,
    raw_data: String,
    key_cols: String,
    q_sin: [i64; 4],
}

/// If the query named any attribute (ATTR block, tag = "[column]"), keep only the
/// row's key columns plus those requested columns; otherwise return the whole row.
/// A requested column absent from this row is simply skipped.
fn project_row(row: serde_json::Value, key_cols: &str, blocks: &[Block]) -> serde_json::Value {
    let attr_cols: Vec<String> = blocks
        .iter()
        .filter(|b| b.obj.type_ == "ATTR")
        .map(|b| b.obj.tag.trim_start_matches('[').trim_end_matches(']').to_string())
        .collect();
    if attr_cols.is_empty() {
        return row;
    }
    let Some(obj) = row.as_object() else {
        return row;
    };
    let mut proj = serde_json::Map::new();
    for k in key_cols.split(',').filter(|k| !k.is_empty()) {
        if let Some(v) = obj.get(k) {
            proj.insert(k.to_string(), v.clone());
        }
    }
    for c in &attr_cols {
        if let Some(v) = obj.get(c) {
            proj.insert(c.clone(), v.clone());
        }
    }
    if proj.is_empty() {
        row
    } else {
        serde_json::Value::Object(proj)
    }
}

pub struct TopologicalDiffusionResolver {
    state_rows: Vec<StateEntry>,
    table_tags: HashMap<String, HashSet<String>>,
    data_dir: String,
}

fn lookup_day_text(code: &str, data_dir: &str) -> Option<String> {
    let table = parquet_io::read_parquet(&format!("{}/days_code.parquet", data_dir)).ok()?;
    (0..table.num_rows)
        .find(|&row| table.row_str("day_code", row) == code)
        .map(|row| table.row_str("day_text", row))
}

fn translate_state_days_code(state: &mut serde_json::Value, data_dir: &str) {
    let serde_json::Value::Object(map) = state else { return };
    let Some(codes) = map.get("days").and_then(|v| v.as_array()).cloned() else { return };
    let decoded: Vec<serde_json::Value> = codes
        .iter()
        .filter_map(|v| v.as_i64())
        .map(|code| match lookup_day_text(&code.to_string(), data_dir) {
            Some(text) => serde_json::Value::String(text),
            None => serde_json::Value::Number(code.into()),
        })
        .collect();
    map.insert("days".to_string(), serde_json::Value::Array(decoded));
}

fn lookup_specialty_text(code: &str, data_dir: &str) -> Option<String> {
    let table = parquet_io::read_parquet(&format!("{}/specialty_codes.parquet", data_dir)).ok()?;
    (0..table.num_rows)
        .find(|&row| table.row_str("specialty_code", row) == code)
        .map(|row| table.row_str("specialty_text", row))
}

fn translate_state_specialty_code(state: &mut serde_json::Value, data_dir: &str) {
    let serde_json::Value::Object(map) = state else { return };
    let Some(codes) = map.get("specialty").and_then(|v| v.as_array()).cloned() else { return };
    let decoded: Vec<serde_json::Value> = codes
        .iter()
        .filter_map(|v| v.as_i64())
        .map(|code| match lookup_specialty_text(&code.to_string(), data_dir) {
            Some(text) => serde_json::Value::String(text),
            None => serde_json::Value::Number(code.into()),
        })
        .collect();
    map.insert("specialty".to_string(), serde_json::Value::Array(decoded));
}

fn row_str_values(data: &serde_json::Value) -> Vec<String> {
    let serde_json::Value::Object(map) = data else {
        return Vec::new();
    };
    map.values()
        .filter(|v| !v.is_null())
        .map(|v| match v {
            serde_json::Value::String(s) => s.to_lowercase().trim().to_string(),
            other => other.to_string().to_lowercase(),
        })
        .collect()
}

impl TopologicalDiffusionResolver {
    pub fn new(data_dir: &str) -> Result<Self, Box<dyn Error>> {
        let siliq_path = format!("{}/index.siliq", data_dir);
        if !Path::new(&siliq_path).exists() {
            return Err(format!("Database {} not found. Run indexer first.", siliq_path).into());
        }

        let mut state_rows = Vec::new();
        if siliq::member_exists(&siliq_path, "state_embeddings.parquet") {
            if let Some(tmp) = siliq::extract_member(&siliq_path, "state_embeddings.parquet") {
                let table = parquet_io::read_parquet(&tmp)?;
                let _ = std::fs::remove_file(&tmp);
                for row in 0..table.num_rows {
                    state_rows.push(StateEntry {
                        table_name: table.row_str("table_name", row),
                        raw_data: table.row_str("raw_data", row),
                        key_cols: table.row_str("key_cols", row),
                        q_sin: [
                            table.row_i64("q_sin_0", row),
                            table.row_i64("q_sin_1", row),
                            table.row_i64("q_sin_2", row),
                            table.row_i64("q_sin_3", row),
                        ],
                    });
                }
            }
        }

        let mut dict_entities: Vec<(String, String)> = Vec::new();
        if siliq::member_exists(&siliq_path, "unified_dict_metadata.parquet") {
            if let Some(tmp) = siliq::extract_member(&siliq_path, "unified_dict_metadata.parquet") {
                let table = parquet_io::read_parquet(&tmp)?;
                let _ = std::fs::remove_file(&tmp);
                for row in 0..table.num_rows {
                    if table.row_str("type", row) == "ENTITY" {
                        dict_entities.push((table.row_str("text", row), table.row_str("tag", row)));
                    }
                }
            }
        }

        let mut table_tags: HashMap<String, HashSet<String>> = HashMap::new();
        if !state_rows.is_empty() && !dict_entities.is_empty() {
            let table_names: HashSet<String> = state_rows.iter().map(|s| s.table_name.clone()).collect();
            for table_name in table_names {
                let mut cell_values: HashSet<String> = HashSet::new();
                for s in state_rows.iter().filter(|s| s.table_name == table_name) {
                    if let Ok(v) = serde_json::from_str::<serde_json::Value>(&s.raw_data) {
                        for val in row_str_values(&v) {
                            cell_values.insert(val);
                        }
                    }
                }
                let mut relevant = HashSet::new();
                for (text, tag) in &dict_entities {
                    if cell_values.contains(text.trim()) {
                        relevant.insert(tag.clone());
                    }
                }
                table_tags.insert(table_name, relevant);
            }
        }

        Ok(TopologicalDiffusionResolver { state_rows, table_tags, data_dir: data_dir.to_string() })
    }

    pub fn resolve(&self, blocks: &[Block], wn: &WordNet) -> Option<serde_json::Value> {
        if self.state_rows.is_empty() {
            return None;
        }
        let entities: Vec<&UnifiedEntry> = blocks
            .iter()
            .filter(|b| b.obj.type_ == "ENTITY")
            .map(|b| &b.obj)
            .collect();
        if entities.is_empty() {
            return None;
        }

        let query_tags: HashSet<String> = entities.iter().map(|e| e.tag.clone()).collect();

        let mut table_scores: Vec<(usize, usize, String)> = Vec::new();
        for (table_name, tags) in &self.table_tags {
            let overlap = query_tags.intersection(tags).count();
            if overlap > 0 {
                table_scores.push((overlap, tags.len(), table_name.clone()));
            }
        }
        if table_scores.is_empty() {
            return None;
        }

        table_scores.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        let max_score = table_scores[0].0;
        let best_tables: Vec<&(usize, usize, String)> =
            table_scores.iter().filter(|t| t.0 == max_score).collect();

        for &(_, _, ref table_name) in best_tables {
            let relevant_entities: Vec<&UnifiedEntry> = entities
                .iter()
                .filter(|e| self.table_tags.get(table_name).map(|t| t.contains(&e.tag)).unwrap_or(false))
                .copied()
                .collect();
            if relevant_entities.is_empty() {
                continue;
            }

            let composite_query: String = relevant_entities.iter().map(|e| e.text.clone()).collect::<Vec<_>>().join(" ");
            let (q_sin, _) = get_composite_tensor(&composite_query, wn);

            let mut best_row: Option<serde_json::Value> = None;
            let mut best_key = String::new();
            let mut min_dist = i64::MAX;

            for s in self.state_rows.iter().filter(|s| &s.table_name == table_name) {
                let Ok(data) = serde_json::from_str::<serde_json::Value>(&s.raw_data) else {
                    continue;
                };
                let vals = row_str_values(&data);

                let mut valid = true;
                for ent in &relevant_entities {
                    if !vals.iter().any(|v| v.contains(&ent.text)) {
                        valid = false;
                        break;
                    }
                }
                if !valid {
                    continue;
                }

                let dist: i64 = (0..4).map(|i| (s.q_sin[i] - q_sin[i]).abs()).sum();
                if dist < min_dist {
                    min_dist = dist;
                    best_row = Some(data);
                    best_key = s.key_cols.clone();
                }
            }

            if let Some(mut row) = best_row {
                translate_state_days_code(&mut row, &self.data_dir);
                translate_state_specialty_code(&mut row, &self.data_dir);
                return Some(row);
            if let Some(row) = best_row {
                return Some(project_row(row, &best_key, blocks));
            }
        }

        None
    }

    /// Ablation Variant A: unconditional argmin over the full state table, no
    /// lexical validation, no schema gating.
    pub fn resolve_variant_a(&self, blocks: &[Block], wn: &WordNet) -> Option<serde_json::Value> {
        if self.state_rows.is_empty() {
            return None;
        }
        let entities: Vec<String> = blocks
            .iter()
            .filter(|b| b.obj.type_ == "ENTITY")
            .map(|b| b.obj.text.clone())
            .collect();
        if entities.is_empty() {
            return None;
        }

        let composite_query = entities.join(" ");
        let (q_sin, _) = get_composite_tensor(&composite_query, wn);

        let mut best: Option<serde_json::Value> = None;
        let mut min_dist = i64::MAX;
        for s in &self.state_rows {
            let dist: i64 = (0..4).map(|i| (s.q_sin[i] - q_sin[i]).abs()).sum();
            if dist < min_dist {
                min_dist = dist;
                best = serde_json::from_str(&s.raw_data).ok();
            }
        }
        best
    }

    /// Ablation Variant B: lexical validation but no schema gating or
    /// coverage-priority table selection.
    pub fn resolve_variant_b(&self, blocks: &[Block], wn: &WordNet) -> Option<serde_json::Value> {
        if self.state_rows.is_empty() {
            return None;
        }
        let entities: Vec<&UnifiedEntry> = blocks
            .iter()
            .filter(|b| b.obj.type_ == "ENTITY")
            .map(|b| &b.obj)
            .collect();
        if entities.is_empty() {
            return None;
        }

        let composite_query: String = entities.iter().map(|e| e.text.clone()).collect::<Vec<_>>().join(" ");
        let (q_sin, _) = get_composite_tensor(&composite_query, wn);

        let mut best_row: Option<serde_json::Value> = None;
        let mut min_dist = i64::MAX;

        for s in &self.state_rows {
            let Ok(data) = serde_json::from_str::<serde_json::Value>(&s.raw_data) else {
                continue;
            };
            let vals = row_str_values(&data);

            let mut valid = true;
            for ent in &entities {
                if !vals.iter().any(|v| v.contains(&ent.text)) {
                    valid = false;
                    break;
                }
            }
            if !valid {
                continue;
            }

            let dist: i64 = (0..4).map(|i| (s.q_sin[i] - q_sin[i]).abs()).sum();
            if dist < min_dist {
                min_dist = dist;
                best_row = Some(data);
            }
        }

        best_row
    }
}
