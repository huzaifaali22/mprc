// Ported from mprc_engine/extractor.py

use crate::parquet_io;
use crate::tokenizer;
use crate::wordnet::WordNet;
use std::collections::HashMap;

pub struct TopologicalExtractor;

fn json_str(v: &serde_json::Value, key: &str) -> String {
    v.get(key).and_then(|x| x.as_str()).unwrap_or("").to_string()
}

fn json_str_list(v: &serde_json::Value, key: &str) -> Vec<String> {
    v.get(key)
        .and_then(|x| x.as_array())
        .map(|arr| arr.iter().filter_map(|e| e.as_str().map(String::from)).collect())
        .unwrap_or_default()
}

impl TopologicalExtractor {
    /// Calculates the topological gaps between matched tokens in the query and
    /// template to slice out unmapped variables dynamically.
    pub fn extract_slots(
        query_text: &str,
        template_text: &str,
        external_ref: &serde_json::Value,
        wn: &WordNet,
    ) -> HashMap<String, String> {
        let query_tokens = tokenizer::get_tokens(query_text, wn);
        let template_tokens = tokenizer::get_tokens(template_text, wn);

        let mut matches: Vec<(usize, usize)> = Vec::new();
        for (q_idx, q_tok) in query_tokens.iter().enumerate() {
            for (t_idx, t_tok) in template_tokens.iter().enumerate() {
                if q_tok == t_tok {
                    matches.push((q_idx, t_idx));
                    break;
                }
            }
        }

        let variables = json_str_list(external_ref, "lookup_columns");
        let mut extracted_slots = HashMap::new();
        if matches.is_empty() {
            return extracted_slots;
        }

        matches.sort_by_key(|m| m.0);
        let q_matched_indices: std::collections::HashSet<usize> = matches.iter().map(|m| m.0).collect();

        let mut gaps: Vec<String> = Vec::new();
        let mut current_gap: Vec<String> = Vec::new();
        for (i, q_tok) in query_tokens.iter().enumerate() {
            if !q_matched_indices.contains(&i) {
                current_gap.push(q_tok.clone());
            } else if !current_gap.is_empty() {
                gaps.push(current_gap.join(" "));
                current_gap.clear();
            }
        }
        if !current_gap.is_empty() {
            gaps.push(current_gap.join(" "));
        }

        for (i, var) in variables.iter().enumerate() {
            if i < gaps.len() {
                extracted_slots.insert(var.clone(), gaps[i].clone());
            }
        }

        extracted_slots
    }

    /// Queries the external reference table using the extracted slots and
    /// formats the final response.
    pub fn resolve_dynamic_response(
        extracted_slots: &HashMap<String, String>,
        external_ref: &serde_json::Value,
    ) -> Option<String> {
        if extracted_slots.is_empty() {
            return None;
        }

        let ref_table = json_str(external_ref, "reference_table");
        let lookup_cols = json_str_list(external_ref, "lookup_columns");
        let target_cols = json_str_list(external_ref, "target_columns");
        let return_cols = json_str_list(external_ref, "return_columns");
        let template = json_str(external_ref, "response_template");

        let table = match parquet_io::read_parquet(&ref_table) {
            Ok(t) => t,
            Err(_) => return Some(format!("[Error: Could not load {}]", ref_table)),
        };

        let mut mask: Vec<bool> = vec![true; table.num_rows];
        for (i, var) in lookup_cols.iter().enumerate() {
            if let Some(search_val) = extracted_slots.get(var) {
                let search_val_lower = search_val.to_lowercase();
                let Some(col_name) = target_cols.get(i) else { continue };
                for row in 0..table.num_rows {
                    let db_val = table.row_str(col_name, row).to_lowercase();
                    let ok = db_val.contains(&search_val_lower) || search_val_lower.contains(&db_val);
                    mask[row] = mask[row] && ok;
                }
            }
        }

        let matched_rows: Vec<usize> = (0..table.num_rows).filter(|&r| mask[r]).collect();
        if matched_rows.is_empty() {
            let vals: Vec<&String> = extracted_slots.values().collect();
            return Some(format!("I couldn't find information for {:?} in my database.", vals));
        }

        let row = matched_rows[0];
        let mut format_dict = extracted_slots.clone();
        for col in &return_cols {
            format_dict.insert(col.clone(), table.row_str(col, row));
        }

        match format_template(&template, &format_dict) {
            Ok(s) => Some(s),
            Err(e) => Some(e),
        }
    }
}

pub fn format_template(template: &str, values: &HashMap<String, String>) -> Result<String, String> {
    let mut result = String::new();
    let mut chars = template.chars().peekable();

    while let Some(c) = chars.next() {
        if c == '{' {
            let mut key = String::new();
            let mut closed = false;
            for nc in chars.by_ref() {
                if nc == '}' {
                    closed = true;
                    break;
                }
                key.push(nc);
            }
            if !closed {
                return Err(format!("Format error: unterminated placeholder {{{}", key));
            }
            match values.get(&key) {
                Some(v) => result.push_str(v),
                None => return Err(format!("Format error missing key: '{}'", key)),
            }
        } else {
            result.push(c);
        }
    }

    Ok(result)
}
