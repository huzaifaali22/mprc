// Ported from mprc_engine/indexer.py

use crate::mprc_math::{get_4d_tensor, STRIDE_X, STRIDE_Y, TAU};
use crate::parquet_io::{self, Table};
use crate::porter;
use crate::siliq;
use crate::tokenizer::{self, hash_word, stopwords};
use crate::wordnet::WordNet;
use crate::xlsx_io;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::error::Error;

#[derive(Deserialize, Default)]
pub struct IndexConfig {
    #[serde(default)]
    pub reference_tables: Vec<ReferenceTableConfig>,
}

#[derive(Deserialize, Clone)]
pub struct ReferenceTableConfig {
    pub file: String,
    pub tag: String,
    pub key_columns: Vec<String>,
    pub state_name: String,
    /// Optional, generic decode rules for coded List<Int64> columns on this
    /// table (e.g. a doctor's `days`/`timings`/`specialty` code arrays) — each
    /// entry names a column plus the lookup parquet file that maps its codes
    /// back to text. Not specific to any one table/column; any reference
    /// table can declare as many of these as it has coded columns.
    #[serde(default)]
    pub code_columns: Vec<CodeColumnConfig>,
    /// Optional columns holding pipe-delimited alternate names for the same
    /// row (e.g. a test's `Synonyms` cell "Urine C/E|Urine D/R|Urine R/E").
    /// Each piece is ingested as its own searchable ENTITY under the same
    /// `tag`, so short/abbreviated query terms can match without requiring
    /// the full primary name. Separate from `key_columns` because those
    /// columns represent different entity concepts (e.g. a service name vs.
    /// a city) and must not all collapse into one tag.
    #[serde(default)]
    pub synonym_columns: Vec<String>,
}

#[derive(Deserialize, Clone)]
pub struct CodeColumnConfig {
    pub column: String,
    pub lookup_file: String,
    pub code_column: String,
    pub text_column: String,
}

#[derive(Clone)]
pub struct DictEntry {
    pub obj_id: i64,
    pub text: String,
    pub tag: String,
    pub type_: String,
    pub raw_answer: Option<String>,
    pub classification: Option<String>,
    pub external_ref: Option<String>,
}

pub fn get_composite_tensor(text: &str, wn: &WordNet) -> ([i64; 4], [i64; 4]) {
    let tokens = tokenizer::get_tokens(text, wn);
    let mut comp_sin = [0i64; 4];
    let mut comp_cos = [0i64; 4];

    for word in &tokens {
        let theta = hash_word(word);
        let sin_val = theta * STRIDE_X;
        let cos_val = theta * STRIDE_Y;
        let sin_tensor = get_4d_tensor(sin_val);
        let cos_tensor = get_4d_tensor(cos_val);
        for i in 0..4 {
            comp_sin[i] += sin_tensor[i];
            comp_cos[i] += cos_tensor[i];
        }
    }

    (comp_sin, comp_cos)
}

fn ingest_reference_table(
    parquet_path: &str,
    tag_name: &str,
    key_columns: &[String],
    synonym_columns: &[String],
) -> Vec<DictEntry> {
    let mut out = Vec::new();
    let Ok(table) = parquet_io::read_parquet(parquet_path) else {
        eprintln!("Warning: Could not ingest {}", parquet_path);
        return out;
    };
    let Some(primary_col) = key_columns.first() else {
        return out;
    };
    let Some(vals) = table.get_utf8(primary_col) else {
        return out;
    };

    let mut seen = HashSet::new();
    for v in vals {
        if let Some(v) = v {
            let lower = v.to_lowercase();
            if seen.insert(lower.clone()) {
                out.push(DictEntry {
                    obj_id: 0,
                    text: lower,
                    tag: tag_name.to_string(),
                    type_: "ENTITY".to_string(),
                    raw_answer: None,
                    classification: None,
                    external_ref: None,
                });
            }
        }
    }

    for syn_col in synonym_columns {
        let Some(syn_vals) = table.get_utf8(syn_col) else { continue };
        for v in syn_vals {
            let Some(v) = v else { continue };
            for piece in v.split('|') {
                let lower = piece.trim().to_lowercase();
                if lower.is_empty() {
                    continue;
                }
                if seen.insert(lower.clone()) {
                    out.push(DictEntry {
                        obj_id: 0,
                        text: lower,
                        tag: tag_name.to_string(),
                        type_: "ENTITY".to_string(),
                        raw_answer: None,
                        classification: None,
                        external_ref: None,
                    });
                }
            }
        }
    }
    out
}

pub struct StateRow {
    pub state_id: String,
    pub table_name: String,
    pub raw_data: String,
    /// Lowercased values from only this row's searchable columns (the
    /// primary key column + any synonym columns) — the surface that entity
    /// matches are validated against, kept separate from `raw_data` (which
    /// holds every column, including free-text fields that must NOT be
    /// treated as a match source).
    pub searchable_text: String,
    pub q_sin: [i64; 4],
    pub a_cos: [i64; 4],
}

/// Loads a code -> text lookup table (e.g. `days_code.parquet`) into a map.
/// Generic over which columns hold the code/text pair, so any coded table
/// works without bespoke code — only `index_config.json` needs to name it.
fn load_code_lookup(output_dir: &str, cfg: &CodeColumnConfig) -> HashMap<i64, String> {
    let mut map = HashMap::new();
    let lookup_path = format!("{}/{}", output_dir, cfg.lookup_file);
    let Ok(lookup_table) = parquet_io::read_parquet(&lookup_path) else {
        eprintln!("Warning: Could not load code lookup {}", lookup_path);
        return map;
    };
    for row in 0..lookup_table.num_rows {
        let code_str = lookup_table.row_str(&cfg.code_column, row);
        let text = lookup_table.row_str(&cfg.text_column, row);
        if let Ok(code) = code_str.parse::<i64>() {
            map.insert(code, text);
        }
    }
    map
}

fn ingest_database_states(
    output_dir: &str,
    parquet_path: &str,
    table_name: &str,
    key_columns: &[String],
    synonym_columns: &[String],
    code_columns: &[CodeColumnConfig],
    wn: &WordNet,
) -> Vec<StateRow> {
    let mut states = Vec::new();
    let Ok(table) = parquet_io::read_parquet(parquet_path) else {
        eprintln!("Warning: Could not ingest states for {}", parquet_path);
        return states;
    };

    // Build code->text decoders once per configured coded column, generically
    // (works for any table/column named in index_config.json, not just
    // doctor days/timings/specialty).
    let decoders: HashMap<&str, HashMap<i64, String>> = code_columns
        .iter()
        .map(|cc| (cc.column.as_str(), load_code_lookup(output_dir, cc)))
        .collect();

    // Columns that actually produce searchable ENTITY text for this table
    // (mirrors `ingest_reference_table`: only the primary key column plus
    // any synonym columns become entities — not every key_column, and
    // definitely not free-text description columns).
    let mut search_cols: Vec<&String> = Vec::new();
    if let Some(primary) = key_columns.first() {
        search_cols.push(primary);
    }
    search_cols.extend(synonym_columns.iter());

    for row in 0..table.num_rows {
        let mut key_values = Vec::new();
        for col in key_columns {
            let v = table.row_str(col, row);
            if !v.is_empty() {
                key_values.push(v);
            }
        }
        let signature = key_values.join(" ");
        let (comp_sin, comp_cos) = get_composite_tensor(&signature, wn);
        let mut raw_data = parquet_io::row_to_json(&table, row);

        if let serde_json::Value::Object(map) = &mut raw_data {
            for (col_name, decode_map) in &decoders {
                if let Some(serde_json::Value::Array(arr)) = map.get(*col_name) {
                    let decoded: Vec<serde_json::Value> = arr
                        .iter()
                        .map(|v| match v.as_i64().and_then(|code| decode_map.get(&code)) {
                            Some(text) => serde_json::Value::String(text.clone()),
                            None => v.clone(),
                        })
                        .collect();
                    map.insert(col_name.to_string(), serde_json::Value::Array(decoded));
                }
            }
        }

        // Lowercased blob of only the searchable columns' values, used at
        // query time to validate a matched entity against THIS row without
        // false-positive substring hits inside unrelated free-text fields
        // (e.g. a "thyroid test" phrase appearing inside another row's
        // `HowUsed` description).
        let searchable_text: String = search_cols
            .iter()
            .map(|c| table.row_str(c, row).to_lowercase())
            .filter(|v| !v.is_empty())
            .collect::<Vec<_>>()
            .join("|");

        states.push(StateRow {
            state_id: format!("{}_{}", table_name, row),
            table_name: table_name.to_string(),
            raw_data: serde_json::to_string(&raw_data).unwrap(),
            searchable_text,
            q_sin: comp_sin,
            a_cos: comp_cos,
        });
    }

    states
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

fn get_token_stride(token: &str, token_roles: &HashMap<String, String>) -> i64 {
    if ACTION_KEYWORDS.contains(&token) {
        return 3;
    }
    let role = token_roles.get(token).map(String::as_str).unwrap_or("general");
    role_stride(role)
}

fn bind_token(token: &str, token_roles: &HashMap<String, String>) -> i64 {
    let phase = hash_word(token);
    let stride = get_token_stride(token, token_roles);
    (phase * stride).rem_euclid(256)
}

fn lexical_bridges() -> HashMap<&'static str, &'static [&'static str]> {
    HashMap::from([
        ("price", &["fee"][..]),
        ("cost", &["fee"][..]),
        ("portabl", &["mobile"][..]),
        ("center", &["branch"][..]),
        ("xyz", &["area"][..]),
        ("doctor", &["professional", "profession", "medical"][..]),
        ("discount", &["concession"][..]),
    ])
}

fn get_wordnet_synonyms(word: &str, wn: &WordNet) -> HashSet<String> {
    let mut syns = wn.get_synonyms(word);
    let bridges = lexical_bridges();
    let stem = porter::stem(word);
    if let Some(extra) = bridges.get(stem.as_str()) {
        for s in *extra {
            syns.insert(s.to_string());
        }
    }
    syns
}

fn clean_and_tokenize(text: &str, wn: &WordNet) -> Vec<String> {
    let normalized: String = text
        .to_lowercase()
        .chars()
        .filter(|c| !c.is_ascii_punctuation())
        .collect();
    let words: Vec<&str> = normalized.split_whitespace().collect();
    let sw = stopwords();
    let mut tokens = Vec::new();

    for w in words {
        if sw.contains(w) {
            continue;
        }
        if wn.has_synsets(w) || w.chars().count() <= 4 {
            tokens.push(w.to_string());
        } else {
            let chars: Vec<char> = w.chars().collect();
            let mut split_found = false;
            for i in 3..chars.len().saturating_sub(2) {
                let left: String = chars[..i].iter().collect();
                let right: String = chars[i..].iter().collect();
                if wn.has_synsets(&left) && wn.has_synsets(&right) {
                    tokens.push(left);
                    tokens.push(right);
                    split_found = true;
                    break;
                }
            }
            if !split_found {
                tokens.push(w.to_string());
            }
        }
    }

    tokens
}

pub fn build_index(
    data_path: &str,
    output_dir: &str,
    config_path: &str,
    wn: &WordNet,
) -> Result<(), Box<dyn Error>> {
    println!("Loading FAQs and Reference Tables...");

    let config: IndexConfig = if std::path::Path::new(config_path).exists() {
        let content = std::fs::read_to_string(config_path)?;
        serde_json::from_str(&content)?
    } else {
        println!("Warning: {} not found. Skipping dynamic tables.", config_path);
        IndexConfig::default()
    };

    let mut unified_dictionary: Vec<DictEntry> = Vec::new();
    for t in &config.reference_tables {
        let table_path = format!("{}/{}", output_dir, t.file);
        unified_dictionary.extend(ingest_reference_table(&table_path, &t.tag, &t.key_columns, &t.synonym_columns));
    }

    // Classification (e.g. "Appointment", "Radiology") and external_ref
    // (which reference table/columns back a structured answer, if any)
    // aren't in the FAQ Excel sheet itself — both are pre-baked per-question
    // in faqs_metadata.parquet. Matched by exact question text rather than
    // row position, so it stays correct even if the Excel sheet's FAQ order
    // ever changes relative to that file.
    let faq_meta_by_question: HashMap<String, (String, String)> = {
        let path = format!("{}/faqs_metadata.parquet", output_dir);
        match parquet_io::read_parquet(&path) {
            Ok(meta) => (0..meta.num_rows)
                .filter_map(|r| {
                    let q = meta.row_str("q", r);
                    if q.is_empty() {
                        return None;
                    }
                    let c = meta.row_str("classification", r);
                    let ext = meta.row_str("external_ref", r);
                    Some((q, (c, ext)))
                })
                .collect(),
            Err(_) => {
                println!("Warning: {} not found. FAQ classification/external_ref will be unavailable.", path);
                HashMap::new()
            }
        }
    };

    let faqs = xlsx_io::read_faqs(data_path)?;
    for (i, faq) in faqs.iter().enumerate() {
        let meta = faq_meta_by_question.get(&faq.q);
        unified_dictionary.push(DictEntry {
            obj_id: 0,
            text: faq.q.clone(),
            tag: format!("[Intent_FAQ_{}]", i),
            type_: "INTENT".to_string(),
            raw_answer: Some(faq.a.clone()),
            classification: meta.map(|(c, _)| c.clone()).filter(|c| !c.is_empty()),
            external_ref: meta.map(|(_, e)| e.clone()).filter(|e| !e.is_empty()),
        });
    }

    // obj_id assignment
    for (i, obj) in unified_dictionary.iter_mut().enumerate() {
        obj.obj_id = i as i64;
    }

    let mut rec_obj_id = Vec::new();
    let mut rec_token_str = Vec::new();
    let mut rec_token_pos = Vec::new();
    let mut rec_q = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut rec_a = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];

    for obj in &unified_dictionary {
        let tokens = tokenizer::get_tokens(&obj.text, wn);
        for (m, word) in tokens.iter().enumerate() {
            let theta = hash_word(word);
            let theta_m = (theta + m as i64).rem_euclid(TAU);
            let sin_val = theta_m * STRIDE_X;
            let cos_val = theta_m * STRIDE_Y;
            let sin_tensor = get_4d_tensor(sin_val);
            let cos_tensor = get_4d_tensor(cos_val);

            rec_obj_id.push(obj.obj_id);
            rec_token_str.push(Some(word.clone()));
            rec_token_pos.push(m as i64);
            for i in 0..4 {
                rec_q[i].push(sin_tensor[i]);
                rec_a[i].push(cos_tensor[i]);
            }
        }
    }

    let mut dict_table = Table::new();
    dict_table.add_int64("obj_id", unified_dictionary.iter().map(|o| o.obj_id).collect());
    dict_table.add_utf8("text", unified_dictionary.iter().map(|o| Some(o.text.clone())).collect());
    dict_table.add_utf8("tag", unified_dictionary.iter().map(|o| Some(o.tag.clone())).collect());
    dict_table.add_utf8("type", unified_dictionary.iter().map(|o| Some(o.type_.clone())).collect());
    dict_table.add_utf8("raw_answer", unified_dictionary.iter().map(|o| o.raw_answer.clone()).collect());
    dict_table.add_utf8("classification", unified_dictionary.iter().map(|o| o.classification.clone()).collect());
    dict_table.add_utf8("external_ref", unified_dictionary.iter().map(|o| o.external_ref.clone()).collect());

    let mut emb_table = Table::new();
    emb_table.add_int64("obj_id", rec_obj_id);
    emb_table.add_utf8("token_str", rec_token_str);
    emb_table.add_int64("token_pos", rec_token_pos);
    emb_table.add_int64("q_sin_0", std::mem::take(&mut rec_q[0]));
    emb_table.add_int64("q_sin_1", std::mem::take(&mut rec_q[1]));
    emb_table.add_int64("q_sin_2", std::mem::take(&mut rec_q[2]));
    emb_table.add_int64("q_sin_3", std::mem::take(&mut rec_q[3]));
    emb_table.add_int64("a_cos_0", std::mem::take(&mut rec_a[0]));
    emb_table.add_int64("a_cos_1", std::mem::take(&mut rec_a[1]));
    emb_table.add_int64("a_cos_2", std::mem::take(&mut rec_a[2]));
    emb_table.add_int64("a_cos_3", std::mem::take(&mut rec_a[3]));

    let dict_path = format!("{}/unified_dict_metadata.parquet", output_dir);
    let emb_path = format!("{}/unified_embeddings.parquet", output_dir);
    let state_path = format!("{}/state_embeddings.parquet", output_dir);

    parquet_io::write_parquet(&dict_path, &dict_table)?;
    parquet_io::write_parquet(&emb_path, &emb_table)?;

    println!("Ingesting Database States for Diffusion Resolution...");
    let mut states = Vec::new();
    for t in &config.reference_tables {
        let table_path = format!("{}/{}", output_dir, t.file);
        states.extend(ingest_database_states(
            output_dir,
            &table_path,
            &t.state_name,
            &t.key_columns,
            &t.synonym_columns,
            &t.code_columns,
            wn,
        ));
    }

    let mut files_to_zip = vec![dict_path.clone(), emb_path.clone()];

    if !states.is_empty() {
        let mut state_table = Table::new();
        state_table.add_utf8("state_id", states.iter().map(|s| Some(s.state_id.clone())).collect());
        state_table.add_utf8("table_name", states.iter().map(|s| Some(s.table_name.clone())).collect());
        state_table.add_utf8("raw_data", states.iter().map(|s| Some(s.raw_data.clone())).collect());
        state_table.add_utf8("searchable_text", states.iter().map(|s| Some(s.searchable_text.clone())).collect());
        for i in 0..4 {
            state_table.add_int64(&format!("q_sin_{}", i), states.iter().map(|s| s.q_sin[i]).collect());
        }
        for i in 0..4 {
            state_table.add_int64(&format!("a_cos_{}", i), states.iter().map(|s| s.a_cos[i]).collect());
        }
        parquet_io::write_parquet(&state_path, &state_table)?;
        println!("Ingested {} composite states into the Topological Diffusion ring.", states.len());
        files_to_zip.push(state_path.clone());
    }

    // --- CLOSED-SET WORDNET SYNONYM EXPANSION & COLLISION GUARD ---
    println!("\nExtracting dynamic synonyms from WordNet with closed-set collision guard...");

    let faq_entries: Vec<&DictEntry> = unified_dictionary.iter().filter(|o| o.type_ == "INTENT").collect();
    let num_faqs = faq_entries.len();
    println!("Closed-system intent count (N) = {}", num_faqs);

    let mut token_roles: HashMap<String, String> = HashMap::new();
    for obj in unified_dictionary.iter().filter(|o| o.type_ == "ENTITY") {
        let role = obj.tag.replace(['[', ']'], "").to_lowercase();
        for tok in tokenizer::get_tokens(&obj.text, wn) {
            token_roles.insert(tok, role.clone());
        }
    }

    let faq_tokens: Vec<HashSet<String>> = faq_entries
        .iter()
        .map(|f| tokenizer::get_tokens(&f.text, wn).into_iter().collect())
        .collect();
    let faq_phases: Vec<HashSet<i64>> = faq_tokens
        .iter()
        .map(|toks| toks.iter().map(|t| bind_token(t, &token_roles)).collect())
        .collect();

    let sw = stopwords();
    let mut candidates: HashSet<(String, String, usize)> = HashSet::new();
    for (i, faq) in faq_entries.iter().enumerate() {
        let content_words = clean_and_tokenize(&faq.text, wn);
        for w in content_words {
            let concept_stem = porter::stem(&w);
            let syns = get_wordnet_synonyms(&w, wn);
            for s in syns {
                let s_stem = porter::stem(&s);
                if s_stem != concept_stem && !sw.contains(s_stem.as_str()) {
                    candidates.insert((s_stem, concept_stem.clone(), i));
                }
            }
        }
    }

    let mut syn_to_concepts: HashMap<String, HashSet<String>> = HashMap::new();
    for (syn, concept, _) in &candidates {
        syn_to_concepts.entry(syn.clone()).or_default().insert(concept.clone());
    }

    let mut synonyms_map: HashMap<String, String> = HashMap::new();
    let (mut rej_ambig, mut rej_base, mut rej_phase) = (0, 0, 0);

    for (syn, concept, idx) in &candidates {
        if syn_to_concepts.get(syn).map(|s| s.len()).unwrap_or(0) > 1 {
            rej_ambig += 1;
            continue;
        }

        let mut collides_base = false;
        for j in 0..num_faqs {
            if j == *idx {
                continue;
            }
            if faq_tokens[j].contains(concept) {
                continue;
            }
            if faq_tokens[j].contains(syn) {
                collides_base = true;
                break;
            }
        }
        if collides_base {
            rej_base += 1;
            continue;
        }

        let mapped_phase = bind_token(concept, &token_roles);
        let mut collides_phase = false;
        for j in 0..num_faqs {
            if j == *idx {
                continue;
            }
            if faq_tokens[j].contains(concept) {
                continue;
            }
            if faq_phases[j].contains(&mapped_phase) {
                collides_phase = true;
                break;
            }
        }
        if collides_phase {
            rej_phase += 1;
            continue;
        }

        synonyms_map.insert(syn.clone(), concept.clone());
    }

    println!("--- Collision Guard Report ---");
    println!("Total Candidates Generated  : {}", candidates.len());
    println!("Rejected (Ambiguity)       : {}", rej_ambig);
    println!("Rejected (Base Collision)   : {}", rej_base);
    println!("Rejected (Phase Collision)  : {}", rej_phase);
    println!("Accepted & Baked Synonyms   : {}", synonyms_map.len());
    println!("------------------------------");

    let synonyms_json_path = format!("{}/synonyms.json", output_dir);
    std::fs::write(&synonyms_json_path, serde_json::to_string_pretty(&synonyms_map)?)?;
    files_to_zip.push(synonyms_json_path.clone());

    println!("\nPackaging index into standalone .siliq database...");
    let siliq_path = format!("{}/index.siliq", output_dir);
    siliq::package_and_cleanup(&siliq_path, &files_to_zip)?;

    println!("Success! Unified Siliq Database built at {}", siliq_path);
    Ok(())
}
