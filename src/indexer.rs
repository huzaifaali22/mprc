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
}

#[derive(Clone)]
pub struct DictEntry {
    pub obj_id: i64,
    pub text: String,
    pub tag: String,
    pub type_: String,
    pub raw_answer: Option<String>,
    pub external_ref: Option<String>,
    pub classification: Option<String>,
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

fn ingest_reference_table(parquet_path: &str, tag_name: &str, key_columns: &[String]) -> Vec<DictEntry> {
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
                    external_ref: None,
                    classification: None,
                });
            }
        }
    }
    out
}

/// Attribute entries: every non-key column of a reference table becomes a
/// taggable word whose tag IS the column name in brackets — no synthetic label.
/// `price` -> text "price", tag "[price]"; `where_to_get` -> text "where to get",
/// tag "[where_to_get]". The resolver strips the brackets back to the raw column
/// name to project that one field out of the resolved row.
fn ingest_attribute_names(parquet_path: &str, key_columns: &[String]) -> Vec<DictEntry> {
    let mut out = Vec::new();
    let Ok(table) = parquet_io::read_parquet(parquet_path) else {
        return out;
    };
    for (name, _) in &table.columns {
        if key_columns.iter().any(|k| k == name) {
            continue;
        }
        out.push(DictEntry {
            obj_id: 0,
            text: name.replace('_', " ").to_lowercase(),
            tag: format!("[{}]", name),
            type_: "ATTR".to_string(),
            raw_answer: None,
            external_ref: None,
            classification: None,
        });
    }
    out
}

pub struct StateRow {
    pub state_id: String,
    pub table_name: String,
    pub raw_data: String,
    /// Comma-joined key column names, so the resolver can keep the row's
    /// identifying fields when it projects down to a requested attribute.
    pub key_cols: String,
    pub q_sin: [i64; 4],
    pub a_cos: [i64; 4],
}

fn ingest_database_states(
    parquet_path: &str,
    table_name: &str,
    key_columns: &[String],
    wn: &WordNet,
) -> Vec<StateRow> {
    let mut states = Vec::new();
    let Ok(table) = parquet_io::read_parquet(parquet_path) else {
        eprintln!("Warning: Could not ingest states for {}", parquet_path);
        return states;
    };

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
        let raw_data = parquet_io::row_to_json(&table, row);

        states.push(StateRow {
            state_id: format!("{}_{}", table_name, row),
            table_name: table_name.to_string(),
            raw_data: serde_json::to_string(&raw_data).unwrap(),
            key_cols: key_columns.join(","),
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
        unified_dictionary.extend(ingest_reference_table(&table_path, &t.tag, &t.key_columns));
    }

    // Column names become taggable attribute words (tag = the column name itself),
    // deduped so "price" seen in several tables is indexed once.
    let mut seen_attr: HashSet<String> = HashSet::new();
    for t in &config.reference_tables {
        let table_path = format!("{}/{}", output_dir, t.file);
        for e in ingest_attribute_names(&table_path, &t.key_columns) {
            if seen_attr.insert(e.text.clone()) {
                unified_dictionary.push(e);
            }
        }
    }

    let faqs = xlsx_io::read_faqs(data_path)?;
    for (i, faq) in faqs.iter().enumerate() {
        unified_dictionary.push(DictEntry {
            obj_id: 0,
            text: faq.q.clone(),
            tag: format!("[Intent_FAQ_{}]", i),
            type_: "INTENT".to_string(),
            raw_answer: Some(faq.a.clone()),
            external_ref: faq.external_ref.clone(),
            classification: faq.classification.clone(),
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
    dict_table.add_utf8("external_ref", unified_dictionary.iter().map(|o| o.external_ref.clone()).collect());
    dict_table.add_utf8("classification", unified_dictionary.iter().map(|o| o.classification.clone()).collect());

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
        states.extend(ingest_database_states(&table_path, &t.state_name, &t.key_columns, wn));
    }

    let mut files_to_zip = vec![dict_path.clone(), emb_path.clone()];

    if !states.is_empty() {
        let mut state_table = Table::new();
        state_table.add_utf8("state_id", states.iter().map(|s| Some(s.state_id.clone())).collect());
        state_table.add_utf8("table_name", states.iter().map(|s| Some(s.table_name.clone())).collect());
        state_table.add_utf8("raw_data", states.iter().map(|s| Some(s.raw_data.clone())).collect());
        state_table.add_utf8("key_cols", states.iter().map(|s| Some(s.key_cols.clone())).collect());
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
