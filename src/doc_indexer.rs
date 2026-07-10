// Ported from mprc_engine/doc_indexer.py

use crate::document_parser;
use crate::mprc_math::{get_4d_tensor, STRIDE_X, STRIDE_Y, TAU};
use crate::parquet_io::{self, Table};
use crate::siliq;
use crate::tokenizer::{self, hash_word};
use crate::wordnet::WordNet;
use std::error::Error;
use std::path::Path;

struct DictRow {
    obj_id: i64,
    text: String,
    tag: String,
    type_: String,
    raw_answer: String,
}

struct EmbRow {
    obj_id: i64,
    token_str: String,
    token_pos: i64,
    sin: [i64; 4],
    cos: [i64; 4],
}

/// Parses a document, chunks it, and adds the topological embeddings to documents.siliq.
/// Returns the number of paragraphs ingested (matches ingest_document's return in Python).
pub fn ingest_document(file_path: &str, data_dir: &str, wn: &WordNet) -> Result<usize, Box<dyn Error>> {
    let paragraphs = document_parser::extract_paragraphs_from_file(file_path);
    if paragraphs.is_empty() {
        return Ok(0);
    }

    let doc_name = Path::new(file_path)
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| file_path.to_string());

    let siliq_path = format!("{}/documents.siliq", data_dir);
    let mut dict_metadata: Vec<DictRow> = Vec::new();
    let mut records: Vec<EmbRow> = Vec::new();
    let mut start_obj_id = 0i64;

    if Path::new(&siliq_path).exists() {
        if siliq::member_exists(&siliq_path, "doc_dict_metadata.parquet") {
            if let Some(tmp) = siliq::extract_member(&siliq_path, "doc_dict_metadata.parquet") {
                let table = parquet_io::read_parquet(&tmp)?;
                let _ = std::fs::remove_file(&tmp);
                start_obj_id = table.num_rows as i64;
                for row in 0..table.num_rows {
                    dict_metadata.push(DictRow {
                        obj_id: table.row_i64("obj_id", row),
                        text: table.row_str("text", row),
                        tag: table.row_str("tag", row),
                        type_: table.row_str("type", row),
                        raw_answer: table.row_str("raw_answer", row),
                    });
                }
            }
        }
        if siliq::member_exists(&siliq_path, "doc_embeddings.parquet") {
            if let Some(tmp) = siliq::extract_member(&siliq_path, "doc_embeddings.parquet") {
                let table = parquet_io::read_parquet(&tmp)?;
                let _ = std::fs::remove_file(&tmp);
                for row in 0..table.num_rows {
                    records.push(EmbRow {
                        obj_id: table.row_i64("obj_id", row),
                        token_str: table.row_str("token_str", row),
                        token_pos: table.row_i64("token_pos", row),
                        sin: [
                            table.row_i64("q_sin_0", row),
                            table.row_i64("q_sin_1", row),
                            table.row_i64("q_sin_2", row),
                            table.row_i64("q_sin_3", row),
                        ],
                        cos: [
                            table.row_i64("a_cos_0", row),
                            table.row_i64("a_cos_1", row),
                            table.row_i64("a_cos_2", row),
                            table.row_i64("a_cos_3", row),
                        ],
                    });
                }
            }
        }
    }

    for (i, para) in paragraphs.iter().enumerate() {
        let obj_id = start_obj_id + i as i64;
        dict_metadata.push(DictRow {
            obj_id,
            text: para.clone(),
            tag: format!("[{}_Chunk_{}]", doc_name, i),
            type_: "DOCUMENT_CHUNK".to_string(),
            raw_answer: para.clone(),
        });

        let tokens = tokenizer::get_tokens(para, wn);
        for (m, word) in tokens.iter().take(256).enumerate() {
            let theta = hash_word(word);
            let theta_m = (theta + m as i64).rem_euclid(TAU);
            let sin_val = theta_m * STRIDE_X;
            let cos_val = theta_m * STRIDE_Y;

            records.push(EmbRow {
                obj_id,
                token_str: word.clone(),
                token_pos: m as i64,
                sin: get_4d_tensor(sin_val),
                cos: get_4d_tensor(cos_val),
            });
        }
    }

    let mut dict_table = Table::new();
    dict_table.add_int64("obj_id", dict_metadata.iter().map(|r| r.obj_id).collect());
    dict_table.add_utf8("text", dict_metadata.iter().map(|r| Some(r.text.clone())).collect());
    dict_table.add_utf8("tag", dict_metadata.iter().map(|r| Some(r.tag.clone())).collect());
    dict_table.add_utf8("type", dict_metadata.iter().map(|r| Some(r.type_.clone())).collect());
    dict_table.add_utf8("raw_answer", dict_metadata.iter().map(|r| Some(r.raw_answer.clone())).collect());

    let mut emb_table = Table::new();
    emb_table.add_int64("obj_id", records.iter().map(|r| r.obj_id).collect());
    emb_table.add_utf8("token_str", records.iter().map(|r| Some(r.token_str.clone())).collect());
    emb_table.add_int64("token_pos", records.iter().map(|r| r.token_pos).collect());
    for i in 0..4 {
        emb_table.add_int64(&format!("q_sin_{}", i), records.iter().map(|r| r.sin[i]).collect());
    }
    for i in 0..4 {
        emb_table.add_int64(&format!("a_cos_{}", i), records.iter().map(|r| r.cos[i]).collect());
    }

    let dict_path = format!("{}/doc_dict_metadata.parquet", data_dir);
    let emb_path = format!("{}/doc_embeddings.parquet", data_dir);
    parquet_io::write_parquet(&dict_path, &dict_table)?;
    parquet_io::write_parquet(&emb_path, &emb_table)?;

    siliq::package_and_cleanup(&siliq_path, &[dict_path, emb_path])?;

    Ok(paragraphs.len())
}
