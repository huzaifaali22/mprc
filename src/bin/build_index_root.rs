// Ported from the root-level build_index.py (distinct from mprc_engine/indexer.py —
// this variant uses the bare-bones tokenizer and only emits faq_embeddings.parquet /
// faqs_metadata.parquet, no unified dictionary or structured-table states).

use mprc_engine_rs::mprc_math::{get_4d_tensor, STRIDE_X, STRIDE_Y, TAU};
use mprc_engine_rs::parquet_io::{self, Table};
use mprc_engine_rs::tokenizer::{get_tokens_simple, hash_word};
use mprc_engine_rs::xlsx_io;

const FAQ_XLSX_PATH: &str = "C:/Users/Huzaifa Ali/Downloads/Agentix FAQ's (1).xlsx";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("1. Loading FAQs from Downloads...");
    let faqs = xlsx_io::read_faqs(FAQ_XLSX_PATH)?;
    println!("Found {} QA pairs. Tokenizing into 4D Tensors...", faqs.len());

    let mut faq_id_col = Vec::new();
    let mut token_str_col = Vec::new();
    let mut q_sin = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut a_cos = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];

    for (faq_id, faq) in faqs.iter().enumerate() {
        let tokens = get_tokens_simple(&faq.q);
        for (m, word) in tokens.iter().enumerate() {
            let theta = hash_word(word);
            let theta_m = (theta + m as i64).rem_euclid(TAU);
            let sin_val = theta_m * STRIDE_X;
            let cos_val = theta_m * STRIDE_Y;
            let sin_tensor = get_4d_tensor(sin_val);
            let cos_tensor = get_4d_tensor(cos_val);

            faq_id_col.push(faq_id as i64);
            token_str_col.push(Some(word.clone()));
            for i in 0..4 {
                q_sin[i].push(sin_tensor[i]);
                a_cos[i].push(cos_tensor[i]);
            }
        }
    }

    let mut faq_table = Table::new();
    faq_table.add_int64("faq_id", (0..faqs.len() as i64).collect());
    faq_table.add_utf8("q", faqs.iter().map(|f| Some(f.q.clone())).collect());
    faq_table.add_utf8("a", faqs.iter().map(|f| Some(f.a.clone())).collect());
    faq_table.add_utf8("external_ref", faqs.iter().map(|f| f.external_ref.clone()).collect());
    faq_table.add_utf8("classification", faqs.iter().map(|f| f.classification.clone()).collect());
    parquet_io::write_parquet("faqs_metadata.parquet", &faq_table)?;

    let mut emb_table = Table::new();
    emb_table.add_int64("faq_id", faq_id_col);
    emb_table.add_utf8("token_str", token_str_col);
    for i in 0..4 {
        emb_table.add_int64(&format!("q_sin_{}", i), std::mem::take(&mut q_sin[i]));
    }
    for i in 0..4 {
        emb_table.add_int64(&format!("a_cos_{}", i), std::mem::take(&mut a_cos[i]));
    }
    parquet_io::write_parquet("faq_embeddings.parquet", &emb_table)?;

    println!("Index built! Saved {} 4D Token Tensors to faq_embeddings.parquet.", emb_table.num_rows);
    Ok(())
}
