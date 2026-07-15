use mprc_engine_rs::parquet_io::{self, Table};
use mprc_engine_rs::tokenizer::hash_word;

const DAYS: [&str; 7] = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut table = Table::new();
    let codes: Vec<Option<String>> = DAYS
        .iter()
        .map(|d| Some(hash_word(&d.to_lowercase()).to_string()))
        .collect();
    let texts: Vec<Option<String>> = DAYS.iter().map(|d| Some(d.to_string())).collect();

    table.add_utf8("day_code", codes);
    table.add_utf8("day_text", texts);

    parquet_io::write_parquet("days_code.parquet", &table)?;
    println!("Saved days_code.parquet with {} rows.", DAYS.len());
    Ok(())
}
