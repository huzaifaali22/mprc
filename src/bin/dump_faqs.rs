// Ported from dump_faqs.py

use mprc_engine_rs::xlsx_io;

const FAQ_XLSX_PATH: &str = "C:/Users/Huzaifa Ali/Downloads/Agentix FAQ's.xlsx";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let faqs = xlsx_io::read_faqs(FAQ_XLSX_PATH)?;

    for (i, f) in faqs.iter().take(5).enumerate() {
        println!("FAQ {}:", i);
        println!("  Q: {}", f.q);
        let a_preview: String = f.a.chars().take(60).collect();
        println!("  A: {}...", a_preview);
    }

    Ok(())
}
