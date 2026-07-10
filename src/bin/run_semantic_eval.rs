// Ported from paper_eval/run_semantic_eval.py

use mprc_engine_rs::retriever::MPRCRetriever;
use mprc_engine_rs::wordnet::WordNet;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let wn = WordNet::load("data/wordnet");

    println!("Initializing MPRCRetriever...");
    let retriever = MPRCRetriever::new(".", &wn)?;

    println!("\n--- Running Self-Retrieval Test (27 FAQs) ---");
    let faqs = retriever_faqs(&retriever, &wn);
    let mut self_correct = 0;
    let mut self_latencies = Vec::new();

    for faq in &faqs {
        let start = Instant::now();
        let top = retriever.search_semantic(&faq.0, &wn, 1);
        self_latencies.push(start.elapsed().as_secs_f64() * 1000.0);

        if let Some(top0) = top.first() {
            if top0.a == faq.1 {
                self_correct += 1;
            } else {
                println!("FAILED Self-Retrieval: '{}'", faq.0);
                println!("  Got: '{}...'", top0.a.chars().take(60).collect::<String>());
            }
        }
    }

    let self_acc = self_correct as f64 / faqs.len() as f64 * 100.0;
    let avg_self_lat = self_latencies.iter().sum::<f64>() / self_latencies.len() as f64;
    println!("Self-Retrieval Accuracy: {}/{} ({:.1}%)", self_correct, faqs.len(), self_acc);
    println!("Average Self-Retrieval Latency: {:.2} ms/query", avg_self_lat);

    println!("\n--- Running Paraphrase Recovery Test (32 Queries) ---");
    let paraphrase_tests: Vec<(&str, &str)> = vec![
        ("could you share your name please", "May I know your name for documentation?"),
        ("please tell me your name for the records", "May I know your name for documentation?"),
        ("where are you calling from", "Which city are you calling from?"),
        ("what is your current city", "Which city are you calling from?"),
        ("home nursing services needed", "I need nursing staff at my home."),
        ("can I get a nurse at my house", "I need nursing staff at my home."),
        ("is OPG dental X-ray available", "Do you offer OPG X-ray services?"),
        ("do you perform OPG scans", "Do you offer OPG X-ray services?"),
        ("want to book full body MRI", "I need a full body MRI scan"),
        ("mri of the whole body price", "I need a full body MRI scan"),
        ("do I need to fast before my blood test", "I want to get test done. Please let me know whether fasting is required for tests."),
        ("fasting guidelines for lab tests", "I want to get test done. Please let me know whether fasting is required for tests."),
        ("which tests are done for kidney?", "Could you please tell me which tests are done for the kidneys?"),
        ("what kidney tests do you offer", "Could you please tell me which tests are done for the kidneys?"),
        ("tests for the kidneys please", "Could you please tell me which tests are done for the kidneys?"),
        ("Could you please tell me which tests are done for the kidneys?", "Could you please tell me which tests are done for the kidneys?"),
        ("ultrasound of the abdomen booking", "I want to book an abdomen ultrasound."),
        ("need an abdominal scan", "I want to book an abdomen ultrasound."),
        ("mobile x-ray services in my area", "Do you provide Portable X-Ray service in  XYZ city?"),
        ("portable x-ray at home", "Do you provide Portable X-Ray service in  XYZ city?"),
        ("any mri deals in lahore", "I want to know discount offer for MRI in Lahore."),
        ("discounted mri scan lahore", "I want to know discount offer for MRI in Lahore."),
        ("when will I get my x-ray report", "What is the reporting time for X-ray scans?"),
        ("x-ray scan report delivery time", "What is the reporting time for X-ray scans?"),
        ("is ct scan safe during pregnancy", "Are CT scans performed on pregnant females?"),
        ("can pregnant women get a ct scan", "Are CT scans performed on pregnant females?"),
        ("bcg vaccination booking", "I want to get a BCG vaccine."),
        ("do you offer bcg vaccine", "I want to get a BCG vaccine."),
        ("doctor discounts on tests", "Is there any discount for doctors on lab tests?"),
        ("are there concessions for medical professionals", "Is there any discount for doctors on lab tests?"),
        ("do you provide home sample collection in my city", "Is home care service available in XYZ city."),
        ("homecare services contact details", "Is home care service available in XYZ city."),
    ];

    let mut para_correct = 0;
    let mut para_latencies = Vec::new();

    for (idx, (p, target_q)) in paraphrase_tests.iter().enumerate() {
        let start = Instant::now();
        let top = retriever.search_semantic(p, &wn, 1);
        para_latencies.push(start.elapsed().as_secs_f64() * 1000.0);

        let is_ok = top.first().map(|t| t.q == *target_q).unwrap_or(false);
        if is_ok {
            para_correct += 1;
        } else {
            println!("FAILED Query {}: '{}'", idx, p);
            if let Some(t) = top.first() {
                println!("  Expected: '{}'", target_q);
                println!("  Got     : '{}'", t.q);
            }
        }
    }

    let para_acc = para_correct as f64 / paraphrase_tests.len() as f64 * 100.0;
    let avg_para_lat = para_latencies.iter().sum::<f64>() / paraphrase_tests.len() as f64;
    println!("Paraphrase Recovery Accuracy: {}/{} ({:.1}%)", para_correct, paraphrase_tests.len(), para_acc);
    println!("Average Paraphrase Latency: {:.2} ms/query", avg_para_lat);

    println!("\n====================================");
    println!("    ADI-4 SEMANTIC RETRIEVAL STATS");
    println!("====================================");
    println!("Self-Retrieval    : {}/27 ({:.1}%)", self_correct, self_acc);
    println!("Paraphrase Recovery: {}/{} ({:.1}%)", para_correct, paraphrase_tests.len(), para_acc);
    let overall_avg = (self_latencies.iter().sum::<f64>() + para_latencies.iter().sum::<f64>())
        / (self_latencies.len() + para_latencies.len()) as f64;
    println!("Average Latency   : {:.2} ms", overall_avg);
    println!("====================================\n");

    Ok(())
}

fn retriever_faqs(_retriever: &MPRCRetriever, _wn: &WordNet) -> Vec<(String, String)> {
    // MPRCRetriever doesn't expose its internal faqs list publicly; re-derive
    // via a k=huge search_semantic call would reorder them, so instead we
    // read faqs_metadata.parquet directly here to iterate in original order.
    let table = mprc_engine_rs::parquet_io::read_parquet("faqs_metadata.parquet").unwrap();
    (0..table.num_rows)
        .map(|i| (table.row_str("q", i), table.row_str("a", i)))
        .collect()
}
