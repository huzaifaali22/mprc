// Ported from paper_eval/gen_queries.py

use serde_json::json;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut queries = Vec::new();

    let centers: [(&str, &str, &str); 8] = [
        ("Johar Town", "09:00 AM - 10:00 PM", "Johar Town"),
        ("Defence", "24 Hours", "Defence"),
        ("Gulberg", "08:00 AM - 08:00 PM", "Gulberg"),
        ("Model Town", "09:00 AM - 09:00 PM", "Model Town"),
        ("Faisal Town", "08:00 AM - 10:00 PM", "Faisal Town"),
        ("Samanabad", "10:00 AM - 08:00 PM", "Samanabad"),
        ("Shadman", "09:00 AM - 06:00 PM", "Shadman"),
        ("Wapda Town", "08:00 AM - 11:00 PM", "Wapda Town"),
    ];
    for (name, timing, label) in centers {
        queries.push(json!({
            "query": format!("What are the timings of your {} center/lab?", label),
            "expected": {"center_name": name, "timing": timing},
            "category": "valid_center"
        }));
    }

    let tests: [(&str, &str); 11] = [
        ("Ultrasound", "1500"),
        ("X-ray", "2000"),
        ("Blood Test", "500"),
        ("MRI", "5000"),
        ("CT Scan", "8000"),
        ("Electrocardiogram", "1200"),
        ("CBC", "800"),
        ("Liver Function Test", "2500"),
        ("Renal Function Test", "2200"),
        ("Lipid Profile", "1800"),
        ("Urine Analysis", "400"),
    ];
    for (name, price) in tests {
        queries.push(json!({
            "query": format!("What is the price of {}?", name),
            "expected": {"test_name": name, "price": price},
            "category": "valid_test"
        }));
    }

    let doctors: [(&str, &str, &str, &str); 10] = [
        ("Doctor Smith", "Johar Town", "02:00 PM - 05:00 PM", "Available"),
        ("Doctor Smith", "Defence", "09:00 AM - 01:00 PM", "Available"),
        ("Doctor Khan", "Gulberg", "N/A", "Not Available"),
        ("Doctor Khan", "Model Town", "05:00 PM - 08:00 PM", "Available"),
        ("Doctor Ali", "Faisal Town", "01:00 PM - 04:00 PM", "Available"),
        ("Doctor Ali", "Samanabad", "09:00 AM - 12:00 PM", "Available"),
        ("Doctor Ahmed", "Shadman", "06:00 PM - 09:00 PM", "Available"),
        ("Doctor Ahmed", "Wapda Town", "03:00 PM - 06:00 PM", "Available"),
        ("Doctor Fatima", "Defence", "10:00 AM - 01:00 PM", "Available"),
        ("Doctor Fatima", "Johar Town", "04:00 PM - 07:00 PM", "Available"),
    ];
    for (doc, loc, timings, status) in doctors {
        queries.push(json!({
            "query": format!("timings for {} at {}", doc, loc),
            "expected": {"doctor_name": doc, "location_name": loc, "timings": timings, "status": status},
            "category": "valid_doctor"
        }));
    }

    let invalid_combos: [(&str, &str); 10] = [
        ("Doctor Smith", "Gulberg"),
        ("Doctor Smith", "Model Town"),
        ("Doctor Khan", "Johar Town"),
        ("Doctor Khan", "Defence"),
        ("Doctor Ali", "Johar Town"),
        ("Doctor Ahmed", "Defence"),
        ("Doctor Fatima", "Gulberg"),
        ("Doctor Fatima", "Model Town"),
        ("Doctor Smith", "Faisal Town"),
        ("Doctor Khan", "Faisal Town"),
    ];
    for (doc, loc) in invalid_combos {
        queries.push(json!({
            "query": format!("timings for {} at {}", doc, loc),
            "expected": null,
            "category": "invalid_combo"
        }));
    }

    let oov_queries = [
        "timings for Doctor Watson at Johar Town",
        "Ultrasound price at Bahria Town",
        "What are the timings of your Islamabad center?",
        "What is the price of Covid test?",
        "Doctor Watson at Gulberg",
    ];
    for q in oov_queries {
        queries.push(json!({"query": q, "expected": null, "category": "oov"}));
    }

    let gibberish = ["random gibberish words", "hello there", "is there any doctor available"];
    for q in gibberish {
        queries.push(json!({"query": q, "expected": null, "category": "gibberish"}));
    }

    std::fs::create_dir_all("paper_eval")?;
    std::fs::write("paper_eval/queries.json", serde_json::to_string_pretty(&queries)?)?;
    println!("Generated {} queries at paper_eval/queries.json", queries.len());

    Ok(())
}
