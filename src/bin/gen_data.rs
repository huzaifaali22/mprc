// Ported from paper_eval/gen_data.py

use mprc_engine_rs::parquet_io::{self, Table};
use mprc_engine_rs::xlsx_io;
use serde_json::json;

const FAQ_XLSX_PATH: &str = "C:/Users/Huzaifa Ali/Downloads/Agentix FAQ's.xlsx";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Generating synthetic reference database (seed=7)...");

    let centers_names = [
        "Johar Town", "Defence", "Gulberg", "Model Town", "Faisal Town", "Samanabad", "Shadman", "Wapda Town",
    ];
    let centers_timings = [
        "09:00 AM - 10:00 PM",
        "24 Hours",
        "08:00 AM - 08:00 PM",
        "09:00 AM - 09:00 PM",
        "08:00 AM - 10:00 PM",
        "10:00 AM - 08:00 PM",
        "09:00 AM - 06:00 PM",
        "08:00 AM - 11:00 PM",
    ];
    let mut centers = Table::new();
    centers.add_utf8("center_name", centers_names.iter().map(|s| Some(s.to_string())).collect());
    centers.add_utf8("timing", centers_timings.iter().map(|s| Some(s.to_string())).collect());
    parquet_io::write_parquet("centers_data.parquet", &centers)?;
    println!("Saved {} centers.", centers_names.len());

    let test_names = [
        "Ultrasound", "X-ray", "Blood Test", "MRI", "CT Scan", "Electrocardiogram", "CBC", "Liver Function Test",
        "Renal Function Test", "Lipid Profile", "Urine Analysis",
    ];
    let test_prices = ["1500", "2000", "500", "5000", "8000", "1200", "800", "2500", "2200", "1800", "400"];
    let mut tests = Table::new();
    tests.add_utf8("test_name", test_names.iter().map(|s| Some(s.to_string())).collect());
    tests.add_utf8("price", test_prices.iter().map(|s| Some(s.to_string())).collect());
    parquet_io::write_parquet("tests_data.parquet", &tests)?;
    println!("Saved {} tests.", test_names.len());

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
    let mut doctors_table = Table::new();
    doctors_table.add_utf8("doctor_name", doctors.iter().map(|d| Some(d.0.to_string())).collect());
    doctors_table.add_utf8("location_name", doctors.iter().map(|d| Some(d.1.to_string())).collect());
    doctors_table.add_utf8("timings", doctors.iter().map(|d| Some(d.2.to_string())).collect());
    doctors_table.add_utf8("status", doctors.iter().map(|d| Some(d.3.to_string())).collect());
    parquet_io::write_parquet("doctors_schedule.parquet", &doctors_table)?;
    println!("Saved {} doctor schedules.", doctors.len());

    let ext_timings = json!({
        "reference_table": "centers_data.parquet",
        "lookup_columns": ["X"],
        "target_columns": ["center_name"],
        "return_columns": ["timing"],
        "response_template": "The timings for {X} center are {timing}."
    });
    let ext_schedule = json!({
        "reference_table": "doctors_schedule.parquet",
        "lookup_columns": ["X", "Y"],
        "target_columns": ["doctor_name", "location_name"],
        "return_columns": ["timings", "status"],
        "response_template": "Doctor {X} is {status} at {Y} during {timings}."
    });
    let ext_tests = json!({
        "reference_table": "tests_data.parquet",
        "lookup_columns": ["X"],
        "target_columns": ["test_name"],
        "return_columns": ["price"],
        "response_template": "The price of {X} is {price}."
    });

    let rows = vec![
        ("Question:", "What are the timings of your Johar Town center/lab?".to_string()),
        ("Answer:", "The timings for Johar Town center are 09:00 AM - 10:00 PM.".to_string()),
        ("ExternalRef:", ext_timings.to_string()),
        (
            "Question:",
            "Want to perform Ultrasound/ Are you doing in your lab? Doctor Smith at Johar Town?".to_string(),
        ),
        ("Answer:", "Doctor Smith is Available at Johar Town during 02:00 PM - 05:00 PM.".to_string()),
        ("ExternalRef:", ext_schedule.to_string()),
        ("Question:", "Can I get a Blood Test done by Doctor Khan at Gulberg?".to_string()),
        ("Answer:", "Doctor Khan is Not Available at Gulberg during N/A.".to_string()),
        ("ExternalRef:", ext_schedule.to_string()),
        ("Question:", "What is the price of Blood Test?".to_string()),
        ("Answer:", "The price of Blood Test is 500.".to_string()),
        ("ExternalRef:", ext_tests.to_string()),
    ];

    xlsx_io::write_faq_sheet(FAQ_XLSX_PATH, &rows)?;
    println!("Saved FAQ Excel sheet to {}", FAQ_XLSX_PATH);

    Ok(())
}
