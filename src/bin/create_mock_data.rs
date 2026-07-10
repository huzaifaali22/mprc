// Ported from create_mock_data.py

use mprc_engine_rs::parquet_io::{self, Table};
use serde_json::json;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let external_refs_config = json!({
        "timings": {
            "reference_table": "centers_data.parquet",
            "lookup_columns": ["X"],
            "target_columns": ["center_name"],
            "return_columns": ["timing"],
            "response_template": "The timings for {X} center are {timing}."
        },
        "ultrasound": {
            "reference_table": "doctors_schedule.parquet",
            "lookup_columns": ["X", "Y"],
            "target_columns": ["doctor_name", "location_name"],
            "return_columns": ["timings", "status"],
            "response_template": "Doctor {X} is {status} at {Y} during {timings}."
        }
    });
    std::fs::write("external_refs.json", serde_json::to_string_pretty(&external_refs_config)?)?;

    let mut centers = Table::new();
    centers.add_utf8("center_name", vec![Some("Johar Town".into()), Some("DHA".into()), Some("Gulberg".into())]);
    centers.add_utf8(
        "timing",
        vec![
            Some("09:00 AM - 10:00 PM".into()),
            Some("24 Hours".into()),
            Some("08:00 AM - 08:00 PM".into()),
        ],
    );
    parquet_io::write_parquet("centers_data.parquet", &centers)?;

    let mut doctors = Table::new();
    doctors.add_utf8(
        "doctor_name",
        vec![Some("Doctor Smith".into()), Some("Doctor Smith".into()), Some("Doctor Khan".into())],
    );
    doctors.add_utf8(
        "location_name",
        vec![Some("Johar Town".into()), Some("DHA".into()), Some("Gulberg".into())],
    );
    doctors.add_utf8(
        "timings",
        vec![Some("02:00 PM - 05:00 PM".into()), Some("09:00 AM - 01:00 PM".into()), Some("N/A".into())],
    );
    doctors.add_utf8(
        "status",
        vec![Some("Available".into()), Some("Available".into()), Some("Not Available".into())],
    );
    parquet_io::write_parquet("doctors_schedule.parquet", &doctors)?;

    let mut tests = Table::new();
    tests.add_utf8("test_name", vec![Some("Ultrasound".into()), Some("X-ray".into()), Some("Blood Test".into())]);
    tests.add_utf8("price", vec![Some("1500".into()), Some("2000".into()), Some("500".into())]);
    parquet_io::write_parquet("tests_data.parquet", &tests)?;

    println!("Mock External References & Parquet Tables Built.");
    Ok(())
}
