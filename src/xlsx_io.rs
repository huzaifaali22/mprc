// FAQ Excel sheet I/O — shared by cli.rs, build_index_root.rs, dump_faqs.rs,
// mprc_token_engine*.rs (reading), and gen_data.rs (writing).
// The sheet format is a two-column tag/value log:
//   Question: <text>
//   Answer:   <text>
//   ExternalRef: <json>   (optional, precedes the next Question:)
//   Classification: <text> (optional, precedes the next Question:)

use calamine::{open_workbook, Reader, Xlsx};
use std::error::Error;

pub struct Faq {
    pub q: String,
    pub a: String,
    pub external_ref: Option<String>,
    pub classification: Option<String>,
}

pub fn read_faqs(path: &str) -> Result<Vec<Faq>, Box<dyn Error>> {
    let mut workbook: Xlsx<_> = open_workbook(path)?;
    let range = workbook
        .worksheet_range("Sheet1")
        .map_err(|e| format!("{:?}", e))?;

    let mut faqs = Vec::new();
    let mut q: Option<String> = None;

    for row in range.rows() {
        if row.len() < 2 {
            continue;
        }
        let tag = row[0].to_string();
        let val = row[1].to_string();
        if val.trim().is_empty() {
            continue;
        }

        if tag == "Question:" {
            q = Some(val);
        } else if tag == "Answer:" {
            if let Some(qq) = q.take() {
                faqs.push(Faq {
                    q: qq,
                    a: val,
                    external_ref: None,
                    classification: None,
                });
            }
        } else if tag == "ExternalRef:" {
            // Always follows this FAQ's own Answer: row (before the next
            // Question:), so it updates the FAQ just pushed.
            if let Some(last) = faqs.last_mut() {
                last.external_ref = Some(val);
            }
        } else if tag == "Classification:" {
            if let Some(last) = faqs.last_mut() {
                last.classification = Some(val);
            }
        }
    }

    Ok(faqs)
}

pub fn write_faq_sheet(path: &str, rows: &[(&str, String)]) -> Result<(), Box<dyn Error>> {
    let mut workbook = rust_xlsxwriter::Workbook::new();
    let sheet = workbook.add_worksheet();
    sheet.set_name("Sheet1")?;
    for (i, (tag, val)) in rows.iter().enumerate() {
        sheet.write_string(i as u32, 0, *tag)?;
        sheet.write_string(i as u32, 1, val.as_str())?;
    }
    workbook.save(path)?;
    Ok(())
}
