// Ported from mprc_engine/document_parser.py

use calamine::Reader as CalamineReader;
use quick_xml::events::Event;
use quick_xml::Reader;
use std::io::Read;
use std::path::Path;

pub fn extract_paragraphs_from_file(file_path: &str) -> Vec<String> {
    let ext = Path::new(file_path)
        .extension()
        .map(|e| e.to_string_lossy().to_lowercase())
        .unwrap_or_default();

    match ext.as_str() {
        "pdf" => extract_pdf(file_path),
        "docx" => extract_docx(file_path),
        "txt" => extract_txt(file_path),
        "xlsx" | "xls" | "csv" => extract_spreadsheet(file_path, &ext),
        _ => Vec::new(),
    }
}

fn split_paragraphs(text: &str) -> Vec<String> {
    text.split("\n\n")
        .map(|p| p.trim().to_string())
        .filter(|p| p.chars().count() > 20)
        .collect()
}

fn extract_pdf(path: &str) -> Vec<String> {
    let mut paragraphs = Vec::new();
    match pdf_extract::extract_text_by_pages(path) {
        Ok(pages) => {
            for text in pages {
                paragraphs.extend(split_paragraphs(&text));
            }
        }
        Err(e) => eprintln!("Error parsing PDF {}: {}", path, e),
    }
    paragraphs
}

fn extract_docx(path: &str) -> Vec<String> {
    let mut paragraphs = Vec::new();

    let result: Result<(), Box<dyn std::error::Error>> = (|| {
        let file = std::fs::File::open(path)?;
        let mut archive = zip::ZipArchive::new(file)?;
        let mut doc_xml = archive.by_name("word/document.xml")?;
        let mut xml_content = String::new();
        doc_xml.read_to_string(&mut xml_content)?;
        drop(doc_xml);

        let mut reader = Reader::from_str(&xml_content);
        let mut buf = Vec::new();
        let mut current = String::new();
        let mut in_t = false;
        let mut table_depth = 0u32;

        loop {
            match reader.read_event_into(&mut buf) {
                Ok(Event::Start(e)) => {
                    let name = e.name();
                    if name.as_ref() == b"w:tbl" {
                        table_depth += 1;
                    } else if name.as_ref() == b"w:t" {
                        in_t = true;
                    } else if name.as_ref() == b"w:p" {
                        current.clear();
                    }
                }
                Ok(Event::Text(t)) => {
                    if in_t {
                        if let Ok(txt) = t.unescape() {
                            current.push_str(&txt);
                        }
                    }
                }
                Ok(Event::End(e)) => {
                    let name = e.name();
                    if name.as_ref() == b"w:tbl" {
                        table_depth = table_depth.saturating_sub(1);
                    } else if name.as_ref() == b"w:t" {
                        in_t = false;
                    } else if name.as_ref() == b"w:p" {
                        // python-docx's `Document.paragraphs` excludes paragraphs
                        // nested inside tables, so we mirror that here.
                        if table_depth == 0 {
                            let trimmed = current.trim().to_string();
                            if trimmed.chars().count() > 20 {
                                paragraphs.push(trimmed);
                            }
                        }
                        current.clear();
                    }
                }
                Ok(Event::Eof) => break,
                Err(_) => break,
                _ => {}
            }
            buf.clear();
        }
        Ok(())
    })();

    if let Err(e) = result {
        eprintln!("Error parsing DOCX {}: {}", path, e);
    }

    paragraphs
}

fn extract_txt(path: &str) -> Vec<String> {
    match std::fs::read_to_string(path) {
        Ok(text) => split_paragraphs(&text),
        Err(e) => {
            eprintln!("Error parsing TXT {}: {}", path, e);
            Vec::new()
        }
    }
}

fn extract_spreadsheet(path: &str, ext: &str) -> Vec<String> {
    let mut paragraphs = Vec::new();

    if ext == "csv" {
        match csv::Reader::from_path(path) {
            Ok(mut rdr) => {
                for result in rdr.records() {
                    if let Ok(record) = result {
                        let vals: Vec<String> = record
                            .iter()
                            .filter(|v| !v.trim().is_empty())
                            .map(|v| v.to_string())
                            .collect();
                        if !vals.is_empty() {
                            paragraphs.push(vals.join(" "));
                        }
                    }
                }
            }
            Err(e) => eprintln!("Error parsing Spreadsheet {}: {}", path, e),
        }
        return paragraphs;
    }

    match calamine::open_workbook_auto(path) {
        Ok(mut workbook) => {
            let sheet_names = workbook.sheet_names().to_owned();
            if let Some(first) = sheet_names.first() {
                if let Ok(range) = workbook.worksheet_range(first) {
                    // Skip header row to match pandas.read_excel's default behaviour.
                    for row in range.rows().skip(1) {
                        let vals: Vec<String> = row
                            .iter()
                            .map(|c| c.to_string())
                            .filter(|s| !s.trim().is_empty())
                            .collect();
                        if !vals.is_empty() {
                            paragraphs.push(vals.join(" "));
                        }
                    }
                }
            }
        }
        Err(e) => eprintln!("Error parsing Spreadsheet {}: {}", path, e),
    }

    paragraphs
}
