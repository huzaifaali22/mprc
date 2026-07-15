// Parses the free-text "Timing" column of doctors_timings_list.md (row order
// matches doctors_data.parquet exactly, 217 rows) into canonical clock-range
// strings (e.g. "9am to 2pm" -> "09:00am-02:00pm"), hashes each unique range
// through hash_word (Z256 ring, tokenizer.rs) to get its reference code, and
// writes:
//   - timing_codes.parquet (timing_code, timing_text): one row per unique range
//   - doctors_data.parquet "timings" column: list<int64> of codes per doctor,
//     empty when the row had no parseable range (N/A, On Call, day-only text,
//     or a data misalignment in the source table).
//
// A 256-value ring can't fit every possible timing string collision-free, so
// hash_word's raw output is only used as a starting point: on collision we
// linearly probe (skipping the 4 anchor values via get_valid_phase) until a
// free slot is found. This guarantees every *distinct* range actually present
// in this dataset gets its own code, which plain hash_word alone could not.
use mprc_engine_rs::mprc_math::get_valid_phase;
use mprc_engine_rs::parquet_io::{self, Table};
use mprc_engine_rs::tokenizer::hash_word;
use regex::Regex;
use std::collections::{HashMap, HashSet};

fn parse_doctor_rows(path: &str) -> Vec<String> {
    let content = std::fs::read_to_string(path).expect("read doctors_timings_list.md");
    let mut rows = Vec::new();
    for line in content.lines() {
        let line = line.trim();
        if !line.starts_with('|') {
            continue;
        }
        let cols: Vec<&str> = line.trim_matches('|').split('|').map(|s| s.trim()).collect();
        if cols.len() < 2 {
            continue;
        }
        if cols[0] == "Doctor Name" || cols[0].starts_with(":---") {
            continue;
        }
        rows.push(cols[1].to_string());
    }
    rows
}

fn normalize_meridiem(s: &str) -> String {
    s.to_lowercase().replace('.', "").replace(' ', "").chars().take(2).collect()
}

fn parse_ranges(text: &str, range_re: &Regex) -> Vec<String> {
    let mut out = Vec::new();
    for caps in range_re.captures_iter(text) {
        let h1: i64 = caps[1].parse().unwrap();
        let m1: i64 = caps.get(2).map(|m| m.as_str().parse().unwrap()).unwrap_or(0);
        let ap1 = caps.get(3).map(|m| normalize_meridiem(m.as_str()));
        let h2: i64 = caps[4].parse().unwrap();
        let m2: i64 = caps.get(5).map(|m| m.as_str().parse().unwrap()).unwrap_or(0);
        let ap2 = caps.get(6).map(|m| normalize_meridiem(m.as_str()));

        let (ap1, ap2) = match (ap1, ap2) {
            (Some(a), Some(b)) => (a, b),
            (Some(a), None) => (a.clone(), a),
            (None, Some(b)) => (b.clone(), b),
            (None, None) => continue, // no am/pm anywhere in the match, can't resolve
        };

        let disp = |h: i64| { let h = h % 12; if h == 0 { 12 } else { h } };
        out.push(format!("{:02}:{:02}{}-{:02}:{:02}{}", disp(h1), m1, ap1, disp(h2), m2, ap2));
    }
    out
}

fn assign_code(text: &str, used: &mut HashSet<i64>) -> i64 {
    let base = hash_word(text);
    let mut offset = 0i64;
    loop {
        let cand = get_valid_phase(base + offset);
        if used.insert(cand) {
            return cand;
        }
        offset += 1;
    }
}

fn dedup_preserve_order(items: Vec<String>) -> Vec<String> {
    let mut seen = HashSet::new();
    items.into_iter().filter(|x| seen.insert(x.clone())).collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let range_re = Regex::new(
        r"(?i)(\d{1,2})(?:[:.](\d{2}))?\s*([ap]\.?\s?m+\.?)?\s*(?:to|-|\u{2013}|\u{2014})\s*(\d{1,2})(?:[:.](\d{2}))?\s*([ap]\.?\s?m+\.?)?",
    )?;

    let raw_rows = parse_doctor_rows("doctors_timings_list.md");
    let per_row_ranges: Vec<Vec<String>> = raw_rows
        .iter()
        .map(|t| dedup_preserve_order(parse_ranges(t, &range_re)))
        .collect();

    let mut unique_texts: Vec<String> = per_row_ranges
        .iter()
        .flatten()
        .cloned()
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    unique_texts.sort();

    let mut used = HashSet::new();
    let mut code_map: HashMap<String, i64> = HashMap::new();
    for text in &unique_texts {
        let code = assign_code(text, &mut used);
        code_map.insert(text.clone(), code);
    }

    let mut codes_table = Table::new();
    let codes: Vec<Option<String>> = unique_texts.iter().map(|t| Some(code_map[t].to_string())).collect();
    let texts: Vec<Option<String>> = unique_texts.iter().map(|t| Some(t.clone())).collect();
    codes_table.add_utf8("timing_code", codes);
    codes_table.add_utf8("timing_text", texts);
    parquet_io::write_parquet("timing_codes.parquet", &codes_table)?;
    println!("Saved timing_codes.parquet with {} unique timings (0 collisions).", unique_texts.len());

    let mut table = parquet_io::read_parquet("doctors_data.parquet")?;
    assert_eq!(per_row_ranges.len(), table.num_rows, "timing row count must match doctors_data.parquet");
    let timings: Vec<Vec<i64>> = per_row_ranges
        .iter()
        .map(|ranges| ranges.iter().map(|t| code_map[t]).collect())
        .collect();

    table.columns.retain(|(name, _)| name != "timings");
    table.add_int64_list("timings", timings);
    parquet_io::write_parquet("doctors_data.parquet", &table)?;
    println!("Added timings column to doctors_data.parquet ({} rows).", table.num_rows);

    Ok(())
}
