// Helpers for packaging/reading .siliq databases — plain zip archives of
// parquet + json member files, matching the Python `zipfile` usage throughout
// mprc_engine/indexer.py, doc_indexer.py, stream_tagger.py, etc.

use std::error::Error;
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

/// Extracts a single member from a .siliq (zip) archive into a temp file next
/// to it, returning the temp file's path so callers can hand it to
/// `parquet_io::read_parquet`. Returns None if the archive or member is missing.
pub fn extract_member(siliq_path: &str, member: &str) -> Option<String> {
    let file = File::open(siliq_path).ok()?;
    let mut archive = zip::ZipArchive::new(file).ok()?;
    let mut entry = archive.by_name(member).ok()?;
    let mut buf = Vec::new();
    entry.read_to_end(&mut buf).ok()?;

    let tmp_path = format!("{}.{}.tmp", siliq_path, member.replace(['/', '\\'], "_"));
    let mut out = File::create(&tmp_path).ok()?;
    out.write_all(&buf).ok()?;
    Some(tmp_path)
}

pub fn read_member_bytes(siliq_path: &str, member: &str) -> Option<Vec<u8>> {
    let file = File::open(siliq_path).ok()?;
    let mut archive = zip::ZipArchive::new(file).ok()?;
    let mut entry = archive.by_name(member).ok()?;
    let mut buf = Vec::new();
    entry.read_to_end(&mut buf).ok()?;
    Some(buf)
}

pub fn member_exists(siliq_path: &str, member: &str) -> bool {
    let Ok(file) = File::open(siliq_path) else {
        return false;
    };
    let Ok(mut archive) = zip::ZipArchive::new(file) else {
        return false;
    };
    let found = archive.by_name(member).is_ok();
    found
}

/// Packages the given files (by path) into a new .siliq zip archive using
/// just their basenames as member names, then deletes the source files
/// (mirrors the Python indexer's cleanup step).
pub fn package_and_cleanup(siliq_path: &str, files: &[String]) -> Result<(), Box<dyn Error>> {
    let file = File::create(siliq_path)?;
    let mut zip = zip::ZipWriter::new(file);
    let options: zip::write::FileOptions<()> =
        zip::write::FileOptions::default().compression_method(zip::CompressionMethod::Deflated);

    for f in files {
        if !Path::new(f).exists() {
            continue;
        }
        let name = Path::new(f)
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_string();
        zip.start_file(name, options)?;
        let mut buf = Vec::new();
        File::open(f)?.read_to_end(&mut buf)?;
        zip.write_all(&buf)?;
    }
    zip.finish()?;

    for f in files {
        let _ = std::fs::remove_file(f);
    }

    Ok(())
}
