// Ported from mprc_engine/tokenizer.py

use crate::mprc_math::{get_valid_phase, STRIDE_Y};
use crate::porter;
use crate::wordnet::WordNet;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

/// Roman Urdu -> English term dictionary (e.g. "gurday" -> "kidney"), baked
/// into the binary at compile time from `roman_urdu_synonyms.json`. Kept as
/// a plain data file (rather than hardcoded match arms) so new terms can be
/// added without touching this module's logic.
fn roman_urdu_map() -> &'static HashMap<String, String> {
    static MAP: OnceLock<HashMap<String, String>> = OnceLock::new();
    MAP.get_or_init(|| {
        let raw = include_str!("../roman_urdu_synonyms.json");
        serde_json::from_str(raw).unwrap_or_default()
    })
}

pub fn stopwords() -> &'static HashSet<&'static str> {
    static STOPWORDS: OnceLock<HashSet<&'static str>> = OnceLock::new();
    STOPWORDS.get_or_init(|| {
        [
            "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "you're",
            "you've", "you'll", "you'd", "your", "yours", "yourself", "yourselves", "he",
            "him", "his", "himself", "she", "she's", "her", "hers", "herself", "it", "it's",
            "its", "itself", "they", "them", "their", "theirs", "themselves", "what", "which",
            "who", "whom", "this", "that", "that'll", "these", "those", "am", "is", "are",
            "was", "were", "be", "been", "being", "have", "has", "had", "having", "do", "does",
            "did", "doing", "a", "an", "the", "and", "but", "if", "or", "because", "as", "until",
            "while", "of", "at", "by", "for", "with", "about", "against", "between", "into",
            "through", "during", "before", "after", "above", "below", "to", "from", "up", "down",
            "in", "out", "on", "off", "over", "under", "again", "further", "then", "once", "here",
            "there", "when", "where", "why", "how", "all", "any", "both", "each", "few", "more",
            "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same", "so",
            "than", "too", "very", "s", "t", "can", "will", "just", "don", "don't", "should",
            "should've", "now", "d", "ll", "m", "o", "re", "ve", "y", "ain", "aren", "aren't",
            "couldn", "couldn't", "didn", "didn't", "doesn", "doesn't", "hadn", "hadn't",
            "hasn", "hasn't", "haven", "haven't", "isn", "isn't", "ma", "mightn", "mightn't",
            "mustn", "mustn't", "needn", "needn't", "shan", "shan't", "shouldn", "shouldn't",
            "wasn", "wasn't", "weren", "weren't", "won", "won't", "wouldn", "wouldn't",
            "please", "tell", "know", "could",
            // Roman Urdu function words (particles, pronouns, auxiliary/"to do"
            // verb forms, question words) — mirrors the English stopwords
            // above so mixed-language queries like "Awan town lab ka time kya
            // h" or "kya ap ... provide krty h" don't have their content
            // words (branch names, "time", "provide") drowned out by grammar.
            "ka", "ki", "ke", "kaa", "kii", "kay", "k",
            "hai", "hain", "h", "hy", "ha", "hoga", "hogi", "hoon", "hun",
            "ho", "hota", "hoti", "hotay", "hotey",
            "kya", "kyun", "kiun", "kaisay", "kaise", "kese", "kahan", "kaha",
            "kab", "kaun", "kis", "kisi", "kitna", "kitni", "kitne",
            "kar", "kr", "krna", "karna", "krny", "karny", "krta", "karta",
            "krti", "karti", "krte", "karte", "krty", "karty", "kiya", "kia",
            "hua", "hui", "hue", "huay",
            "ap", "aap", "tum", "tu", "hum", "hm", "unn", "un", "iss", "is",
            "uss", "us", "ye", "yeh", "wo", "woh", "inn", "unhein", "unhe",
            "mein", "me", "mujhe", "mjhy", "mera", "meri", "mere",
            "tera", "teri", "tere", "uska", "uski", "uske", "iska", "iski", "iske",
            "hamara", "hamari", "hamare",
            "se", "sy", "ko", "ku", "pe", "pr", "par",
            "tha", "thi", "thay", "the",
            "raha", "rha", "rahi", "rhi", "rahay", "rhy", "rahey",
            "liye", "liy", "lye", "wala", "wali", "walay", "waly",
            "jo", "bhi", "nahi", "nahin", "nhi", "haan", "han",
            "aur", "ya", "lekin", "magar", "agar", "phir", "abhi",
            "sab", "sub", "bas", "bs", "sirf", "bhai", "yaar",
            "tw", "to",
        ]
        .into_iter()
        .collect()
    })
}

fn normalize(text: &str) -> String {
    text.to_lowercase()
        .chars()
        .filter(|c| !c.is_ascii_punctuation())
        .collect()
}

/// Canonicalizes known word-level abbreviation/translation equivalents to a
/// single form so index-time entity text (e.g. "Dr Asma Abdullah") and
/// query-time text (e.g. "doctor Asma Abdullah", or Roman Urdu like "gurday"
/// for "kidney") tokenize identically. Applied uniformly by `get_tokens`, so
/// both indexing and querying stay in sync automatically — no separate
/// synonym table to keep in step.
fn canonicalize_abbreviation(word: &str) -> String {
    match word {
        "doctor" => "dr".to_string(),
        _ => roman_urdu_map().get(word).cloned().unwrap_or_else(|| word.to_string()),
    }
}

/// Cleans, tokenizes, removes stopwords, splits concatenated compound words
/// using WordNet, and stems words for robust structural mapping.
pub fn get_tokens(text: &str, wn: &WordNet) -> Vec<String> {
    let normalized = normalize(text);
    let words: Vec<&str> = normalized.split_whitespace().collect();
    let sw = stopwords();
    let mut stopwords_debug: Vec<&str> = sw.iter().copied().collect();
    stopwords_debug.sort_unstable();

    // println!("[tokenizer] normalized: {}", normalized);
    // println!("[tokenizer] words: {:?}", words);
    // println!("[tokenizer] stopwords: {:?}", stopwords_debug);

    let mut split_words: Vec<String> = Vec::new();
    for w in words {
        let w = canonicalize_abbreviation(w);
        if w.is_empty() || sw.contains(w.as_str()) {
            continue;
        }

        if w.chars().count() > 6 && !wn.has_synsets(&w) {
            let chars: Vec<char> = w.chars().collect();
            let mut split_found = false;
            for i in 3..chars.len().saturating_sub(2) {
                let left: String = chars[..i].iter().collect();
                let right: String = chars[i..].iter().collect();
                if wn.has_synsets(&left) && wn.has_synsets(&right) {
                    split_words.push(left);
                    split_words.push(right);
                    split_found = true;
                    break;
                }
            }
            if !split_found {
                split_words.push(w);
            }
        } else {
            split_words.push(w);
        }
    }

    split_words
        .into_iter()
        .filter(|w| !sw.contains(w.as_str()))
        .map(|w| porter::stem(&w))
        .collect()
}

/// Same tokenization pipeline as `get_tokens`, but also records which
/// whitespace-delimited word of the ORIGINAL (un-normalized) query text each
/// output token came from — used to highlight matched spans back in the raw
/// query text (stream_tagger's NER-stream display). Kept as a separate
/// function, duplicating the pipeline rather than sharing code with
/// `get_tokens`, so that function (used by index-building and every other
/// caller) stays byte-for-byte untouched.
///
/// Splits the RAW text first and normalizes each word independently (unlike
/// `get_tokens`, which normalizes the whole text before splitting) so a
/// word that's pure punctuation becomes an empty string at its own index
/// instead of vanishing and shifting later word indices out of alignment.
pub fn get_tokens_with_word_idx(text: &str, wn: &WordNet) -> Vec<(String, usize)> {
    let raw_words: Vec<&str> = text.split_whitespace().collect();
    let sw = stopwords();

    let mut split_words: Vec<(String, usize)> = Vec::new();
    for (raw_idx, raw_w) in raw_words.iter().enumerate() {
        let cleaned: String = raw_w.to_lowercase().chars().filter(|c| !c.is_ascii_punctuation()).collect();
        let w = canonicalize_abbreviation(&cleaned);
        if w.is_empty() || sw.contains(w.as_str()) {
            continue;
        }

        if w.chars().count() > 6 && !wn.has_synsets(&w) {
            let chars: Vec<char> = w.chars().collect();
            let mut split_found = false;
            for i in 3..chars.len().saturating_sub(2) {
                let left: String = chars[..i].iter().collect();
                let right: String = chars[i..].iter().collect();
                if wn.has_synsets(&left) && wn.has_synsets(&right) {
                    split_words.push((left, raw_idx));
                    split_words.push((right, raw_idx));
                    split_found = true;
                    break;
                }
            }
            if !split_found {
                split_words.push((w, raw_idx));
            }
        } else {
            split_words.push((w, raw_idx));
        }
    }

    split_words
        .into_iter()
        .filter(|(w, _)| !sw.contains(w.as_str()))
        .map(|(w, idx)| (porter::stem(&w), idx))
        .collect()
}

/// The bare-bones tokenizer duplicated locally in the root-level experiment
/// scripts (build_index.py, mprc_4d_engine.py, mprc_token_engine.py): no
/// stopwords, no stemming, no WordNet — just lowercase + strip punctuation + split.
pub fn get_tokens_simple(text: &str) -> Vec<String> {
    normalize(text).split_whitespace().map(String::from).collect()
}

/// Discrete string hash that safely maps into the Z256 MPRC Ring.
pub fn hash_word(word: &str) -> i64 {
    let mut h: i64 = 0;
    for c in word.chars() {
        h = (h * STRIDE_Y + c as i64).rem_euclid(256);
    }
    get_valid_phase(h)
}

/// Trigram tokenizer used by the root-level experiment engines
/// (mprc_token_engine_v2.py, mprc_4d_engine.py).
pub fn get_trigrams(text: &str) -> Vec<String> {
    let cleaned = normalize(text).replace(' ', "");
    let chars: Vec<char> = cleaned.chars().collect();
    if chars.len() < 3 {
        return vec![cleaned];
    }
    chars
        .windows(3)
        .map(|w| w.iter().collect::<String>())
        .collect()
}

pub fn hash_trigram(tg: &str) -> i64 {
    let mut h: i64 = 0;
    for c in tg.chars() {
        h = (h * 31 + c as i64).rem_euclid(256);
    }
    get_valid_phase(h)
}
