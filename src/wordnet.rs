// Minimal reader for the raw Princeton WordNet database files (index.* / data.*),
// bundled under data/wordnet/. Ported from the small surface of nltk.corpus.wordnet
// actually used by tokenizer.py and mprc_engine/indexer.py: `wn.synsets(word)`
// truthiness checks, lemma-name synonym expansion, and
// `lemma.derivationally_related_forms()` (via the "+" pointer relation).

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{BufRead, BufReader, Seek, SeekFrom};
use std::path::{Path, PathBuf};

#[derive(Debug)]
pub struct WordNet {
    base_dir: PathBuf,
    offsets: HashMap<String, Vec<(char, u64)>>,
}

impl WordNet {
    pub fn load(base_dir: &str) -> Self {
        let mut offsets: HashMap<String, Vec<(char, u64)>> = HashMap::new();

        for (fname, pos) in [
            ("index.noun", 'n'),
            ("index.verb", 'v'),
            ("index.adj", 'a'),
            ("index.adv", 'r'),
        ] {
            let path = Path::new(base_dir).join(fname);
            let Ok(content) = fs::read_to_string(&path) else {
                continue;
            };

            for line in content.lines() {
                if line.starts_with(' ') || line.is_empty() {
                    continue;
                }
                let tokens: Vec<&str> = line.split_whitespace().collect();
                if tokens.len() < 4 {
                    continue;
                }
                let lemma = tokens[0].replace('_', " ");
                let Ok(synset_cnt) = tokens[2].parse::<usize>() else {
                    continue;
                };
                let Ok(p_cnt) = tokens[3].parse::<usize>() else {
                    continue;
                };
                // layout: lemma pos synset_cnt p_cnt [ptr_symbol x p_cnt] sense_cnt tagsense_cnt [offset x synset_cnt]
                let idx = 4 + p_cnt + 2;
                if idx + synset_cnt > tokens.len() {
                    continue;
                }
                let entry = offsets.entry(lemma).or_default();
                for i in 0..synset_cnt {
                    if let Ok(off) = tokens[idx + i].parse::<u64>() {
                        entry.push((pos, off));
                    }
                }
            }
        }

        WordNet {
            base_dir: PathBuf::from(base_dir),
            offsets,
        }
    }

    /// Mirrors `bool(wn.synsets(word))` as used by tokenizer.py's compound splitter.
    pub fn has_synsets(&self, word: &str) -> bool {
        self.offsets.contains_key(&word.to_lowercase())
    }

    fn data_file_name(pos: char) -> &'static str {
        match pos {
            'n' => "data.noun",
            'v' => "data.verb",
            'a' => "data.adj",
            'r' => "data.adv",
            _ => "data.noun",
        }
    }

    /// Reads one synset's word list plus its outgoing pointers (symbol, target
    /// offset, target pos, source word-index, target word-index) — enough to
    /// resolve `derivationally_related_forms()`.
    fn read_synset(&self, pos: char, offset: u64) -> Option<SynsetData> {
        let path = self.base_dir.join(Self::data_file_name(pos));
        let mut f = fs::File::open(&path).ok()?;
        f.seek(SeekFrom::Start(offset)).ok()?;

        let mut reader = BufReader::new(f);
        let mut line = String::new();
        reader.read_line(&mut line).ok()?;

        let tokens: Vec<&str> = line.split_whitespace().collect();
        if tokens.len() < 4 {
            return None;
        }
        let w_cnt = u32::from_str_radix(tokens[3], 16).ok()? as usize;

        let mut words = Vec::new();
        for i in 0..w_cnt {
            let idx = 4 + 2 * i;
            if idx < tokens.len() {
                let raw = tokens[idx];
                let cleaned: String = raw.chars().take_while(|&c| c != '(').collect();
                words.push(cleaned.replace('_', " ").to_lowercase());
            }
        }

        let p_idx = 4 + 2 * w_cnt;
        let mut pointers = Vec::new();
        if p_idx < tokens.len() {
            if let Ok(p_cnt) = tokens[p_idx].parse::<usize>() {
                for i in 0..p_cnt {
                    let base = p_idx + 1 + 4 * i;
                    if base + 3 >= tokens.len() {
                        break;
                    }
                    let symbol = tokens[base];
                    let Ok(t_offset) = tokens[base + 1].parse::<u64>() else { continue };
                    let Some(t_pos) = tokens[base + 2].chars().next() else { continue };
                    let src_tgt = tokens[base + 3];
                    if src_tgt.len() != 4 {
                        continue;
                    }
                    let Ok(src_idx) = u8::from_str_radix(&src_tgt[0..2], 16) else { continue };
                    let Ok(tgt_idx) = u8::from_str_radix(&src_tgt[2..4], 16) else { continue };
                    pointers.push((symbol.to_string(), t_offset, t_pos, src_idx, tgt_idx));
                }
            }
        }

        Some(SynsetData { words, pointers })
    }

    /// Approximates indexer.py's `get_wordnet_synonyms`: same-synset lemma
    /// names across all POS, plus `derivationally_related_forms()` via the
    /// "+" pointer relation (e.g. "abdominal" -> "abdomen", "pregnancy" -> "pregnant").
    pub fn get_synonyms(&self, word: &str) -> HashSet<String> {
        let mut syns = HashSet::new();
        let target = word.to_lowercase();

        let Some(entries) = self.offsets.get(&target) else {
            return syns;
        };

        for &(pos, offset) in entries {
            let Some(syn_data) = self.read_synset(pos, offset) else {
                continue;
            };

            for w in &syn_data.words {
                if is_plain_word(w) {
                    syns.insert(w.clone());
                }
            }

            // 1-indexed position of our word within this synset's word list,
            // used to match the pointer's source word-index.
            let word_idx = syn_data.words.iter().position(|w| w == &target).map(|i| (i + 1) as u8);

            for (symbol, t_offset, t_pos, src_idx, tgt_idx) in &syn_data.pointers {
                if symbol != "+" {
                    continue;
                }
                if *src_idx != 0 && Some(*src_idx) != word_idx {
                    continue;
                }
                let Some(target_syn) = self.read_synset(*t_pos, *t_offset) else {
                    continue;
                };
                let idx = if *tgt_idx == 0 { 0 } else { (*tgt_idx as usize).saturating_sub(1) };
                if let Some(w) = target_syn.words.get(idx) {
                    if is_plain_word(w) {
                        syns.insert(w.clone());
                    }
                }
            }
        }

        syns
    }
}

struct SynsetData {
    words: Vec<String>,
    /// (pointer_symbol, target_synset_offset, target_pos, source_word_index, target_word_index)
    pointers: Vec<(String, u64, char, u8, u8)>,
}

fn is_plain_word(w: &str) -> bool {
    w.chars().all(|c| c.is_alphabetic() || c == ' ')
}
