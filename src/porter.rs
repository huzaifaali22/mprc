// Classic Porter (1980) stemming algorithm — hand-ported to match the
// behaviour of nltk.stem.PorterStemmer used throughout the Python codebase.
// Operates on lowercase ASCII words (matches tokenizer.rs's preprocessing).

fn is_consonant(w: &[char], i: usize) -> bool {
    match w[i] {
        'a' | 'e' | 'i' | 'o' | 'u' => false,
        'y' => {
            if i == 0 {
                true
            } else {
                !is_consonant(w, i - 1)
            }
        }
        _ => true,
    }
}

fn pattern(w: &[char]) -> Vec<bool> {
    // true = consonant, false = vowel
    (0..w.len()).map(|i| is_consonant(w, i)).collect()
}

fn measure(w: &[char]) -> usize {
    if w.is_empty() {
        return 0;
    }
    let p = pattern(w);
    let mut m = 0;
    for i in 0..p.len().saturating_sub(1) {
        if !p[i] && p[i + 1] {
            m += 1;
        }
    }
    m
}

fn contains_vowel(w: &[char]) -> bool {
    (0..w.len()).any(|i| !is_consonant(w, i))
}

fn ends_double_consonant(w: &[char]) -> bool {
    let n = w.len();
    n >= 2 && w[n - 1] == w[n - 2] && is_consonant(w, n - 1) && is_consonant(w, n - 2)
}

fn ends_cvc(w: &[char]) -> bool {
    let n = w.len();
    if n < 3 {
        return false;
    }
    is_consonant(w, n - 3)
        && !is_consonant(w, n - 2)
        && is_consonant(w, n - 1)
        && !matches!(w[n - 1], 'w' | 'x' | 'y')
}

fn ends_with(w: &[char], suffix: &str) -> bool {
    let suf: Vec<char> = suffix.chars().collect();
    w.len() >= suf.len() && w[w.len() - suf.len()..] == suf[..]
}

fn replace_suffix(w: &[char], suffix_len: usize, replacement: &str) -> Vec<char> {
    let mut stem: Vec<char> = w[..w.len() - suffix_len].to_vec();
    stem.extend(replacement.chars());
    stem
}

fn stem_of(w: &[char], suffix_len: usize) -> Vec<char> {
    w[..w.len() - suffix_len].to_vec()
}

fn apply_rules(w: Vec<char>, rules: &[(&str, &str, usize)]) -> Vec<char> {
    // rule = (suffix, replacement, min_measure)
    for &(suffix, replacement, min_m) in rules {
        if ends_with(&w, suffix) {
            let stem = stem_of(&w, suffix.len());
            if measure(&stem) >= min_m {
                return replace_suffix(&w, suffix.len(), replacement);
            }
            return w;
        }
    }
    w
}

fn step1a(w: Vec<char>) -> Vec<char> {
    // NLTK_EXTENSIONS: a bare 4-letter "*ies" word (e.g. "ties") stems to
    // "ie", not the generic rule's "i".
    if ends_with(&w, "ies") && w.len() == 4 {
        return replace_suffix(&w, 3, "ie");
    }

    if ends_with(&w, "sses") {
        replace_suffix(&w, 4, "ss")
    } else if ends_with(&w, "ies") {
        replace_suffix(&w, 3, "i")
    } else if ends_with(&w, "ss") {
        w
    } else if ends_with(&w, "s") {
        replace_suffix(&w, 1, "")
    } else {
        w
    }
}

fn step1b(w: Vec<char>) -> Vec<char> {
    let mut word = w;
    let mut did_ed_or_ing = false;

    if ends_with(&word, "eed") {
        let stem = stem_of(&word, 3);
        if measure(&stem) > 0 {
            word = replace_suffix(&word, 3, "ee");
        }
    } else if ends_with(&word, "ed") {
        let stem = stem_of(&word, 2);
        if contains_vowel(&stem) {
            word = stem;
            did_ed_or_ing = true;
        }
    } else if ends_with(&word, "ing") {
        let stem = stem_of(&word, 3);
        if contains_vowel(&stem) {
            word = stem;
            did_ed_or_ing = true;
        }
    }

    if did_ed_or_ing {
        if ends_with(&word, "at") || ends_with(&word, "bl") || ends_with(&word, "iz") {
            word.push('e');
        } else if ends_double_consonant(&word)
            && !matches!(word[word.len() - 1], 'l' | 's' | 'z')
        {
            word.pop();
        } else if measure(&word) == 1 && ends_cvc(&word) {
            word.push('e');
        }
    }

    word
}

fn step1c(w: Vec<char>) -> Vec<char> {
    // NLTK_EXTENSIONS uses "stem ends in a consonant" here, not the original
    // 1980 paper's "*v*" (stem contains a vowel) — this is what keeps words
    // like "xray" from stemming to "xrai".
    if ends_with(&w, "y") {
        let stem = stem_of(&w, 1);
        if stem.len() > 1 && is_consonant(&stem, stem.len() - 1) {
            return replace_suffix(&w, 1, "i");
        }
    }
    w
}

fn step2(w: Vec<char>) -> Vec<char> {
    // NLTK_EXTENSIONS-specific rule: "logi" -> "log", gated on the measure of
    // stem+"l" rather than the stem itself (handles e.g. "analogi" -> "analog").
    if ends_with(&w, "logi") {
        let mut probe = stem_of(&w, 4);
        probe.push('l');
        if measure(&probe) > 0 {
            return replace_suffix(&w, 4, "log");
        }
    }

    apply_rules(
        w,
        &[
            ("ational", "ate", 1),
            ("tional", "tion", 1),
            ("enci", "ence", 1),
            ("anci", "ance", 1),
            ("izer", "ize", 1),
            ("abli", "able", 1),
            ("alli", "al", 1),
            ("entli", "ent", 1),
            ("eli", "e", 1),
            ("ousli", "ous", 1),
            ("ization", "ize", 1),
            ("ation", "ate", 1),
            ("ator", "ate", 1),
            ("alism", "al", 1),
            ("iveness", "ive", 1),
            ("fulness", "ful", 1),
            ("ousness", "ous", 1),
            ("aliti", "al", 1),
            ("iviti", "ive", 1),
            ("biliti", "ble", 1),
        ],
    )
}

fn step3(w: Vec<char>) -> Vec<char> {
    apply_rules(
        w,
        &[
            ("icate", "ic", 1),
            ("ative", "", 1),
            ("alize", "al", 1),
            ("iciti", "ic", 1),
            ("ical", "ic", 1),
            ("ful", "", 1),
            ("ness", "", 1),
        ],
    )
}

fn step4(w: Vec<char>) -> Vec<char> {
    let suffixes = [
        "al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement", "ment", "ent", "ou",
        "ism", "ate", "iti", "ous", "ive", "ize",
    ];

    for suffix in suffixes {
        if ends_with(&w, suffix) {
            let stem = stem_of(&w, suffix.len());
            if measure(&stem) > 1 {
                return stem;
            }
            return w;
        }
    }

    // "ion" has the extra *S or *T condition on the stem.
    if ends_with(&w, "ion") {
        let stem = stem_of(&w, 3);
        if measure(&stem) > 1 && !stem.is_empty() && matches!(stem[stem.len() - 1], 's' | 't') {
            return stem;
        }
    }

    w
}

fn step5a(w: Vec<char>) -> Vec<char> {
    if ends_with(&w, "e") {
        let stem = stem_of(&w, 1);
        let m = measure(&stem);
        if m > 1 || (m == 1 && !ends_cvc(&stem)) {
            return stem;
        }
    }
    w
}

fn step5b(w: Vec<char>) -> Vec<char> {
    if measure(&w) > 1 && ends_double_consonant(&w) && w.last() == Some(&'l') {
        let mut w = w;
        w.pop();
        return w;
    }
    w
}

/// Irregular forms NLTK's PorterStemmer (NLTK_EXTENSIONS mode) special-cases
/// to avoid over-stemming.
fn irregular_pool(word: &str) -> Option<&'static str> {
    match word {
        "sky" => Some("sky"),
        "news" => Some("news"),
        "howe" => Some("howe"),
        "atlas" => Some("atlas"),
        "cosmos" => Some("cosmos"),
        "bias" => Some("bias"),
        "andes" => Some("andes"),
        _ => None,
    }
}

pub fn stem(word: &str) -> String {
    let lower = word.to_lowercase();
    if let Some(irregular) = irregular_pool(&lower) {
        return irregular.to_string();
    }

    let w: Vec<char> = lower.chars().collect();
    if w.len() <= 2 {
        return w.into_iter().collect();
    }

    let w = step1a(w);
    let w = step1b(w);
    let w = step1c(w);
    let w = step2(w);
    let w = step3(w);
    let w = step4(w);
    let w = step5a(w);
    let w = step5b(w);

    w.into_iter().collect()
}
