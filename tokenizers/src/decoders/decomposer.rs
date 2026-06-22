use serde::{Deserialize, Serialize};
use unicode_normalization_alignments::UnicodeNormalization;

use crate::pre_tokenizers::decomposer::Mod;
use crate::tokenizer::{Decoder, Result};

/// Strips leading PUA modifier codepoints from a token string.
///
/// Returns `(mods, remainder)` where `remainder` is the first non-PUA suffix.
fn parse_mod_prefix(token: &str) -> (Vec<Mod>, &str) {
    let mut mods = Vec::new();
    let mut byte_len = 0;

    for c in token.chars() {
        match Mod::from_pua_char(c) {
            Some(m) => {
                mods.push(m);
                byte_len += c.len_utf8();
            }
            None => break,
        }
    }

    (mods, &token[byte_len..])
}

#[derive(Debug, Default)]
struct DecoderState {
    mods: Vec<Mod>,
}

impl DecoderState {
    fn add(&mut self, m: Mod) {
        self.mods.push(m);
    }

    /// Applies collected modifiers to `base` in decode order:
    /// CAPITALIZE → SERIALIZE → REPEAT.
    fn apply(&self, base: &str) -> String {
        if self.mods.is_empty() {
            return base.to_string();
        }

        // Represent the base as a Vec<String> (one element per original char).
        // Elements may grow after CAPITALIZE (e.g. ß → SS) or SERIALIZE (NFC).
        let mut result: Vec<String> = base.chars().map(|c| c.to_string()).collect();

        // Step 1: CAPITALIZE
        for m in &self.mods {
            if let Mod::Capitalize(pos) = m {
                if let Some(s) = result.get_mut(*pos) {
                    *s = s.chars().flat_map(|c| c.to_uppercase()).collect();
                }
            }
        }

        // Step 2: SERIALIZE — NFC-compose the combining mark onto the target char
        for m in &self.mods {
            if let Mod::Serialize(pos, kind) = m {
                if let Some(s) = result.get_mut(*pos) {
                    let combining = kind.combining_char();
                    *s = format!("{s}{combining}").nfc().map(|(c, _)| c).collect();
                }
            }
        }

        // Step 3: REPEAT — expand char at pos to count total copies (applied last
        // so positions refer to the pre-expansion base)
        let mut repeats: Vec<(usize, usize)> = self.mods.iter().filter_map(|m| {
            if let Mod::Repeat(pos, count) = m {
                Some((*pos, *count))
            } else {
                None
            }
        }).collect();

        // Sort repeats by position in descending order (right-to-left).
        // This ensures index shifting from earlier expansions does not affect
        // subsequent position offsets.
        repeats.sort_by(|a, b| b.0.cmp(&a.0));

        for (pos, count) in repeats {
            if pos < result.len() {
                let repeated: Vec<String> =
                    std::iter::repeat(result[pos].clone()).take(count).collect();
                result.splice(pos..=pos, repeated);
            }
        }

        result.join("")
    }
}

/// Decoder that reverses the [`Decomposer`](crate::pre_tokenizers::Decomposer)
/// pre-tokenizer transformations.
///
/// PUA modifier codepoints at the start of each token are decoded into `Mod`
/// values.  Modifiers are applied to the accumulated base string in order:
/// `CAPITALIZE` → `SERIALIZE` → `REPEAT`.
/// # Flags
///
/// Mirror those of the pre-tokenizer:
///
/// - `capitalize` — reconstruct original case via `CAPITALIZE` modifiers.
/// - `repeat` — expand `REPEAT` modifiers back to the full character run.
/// - `serialize` — recompose diacritical marks via `SERIALIZE` modifiers.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type")]
pub struct DecomposerDecoder {
    pub capitalize: bool,
    pub repeat: bool,
    pub serialize: bool,
    pub split_operators: bool,
}

impl Default for DecomposerDecoder {
    fn default() -> Self {
        Self {
            capitalize: true,
            repeat: true,
            serialize: true,
            split_operators: true,
        }
    }
}

impl DecomposerDecoder {
    pub fn new(capitalize: bool, repeat: bool, serialize: bool, split_operators: bool) -> Self {
        Self {
            capitalize,
            repeat,
            serialize,
            split_operators,
        }
    }
}

impl Decoder for DecomposerDecoder {
    fn decode_chain(&self, tokens: Vec<String>) -> Result<Vec<String>> {
        let mut result = vec![String::new(); tokens.len()];
        let mut i = 0;

        while i < tokens.len() {
            let (mods, base) = parse_mod_prefix(&tokens[i]);

            if mods.is_empty() {
                result[i] = base.to_string();
                i += 1;
                continue;
            }

            let mut state = DecoderState::default();
            for m in mods {
                state.add(m);
            }
            let mut full_base = base.to_string();
            let start = i;
            i += 1;

            // Accumulate following tokens into the base until:
            //   - next token begins its own modifier group, or
            //   - next token is whitespace-only (word boundary), or
            //   - end of token list.
            while i < tokens.len() {
                let (next_mods, next_base) = parse_mod_prefix(&tokens[i]);
                if !next_mods.is_empty() {
                    break;
                }
                if !next_base.is_empty() && next_base.chars().all(char::is_whitespace) {
                    break;
                }
                full_base.push_str(next_base);
                i += 1;
            }

            result[start] = state.apply(&full_base);
            // Slots from start+1 to i-1 stay as empty strings; they were absorbed.
        }

        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Decoder;

    fn decode(tokens: &[&str], dec: &DecomposerDecoder) -> String {
        dec.decode(tokens.iter().map(|s| s.to_string()).collect())
            .unwrap()
    }

    #[test]
    fn test_capitalize_single_token() {
        let dec = DecomposerDecoder::new(true, false, false, false);
        // CAPITALIZE(pos) = 0xE100 + pos×16
        assert_eq!(decode(&["\u{E140}\u{E150}\u{E160}testxyz"], &dec), "testXYZ");
        assert_eq!(decode(&["\u{E100}hello"], &dec), "Hello");
        assert_eq!(decode(&["hello"], &dec), "hello");
        assert_eq!(decode(&["\u{E100}\u{E110}\u{E120}abc"], &dec), "ABC");
    }

    #[test]
    fn test_capitalize_split_tokens() {
        let dec = DecomposerDecoder::new(true, false, false, false);
        assert_eq!(
            decode(&["\u{E140}\u{E150}\u{E160}", "testxyz"], &dec),
            "testXYZ"
        );
        assert_eq!(
            decode(&["\u{E140}\u{E150}\u{E160}", "test", "xyz"], &dec),
            "testXYZ"
        );
    }

    #[test]
    fn test_repeat_single_token() {
        let dec = DecomposerDecoder::new(false, true, false, false);
        // REPEAT(pos=0, count) = 0xE200 + count
        assert_eq!(decode(&["\u{E206}#"], &dec), "######");
        assert_eq!(decode(&["\u{E203}a"], &dec), "aaa");
    }
    #[test]
    fn test_multiple_repeats_single_token() {
        let dec = DecomposerDecoder::new(false, true, false, false);
        // REPEAT(pos=1, count=3) = 0xE213
        // REPEAT(pos=3, count=4) = 0xE234
        // base = "abcde" -> expand 'b' (pos 1) 3 times, 'd' (pos 3) 4 times
        // Pre-expanded: 'a', 'b', 'c', 'd', 'e'
        // Expected: "abbbcdddde"
        assert_eq!(decode(&["\u{E213}\u{E234}abcde"], &dec), "abbbcdddde");
        assert_eq!(decode(&["\u{E234}\u{E213}abcde"], &dec), "abbbcdddde");
    }

    #[test]
    fn test_repeat_split_tokens() {
        let dec = DecomposerDecoder::new(false, true, false, false);
        assert_eq!(decode(&["\u{E206}", "#"], &dec), "######");
        assert_eq!(decode(&["\u{E206}#", "hello"], &dec), "######hello");
        assert_eq!(decode(&["\u{E206}", "#", "hello"], &dec), "######hello");
    }

    #[test]
    fn test_serialize_single_token() {
        let dec = DecomposerDecoder::new(false, false, true, false);
        // SERIALIZE(pos=3, Acute=1) = 0xE031
        assert_eq!(decode(&["\u{E031}cafe"], &dec), "café");
        // SERIALIZE(pos=2, Diaeresis=4) = 0xE024
        assert_eq!(decode(&["\u{E024}naive"], &dec), "naïve");
    }

    #[test]
    fn test_serialize_split_tokens() {
        let dec = DecomposerDecoder::new(false, false, true, false);
        assert_eq!(decode(&["\u{E031}", "cafe"], &dec), "café");
    }

    #[test]
    fn test_combined_serialize_and_capitalize() {
        let dec = DecomposerDecoder::new(true, false, true, false);
        // SERIALIZE(3,Acute)=E031, CAPITALIZE(0..3)=E100/E110/E120/E130, base="cafe"
        assert_eq!(
            decode(&["\u{E031}\u{E100}\u{E110}\u{E120}\u{E130}cafe"], &dec),
            "CAFÉ"
        );
    }

    #[test]
    fn test_plain_tokens_unchanged() {
        let dec = DecomposerDecoder::new(true, true, true, false);
        assert_eq!(decode(&["hello", " ", "world"], &dec), "hello world");
    }

    #[test]
    fn test_serde() {
        let dec = DecomposerDecoder::new(true, false, true, true);
        let s = serde_json::to_string(&dec).unwrap();
        assert!(s.contains("\"type\":\"DecomposerDecoder\""));
        assert!(s.contains("\"split_operators\":true"));
        let dec2: DecomposerDecoder = serde_json::from_str(&s).unwrap();
        assert_eq!(dec, dec2);
    }
}
