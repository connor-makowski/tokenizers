use serde::{Deserialize, Serialize};
use unicode_normalization_alignments::UnicodeNormalization;

use crate::pre_tokenizers::functionalizer::{is_pua, Mod};
use crate::tokenizer::{Decoder, Result};

/// Parses all PUA characters from the token stream starting at `start_idx`.
///
/// Returns `Some((mods, consumed_tokens, base_start_byte))` if validation succeeds.
/// Returns `None` if validation fails (e.g. operators missing parameters).
fn parse_mods_from_stream(
    tokens: &[String],
    start_idx: usize,
) -> Option<(Vec<Mod>, usize, usize)> {
    let mut pua_chars = Vec::new();
    let mut curr_idx = start_idx;
    let mut base_start_byte = 0;
    let mut partially_consumed = false;

    while curr_idx < tokens.len() {
        let token = &tokens[curr_idx];
        let mut token_all_pua = true;
        let mut byte_offset = 0;

        for c in token.chars() {
            if is_pua(c) {
                pua_chars.push(c);
                byte_offset += c.len_utf8();
            } else {
                token_all_pua = false;
                base_start_byte = byte_offset;
                break;
            }
        }

        if token_all_pua {
            curr_idx += 1;
        } else {
            if byte_offset > 0 {
                partially_consumed = true;
            }
            break;
        }
    }

    let (mods, consumed_chars) = Mod::parse_mods(&pua_chars)?;

    if consumed_chars != pua_chars.len() {
        return None;
    }

    let consumed_tokens = if partially_consumed {
        curr_idx - start_idx + 1
    } else {
        curr_idx - start_idx
    };

    Some((mods, consumed_tokens, base_start_byte))
}

fn merge_token_repeats(tokens: &mut Vec<String>, repeat: bool, split_operators: bool) {
    if !repeat || tokens.is_empty() {
        return;
    }
    let mut i = 0;
    while i < tokens.len() {
        if let Some((mods, consumed_tokens, base_start_byte)) = parse_mods_from_stream(tokens, i) {
            if !mods.is_empty() {
                let needed_chars = mods.iter().map(|m| match m {
                    Mod::MultiRepeat(_, end, _) => *end,
                    m => m.pos() + 1,
                }).max().unwrap_or(0);
                
                let mut base_idx = i + consumed_tokens;
                let mut char_count = 0;
                if base_start_byte > 0 && consumed_tokens > 0 {
                    let last_consumed = &tokens[i + consumed_tokens - 1];
                    let base_part = &last_consumed[base_start_byte..];
                    char_count += base_part.chars().count();
                }
                while base_idx < tokens.len() && char_count < needed_chars {
                    if let Some(first_char) = tokens[base_idx].chars().next() {
                        if is_pua(first_char) {
                            break;
                        }
                    }
                    char_count += tokens[base_idx].chars().count();
                    base_idx += 1;
                }
                i = base_idx;
                continue;
            }
        }


        let token = &tokens[i];
        let chars: Vec<char> = token.chars().collect();
        if chars.len() == 1 {
            let c = chars[0];
            if is_pua(c) {
                i += 1;
                continue;
            }
            let mut count = 1;
            while i + count < tokens.len() && tokens[i + count] == *token {
                count += 1;
            }
            if count >= 3 {
                if let Some(pua_str) = Mod::Repeat(0, count).to_pua_string() {
                    if split_operators {
                        tokens[i] = pua_str;
                        for j in 2..count {
                            tokens[i + j] = String::new();
                        }
                    } else {
                        tokens[i] = format!("{}{}", pua_str, token);
                        for j in 1..count {
                            tokens[i + j] = String::new();
                        }
                    }
                }
                i += count;
            } else {
                i += 1;
            }
        } else {
            i += 1;
        }
    }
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
    /// CAPITALIZE → SERIALIZE → REPEAT / MULTIREPEAT.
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
            if let Some(combining) = m.combining_char() {
                let pos = m.pos();
                if let Some(s) = result.get_mut(pos) {
                    *s = format!("{s}{combining}").nfc().map(|(c, _)| c).collect();
                }
            }
        }

        // Step 3: REPEAT / MULTIREPEAT — expand character runs (applied last
        // so positions refer to the pre-expansion base)
        let mut repeats: Vec<(usize, usize, usize)> = self.mods.iter().filter_map(|m| {
            match m {
                Mod::Repeat(pos, count) => Some((*pos, *pos + 1, *count)),
                Mod::MultiRepeat(start, end, count) => Some((*start, *end, *count)),
                _ => None,
            }
        }).collect();

        // Sort repeats by position in descending order (right-to-left).
        // This ensures index shifting from earlier expansions does not affect
        // subsequent position offsets.
        repeats.sort_by(|a, b| b.0.cmp(&a.0));

        for (start, end, count) in repeats {
            if start < result.len() && end <= result.len() && start < end {
                let subslice = result[start..end].to_vec();
                let repeated: Vec<String> = std::iter::repeat(subslice)
                    .take(count)
                    .flatten()
                    .collect();
                result.splice(start..end, repeated);
            }
        }

        result.join("")
    }
}

/// Decoder that reverses the [`Functionalizer`](crate::pre_tokenizers::Functionalizer)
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
pub struct FunctionalizerDecoder {
    pub capitalize: bool,
    pub repeat: bool,
    pub serialize: bool,
    pub split_operators: bool,
}

impl Default for FunctionalizerDecoder {
    fn default() -> Self {
        Self {
            capitalize: true,
            repeat: true,
            serialize: true,
            split_operators: true,
        }
    }
}

impl FunctionalizerDecoder {
    pub fn new(capitalize: bool, repeat: bool, serialize: bool, split_operators: bool) -> Self {
        Self {
            capitalize,
            repeat,
            serialize,
            split_operators,
        }
    }
}

impl Decoder for FunctionalizerDecoder {
    fn decode_chain(&self, mut tokens: Vec<String>) -> Result<Vec<String>> {
        merge_token_repeats(&mut tokens, self.repeat, self.split_operators);
        let mut result = vec![String::new(); tokens.len()];
        let mut i = 0;

        while i < tokens.len() {
            if let Some((mods, consumed_tokens, base_start_byte)) = parse_mods_from_stream(&tokens, i) {
                if mods.is_empty() {
                    result[i] = tokens[i].to_string();
                    i += 1;
                    continue;
                }

                let mut state = DecoderState::default();
                for m in mods {
                    state.add(m);
                }

                let start = i;
                let mut full_base = String::new();
                let base_token_idx;

                if consumed_tokens > 0 && base_start_byte > 0 {
                    let last_consumed_token = &tokens[start + consumed_tokens - 1];
                    full_base.push_str(&last_consumed_token[base_start_byte..]);
                    base_token_idx = start + consumed_tokens;
                } else {
                    base_token_idx = start + consumed_tokens;
                }

                i = base_token_idx;

                // Accumulate following tokens into the base until:
                //   - next token begins its own modifier group, or
                //   - end of token list.
                while i < tokens.len() {
                    if let Some(first_char) = tokens[i].chars().next() {
                        if is_pua(first_char) {
                            break;
                        }
                    }
                    full_base.push_str(&tokens[i]);
                    i += 1;
                }

                result[start] = state.apply(&full_base);
            } else {
                result[i] = tokens[i].to_string();
                i += 1;
            }
        }

        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Decoder;

    fn decode(tokens: &[&str], dec: &FunctionalizerDecoder) -> String {
        dec.decode(tokens.iter().map(|s| s.to_string()).collect())
            .unwrap()
    }

    #[test]
    fn test_capitalize_single_token() {
        let dec = FunctionalizerDecoder::new(true, false, false, false);
        assert_eq!(decode(&["\u{E100}\u{E004}\u{E100}\u{E005}\u{E100}\u{E006}testxyz"], &dec), "testXYZ");
        assert_eq!(decode(&["\u{E100}\u{E000}hello"], &dec), "Hello");
        assert_eq!(decode(&["hello"], &dec), "hello");
        assert_eq!(decode(&["\u{E100}\u{E000}\u{E100}\u{E001}\u{E100}\u{E002}abc"], &dec), "ABC");
    }

    #[test]
    fn test_capitalize_split_tokens() {
        let dec = FunctionalizerDecoder::new(true, false, false, false);
        // Grouped format
        assert_eq!(
            decode(&["\u{E100}\u{E004}", "\u{E100}\u{E005}", "\u{E100}\u{E006}", "testxyz"], &dec),
            "testXYZ"
        );
        // Individually split format (backward compatibility)
        assert_eq!(
            decode(&["\u{E100}", "\u{E004}", "\u{E100}", "\u{E005}", "\u{E100}", "\u{E006}", "testxyz"], &dec),
            "testXYZ"
        );
        // Mixed token boundaries
        assert_eq!(
            decode(&["\u{E100}\u{E004}", "\u{E100}", "\u{E005}", "\u{E100}\u{E006}", "test", "xyz"], &dec),
            "testXYZ"
        );
    }

    #[test]
    fn test_repeat_single_token() {
        let dec = FunctionalizerDecoder::new(false, true, false, false);
        assert_eq!(decode(&["\u{E200}\u{E000}\u{E006}#"], &dec), "######");
        assert_eq!(decode(&["\u{E200}\u{E000}\u{E003}a"], &dec), "aaa");
    }

    #[test]
    fn test_multiple_repeats_single_token() {
        let dec = FunctionalizerDecoder::new(false, true, false, false);
        assert_eq!(decode(&["\u{E200}\u{E001}\u{E003}\u{E200}\u{E003}\u{E004}abcde"], &dec), "abbbcdddde");
        assert_eq!(decode(&["\u{E200}\u{E003}\u{E004}\u{E200}\u{E001}\u{E003}abcde"], &dec), "abbbcdddde");
    }

    #[test]
    fn test_repeat_split_tokens() {
        let dec = FunctionalizerDecoder::new(false, true, false, false);
        // Grouped format
        assert_eq!(decode(&["\u{E200}\u{E000}\u{E006}", "#"], &dec), "######");
        // Individually split format (backward compatibility)
        assert_eq!(decode(&["\u{E200}", "\u{E000}", "\u{E006}", "#"], &dec), "######");
        assert_eq!(decode(&["\u{E200}\u{E000}\u{E006}#", "hello"], &dec), "######hello");
        assert_eq!(decode(&["\u{E200}", "\u{E000}", "\u{E006}", "#", "hello"], &dec), "######hello");
    }

    #[test]
    fn test_serialize_single_token() {
        let dec = FunctionalizerDecoder::new(false, false, true, false);
        assert_eq!(decode(&["\u{E102}\u{E003}cafe"], &dec), "café");
        assert_eq!(decode(&["\u{E105}\u{E002}naive"], &dec), "naïve");
    }

    #[test]
    fn test_serialize_split_tokens() {
        let dec = FunctionalizerDecoder::new(false, false, true, false);
        // Grouped format
        assert_eq!(decode(&["\u{E102}\u{E003}", "cafe"], &dec), "café");
        // Individually split format
        assert_eq!(decode(&["\u{E102}", "\u{E003}", "cafe"], &dec), "café");
    }

    #[test]
    fn test_combined_serialize_and_capitalize() {
        let dec = FunctionalizerDecoder::new(true, false, true, false);
        assert_eq!(
            decode(&["\u{E102}\u{E003}\u{E100}\u{E000}\u{E100}\u{E001}\u{E100}\u{E002}\u{E100}\u{E003}cafe"], &dec),
            "CAFÉ"
        );
    }

    #[test]
    fn test_multirepeat_decoder() {
        let dec = FunctionalizerDecoder::new(false, true, false, false);
        assert_eq!(decode(&["\u{E201}\u{E000}\u{E003}\u{E003}abc"], &dec), "abcabcabc");
        assert_eq!(decode(&["\u{E201}\u{E001}\u{E003}\u{E002}abcd"], &dec), "abcbcd");
        assert_eq!(decode(&["\u{E201}\u{E000}\u{E003}\u{E00A}abc"], &dec), "abc".repeat(10));
    }

    #[test]
    fn test_plain_tokens_unchanged() {
        let dec = FunctionalizerDecoder::new(true, true, true, false);
        assert_eq!(decode(&["hello", " ", "world"], &dec), "hello world");
    }

    #[test]
    fn test_repeat_split_tokens_merge() {
        let dec = FunctionalizerDecoder::new(false, true, false, true); // split_operators = true
        assert_eq!(decode(&["▁", "▁", "▁", "▁"], &dec), "▁▁▁▁");

        let dec_no_split = FunctionalizerDecoder::new(false, true, false, false); // split_operators = false
        assert_eq!(decode(&["▁", "▁", "▁", "▁"], &dec_no_split), "▁▁▁▁");
    }

    #[test]
    fn test_serde() {
        let dec = FunctionalizerDecoder::new(true, false, true, true);
        let s = serde_json::to_string(&dec).unwrap();
        assert!(s.contains("\"type\":\"FunctionalizerDecoder\""));
        assert!(s.contains("\"split_operators\":true"));
        let dec2: FunctionalizerDecoder = serde_json::from_str(&s).unwrap();
        assert_eq!(dec, dec2);
    }

    #[test]
    fn test_whitespace_handling_without_space_tokens() {
        let dec = FunctionalizerDecoder::new(true, true, true, false);
        
        // When pre-tokenization strips whitespace, the decoder receives token lists with no space tokens.
        // It decodes PUA operators successfully, but concatenates them without inserting extra spaces.
        let tokens = vec!["\u{E100}\u{E000}hello", "world"];
        assert_eq!(decode(&tokens, &dec), "Helloworld");

        // When space is explicitly represented as a token, it preserves it:
        let tokens_with_spaces = vec!["\u{E100}\u{E000}hello", " ", "world"];
        assert_eq!(decode(&tokens_with_spaces, &dec), "Hello world");
    }

    #[test]
    fn test_casing_across_whitespace_tokens() {
        let dec = FunctionalizerDecoder::new(true, true, true, false);
        // Test case from Go code: capitalization indices 8, 13, 21
        // relative to base starting with a newline and tab characters
        let tokens = vec![
            "\u{E100}\u{E008}",
            "\u{E100}\u{E00D}",
            "\u{E100}\u{E015}",
            "▁{\n",
            "\t\t",
            "put",
            "point",
            "s",
            "li",
            "ce",
            "(",
            "s.",
            "point",
            "s)\n",
        ];
        assert_eq!(
            decode(&tokens, &dec),
            "▁{\n\t\tputPointSlice(s.Points)\n"
        );
    }

    #[test]
    fn test_fault_tolerant_decoding() {
        let dec = FunctionalizerDecoder::new(true, true, true, false);
        // Truncated/corrupted PUA sequence: operator present but parameter is missing (e.g. replaced by UNK)
        let tokens = vec!["\u{E100}", "[UNK]", "hello"];
        // Should decode gracefully by outputting raw tokens instead of crashing
        assert_eq!(decode(&tokens, &dec), "\u{E100}[UNK]hello");
    }

    #[test]
    fn test_multirepeat_trailing_ticks() {
        let dec = FunctionalizerDecoder::new(true, true, true, true);
        let tokens = vec![
            "\u{E201}\u{E000}\u{E004}\u{E002}",
            "\n",
            "`",
            "`",
            "`",
        ];
        assert_eq!(decode(&tokens, &dec), "\n```\n```");
    }
}

