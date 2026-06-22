use serde::{Deserialize, Serialize};
use unicode_categories::UnicodeCategories;
use unicode_normalization_alignments::UnicodeNormalization;

use crate::normalizer::Range;
use crate::tokenizer::{NormalizedString, PreTokenizedString, PreTokenizer, Result};

/// The diacritical modification applied by a `SERIALIZE` instruction.
///
/// Maps to the `arg` nibble in the PUA codepoint `\uE0[pos][arg]`.
#[derive(Clone, Debug, PartialEq)]
pub enum SerializeKind {
    Tilde,       // 0x0
    Acute,       // 0x1
    Grave,       // 0x2
    Circumflex,  // 0x3
    Diaeresis,   // 0x4
    Macron,      // 0x5
    DotAbove,    // 0x6
    RingAbove,   // 0x7
    DoubleAcute, // 0x8
    Caron,       // 0x9
    CommaBelow,  // 0xA
    Cedilla,     // 0xB
    Ogonek,      // 0xC
}

impl SerializeKind {
    pub fn to_arg(&self) -> u8 {
        match self {
            SerializeKind::Tilde       => 0x0,
            SerializeKind::Acute       => 0x1,
            SerializeKind::Grave       => 0x2,
            SerializeKind::Circumflex  => 0x3,
            SerializeKind::Diaeresis   => 0x4,
            SerializeKind::Macron      => 0x5,
            SerializeKind::DotAbove    => 0x6,
            SerializeKind::RingAbove   => 0x7,
            SerializeKind::DoubleAcute => 0x8,
            SerializeKind::Caron       => 0x9,
            SerializeKind::CommaBelow  => 0xA,
            SerializeKind::Cedilla     => 0xB,
            SerializeKind::Ogonek      => 0xC,
        }
    }

    pub fn from_arg(arg: u8) -> Option<Self> {
        Some(match arg {
            0x0 => SerializeKind::Tilde,
            0x1 => SerializeKind::Acute,
            0x2 => SerializeKind::Grave,
            0x3 => SerializeKind::Circumflex,
            0x4 => SerializeKind::Diaeresis,
            0x5 => SerializeKind::Macron,
            0x6 => SerializeKind::DotAbove,
            0x7 => SerializeKind::RingAbove,
            0x8 => SerializeKind::DoubleAcute,
            0x9 => SerializeKind::Caron,
            0xA => SerializeKind::CommaBelow,
            0xB => SerializeKind::Cedilla,
            0xC => SerializeKind::Ogonek,
            _ => return None,
        })
    }

    pub fn from_combining(c: char) -> Option<Self> {
        Some(match c as u32 {
            0x0303 => SerializeKind::Tilde,
            0x0301 => SerializeKind::Acute,
            0x0300 => SerializeKind::Grave,
            0x0302 => SerializeKind::Circumflex,
            0x0308 => SerializeKind::Diaeresis,
            0x0304 => SerializeKind::Macron,
            0x0307 => SerializeKind::DotAbove,
            0x030A => SerializeKind::RingAbove,
            0x030B => SerializeKind::DoubleAcute,
            0x030C => SerializeKind::Caron,
            0x0326 => SerializeKind::CommaBelow,
            0x0327 => SerializeKind::Cedilla,
            0x0328 => SerializeKind::Ogonek,
            _ => return None,
        })
    }

    pub fn combining_char(&self) -> char {
        match self {
            SerializeKind::Tilde       => '\u{0303}',
            SerializeKind::Acute       => '\u{0301}',
            SerializeKind::Grave       => '\u{0300}',
            SerializeKind::Circumflex  => '\u{0302}',
            SerializeKind::Diaeresis   => '\u{0308}',
            SerializeKind::Macron      => '\u{0304}',
            SerializeKind::DotAbove    => '\u{0307}',
            SerializeKind::RingAbove   => '\u{030A}',
            SerializeKind::DoubleAcute => '\u{030B}',
            SerializeKind::Caron       => '\u{030C}',
            SerializeKind::CommaBelow  => '\u{0326}',
            SerializeKind::Cedilla     => '\u{0327}',
            SerializeKind::Ogonek      => '\u{0328}',
        }
    }
}

/// A single modifier instruction produced during pre-tokenization.
///
/// Each variant encodes as one PUA codepoint `\uE[fn][pos][arg]`:
///
/// ```text
/// codepoint = 0xE000 + fn×256 + pos×16 + arg
/// ```
///
/// - `SERIALIZE` (fn=0): apply a diacritical mark to the character at `pos`.
/// - `CAPITALIZE` (fn=1): uppercase the character at `pos`.
/// - `REPEAT` (fn=2): expand the character at `pos` to `count` total copies.
///
/// `to_pua_char` returns `None` when `pos` or `arg` would exceed 4 bits (> 0xF).
#[derive(Clone, Debug)]
pub enum Mod {
    Serialize(usize, SerializeKind),
    Capitalize(usize),
    Repeat(usize, usize),
}

impl Mod {
    /// Creates a `SERIALIZE` mod from a Unicode combining character.
    ///
    /// Returns `None` for combining characters outside the known set.
    pub fn from_combining(c: char, pos: usize) -> Option<Self> {
        SerializeKind::from_combining(c).map(|kind| Mod::Serialize(pos, kind))
    }

    /// Encodes this modifier as a single PUA codepoint.
    ///
    /// Returns `None` when `pos` > 15 or the count/arg > 15.
    pub fn to_pua_char(&self) -> Option<char> {
        let (fn_idx, pos, arg) = match self {
            Mod::Serialize(pos, kind) => (0u32, *pos as u32, kind.to_arg() as u32),
            Mod::Capitalize(pos)      => (1u32, *pos as u32, 0u32),
            Mod::Repeat(pos, count)   => (2u32, *pos as u32, *count as u32),
        };
        if pos > 0xF || arg > 0xF {
            return None;
        }
        char::from_u32(0xE000 + fn_idx * 256 + pos * 16 + arg)
    }

    /// Decodes a PUA codepoint back into a `Mod`.
    ///
    /// Returns `None` for codepoints outside ``–``, for reserved
    /// function indices (3–F), or for unknown `SERIALIZE` arg values.
    pub fn from_pua_char(c: char) -> Option<Self> {
        let cp = c as u32;
        if cp < 0xE000 || cp > 0xEFFF {
            return None;
        }
        let offset = cp - 0xE000;
        let fn_idx = offset >> 8;
        let pos    = ((offset >> 4) & 0xF) as usize;
        let arg    = (offset & 0xF) as u8;
        Some(match fn_idx {
            0 => Mod::Serialize(pos, SerializeKind::from_arg(arg)?),
            1 => Mod::Capitalize(pos),
            2 => Mod::Repeat(pos, arg as usize),
            _ => return None,
        })
    }
}

/// Finds character run boundaries in text.
///
/// Returns `(start_byte, end_byte, is_repeat)` triples where `is_repeat` means
/// the run contains 3+ identical consecutive characters.  Adjacent non-repeat
/// runs are merged into a single segment.
fn find_repeat_boundaries(text: &str) -> Vec<(usize, usize, bool)> {
    let mut result = Vec::new();
    let mut run_char: Option<char> = None;
    let mut run_start_byte = 0usize;
    let mut run_count = 0usize;
    let mut non_repeat_start: Option<usize> = None;

    for (byte_pos, c) in text.char_indices() {
        if run_char == Some(c) {
            run_count += 1;
        } else {
            // Flush previous run
            if run_count > 0 {
                if run_count >= 3 {
                    if let Some(nr_start) = non_repeat_start.take() {
                        result.push((nr_start, run_start_byte, false));
                    }
                    result.push((run_start_byte, byte_pos, true));
                } else if non_repeat_start.is_none() {
                    non_repeat_start = Some(run_start_byte);
                }
            }
            run_char = Some(c);
            run_start_byte = byte_pos;
            run_count = 1;
        }
    }

    // Flush final run
    if run_count > 0 {
        if run_count >= 3 {
            if let Some(nr_start) = non_repeat_start.take() {
                result.push((nr_start, run_start_byte, false));
            }
            result.push((run_start_byte, text.len(), true));
        } else if non_repeat_start.is_none() {
            non_repeat_start = Some(run_start_byte);
        }
    }

    if let Some(nr_start) = non_repeat_start {
        result.push((nr_start, text.len(), false));
    }

    result
}

/// Transforms a NormalizedString of `count` identical chars into `{PUA}char`.
///
/// The PUA codepoint is `REPEAT(pos=0, count)`.  If `count` exceeds the 4-bit
/// argument range (> 15) the string is left unchanged.
fn apply_repeat_transform(ns: &mut NormalizedString, repeat_char: char, count: usize) {
    debug_assert!(count >= 3);

    let Some(pua) = Mod::Repeat(0, count).to_pua_char() else { return };

    // pua replaces first input char (changes=0 → consumes 1).
    // repeat_char replaces second and consumes the remainder.
    ns.transform(
        [(pua, 0isize), (repeat_char, -(count as isize - 2))].iter().copied(),
        0,
    );
}

/// Analyzes a text piece for uppercase and diacritical modifiers, then
/// prepends the PUA instruction prefix in-place.
///
/// Instruction order in the prefix: SERIALIZE first, then CAPITALIZE.
fn process_piece(mut ns: NormalizedString, capitalize: bool, serialize: bool) -> Result<NormalizedString> {
    if !capitalize && !serialize {
        return Ok(ns);
    }

    let text = ns.get().to_owned();
    let mut capitalize_mods: Vec<Mod> = Vec::new();
    let mut serialize_mods: Vec<Mod> = Vec::new();
    let mut base_pos = 0usize;
    let mut has_combining = false;

    if serialize {
        for (c, _) in text.nfd() {
            if c.is_mark_nonspacing() {
                if base_pos > 0 {
                    if let Some(m) = Mod::from_combining(c, base_pos - 1) {
                        serialize_mods.push(m);
                    }
                }
                has_combining = true;
            } else {
                if capitalize && c.is_uppercase() {
                    capitalize_mods.push(Mod::Capitalize(base_pos));
                }
                base_pos += 1;
            }
        }
    } else {
        for c in text.chars() {
            if capitalize && c.is_uppercase() {
                capitalize_mods.push(Mod::Capitalize(base_pos));
            }
            base_pos += 1;
        }
    }

    if capitalize_mods.is_empty() && serialize_mods.is_empty() {
        return Ok(ns);
    }

    // Prefix order: SERIALIZE then CAPITALIZE.
    // Mods with pos or arg outside the 4-bit range are silently omitted.
    let mut prefix = String::new();
    for m in serialize_mods.iter().chain(capitalize_mods.iter()) {
        if let Some(pua) = m.to_pua_char() {
            prefix.push(pua);
        }
    }

    if serialize && has_combining {
        ns.nfd();
        ns.filter(|c| !c.is_mark_nonspacing());
    }
    if capitalize && !capitalize_mods.is_empty() {
        ns.lowercase();
    }
    ns.prepend(&prefix);

    Ok(ns)
}

/// Pre-tokenizer that decomposes text into a PUA instruction prefix and a
/// normalized base token.
///
/// Each word piece is transformed so that the information needed to reconstruct
/// the original is encoded as single-codepoint PUA instructions, leaving a
/// simplified base for the downstream tokenizer to learn.
///
/// # Instruction encoding
///
/// `codepoint = 0xE000 + fn×256 + pos×16 + arg`
///
/// - `SERIALIZE` (fn=0): diacritical mark type `arg` on character at `pos`.
/// - `CAPITALIZE` (fn=1): uppercase character at `pos`.
/// - `REPEAT` (fn=2): expand character at `pos` to `arg` total copies.
///
/// # Flags
///
/// - `capitalize` – emit `CAPITALIZE` instructions and lowercase the base.
/// - `repeat` – emit `REPEAT` instructions and collapse runs of 3+ identical characters.
/// - `serialize` – emit `SERIALIZE` instructions and strip combining diacritical marks (NFD).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type")]
pub struct Decomposer {
    pub capitalize: bool,
    pub repeat: bool,
    pub serialize: bool,
    pub split_operators: bool,
}

impl Default for Decomposer {
    fn default() -> Self {
        Self {
            capitalize: true,
            repeat: true,
            serialize: true,
            split_operators: true,
        }
    }
}

impl Decomposer {
    pub fn new(capitalize: bool, repeat: bool, serialize: bool, split_operators: bool) -> Self {
        Self {
            capitalize,
            repeat,
            serialize,
            split_operators,
        }
    }
}

impl PreTokenizer for Decomposer {
    fn pre_tokenize(&self, pretokenized: &mut PreTokenizedString) -> Result<()> {
        let capitalize = self.capitalize;
        let repeat = self.repeat;
        let serialize = self.serialize;
        let split_operators = self.split_operators;

        let split_processed = |processed: NormalizedString| -> Result<Vec<NormalizedString>> {
            let mut prefix_len = 0;
            for c in processed.get().chars() {
                if Mod::from_pua_char(c).is_some() {
                    prefix_len += c.len_utf8();
                } else {
                    break;
                }
            }
            if split_operators && prefix_len > 0 {
                let op_ns = processed
                    .slice(Range::Normalized(0..prefix_len))
                    .ok_or("Failed to slice operators")?;
                let base_ns = processed
                    .slice(Range::Normalized(prefix_len..processed.len()))
                    .ok_or("Failed to slice base")?;
                Ok(vec![op_ns, base_ns])
            } else {
                Ok(vec![processed])
            }
        };

        pretokenized.split(|_, ns| {
            let text = ns.get().to_owned();
            if text.is_empty() {
                return Ok(vec![]);
            }

            if !repeat {
                return Ok(split_processed(process_piece(ns, capitalize, serialize)?)?);
            }

            let boundaries = find_repeat_boundaries(&text);
            if boundaries.is_empty() {
                return Ok(vec![]);
            }

            if boundaries.len() == 1 && !boundaries[0].2 {
                return Ok(split_processed(process_piece(ns, capitalize, serialize)?)?);
            }

            let mut pieces: Vec<(NormalizedString, bool)> = Vec::with_capacity(boundaries.len());
            for &(start, end, is_repeat) in &boundaries {
                let piece = ns
                    .slice(Range::Normalized(start..end))
                    .ok_or("Failed to slice normalized string")?;
                pieces.push((piece, is_repeat));
            }

            let mut results: Vec<NormalizedString> = Vec::with_capacity(pieces.len());
            for (mut piece, is_repeat) in pieces {
                if is_repeat {
                    let piece_text = piece.get().to_owned();
                    let repeat_char = piece_text.chars().next().unwrap();
                    let count = piece_text.chars().count();
                    apply_repeat_transform(&mut piece, repeat_char, count);
                    if split_operators {
                        let op_ns = piece
                            .slice(Range::Normalized(0..3))
                            .ok_or("Failed to slice repeat operator")?;
                        let base_ns = piece
                            .slice(Range::Normalized(3..piece.len()))
                            .ok_or("Failed to slice repeat base")?;
                        results.push(op_ns);
                        results.push(base_ns);
                    } else {
                        results.push(piece);
                    }
                } else {
                    results.extend(split_processed(process_piece(piece, capitalize, serialize)?)?);
                }
            }

            Ok(results)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{OffsetReferential, OffsetType};

    fn normalized_splits(text: &str, pretok: &Decomposer) -> Vec<String> {
        let mut pretokenized = PreTokenizedString::from(text);
        pretok.pre_tokenize(&mut pretokenized).unwrap();
        pretokenized
            .get_splits(OffsetReferential::Normalized, OffsetType::Byte)
            .into_iter()
            .map(|(s, _, _)| s.to_string())
            .collect()
    }

    #[test]
    fn test_capitalize_basic() {
        let pretok = Decomposer::new(true, false, false, false);
        // CAPITALIZE(pos) = 0xE000 + 1×256 + pos×16 = 0xE100 + pos×16
        assert_eq!(
            normalized_splits("testXYZ", &pretok),
            // pos=4 → E140, pos=5 → E150, pos=6 → E160
            vec!["\u{E140}\u{E150}\u{E160}testxyz"]
        );
        assert_eq!(normalized_splits("hello", &pretok), vec!["hello"]);
        assert_eq!(normalized_splits("Hello", &pretok), vec!["\u{E100}hello"]);
        assert_eq!(
            normalized_splits("ABC", &pretok),
            vec!["\u{E100}\u{E110}\u{E120}abc"]
        );
    }

    #[test]
    fn test_repeat_basic() {
        let pretok = Decomposer::new(false, true, false, false);
        // REPEAT(pos=0, count) = 0xE000 + 2×256 + 0×16 + count = 0xE200 + count
        assert_eq!(normalized_splits("######", &pretok), vec!["\u{E206}#"]);
        assert_eq!(normalized_splits("hello", &pretok), vec!["hello"]);
        assert_eq!(
            normalized_splits("######hello", &pretok),
            vec!["\u{E206}#", "hello"]
        );
        assert_eq!(normalized_splits("##", &pretok), vec!["##"]);
        assert_eq!(normalized_splits("###", &pretok), vec!["\u{E203}#"]);
        assert_eq!(normalized_splits("aabbc", &pretok), vec!["aabbc"]);
        assert_eq!(
            normalized_splits("aaabbc", &pretok),
            vec!["\u{E203}a", "bbc"]
        );
        assert_eq!(normalized_splits("abc", &pretok), vec!["abc"]);
    }

    #[test]
    fn test_serialize_basic() {
        let pretok = Decomposer::new(false, false, true, false);
        // SERIALIZE(pos, kind) = 0xE000 + 0×256 + pos×16 + arg
        // Acute=0x1: café → pos=3, arg=1 → 0xE031
        assert_eq!(normalized_splits("café", &pretok), vec!["\u{E031}cafe"]);
        assert_eq!(normalized_splits("hello", &pretok), vec!["hello"]);
        // Diaeresis=0x4: naïve → pos=2, arg=4 → 0xE024
        assert_eq!(normalized_splits("naïve", &pretok), vec!["\u{E024}naive"]);
    }

    #[test]
    fn test_capitalize_and_serialize() {
        let pretok = Decomposer::new(true, false, true, false);
        // CAFÉ: SERIALIZE(3, Acute=1)=E031, then CAPITALIZE(0)=E100..CAPITALIZE(3)=E130
        assert_eq!(
            normalized_splits("CAFÉ", &pretok),
            vec!["\u{E031}\u{E100}\u{E110}\u{E120}\u{E130}cafe"]
        );
    }

    #[test]
    fn test_all_flags() {
        let pretok = Decomposer::new(true, true, true, false);
        assert_eq!(
            normalized_splits("testXYZ", &pretok),
            vec!["\u{E140}\u{E150}\u{E160}testxyz"]
        );
        assert_eq!(
            normalized_splits("######hello", &pretok),
            vec!["\u{E206}#", "hello"]
        );
        assert_eq!(
            normalized_splits("######Hello", &pretok),
            vec!["\u{E206}#", "\u{E100}hello"]
        );
        assert_eq!(
            normalized_splits("Hi###there", &pretok),
            vec!["\u{E100}hi", "\u{E203}#", "there"]
        );
        assert_eq!(
            normalized_splits("    def", &pretok),
            vec!["\u{E204} ", "def"]
        );
        assert_eq!(normalized_splits("café", &pretok), vec!["\u{E031}cafe"]);
    }

    #[test]
    fn test_no_flags() {
        let pretok = Decomposer::new(false, false, false, false);
        assert_eq!(normalized_splits("testXYZ", &pretok), vec!["testXYZ"]);
        assert_eq!(normalized_splits("######", &pretok), vec!["######"]);
        assert_eq!(normalized_splits("café", &pretok), vec!["café"]);
    }

    #[test]
    fn test_repeat_boundary_flush() {
        let pretok = Decomposer::new(false, true, false, false);
        assert_eq!(normalized_splits("##abc##", &pretok), vec!["##abc##"]);
        assert_eq!(
            normalized_splits("###abc###", &pretok),
            vec!["\u{E203}#", "abc", "\u{E203}#"]
        );
    }

    #[test]
    fn test_pua_roundtrip() {
        // SERIALIZE: fn=0, pos=0-15, arg=0-12
        for pos in 0usize..=15 {
            for arg in 0u8..=12 {
                let kind = SerializeKind::from_arg(arg).unwrap();
                let m = Mod::Serialize(pos, kind);
                let pua = m.to_pua_char().unwrap();
                let decoded = Mod::from_pua_char(pua).unwrap();
                assert_eq!(decoded.to_pua_char(), Some(pua));
            }
        }
        // CAPITALIZE: fn=1, pos=0-15
        for pos in 0usize..=15 {
            let m = Mod::Capitalize(pos);
            let pua = m.to_pua_char().unwrap();
            let decoded = Mod::from_pua_char(pua).unwrap();
            assert_eq!(decoded.to_pua_char(), Some(pua));
        }
        // REPEAT: fn=2, pos=0-15, count=0-15
        for pos in 0usize..=15 {
            for count in 0usize..=15 {
                let m = Mod::Repeat(pos, count);
                let pua = m.to_pua_char().unwrap();
                let decoded = Mod::from_pua_char(pua).unwrap();
                assert_eq!(decoded.to_pua_char(), Some(pua));
            }
        }
        // Out-of-range
        assert!(Mod::from_pua_char('\u{D7FF}').is_none()); // just below PUA range
        assert!(Mod::from_pua_char('\u{F000}').is_none());
        // Reserved fn=3
        assert!(Mod::from_pua_char('\u{E300}').is_none());
    }

    #[test]
    fn test_split_operators_default() {
        let pretok = Decomposer::default(); // default split_operators = true
        assert_eq!(
            normalized_splits("testXYZ", &pretok),
            vec!["\u{E140}\u{E150}\u{E160}", "testxyz"]
        );
        assert_eq!(
            normalized_splits("Hello", &pretok),
            vec!["\u{E100}", "hello"]
        );
        assert_eq!(
            normalized_splits("######hello", &pretok),
            vec!["\u{E206}", "#", "hello"]
        );
        assert_eq!(
            normalized_splits("café", &pretok),
            vec!["\u{E031}", "cafe"]
        );
        assert_eq!(
            normalized_splits("CAFÉ", &pretok),
            vec!["\u{E031}\u{E100}\u{E110}\u{E120}\u{E130}", "cafe"]
        );
    }

    #[test]
    fn test_encode_decode_cycle() {
        use crate::decoders::decomposer::DecomposerDecoder;
        use crate::tokenizer::{PreTokenizer, Decoder};

        let pretok = Decomposer::new(true, true, true, false);
        let decoder = DecomposerDecoder::new(true, true, true, false);

        let input = "####---=====++++++";
        let mut pretokenized = PreTokenizedString::from(input);
        pretok.pre_tokenize(&mut pretokenized).unwrap();

        let tokens: Vec<String> = pretokenized
            .get_splits(OffsetReferential::Normalized, OffsetType::Byte)
            .into_iter()
            .map(|(s, _, _)| s.to_string())
            .collect();

        assert_eq!(
            tokens,
            vec!["\u{E204}#", "\u{E203}-", "\u{E205}=", "\u{E206}+"]
        );

        let decoded = decoder.decode(tokens).unwrap();
        assert_eq!(decoded, input);
    }

    #[test]
    fn test_encode_decode_cycle_with_split() {
        use crate::decoders::decomposer::DecomposerDecoder;
        use crate::tokenizer::{PreTokenizer, Decoder};

        let pretok = Decomposer::new(true, true, true, true);
        let decoder = DecomposerDecoder::new(true, true, true, true);

        let input = "####---=====++++++";
        let mut pretokenized = PreTokenizedString::from(input);
        pretok.pre_tokenize(&mut pretokenized).unwrap();

        let tokens: Vec<String> = pretokenized
            .get_splits(OffsetReferential::Normalized, OffsetType::Byte)
            .into_iter()
            .map(|(s, _, _)| s.to_string())
            .collect();

        assert_eq!(
            tokens,
            vec!["\u{E204}", "#", "\u{E203}", "-", "\u{E205}", "=", "\u{E206}", "+"]
        );

        let decoded = decoder.decode(tokens).unwrap();
        assert_eq!(decoded, input);
    }

    #[test]
    fn test_serde() {
        let pretok = Decomposer::new(true, false, true, true);
        let s = serde_json::to_string(&pretok).unwrap();
        assert!(s.contains("\"type\":\"Decomposer\""));
        assert!(s.contains("\"split_operators\":true"));
        let pretok2: Decomposer = serde_json::from_str(&s).unwrap();
        assert_eq!(pretok, pretok2);
    }
}
