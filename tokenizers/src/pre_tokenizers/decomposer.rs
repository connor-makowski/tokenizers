use serde::{Deserialize, Serialize};
use unicode_categories::UnicodeCategories;
use unicode_normalization_alignments::UnicodeNormalization;

use crate::normalizer::Range;
use crate::tokenizer::{NormalizedString, PreTokenizedString, PreTokenizer, Result};
use crate::{OffsetReferential, OffsetType};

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

pub fn is_pua(c: char) -> bool {
    let cp = c as u32;
    cp >= 0xE000 && cp <= 0xEFFF
}

impl Mod {
    /// Creates a `SERIALIZE` mod from a Unicode combining character.
    ///
    /// Returns `None` for combining characters outside the known set.
    pub fn from_combining(c: char, pos: usize) -> Option<Self> {
        SerializeKind::from_combining(c).map(|kind| Mod::Serialize(pos, kind))
    }

    /// Encodes this modifier as a sequence of PUA codepoints.
    ///
    /// Returns `None` when pos, count, or arg would exceed 8 bits (> 255).
    pub fn to_pua_string(&self) -> Option<String> {
        let mut s = String::new();
        match self {
            Mod::Serialize(pos, kind) => {
                let pos_u32 = *pos as u32;
                let kind_u32 = kind.to_arg() as u32;
                if pos_u32 > 0xFF || kind_u32 > 0xFF {
                    return None;
                }
                s.push(char::from_u32(0xE102)?);
                s.push(char::from_u32(0xE000 + pos_u32)?);
                s.push(char::from_u32(0xE000 + kind_u32)?);
            }
            Mod::Capitalize(pos) => {
                let pos_u32 = *pos as u32;
                if pos_u32 > 0xFF {
                    return None;
                }
                s.push(char::from_u32(0xE101)?);
                s.push(char::from_u32(0xE000 + pos_u32)?);
            }
            Mod::Repeat(pos, count) => {
                let pos_u32 = *pos as u32;
                let count_u32 = *count as u32;
                if pos_u32 > 0xFF || count_u32 > 0xFF {
                    return None;
                }
                s.push(char::from_u32(0xE100)?);
                s.push(char::from_u32(0xE000 + pos_u32)?);
                s.push(char::from_u32(0xE000 + count_u32)?);
            }
        }
        Some(s)
    }

    /// Parses all complete modifier instructions from a slice of PUA characters.
    ///
    /// Returns `Some((mods, consumed))` where `consumed` is the number of characters parsed.
    /// Returns `None` if any operator lacks its parameters, parameters are out of bounds,
    /// or if any character is invalid.
    pub fn parse_mods(chars: &[char]) -> Option<(Vec<Mod>, usize)> {
        let mut mods = Vec::new();
        let mut idx = 0;
        while idx < chars.len() {
            let c = chars[idx];
            let cp = c as u32;
            if cp >= 0xE100 && cp <= 0xEFFF {
                match cp {
                    0xE100 => {
                        // REPEAT: needs 2 parameters
                        if idx + 2 >= chars.len() {
                            return None;
                        }
                        let p1 = chars[idx + 1] as u32;
                        let p2 = chars[idx + 2] as u32;
                        if p1 < 0xE000 || p1 > 0xE0FF || p2 < 0xE000 || p2 > 0xE0FF {
                            return None;
                        }
                        let pos = (p1 - 0xE000) as usize;
                        let count = (p2 - 0xE000) as usize;
                        mods.push(Mod::Repeat(pos, count));
                        idx += 3;
                    }
                    0xE101 => {
                        // CAPITALIZE: needs 1 parameter
                        if idx + 1 >= chars.len() {
                            return None;
                        }
                        let p1 = chars[idx + 1] as u32;
                        if p1 < 0xE000 || p1 > 0xE0FF {
                            return None;
                        }
                        let pos = (p1 - 0xE000) as usize;
                        mods.push(Mod::Capitalize(pos));
                        idx += 2;
                    }
                    0xE102 => {
                        // SERIALIZE: needs 2 parameters
                        if idx + 2 >= chars.len() {
                            return None;
                        }
                        let p1 = chars[idx + 1] as u32;
                        let p2 = chars[idx + 2] as u32;
                        if p1 < 0xE000 || p1 > 0xE0FF || p2 < 0xE000 || p2 > 0xE0FF {
                            return None;
                        }
                        let pos = (p1 - 0xE000) as usize;
                        let arg = (p2 - 0xE000) as u8;
                        let kind = SerializeKind::from_arg(arg)?;
                        mods.push(Mod::Serialize(pos, kind));
                        idx += 3;
                    }
                    _ => {
                        return None;
                    }
                }
            } else if cp >= 0xE000 && cp <= 0xE0FF {
                // Standalone numeric reference is invalid
                return None;
            } else {
                break;
            }
        }
        Some((mods, idx))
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
/// The PUA codepoint is `REPEAT(pos=0, count)`.  If `count` exceeds the 8-bit
/// argument range (> 255) the string is left unchanged.
fn apply_repeat_transform(ns: &mut NormalizedString, repeat_char: char, count: usize) {
    debug_assert!(count >= 3);

    let Some(pua_str) = Mod::Repeat(0, count).to_pua_string() else { return };
    let pua_chars: Vec<char> = pua_str.chars().collect();
    debug_assert_eq!(pua_chars.len(), 3);

    // First char replaces the first input char (changes=0 → consumes 1).
    // Subsequent chars are new (changes=1 → consumes 0).
    // repeat_char replaces second and consumes the remainder.
    ns.transform(
        [
            (pua_chars[0], 0isize),
            (pua_chars[1], 1isize),
            (pua_chars[2], 1isize),
            (repeat_char, -(count as isize - 2)),
        ]
        .iter()
        .copied(),
        0,
    );
}

/// Applies repeat transform to a split that only contains a single character.
/// Discards the other splits in the repeat run.
fn apply_split_repeat_transform(ns: &mut NormalizedString, repeat_char: char, count: usize) {
    let Some(pua_str) = Mod::Repeat(0, count).to_pua_string() else { return };
    let pua_chars: Vec<char> = pua_str.chars().collect();
    ns.transform(
        [
            (pua_chars[0], 0isize),
            (pua_chars[1], 1isize),
            (pua_chars[2], 1isize),
            (repeat_char, 1isize),
        ]
        .iter()
        .copied(),
        0,
    );
}

/// Finds runs of 3+ consecutive splits that consist of a single identical character.
fn find_split_repeats(pretokenized: &PreTokenizedString) -> Vec<(usize, usize, char)> {
    let splits = pretokenized.get_splits(OffsetReferential::Normalized, OffsetType::Byte);
    let mut repeats = Vec::new();
    if splits.is_empty() {
        return repeats;
    }

    let mut start_idx = 0;
    let mut run_char = None;
    let mut run_count = 0;

    for (idx, (text, _, _)) in splits.iter().enumerate() {
        let chars: Vec<char> = text.chars().collect();
        if chars.len() == 1 {
            let c = chars[0];
            if run_char == Some(c) {
                run_count += 1;
            } else {
                if run_count >= 3 {
                    repeats.push((start_idx, idx, run_char.unwrap()));
                }
                start_idx = idx;
                run_char = Some(c);
                run_count = 1;
            }
        } else {
            if run_count >= 3 {
                repeats.push((start_idx, idx, run_char.unwrap()));
            }
            run_char = None;
            run_count = 0;
        }
    }

    if run_count >= 3 {
        repeats.push((start_idx, splits.len(), run_char.unwrap()));
    }

    repeats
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
    // Mods with pos or arg outside the 8-bit range are silently omitted.
    let mut prefix = String::new();
    for m in serialize_mods.iter().chain(capitalize_mods.iter()) {
        if let Some(pua) = m.to_pua_string() {
            prefix.push_str(&pua);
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
            let mut prefix_chars = Vec::new();
            let mut prefix_len = 0;
            for c in processed.get().chars() {
                if is_pua(c) {
                    prefix_chars.push(c);
                    prefix_len += c.len_utf8();
                } else {
                    break;
                }
            }
            if split_operators && prefix_len > 0 {
                let mut result = Vec::new();
                let mut char_idx = 0;
                let mut current_offset = 0;
                while char_idx < prefix_chars.len() {
                    let cp = prefix_chars[char_idx] as u32;
                    let num_chars = match cp {
                        0xE100 => 3, // REPEAT: operator + 2 parameters
                        0xE101 => 2, // CAPITALIZE: operator + 1 parameter
                        0xE102 => 3, // SERIALIZE: operator + 2 parameters
                        _ => 1,
                    };
                    let end_char_idx = std::cmp::min(char_idx + num_chars, prefix_chars.len());
                    let mut chunk_len = 0;
                    for i in char_idx..end_char_idx {
                        chunk_len += prefix_chars[i].len_utf8();
                    }
                    let op_chunk = processed
                        .slice(Range::Normalized(current_offset..current_offset + chunk_len))
                        .ok_or("Failed to slice operator chunk")?;
                    result.push(op_chunk);
                    current_offset += chunk_len;
                    char_idx = end_char_idx;
                }
                let base_ns = processed
                    .slice(Range::Normalized(prefix_len..processed.len()))
                    .ok_or("Failed to slice base")?;
                result.push(base_ns);
                Ok(result)
            } else {
                Ok(vec![processed])
            }
        };

        // Find any consecutive splits that represent identical characters (e.g. ['▁', '▁', '▁', '▁'])
        let split_repeats = if repeat {
            find_split_repeats(pretokenized)
        } else {
            Vec::new()
        };

        pretokenized.split(|i, mut ns| {
            // Check if this split index is part of a split repeat run
            if repeat {
                if let Some(&(start, end, c)) = split_repeats.iter().find(|&&(start, end, _)| i >= start && i < end) {
                    if i == start {
                        apply_split_repeat_transform(&mut ns, c, end - start);
                        return split_processed(ns);
                    } else {
                        // Discard subsequent splits in the repeat run
                        return Ok(vec![]);
                    }
                }
            }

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
                        let mut prefix_chars = Vec::new();
                        let mut prefix_len = 0;
                        for c in piece.get().chars() {
                            if is_pua(c) {
                                prefix_chars.push(c);
                                prefix_len += c.len_utf8();
                            } else {
                                break;
                            }
                        }
                        let mut char_idx = 0;
                        let mut current_offset = 0;
                        while char_idx < prefix_chars.len() {
                            let cp = prefix_chars[char_idx] as u32;
                            let num_chars = match cp {
                                0xE100 => 3,
                                0xE101 => 2,
                                0xE102 => 3,
                                _ => 1,
                            };
                            let end_char_idx = std::cmp::min(char_idx + num_chars, prefix_chars.len());
                            let mut chunk_len = 0;
                            for i in char_idx..end_char_idx {
                                chunk_len += prefix_chars[i].len_utf8();
                            }
                            let op_chunk = piece
                                .slice(Range::Normalized(current_offset..current_offset + chunk_len))
                                .ok_or("Failed to slice repeat operator chunk")?;
                            results.push(op_chunk);
                            current_offset += chunk_len;
                            char_idx = end_char_idx;
                        }
                        let base_ns = piece
                            .slice(Range::Normalized(prefix_len..piece.len()))
                            .ok_or("Failed to slice repeat base")?;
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
        assert_eq!(
            normalized_splits("testXYZ", &pretok),
            vec!["\u{E101}\u{E004}\u{E101}\u{E005}\u{E101}\u{E006}testxyz"]
        );
        assert_eq!(normalized_splits("hello", &pretok), vec!["hello"]);
        assert_eq!(normalized_splits("Hello", &pretok), vec!["\u{E101}\u{E000}hello"]);
        assert_eq!(
            normalized_splits("ABC", &pretok),
            vec!["\u{E101}\u{E000}\u{E101}\u{E001}\u{E101}\u{E002}abc"]
        );
    }

    #[test]
    fn test_repeat_basic() {
        let pretok = Decomposer::new(false, true, false, false);
        assert_eq!(normalized_splits("######", &pretok), vec!["\u{E100}\u{E000}\u{E006}#"]);
        assert_eq!(normalized_splits("hello", &pretok), vec!["hello"]);
        assert_eq!(
            normalized_splits("######hello", &pretok),
            vec!["\u{E100}\u{E000}\u{E006}#", "hello"]
        );
        assert_eq!(normalized_splits("##", &pretok), vec!["##"]);
        assert_eq!(normalized_splits("###", &pretok), vec!["\u{E100}\u{E000}\u{E003}#"]);
        assert_eq!(normalized_splits("aabbc", &pretok), vec!["aabbc"]);
        assert_eq!(
            normalized_splits("aaabbc", &pretok),
            vec!["\u{E100}\u{E000}\u{E003}a", "bbc"]
        );
        assert_eq!(normalized_splits("abc", &pretok), vec!["abc"]);
    }

    #[test]
    fn test_serialize_basic() {
        let pretok = Decomposer::new(false, false, true, false);
        assert_eq!(normalized_splits("café", &pretok), vec!["\u{E102}\u{E003}\u{E001}cafe"]);
        assert_eq!(normalized_splits("hello", &pretok), vec!["hello"]);
        assert_eq!(normalized_splits("naïve", &pretok), vec!["\u{E102}\u{E002}\u{E004}naive"]);
    }

    #[test]
    fn test_capitalize_and_serialize() {
        let pretok = Decomposer::new(true, false, true, false);
        assert_eq!(
            normalized_splits("CAFÉ", &pretok),
            vec!["\u{E102}\u{E003}\u{E001}\u{E101}\u{E000}\u{E101}\u{E001}\u{E101}\u{E002}\u{E101}\u{E003}cafe"]
        );
    }

    #[test]
    fn test_all_flags() {
        let pretok = Decomposer::new(true, true, true, false);
        assert_eq!(
            normalized_splits("testXYZ", &pretok),
            vec!["\u{E101}\u{E004}\u{E101}\u{E005}\u{E101}\u{E006}testxyz"]
        );
        assert_eq!(
            normalized_splits("######hello", &pretok),
            vec!["\u{E100}\u{E000}\u{E006}#", "hello"]
        );
        assert_eq!(
            normalized_splits("######Hello", &pretok),
            vec!["\u{E100}\u{E000}\u{E006}#", "\u{E101}\u{E000}hello"]
        );
        assert_eq!(
            normalized_splits("Hi###there", &pretok),
            vec!["\u{E101}\u{E000}hi", "\u{E100}\u{E000}\u{E003}#", "there"]
        );
        assert_eq!(
            normalized_splits("    def", &pretok),
            vec!["\u{E100}\u{E000}\u{E004} ", "def"]
        );
        assert_eq!(normalized_splits("café", &pretok), vec!["\u{E102}\u{E003}\u{E001}cafe"]);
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
            vec!["\u{E100}\u{E000}\u{E003}#", "abc", "\u{E100}\u{E000}\u{E003}#"]
        );
    }

    #[test]
    fn test_pua_roundtrip() {
        // SERIALIZE: fn=E102, pos=0-255, arg=0-12
        for pos in 0usize..=255 {
            for arg in 0u8..=12 {
                let kind = SerializeKind::from_arg(arg).unwrap();
                let m = Mod::Serialize(pos, kind);
                let pua = m.to_pua_string().unwrap();
                let chars: Vec<char> = pua.chars().collect();
                let (decoded, consumed) = Mod::parse_mods(&chars).unwrap();
                assert_eq!(decoded.len(), 1);
                assert_eq!(consumed, chars.len());
                assert_eq!(decoded[0].to_pua_string(), Some(pua));
            }
        }
        // CAPITALIZE: fn=E101, pos=0-255
        for pos in 0usize..=255 {
            let m = Mod::Capitalize(pos);
            let pua = m.to_pua_string().unwrap();
            let chars: Vec<char> = pua.chars().collect();
            let (decoded, consumed) = Mod::parse_mods(&chars).unwrap();
            assert_eq!(decoded.len(), 1);
            assert_eq!(consumed, chars.len());
            assert_eq!(decoded[0].to_pua_string(), Some(pua));
        }
        // REPEAT: fn=E100, pos=0-255, count=0-255
        for pos in 0usize..=255 {
            for count in 0usize..=255 {
                let m = Mod::Repeat(pos, count);
                let pua = m.to_pua_string().unwrap();
                let chars: Vec<char> = pua.chars().collect();
                let (decoded, consumed) = Mod::parse_mods(&chars).unwrap();
                assert_eq!(decoded.len(), 1);
                assert_eq!(consumed, chars.len());
                assert_eq!(decoded[0].to_pua_string(), Some(pua));
            }
        }
        // Out-of-range: check invalid characters or missing parameters
        assert!(Mod::parse_mods(&['\u{D7FF}']).unwrap().0.is_empty()); // below PUA range
        assert!(Mod::parse_mods(&['\u{F000}']).unwrap().0.is_empty()); // above PUA range
        // Standalone numeric references at top level are invalid
        assert!(Mod::parse_mods(&['\u{E000}']).is_none());
        // Missing parameter for CAPITALIZE (needs 1 parameter)
        assert!(Mod::parse_mods(&['\u{E101}']).is_none());
        // Missing parameter for REPEAT (needs 2 parameters)
        assert!(Mod::parse_mods(&['\u{E100}', '\u{E000}']).is_none());
    }

    #[test]
    fn test_split_operators_default() {
        let pretok = Decomposer::default(); // default split_operators = true
        assert_eq!(
            normalized_splits("testXYZ", &pretok),
            vec!["\u{E101}\u{E004}", "\u{E101}\u{E005}", "\u{E101}\u{E006}", "testxyz"]
        );
        assert_eq!(
            normalized_splits("Hello", &pretok),
            vec!["\u{E101}\u{E000}", "hello"]
        );
        assert_eq!(
            normalized_splits("######hello", &pretok),
            vec!["\u{E100}\u{E000}\u{E006}", "#", "hello"]
        );
        assert_eq!(
            normalized_splits("café", &pretok),
            vec!["\u{E102}\u{E003}\u{E001}", "cafe"]
        );
        assert_eq!(
            normalized_splits("CAFÉ", &pretok),
            vec!["\u{E102}\u{E003}\u{E001}", "\u{E101}\u{E000}", "\u{E101}\u{E001}", "\u{E101}\u{E002}", "\u{E101}\u{E003}", "cafe"]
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
            vec!["\u{E100}\u{E000}\u{E004}#", "\u{E100}\u{E000}\u{E003}-", "\u{E100}\u{E000}\u{E005}=", "\u{E100}\u{E000}\u{E006}+"]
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
            vec!["\u{E100}\u{E000}\u{E004}", "#", "\u{E100}\u{E000}\u{E003}", "-", "\u{E100}\u{E000}\u{E005}", "=", "\u{E100}\u{E000}\u{E006}", "+"]
        );

        let decoded = decoder.decode(tokens).unwrap();
        assert_eq!(decoded, input);
    }

    #[test]
    fn test_split_repeats_pre_tokenized() {
        let pretok = Decomposer::new(true, true, true, true);
        let mut pretokenized = PreTokenizedString::from("▁▁▁▁");
        pretokenized.split(|_, ns| {
            let mut result = Vec::new();
            let text = ns.get().to_owned();
            let mut current_offset = 0;
            for c in text.chars() {
                let len = c.len_utf8();
                result.push(ns.slice(Range::Normalized(current_offset..current_offset + len)).unwrap());
                current_offset += len;
            }
            Ok(result)
        }).unwrap();

        pretok.pre_tokenize(&mut pretokenized).unwrap();

        let tokens: Vec<String> = pretokenized
            .get_splits(OffsetReferential::Normalized, OffsetType::Byte)
            .into_iter()
            .map(|(s, _, _)| s.to_string())
            .collect();

        assert_eq!(
            tokens,
            vec!["\u{E100}\u{E000}\u{E004}", "▁"]
        );
    }

    #[test]
    fn test_split_repeats_pre_tokenized_grouped() {
        let pretok = Decomposer::new(true, true, true, false);
        let mut pretokenized = PreTokenizedString::from("▁▁▁▁");
        pretokenized.split(|_, ns| {
            let mut result = Vec::new();
            let text = ns.get().to_owned();
            let mut current_offset = 0;
            for c in text.chars() {
                let len = c.len_utf8();
                result.push(ns.slice(Range::Normalized(current_offset..current_offset + len)).unwrap());
                current_offset += len;
            }
            Ok(result)
        }).unwrap();

        pretok.pre_tokenize(&mut pretokenized).unwrap();

        let tokens: Vec<String> = pretokenized
            .get_splits(OffsetReferential::Normalized, OffsetType::Byte)
            .into_iter()
            .map(|(s, _, _)| s.to_string())
            .collect();

        assert_eq!(
            tokens,
            vec!["\u{E100}\u{E000}\u{E004}▁"]
        );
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

