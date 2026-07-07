use serde::{Deserialize, Serialize};
use unicode_categories::UnicodeCategories;
use unicode_normalization_alignments::UnicodeNormalization;

use crate::normalizer::Range;
use crate::tokenizer::{NormalizedString, PreTokenizedString, PreTokenizer, Result};
use crate::{OffsetReferential, OffsetType};

/// A single modifier instruction produced during pre-tokenization.
///
/// Instructions are encoded as a multi-character sequence consisting of an
/// operator character followed by numeric parameters:
/// - Numeric Parameters (`U+E000` to `U+E0FF`): encode values from 0 to 255 (value = codepoint - `0xE000`).
/// - Operators (`U+E100` to `U+EFFF`): action opcodes that consume a fixed number of subsequent parameters.
///
/// - `CAPITALIZE` (`\u{E100}`): uppercase the character at `pos` (parameter 1).
/// - `TILDE` (`\u{E101}`), `ACUTE` (`\u{E102}`), ..., `OGONEK` (`\u{E10D}`): apply the corresponding combining diacritical mark to the character at `pos`.
/// - `REPEAT` (`\u{E200}`): expand the character at `pos` (parameter 1) to `count` (parameter 2) copies.
/// - `MULTIREPEAT` (`\u{E201}`): expand the sequence of characters from `start` (parameter 1) to `end` (parameter 2) to `count` (parameter 3) copies.
#[derive(Clone, Debug, PartialEq)]
pub enum Mod {
    Capitalize(usize),
    Tilde(usize),
    Acute(usize),
    Grave(usize),
    Circumflex(usize),
    Diaeresis(usize),
    Macron(usize),
    DotAbove(usize),
    RingAbove(usize),
    DoubleAcute(usize),
    Caron(usize),
    CommaBelow(usize),
    Cedilla(usize),
    Ogonek(usize),
    Repeat(usize, usize),
    MultiRepeat(usize, usize, usize),
}

pub fn is_pua(c: char) -> bool {
    let cp = c as u32;
    cp >= 0xE000 && cp <= 0xEFFF
}

impl Mod {
    /// Creates a `SERIALIZE` kind mod from a Unicode combining character.
    ///
    /// Returns `None` for combining characters outside the known set.
    pub fn from_combining(c: char, pos: usize) -> Option<Self> {
        Some(match c as u32 {
            0x0303 => Mod::Tilde(pos),
            0x0301 => Mod::Acute(pos),
            0x0300 => Mod::Grave(pos),
            0x0302 => Mod::Circumflex(pos),
            0x0308 => Mod::Diaeresis(pos),
            0x0304 => Mod::Macron(pos),
            0x0307 => Mod::DotAbove(pos),
            0x030A => Mod::RingAbove(pos),
            0x030B => Mod::DoubleAcute(pos),
            0x030C => Mod::Caron(pos),
            0x0326 => Mod::CommaBelow(pos),
            0x0327 => Mod::Cedilla(pos),
            0x0328 => Mod::Ogonek(pos),
            _ => return None,
        })
    }

    pub fn pos(&self) -> usize {
        match self {
            Mod::Capitalize(pos) => *pos,
            Mod::Tilde(pos) => *pos,
            Mod::Acute(pos) => *pos,
            Mod::Grave(pos) => *pos,
            Mod::Circumflex(pos) => *pos,
            Mod::Diaeresis(pos) => *pos,
            Mod::Macron(pos) => *pos,
            Mod::DotAbove(pos) => *pos,
            Mod::RingAbove(pos) => *pos,
            Mod::DoubleAcute(pos) => *pos,
            Mod::Caron(pos) => *pos,
            Mod::CommaBelow(pos) => *pos,
            Mod::Cedilla(pos) => *pos,
            Mod::Ogonek(pos) => *pos,
            Mod::Repeat(pos, _) => *pos,
            Mod::MultiRepeat(start, _, _) => *start,
        }
    }

    pub fn combining_char(&self) -> Option<char> {
        Some(match self {
            Mod::Tilde(_)       => '\u{0303}',
            Mod::Acute(_)       => '\u{0301}',
            Mod::Grave(_)       => '\u{0300}',
            Mod::Circumflex(_)  => '\u{0302}',
            Mod::Diaeresis(_)   => '\u{0308}',
            Mod::Macron(_)      => '\u{0304}',
            Mod::DotAbove(_)    => '\u{0307}',
            Mod::RingAbove(_)   => '\u{030A}',
            Mod::DoubleAcute(_) => '\u{030B}',
            Mod::Caron(_)       => '\u{030C}',
            Mod::CommaBelow(_)  => '\u{0326}',
            Mod::Cedilla(_)     => '\u{0327}',
            Mod::Ogonek(_)      => '\u{0328}',
            _ => return None,
        })
    }

    pub fn is_serialize(&self) -> bool {
        match self {
            Mod::Tilde(_) |
            Mod::Acute(_) |
            Mod::Grave(_) |
            Mod::Circumflex(_) |
            Mod::Diaeresis(_) |
            Mod::Macron(_) |
            Mod::DotAbove(_) |
            Mod::RingAbove(_) |
            Mod::DoubleAcute(_) |
            Mod::Caron(_) |
            Mod::CommaBelow(_) |
            Mod::Cedilla(_) |
            Mod::Ogonek(_) => true,
            _ => false,
        }
    }

    pub fn is_capitalize(&self) -> bool {
        matches!(self, Mod::Capitalize(_))
    }

    pub fn is_repeat(&self) -> bool {
        matches!(self, Mod::Repeat(_, _) | Mod::MultiRepeat(_, _, _))
    }

    /// Encodes this modifier as a sequence of PUA codepoints.
    ///
    /// Returns `None` when pos, count, or arg would exceed 8 bits (> 255).
    pub fn to_pua_string(&self) -> Option<String> {
        let mut s = String::new();
        match self {
            Mod::Capitalize(pos) => {
                let pos_u32 = *pos as u32;
                if pos_u32 > 0xFF {
                    return None;
                }
                s.push(char::from_u32(0xE100)?);
                s.push(char::from_u32(0xE000 + pos_u32)?);
            }
            Mod::Tilde(pos) => {
                let pos_u32 = *pos as u32;
                if pos_u32 > 0xFF {
                    return None;
                }
                s.push(char::from_u32(0xE101)?);
                s.push(char::from_u32(0xE000 + pos_u32)?);
            }
            Mod::Acute(pos) => {
                let pos_u32 = *pos as u32;
                if pos_u32 > 0xFF {
                    return None;
                }
                s.push(char::from_u32(0xE102)?);
                s.push(char::from_u32(0xE000 + pos_u32)?);
            }
            Mod::Grave(pos) => {
                let pos_u32 = *pos as u32;
                if pos_u32 > 0xFF {
                    return None;
                }
                s.push(char::from_u32(0xE103)?);
                s.push(char::from_u32(0xE000 + pos_u32)?);
            }
            Mod::Circumflex(pos) => {
                let pos_u32 = *pos as u32;
                if pos_u32 > 0xFF {
                    return None;
                }
                s.push(char::from_u32(0xE104)?);
                s.push(char::from_u32(0xE000 + pos_u32)?);
            }
            Mod::Diaeresis(pos) => {
                let pos_u32 = *pos as u32;
                if pos_u32 > 0xFF {
                    return None;
                }
                s.push(char::from_u32(0xE105)?);
                s.push(char::from_u32(0xE000 + pos_u32)?);
            }
            Mod::Macron(pos) => {
                let pos_u32 = *pos as u32;
                if pos_u32 > 0xFF {
                    return None;
                }
                s.push(char::from_u32(0xE106)?);
                s.push(char::from_u32(0xE000 + pos_u32)?);
            }
            Mod::DotAbove(pos) => {
                let pos_u32 = *pos as u32;
                if pos_u32 > 0xFF {
                    return None;
                }
                s.push(char::from_u32(0xE107)?);
                s.push(char::from_u32(0xE000 + pos_u32)?);
            }
            Mod::RingAbove(pos) => {
                let pos_u32 = *pos as u32;
                if pos_u32 > 0xFF {
                    return None;
                }
                s.push(char::from_u32(0xE108)?);
                s.push(char::from_u32(0xE000 + pos_u32)?);
            }
            Mod::DoubleAcute(pos) => {
                let pos_u32 = *pos as u32;
                if pos_u32 > 0xFF {
                    return None;
                }
                s.push(char::from_u32(0xE109)?);
                s.push(char::from_u32(0xE000 + pos_u32)?);
            }
            Mod::Caron(pos) => {
                let pos_u32 = *pos as u32;
                if pos_u32 > 0xFF {
                    return None;
                }
                s.push(char::from_u32(0xE10A)?);
                s.push(char::from_u32(0xE000 + pos_u32)?);
            }
            Mod::CommaBelow(pos) => {
                let pos_u32 = *pos as u32;
                if pos_u32 > 0xFF {
                    return None;
                }
                s.push(char::from_u32(0xE10B)?);
                s.push(char::from_u32(0xE000 + pos_u32)?);
            }
            Mod::Cedilla(pos) => {
                let pos_u32 = *pos as u32;
                if pos_u32 > 0xFF {
                    return None;
                }
                s.push(char::from_u32(0xE10C)?);
                s.push(char::from_u32(0xE000 + pos_u32)?);
            }
            Mod::Ogonek(pos) => {
                let pos_u32 = *pos as u32;
                if pos_u32 > 0xFF {
                    return None;
                }
                s.push(char::from_u32(0xE10D)?);
                s.push(char::from_u32(0xE000 + pos_u32)?);
            }
            Mod::Repeat(pos, count) => {
                let pos_u32 = *pos as u32;
                let count_u32 = *count as u32;
                if pos_u32 > 0xFF || count_u32 > 0xFF {
                    return None;
                }
                s.push(char::from_u32(0xE200)?);
                s.push(char::from_u32(0xE000 + pos_u32)?);
                s.push(char::from_u32(0xE000 + count_u32)?);
            }
            Mod::MultiRepeat(start, end, count) => {
                let start_u32 = *start as u32;
                let end_u32 = *end as u32;
                let count_u32 = *count as u32;
                if start_u32 > 0xFF || end_u32 > 0xFF || count_u32 > 0xFF {
                    return None;
                }
                s.push(char::from_u32(0xE201)?);
                s.push(char::from_u32(0xE000 + start_u32)?);
                s.push(char::from_u32(0xE000 + end_u32)?);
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
                if cp >= 0xE100 && cp <= 0xE10F {
                    // 1-parameter operator: E100 to E10D
                    if idx + 1 >= chars.len() {
                        return None;
                    }
                    let p1 = chars[idx + 1] as u32;
                    if p1 < 0xE000 || p1 > 0xE0FF {
                        return None;
                    }
                    let pos = (p1 - 0xE000) as usize;
                    match cp {
                        0xE100 => mods.push(Mod::Capitalize(pos)),
                        0xE101 => mods.push(Mod::Tilde(pos)),
                        0xE102 => mods.push(Mod::Acute(pos)),
                        0xE103 => mods.push(Mod::Grave(pos)),
                        0xE104 => mods.push(Mod::Circumflex(pos)),
                        0xE105 => mods.push(Mod::Diaeresis(pos)),
                        0xE106 => mods.push(Mod::Macron(pos)),
                        0xE107 => mods.push(Mod::DotAbove(pos)),
                        0xE108 => mods.push(Mod::RingAbove(pos)),
                        0xE109 => mods.push(Mod::DoubleAcute(pos)),
                        0xE10A => mods.push(Mod::Caron(pos)),
                        0xE10B => mods.push(Mod::CommaBelow(pos)),
                        0xE10C => mods.push(Mod::Cedilla(pos)),
                        0xE10D => mods.push(Mod::Ogonek(pos)),
                        _ => return None, // reserved
                    }
                    idx += 2;
                } else if cp == 0xE200 {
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
                } else if cp == 0xE201 {
                    // MULTIREPEAT: needs 3 parameters
                    if idx + 3 >= chars.len() {
                        return None;
                    }
                    let p1 = chars[idx + 1] as u32;
                    let p2 = chars[idx + 2] as u32;
                    let p3 = chars[idx + 3] as u32;
                    if p1 < 0xE000 || p1 > 0xE0FF || p2 < 0xE000 || p2 > 0xE0FF || p3 < 0xE000 || p3 > 0xE0FF {
                        return None;
                    }
                    let start = (p1 - 0xE000) as usize;
                    let end = (p2 - 0xE000) as usize;
                    let count = (p3 - 0xE000) as usize;
                    mods.push(Mod::MultiRepeat(start, end, count));
                    idx += 4;
                } else {
                    return None;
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

fn find_multichar_repeats_window(chars: &[char], start_pos: usize, window_size: usize) -> Option<(usize, usize, usize)> {
    let len = chars.len();
    if start_pos >= len {
        return None;
    }
    
    let max_start = std::cmp::min(len, start_pos + window_size);
    for start_idx in start_pos..max_start {
        let max_pat_len = window_size / 2;
        for pat_len in 2..=max_pat_len {
            if start_idx + 2 * pat_len > len {
                continue;
            }
            let pattern = &chars[start_idx..start_idx + pat_len];
            if pattern.contains(&'\0') {
                continue;
            }
            
            // Check if pattern is just a single character repeated (e.g. "aaa")
            if pattern.iter().all(|&c| c == pattern[0]) {
                continue;
            }
            
            let mut count = 1;
            while start_idx + (count + 1) * pat_len <= len {
                let next_chunk = &chars[start_idx + count * pat_len .. start_idx + (count + 1) * pat_len];
                if next_chunk == pattern {
                    count += 1;
                } else {
                    break;
                }
            }
            if count >= 2 {
                return Some((start_idx, start_idx + pat_len, count));
            }
        }
    }
    None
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

fn decompose_single_char_repeats(
    ns: NormalizedString,
    capitalize: bool,
    serialize: bool,
    split_processed: &impl Fn(NormalizedString) -> Result<Vec<NormalizedString>>,
) -> Result<Vec<NormalizedString>> {
    let text = ns.get().to_owned();
    let boundaries = find_repeat_boundaries(&text);
    if boundaries.is_empty() {
        return Ok(vec![]);
    }

    if boundaries.len() == 1 && !boundaries[0].2 {
        let processed = process_piece(ns, capitalize, serialize, None)?;
        return split_processed(processed);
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
            let mut repeat_char = piece_text.chars().next().unwrap();
            let count = piece_text.chars().count();
            let mut is_upper = false;
            if capitalize && repeat_char.is_uppercase() {
                is_upper = true;
                repeat_char = repeat_char.to_lowercase().next().unwrap();
            }
            apply_repeat_transform(&mut piece, repeat_char, count);
            if is_upper {
                if let Some(cap_pua) = Mod::Capitalize(0).to_pua_string() {
                    piece.prepend(&cap_pua);
                }
            }
            results.extend(split_processed(piece)?);
        } else {
            let processed = process_piece(piece, capitalize, serialize, None)?;
            results.extend(split_processed(processed)?);
        }
    }
    Ok(results)
}

/// Analyzes a text piece for uppercase and diacritical modifiers, then
/// prepends the PUA instruction prefix in-place.
///
/// Instruction order in the prefix: SERIALIZE first, then CAPITALIZE.
fn process_piece(
    mut ns: NormalizedString,
    capitalize: bool,
    serialize: bool,
    extra_prefix: Option<&str>,
) -> Result<NormalizedString> {
    if !capitalize && !serialize {
        if let Some(extra) = extra_prefix {
            ns.prepend(extra);
        }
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
        if let Some(extra) = extra_prefix {
            ns.prepend(extra);
        }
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
    if let Some(extra) = extra_prefix {
        prefix.push_str(extra);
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
/// the original is encoded as multi-character PUA instruction sequences, leaving a
/// simplified base for the downstream tokenizer to learn.
///
/// # Instruction encoding
///
/// - Numeric Parameters (`U+E000` to `U+E0FF`): encode values from 0 to 255 (value = codepoint - `0xE000`).
/// - Operators (`U+E100` to `U+EFFF`): action opcodes that consume a fixed number of subsequent parameters.
///
/// - `REPEAT` (`\u{E100}`): expand the character at `pos` (parameter 1) to `count` (parameter 2) copies.
/// - `CAPITALIZE` (`\u{E101}`): uppercase the character at `pos` (parameter 1).
/// - `SERIALIZE` (`\u{E102}`): apply a combining diacritical mark of type `kind` (parameter 2) to character at `pos` (parameter 1).
///
/// # Flags
///
/// - `capitalize` – emit `CAPITALIZE` instructions and lowercase the base.
/// - `repeat` – emit `REPEAT` instructions and collapse runs of 3+ identical characters.
/// - `serialize` – emit `SERIALIZE` instructions and strip combining diacritical marks (NFD).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type")]
pub struct Functionalizer {
    pub capitalize: bool,
    pub repeat: bool,
    pub serialize: bool,
    pub split_operators: bool,
    pub window_size: usize,
}

impl Default for Functionalizer {
    fn default() -> Self {
        Self {
            capitalize: true,
            repeat: true,
            serialize: true,
            split_operators: true,
            window_size: 16,
        }
    }
}

impl Functionalizer {
    pub fn new(capitalize: bool, repeat: bool, serialize: bool, split_operators: bool) -> Self {
        Self {
            capitalize,
            repeat,
            serialize,
            split_operators,
            window_size: 16,
        }
    }
}

impl PreTokenizer for Functionalizer {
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
                        0xE100..=0xE10F => 2, // 1-parameter operator: operator + 1 parameter
                        0xE200 => 3,          // REPEAT: operator + 2 parameters
                        0xE201 => 4,          // MULTIREPEAT: operator + 3 parameters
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

        let splits = pretokenized.get_splits(OffsetReferential::Original, OffsetType::Byte);
        if splits.is_empty() {
            return Ok(());
        }

        let mut chars = Vec::new();
        let mut split_char_starts = Vec::with_capacity(splits.len());
        let mut split_char_ends = Vec::with_capacity(splits.len());
        let mut split_texts = Vec::with_capacity(splits.len());
        let mut last_end_offset = None;
        for (i, (ns_split, offsets, _)) in splits.iter().enumerate() {
            if let Some(last_end) = last_end_offset {
                if offsets.0 > last_end {
                    chars.push('\0');
                }
            }
            let start = chars.len();
            let is_in_split_repeat = split_repeats.iter().any(|&(s, e, _)| i >= s && i < e);
            if is_in_split_repeat {
                for _ in ns_split.chars() {
                    chars.push('\0');
                }
            } else {
                chars.extend(ns_split.chars());
            }
            let end = chars.len();
            split_char_starts.push(start);
            split_char_ends.push(end);
            split_texts.push(ns_split.to_string());
            last_end_offset = Some(offsets.1);
        }
        std::mem::drop(splits);

        let mut repeats = Vec::new();
        if repeat {
            let mut i = 0;
            while i < chars.len() {
                let c = chars[i];
                let mut single_run_len = 0;
                if c != '\0' {
                    while i + single_run_len < chars.len() && chars[i + single_run_len] == c {
                        single_run_len += 1;
                    }
                }
                if single_run_len >= 3 {
                    repeats.push((i, i + single_run_len, 1, single_run_len));
                    i += single_run_len;
                    continue;
                }

                if let Some((start, pattern_end, count)) = find_multichar_repeats_window(&chars, i, self.window_size) {
                    let pat_len = pattern_end - start;
                    let repeat_len = count * pat_len;
                    repeats.push((start, start + repeat_len, pat_len, count));
                    i = start + repeat_len;
                } else {
                    i += 1;
                }
            }
        }



        pretokenized.split(|i, mut ns| {
            let text = ns.get().to_owned();
            if text.is_empty() {
                return Ok(vec![]);
            }

            // 1. Check cross-split single-character repeats
            if repeat {
                if let Some(&(start, end, mut c)) = split_repeats.iter().find(|&&(start, end, _)| i >= start && i < end) {
                    if i == start {
                        let mut is_upper = false;
                        if capitalize && c.is_uppercase() {
                            is_upper = true;
                            c = c.to_lowercase().next().unwrap();
                        }
                        apply_split_repeat_transform(&mut ns, c, end - start);
                        if is_upper {
                            if let Some(cap_pua) = Mod::Capitalize(0).to_pua_string() {
                                ns.prepend(&cap_pua);
                            }
                        }
                        return split_processed(ns);
                    } else {
                        return Ok(vec![]);
                    }
                }
            }

            let process_and_split_piece = |piece: NormalizedString, rep: bool| -> Result<Vec<NormalizedString>> {
                if rep {
                    decompose_single_char_repeats(piece, capitalize, serialize, &split_processed)
                } else {
                    let processed = process_piece(piece, capitalize, serialize, None)?;
                    split_processed(processed)
                }
            };

            // 2. Check multi-character repeats
            if repeat && !repeats.is_empty() {
                let s_start = split_char_starts[i];
                let s_end = split_char_ends[i];
                let ns_len_chars = text.chars().count();
                let mut byte_indices = Vec::with_capacity(ns_len_chars + 1);
                for (b_idx, _) in text.char_indices() {
                    byte_indices.push(b_idx);
                }
                byte_indices.push(text.len());

                let mut parts = Vec::new();
                let mut curr_char = s_start;
                while curr_char < s_end {
                    if let Some(&(r_start, r_end, pat_len, count)) = repeats.iter().find(|&&(r_start, r_end, _, _)| {
                        curr_char >= r_start && curr_char < r_end
                    }) {
                        if curr_char == r_start {
                            let pattern_end_char = r_start + pat_len;
                            let pattern_chars_in_split = std::cmp::min(pattern_end_char, s_end) - r_start;
                            
                            let start_byte = byte_indices[curr_char - s_start];
                            let end_byte = byte_indices[curr_char - s_start + pattern_chars_in_split];
                            
                            let mut base_ns = ns.slice(Range::Normalized(start_byte..end_byte)).unwrap();
                            if pattern_end_char > s_end {
                                let mut chars_to_append = String::new();
                                let mut chars_needed = pattern_end_char - s_end;
                                let mut next_s = i + 1;
                                while chars_needed > 0 && next_s < split_texts.len() {
                                    let next_text = &split_texts[next_s];
                                    let next_len = next_text.chars().count();
                                    let take = std::cmp::min(chars_needed, next_len);
                                    let take_str: String = next_text.chars().take(take).collect();
                                    chars_to_append.push_str(&take_str);
                                    chars_needed -= take;
                                    next_s += 1;
                                }
                                base_ns.append(&chars_to_append);
                            }
                            
                            let processed_base = if pat_len == 1 {
                                let r_pua = Mod::Repeat(0, count).to_pua_string();
                                process_piece(base_ns, capitalize, serialize, r_pua.as_deref())?
                            } else {
                                let mr_pua = Mod::MultiRepeat(0, pat_len, count).to_pua_string();
                                let mut base = process_piece(base_ns, capitalize, serialize, None)?;
                                if let Some(pua) = mr_pua {
                                    base.prepend(&pua);
                                }
                                base
                            };
                            parts.extend(split_processed(processed_base)?);
                        }
                        curr_char = std::cmp::max(curr_char + 1, r_end);
                    } else {
                        let next_repeat_start = repeats.iter()
                            .map(|r| r.0)
                            .filter(|&start| start > curr_char)
                            .min()
                            .unwrap_or(s_end);
                        let chunk_end = std::cmp::min(next_repeat_start, s_end);
                        
                        let start_byte = byte_indices[curr_char - s_start];
                        let end_byte = byte_indices[chunk_end - s_start];
                        let piece_ns = ns.slice(Range::Normalized(start_byte..end_byte)).unwrap();
                        parts.extend(process_and_split_piece(piece_ns, repeat)?);
                        curr_char = chunk_end;
                    }
                }
                return Ok(parts);
            }

            // 3. Fallback: process the entire split (including single-character repeats if repeat is true)
            process_and_split_piece(ns, repeat)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{OffsetReferential, OffsetType};

    fn normalized_splits(text: &str, pretok: &Functionalizer) -> Vec<String> {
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
        let pretok = Functionalizer::new(true, false, false, false);
        assert_eq!(
            normalized_splits("testXYZ", &pretok),
            vec!["\u{E100}\u{E004}\u{E100}\u{E005}\u{E100}\u{E006}testxyz"]
        );
        assert_eq!(normalized_splits("hello", &pretok), vec!["hello"]);
        assert_eq!(normalized_splits("Hello", &pretok), vec!["\u{E100}\u{E000}hello"]);
        assert_eq!(
            normalized_splits("ABC", &pretok),
            vec!["\u{E100}\u{E000}\u{E100}\u{E001}\u{E100}\u{E002}abc"]
        );
    }

    #[test]
    fn test_repeat_basic() {
        let pretok = Functionalizer::new(false, true, false, false);
        assert_eq!(normalized_splits("######", &pretok), vec!["\u{E200}\u{E000}\u{E006}#"]);
        assert_eq!(normalized_splits("hello", &pretok), vec!["hello"]);
        assert_eq!(
            normalized_splits("######hello", &pretok),
            vec!["\u{E200}\u{E000}\u{E006}#", "hello"]
        );
        assert_eq!(normalized_splits("##", &pretok), vec!["##"]);
        assert_eq!(normalized_splits("###", &pretok), vec!["\u{E200}\u{E000}\u{E003}#"]);
        assert_eq!(normalized_splits("aabbc", &pretok), vec!["aabbc"]);
        assert_eq!(
            normalized_splits("aaabbc", &pretok),
            vec!["\u{E200}\u{E000}\u{E003}a", "bbc"]
        );
        assert_eq!(
            normalized_splits("abcabc", &pretok),
            vec!["\u{E201}\u{E000}\u{E003}\u{E002}abc"]
        );
        assert_eq!(
            normalized_splits("abcabcabc", &pretok),
            vec!["\u{E201}\u{E000}\u{E003}\u{E003}abc"]
        );
    }

    #[test]
    fn test_serialize_basic() {
        let pretok = Functionalizer::new(false, false, true, false);
        assert_eq!(normalized_splits("café", &pretok), vec!["\u{E102}\u{E003}cafe"]);
        assert_eq!(normalized_splits("hello", &pretok), vec!["hello"]);
        assert_eq!(normalized_splits("naïve", &pretok), vec!["\u{E105}\u{E002}naive"]);
    }

    #[test]
    fn test_capitalize_and_serialize() {
        let pretok = Functionalizer::new(true, false, true, false);
        assert_eq!(
            normalized_splits("CAFÉ", &pretok),
            vec!["\u{E102}\u{E003}\u{E100}\u{E000}\u{E100}\u{E001}\u{E100}\u{E002}\u{E100}\u{E003}cafe"]
        );
    }

    #[test]
    fn test_all_flags() {
        let pretok = Functionalizer::new(true, true, true, false);
        assert_eq!(
            normalized_splits("XXX", &pretok),
            vec!["\u{E100}\u{E000}\u{E200}\u{E000}\u{E003}x"]
        );
        let pretok_split = Functionalizer::new(true, true, true, true);
        assert_eq!(
            normalized_splits("XXX", &pretok_split),
            vec!["\u{E100}\u{E000}", "\u{E200}\u{E000}\u{E003}", "x"]
        );
        assert_eq!(
            normalized_splits("XXxXXx", &pretok),
            vec!["\u{E201}\u{E000}\u{E003}\u{E002}\u{E100}\u{E000}\u{E100}\u{E001}xxx"]
        );
        assert_eq!(
            normalized_splits("XXxXXx", &pretok_split),
            vec!["\u{E201}\u{E000}\u{E003}\u{E002}", "\u{E100}\u{E000}", "\u{E100}\u{E001}", "xxx"]
        );
        assert_eq!(
            normalized_splits("testXYZ", &pretok),
            vec!["\u{E100}\u{E004}\u{E100}\u{E005}\u{E100}\u{E006}testxyz"]
        );
        assert_eq!(
            normalized_splits("######hello", &pretok),
            vec!["\u{E200}\u{E000}\u{E006}#", "hello"]
        );
        assert_eq!(
            normalized_splits("######Hello", &pretok),
            vec!["\u{E200}\u{E000}\u{E006}#", "\u{E100}\u{E000}hello"]
        );
        assert_eq!(
            normalized_splits("Hi###there", &pretok),
            vec!["\u{E100}\u{E000}hi", "\u{E200}\u{E000}\u{E003}#", "there"]
        );
        assert_eq!(
            normalized_splits("    def", &pretok),
            vec!["\u{E200}\u{E000}\u{E004} ", "def"]
        );
        assert_eq!(normalized_splits("café", &pretok), vec!["\u{E102}\u{E003}cafe"]);
    }

    #[test]
    fn test_no_flags() {
        let pretok = Functionalizer::new(false, false, false, false);
        assert_eq!(normalized_splits("testXYZ", &pretok), vec!["testXYZ"]);
        assert_eq!(normalized_splits("######", &pretok), vec!["######"]);
        assert_eq!(normalized_splits("café", &pretok), vec!["café"]);
    }

    #[test]
    fn test_repeat_boundary_flush() {
        let pretok = Functionalizer::new(false, true, false, false);
        assert_eq!(normalized_splits("##abc##", &pretok), vec!["##abc##"]);
        assert_eq!(
            normalized_splits("###abc###", &pretok),
            vec!["\u{E200}\u{E000}\u{E003}#", "abc", "\u{E200}\u{E000}\u{E003}#"]
        );
    }

    #[test]
    fn test_pua_roundtrip() {
        // CAPITALIZE: fn=E100, pos=0-255
        for pos in 0usize..=255 {
            let m = Mod::Capitalize(pos);
            let pua = m.to_pua_string().unwrap();
            let chars: Vec<char> = pua.chars().collect();
            let (decoded, consumed) = Mod::parse_mods(&chars).unwrap();
            assert_eq!(decoded.len(), 1);
            assert_eq!(consumed, chars.len());
            assert_eq!(decoded[0].to_pua_string(), Some(pua));
        }

        // SERIALIZE kinds: fn=E101-E10D, pos=0-255
        let serialize_mods_generators = [
            Mod::Tilde,
            Mod::Acute,
            Mod::Grave,
            Mod::Circumflex,
            Mod::Diaeresis,
            Mod::Macron,
            Mod::DotAbove,
            Mod::RingAbove,
            Mod::DoubleAcute,
            Mod::Caron,
            Mod::CommaBelow,
            Mod::Cedilla,
            Mod::Ogonek,
        ];
        for generator in &serialize_mods_generators {
            for pos in 0usize..=255 {
                let m = generator(pos);
                let pua = m.to_pua_string().unwrap();
                let chars: Vec<char> = pua.chars().collect();
                let (decoded, consumed) = Mod::parse_mods(&chars).unwrap();
                assert_eq!(decoded.len(), 1);
                assert_eq!(consumed, chars.len());
                assert_eq!(decoded[0].to_pua_string(), Some(pua));
            }
        }

        // REPEAT: fn=E200, pos=0-255, count=0-255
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

        // MULTIREPEAT: fn=E201, start=0-10, end=0-10, count=0-10
        for start in 0usize..=10 {
            for end in 0usize..=10 {
                for count in 0usize..=10 {
                    let m = Mod::MultiRepeat(start, end, count);
                    let pua = m.to_pua_string().unwrap();
                    let chars: Vec<char> = pua.chars().collect();
                    let (decoded, consumed) = Mod::parse_mods(&chars).unwrap();
                    assert_eq!(decoded.len(), 1);
                    assert_eq!(consumed, chars.len());
                    assert_eq!(decoded[0].to_pua_string(), Some(pua));
                }
            }
        }

        // Out-of-range: check invalid characters or missing parameters
        assert!(Mod::parse_mods(&['\u{D7FF}']).unwrap().0.is_empty()); // below PUA range
        assert!(Mod::parse_mods(&['\u{F000}']).unwrap().0.is_empty()); // above PUA range
        // Standalone numeric references at top level are invalid
        assert!(Mod::parse_mods(&['\u{E000}']).is_none());
        // Missing parameter for CAPITALIZE (needs 1 parameter)
        assert!(Mod::parse_mods(&['\u{E100}']).is_none());
        // Missing parameter for REPEAT (needs 2 parameters)
        assert!(Mod::parse_mods(&['\u{E200}', '\u{E000}']).is_none());
        // Missing parameter for MULTIREPEAT (needs 3 parameters)
        assert!(Mod::parse_mods(&['\u{E201}', '\u{E000}', '\u{E000}']).is_none());
    }

    #[test]
    fn test_split_operators_default() {
        let pretok = Functionalizer::default(); // default split_operators = true
        assert_eq!(
            normalized_splits("testXYZ", &pretok),
            vec!["\u{E100}\u{E004}", "\u{E100}\u{E005}", "\u{E100}\u{E006}", "testxyz"]
        );
        assert_eq!(
            normalized_splits("Hello", &pretok),
            vec!["\u{E100}\u{E000}", "hello"]
        );
        assert_eq!(
            normalized_splits("######hello", &pretok),
            vec!["\u{E200}\u{E000}\u{E006}", "#", "hello"]
        );
        assert_eq!(
            normalized_splits("café", &pretok),
            vec!["\u{E102}\u{E003}", "cafe"]
        );
        assert_eq!(
            normalized_splits("CAFÉ", &pretok),
            vec!["\u{E102}\u{E003}", "\u{E100}\u{E000}", "\u{E100}\u{E001}", "\u{E100}\u{E002}", "\u{E100}\u{E003}", "cafe"]
        );
    }

    #[test]
    fn test_encode_decode_cycle() {
        use crate::decoders::functionalizer::FunctionalizerDecoder;
        use crate::tokenizer::{PreTokenizer, Decoder};

        let pretok = Functionalizer::new(true, true, true, false);
        let decoder = FunctionalizerDecoder::new(true, true, true, false);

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
            vec!["\u{E200}\u{E000}\u{E004}#", "\u{E200}\u{E000}\u{E003}-", "\u{E200}\u{E000}\u{E005}=", "\u{E200}\u{E000}\u{E006}+"]
        );

        let decoded = decoder.decode(tokens).unwrap();
        assert_eq!(decoded, input);
    }

    #[test]
    fn test_encode_decode_cycle_with_split() {
        use crate::decoders::functionalizer::FunctionalizerDecoder;
        use crate::tokenizer::{PreTokenizer, Decoder};

        let pretok = Functionalizer::new(true, true, true, true);
        let decoder = FunctionalizerDecoder::new(true, true, true, true);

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
            vec!["\u{E200}\u{E000}\u{E004}", "#", "\u{E200}\u{E000}\u{E003}", "-", "\u{E200}\u{E000}\u{E005}", "=", "\u{E200}\u{E000}\u{E006}", "+"]
        );

        let decoded = decoder.decode(tokens).unwrap();
        assert_eq!(decoded, input);
    }

    #[test]
    fn test_split_repeats_pre_tokenized() {
        let pretok = Functionalizer::new(true, true, true, true);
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
            vec!["\u{E200}\u{E000}\u{E004}", "▁"]
        );
    }

    #[test]
    fn test_split_repeats_pre_tokenized_grouped() {
        let pretok = Functionalizer::new(true, true, true, false);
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
            vec!["\u{E200}\u{E000}\u{E004}▁"]
        );
    }

    #[test]
    fn test_serde() {
        let pretok = Functionalizer::new(true, false, true, true);
        let s = serde_json::to_string(&pretok).unwrap();
        assert!(s.contains("\"type\":\"Functionalizer\""));
        assert!(s.contains("\"split_operators\":true"));
        let pretok2: Functionalizer = serde_json::from_str(&s).unwrap();
        assert_eq!(pretok, pretok2);
    }

    #[test]
    fn test_multi_string_repeats() {
        let pretok = Functionalizer::new(true, true, true, true);
        let mut pretokenized = PreTokenizedString::from("abcabcabcdef");
        pretokenized.split(|_, ns| {
            Ok(vec![
                ns.slice(Range::Normalized(0..3)).unwrap(),
                ns.slice(Range::Normalized(3..6)).unwrap(),
                ns.slice(Range::Normalized(6..7)).unwrap(),
                ns.slice(Range::Normalized(7..9)).unwrap(),
                ns.slice(Range::Normalized(9..12)).unwrap(),
            ])
        }).unwrap();
        
        pretok.pre_tokenize(&mut pretokenized).unwrap();
        
        let tokens: Vec<String> = pretokenized
            .get_splits(OffsetReferential::Normalized, OffsetType::Byte)
            .into_iter()
            .map(|(s, _, _)| s.to_string())
            .collect();
            
        assert_eq!(
            tokens,
            vec!["\u{E201}\u{E000}\u{E003}\u{E003}", "abc", "def"]
        );

        // Test variation: ['ab', 'ca', 'b', 'c', 'abcabc']
        let mut pretokenized2 = PreTokenizedString::from("abcabcabcabc");
        pretokenized2.split(|_, ns| {
            Ok(vec![
                ns.slice(Range::Normalized(0..2)).unwrap(),
                ns.slice(Range::Normalized(2..4)).unwrap(),
                ns.slice(Range::Normalized(4..5)).unwrap(),
                ns.slice(Range::Normalized(5..6)).unwrap(),
                ns.slice(Range::Normalized(6..12)).unwrap(),
            ])
        }).unwrap();

        pretok.pre_tokenize(&mut pretokenized2).unwrap();

        let tokens2: Vec<String> = pretokenized2
            .get_splits(OffsetReferential::Normalized, OffsetType::Byte)
            .into_iter()
            .map(|(s, _, _)| s.to_string())
            .collect();

        assert_eq!(
            tokens2,
            vec!["\u{E201}\u{E000}\u{E003}\u{E004}", "abc"]
        );
    }

    #[test]
    fn test_multi_string_repeats_no_split() {
        let pretok = Functionalizer::new(true, true, true, false);
        let mut pretokenized = PreTokenizedString::from("abcabcabcdef");
        pretokenized.split(|_, ns| {
            Ok(vec![
                ns.slice(Range::Normalized(0..3)).unwrap(),
                ns.slice(Range::Normalized(3..6)).unwrap(),
                ns.slice(Range::Normalized(6..7)).unwrap(),
                ns.slice(Range::Normalized(7..9)).unwrap(),
                ns.slice(Range::Normalized(9..12)).unwrap(),
            ])
        }).unwrap();
        
        pretok.pre_tokenize(&mut pretokenized).unwrap();
        
        let tokens: Vec<String> = pretokenized
            .get_splits(OffsetReferential::Normalized, OffsetType::Byte)
            .into_iter()
            .map(|(s, _, _)| s.to_string())
            .collect();
            
        assert_eq!(
            tokens,
            vec!["\u{E201}\u{E000}\u{E003}\u{E003}abc", "def"]
        );
    }

    #[test]
    fn test_multi_string_repeats_long() {
        let pretok = Functionalizer::new(true, true, true, false);
        let mut input = "abc".repeat(10);
        input.push_str("def");
        
        let mut pretokenized = PreTokenizedString::from(input.as_str());
        pretokenized.split(|_, ns| {
            let mut splits = Vec::new();
            splits.push(ns.slice(Range::Normalized(0..3)).unwrap());
            splits.push(ns.slice(Range::Normalized(3..6)).unwrap());
            splits.push(ns.slice(Range::Normalized(6..7)).unwrap());
            splits.push(ns.slice(Range::Normalized(7..9)).unwrap());
            for i in 3..10 {
                splits.push(ns.slice(Range::Normalized(i*3 .. (i+1)*3)).unwrap());
            }
            splits.push(ns.slice(Range::Normalized(30..33)).unwrap());
            Ok(splits)
        }).unwrap();
        
        pretok.pre_tokenize(&mut pretokenized).unwrap();
        
        let tokens: Vec<String> = pretokenized
            .get_splits(OffsetReferential::Normalized, OffsetType::Byte)
            .into_iter()
            .map(|(s, _, _)| s.to_string())
            .collect();
            
        assert_eq!(
            tokens,
            vec!["\u{E201}\u{E000}\u{E003}\u{E00A}abc", "def"]
        );

        use crate::decoders::functionalizer::FunctionalizerDecoder;
        use crate::tokenizer::Decoder;
        let decoder = FunctionalizerDecoder::new(true, true, true, false);
        let decoded = decoder.decode(tokens).unwrap();
        assert_eq!(decoded, input);
    }

    #[test]
    fn test_multi_string_repeats_nested() {
        let pretok = Functionalizer::new(true, true, true, false);
        let mut pretokenized = PreTokenizedString::from("abcabcabcabc");
        pretokenized.split(|_, ns| {
            Ok(vec![
                ns.slice(Range::Normalized(0..2)).unwrap(),
                ns.slice(Range::Normalized(2..4)).unwrap(),
                ns.slice(Range::Normalized(4..6)).unwrap(),
                ns.slice(Range::Normalized(6..12)).unwrap(),
            ])
        }).unwrap();

        pretok.pre_tokenize(&mut pretokenized).unwrap();

        let tokens: Vec<String> = pretokenized
            .get_splits(OffsetReferential::Normalized, OffsetType::Byte)
            .into_iter()
            .map(|(s, _, _)| s.to_string())
            .collect();

        assert_eq!(
            tokens,
            vec!["\u{E201}\u{E000}\u{E003}\u{E004}abc"]
        );
        
        use crate::decoders::functionalizer::FunctionalizerDecoder;
        use crate::tokenizer::Decoder;
        let decoder = FunctionalizerDecoder::new(true, true, true, false);
        let decoded = decoder.decode(tokens).unwrap();
        assert_eq!(decoded, "abcabcabcabc");

        // Test variation: ['ab', 'ca', 'b', 'c', 'abcabc']
        let mut pretokenized2 = PreTokenizedString::from("abcabcabcabc");
        pretokenized2.split(|_, ns| {
            Ok(vec![
                ns.slice(Range::Normalized(0..2)).unwrap(),
                ns.slice(Range::Normalized(2..4)).unwrap(),
                ns.slice(Range::Normalized(4..5)).unwrap(),
                ns.slice(Range::Normalized(5..6)).unwrap(),
                ns.slice(Range::Normalized(6..12)).unwrap(),
            ])
        }).unwrap();

        pretok.pre_tokenize(&mut pretokenized2).unwrap();

        let tokens2: Vec<String> = pretokenized2
            .get_splits(OffsetReferential::Normalized, OffsetType::Byte)
            .into_iter()
            .map(|(s, _, _)| s.to_string())
            .collect();

        assert_eq!(
            tokens2,
            vec!["\u{E201}\u{E000}\u{E003}\u{E004}abc"]
        );
        
        let decoded2 = decoder.decode(tokens2).unwrap();
        assert_eq!(decoded2, "abcabcabcabc");
    }

    #[test]
    fn test_cross_split_single_char_repeat() {
        let pretok = Functionalizer::new(false, true, false, false);
        let mut pretokenized = PreTokenizedString::from("####hi");
        pretokenized
            .split(|_, ns| {
                let part1 = ns.slice(Range::Normalized(0..3)).unwrap();
                let part2 = ns.slice(Range::Normalized(3..6)).unwrap();
                Ok(vec![part1, part2])
            })
            .unwrap();

        pretok.pre_tokenize(&mut pretokenized).unwrap();

        let tokens: Vec<String> = pretokenized
            .get_splits(OffsetReferential::Normalized, OffsetType::Byte)
            .into_iter()
            .map(|(s, _, _)| s.to_string())
            .collect();

        assert_eq!(
            tokens,
            vec!["\u{E200}\u{E000}\u{E004}#", "hi"]
        );
    }

    #[test]
    fn test_window_size_parameterized() {
        let pretok = Functionalizer::new(true, true, true, false);
        assert_eq!(
            normalized_splits("abcabc", &pretok),
            vec!["\u{E201}\u{E000}\u{E003}\u{E002}abc"]
        );
        
        let mut pretok_small = Functionalizer::new(true, true, true, false);
        pretok_small.window_size = 5;
        assert_eq!(
            normalized_splits("abcabc", &pretok_small),
            vec!["abcabc"]
        );
    }

    #[test]
    fn test_split_repeats_and_multichar_overlap() {
        let pretok = Functionalizer::new(true, true, true, false);
        let mut pretokenized = PreTokenizedString::from("        if if_not_found_coords");
        pretokenized.split(|_, ns| {
            Ok(vec![
                ns.slice(Range::Normalized(0..1)).unwrap(),
                ns.slice(Range::Normalized(1..2)).unwrap(),
                ns.slice(Range::Normalized(2..3)).unwrap(),
                ns.slice(Range::Normalized(3..4)).unwrap(),
                ns.slice(Range::Normalized(4..5)).unwrap(),
                ns.slice(Range::Normalized(5..6)).unwrap(),
                ns.slice(Range::Normalized(6..7)).unwrap(),
                ns.slice(Range::Normalized(7..8)).unwrap(),
                ns.slice(Range::Normalized(8..10)).unwrap(),
                ns.slice(Range::Normalized(10..11)).unwrap(),
                ns.slice(Range::Normalized(11..30)).unwrap(),
            ])
        }).unwrap();

        pretok.pre_tokenize(&mut pretokenized).unwrap();

        let tokens: Vec<String> = pretokenized
            .get_splits(OffsetReferential::Normalized, OffsetType::Byte)
            .into_iter()
            .map(|(s, _, _)| s.to_string())
            .collect();

        assert_eq!(
            tokens,
            vec![
                "\u{e200}\u{e000}\u{e008} ", "if", " ", "if_not_found_coords"
            ]
        );

        use crate::decoders::functionalizer::FunctionalizerDecoder;
        use crate::tokenizer::Decoder;
        let decoder = FunctionalizerDecoder::new(true, true, true, false);
        let decoded = decoder.decode(tokens).unwrap();
        assert_eq!(decoded, "        if if_not_found_coords");
    }

    #[test]
    fn test_split_repeats_and_multichar_overlap_split_ops() {
        let pretok = Functionalizer::new(true, true, true, true);
        let mut pretokenized = PreTokenizedString::from("        if if_not_found_coords");
        pretokenized.split(|_, ns| {
            Ok(vec![
                ns.slice(Range::Normalized(0..1)).unwrap(),
                ns.slice(Range::Normalized(1..2)).unwrap(),
                ns.slice(Range::Normalized(2..3)).unwrap(),
                ns.slice(Range::Normalized(3..4)).unwrap(),
                ns.slice(Range::Normalized(4..5)).unwrap(),
                ns.slice(Range::Normalized(5..6)).unwrap(),
                ns.slice(Range::Normalized(6..7)).unwrap(),
                ns.slice(Range::Normalized(7..8)).unwrap(),
                ns.slice(Range::Normalized(8..10)).unwrap(),
                ns.slice(Range::Normalized(10..11)).unwrap(),
                ns.slice(Range::Normalized(11..30)).unwrap(),
            ])
        }).unwrap();

        pretok.pre_tokenize(&mut pretokenized).unwrap();

        let tokens: Vec<String> = pretokenized
            .get_splits(OffsetReferential::Normalized, OffsetType::Byte)
            .into_iter()
            .map(|(s, _, _)| s.to_string())
            .collect();

        assert_eq!(
            tokens,
            vec![
                "\u{e200}\u{e000}\u{e008}", " ", "if", " ", "if_not_found_coords"
            ]
        );

        use crate::decoders::functionalizer::FunctionalizerDecoder;
        use crate::tokenizer::Decoder;
        let decoder = FunctionalizerDecoder::new(true, true, true, true);
        let decoded = decoder.decode(tokens).unwrap();
        assert_eq!(decoded, "        if if_not_found_coords");
    }

    #[test]
    fn test_newline_gap_spaces() {
        let pretok = Functionalizer::new(true, true, true, false);
        let mut pretokenized = PreTokenizedString::from("a )\n   b");
        pretokenized.split(|_, ns| {
            Ok(vec![
                ns.slice(Range::Normalized(0..1)).unwrap(),
                ns.slice(Range::Normalized(1..3)).unwrap(),
                ns.slice(Range::Normalized(4..7)).unwrap(),
                ns.slice(Range::Normalized(7..8)).unwrap(),
            ])
        }).unwrap();

        pretok.pre_tokenize(&mut pretokenized).unwrap();

        let tokens: Vec<String> = pretokenized
            .get_splits(OffsetReferential::Normalized, OffsetType::Byte)
            .into_iter()
            .map(|(s, _, _)| s.to_string())
            .collect();

        use crate::decoders::functionalizer::FunctionalizerDecoder;
        use crate::tokenizer::Decoder;
        let decoder = FunctionalizerDecoder::new(true, true, true, false);
        let decoded = decoder.decode(tokens).unwrap();
        assert_eq!(decoded, "a )   b");
    }

    #[test]
    fn test_newline_gap_prevents_merging_repeats() {
        let pretok = Functionalizer::new(true, true, true, false);
        let mut pretokenized = PreTokenizedString::from("a  \n  b");
        pretokenized.split(|_, ns| {
            Ok(vec![
                ns.slice(Range::Normalized(0..3)).unwrap(), // "a  "
                ns.slice(Range::Normalized(4..7)).unwrap(), // "  b"
            ])
        }).unwrap();

        pretok.pre_tokenize(&mut pretokenized).unwrap();

        let tokens: Vec<String> = pretokenized
            .get_splits(OffsetReferential::Normalized, OffsetType::Byte)
            .into_iter()
            .map(|(s, _, _)| s.to_string())
            .collect();

        for t in &tokens {
            assert!(!t.contains('\u{e200}'));
        }

        use crate::decoders::functionalizer::FunctionalizerDecoder;
        use crate::tokenizer::Decoder;
        let decoder = FunctionalizerDecoder::new(true, true, true, false);
        let decoded = decoder.decode(tokens).unwrap();
        assert_eq!(decoded, "a    b");
    }

    #[test]
    fn test_pretokenization_whitespace_discarded() {
        use crate::decoders::functionalizer::FunctionalizerDecoder;
        use crate::tokenizer::{PreTokenizer, Decoder};

        let pretok = Functionalizer::new(true, true, true, false);
        let decoder = FunctionalizerDecoder::new(true, true, true, false);

        // Simulate Whitespace pre-tokenizer splitting "Hello world" into ["Hello", "world"]
        let mut pretokenized = PreTokenizedString::from("Hello world");
        pretokenized.split(|_, ns| {
            Ok(vec![
                ns.slice(Range::Normalized(0..5)).unwrap(), // "Hello"
                ns.slice(Range::Normalized(6..11)).unwrap(), // "world"
            ])
        }).unwrap();

        pretok.pre_tokenize(&mut pretokenized).unwrap();

        let tokens: Vec<String> = pretokenized
            .get_splits(OffsetReferential::Normalized, OffsetType::Byte)
            .into_iter()
            .map(|(s, _, _)| s.to_string())
            .collect();

        // The space was discarded by the split, leaving no space tokens
        assert_eq!(
            tokens,
            vec!["\u{E100}\u{E000}hello", "world"]
        );

        let decoded = decoder.decode(tokens).unwrap();
        assert_eq!(decoded, "Helloworld");
    }

    #[test]
    fn test_functionalizer_with_regex_split_and_metaspace() {
        // This test ensures that when the Functionalizer runs in a pipeline after a regex splitter
        // (like Llama 3) and a Metaspace pre-tokenizer, casing and diacritics are correctly
        // preserved and decoded, even when BPE splits the resulting bases across multiple
        // word, tab, and symbol boundaries.
        let pretok = Functionalizer::new(true, true, true, true);
        let input = "class MyClass {\n\tfn myMethod(Arg1, Arg2) {\n\t\tlet resultVal = doSomething(val);\n\t}\n}";
        
        use crate::pre_tokenizers::metaspace::{Metaspace, PrependScheme};
        use crate::pre_tokenizers::split::Split;
        use crate::tokenizer::{PreTokenizer, Decoder, SplitDelimiterBehavior};
        
        let llama3_pat = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        let split_pretok = Split::new(
            llama3_pat,
            SplitDelimiterBehavior::Isolated,
            false,
        ).unwrap();
        let metaspace_pretok = Metaspace::new('\u{2581}', PrependScheme::Never, true);
        
        let mut pretokenized = PreTokenizedString::from(input);
        split_pretok.pre_tokenize(&mut pretokenized).unwrap();
        metaspace_pretok.pre_tokenize(&mut pretokenized).unwrap();
        
        pretok.pre_tokenize(&mut pretokenized).unwrap();
        
        let tokens: Vec<String> = pretokenized
            .get_splits(OffsetReferential::Normalized, OffsetType::Byte)
            .into_iter()
            .map(|(s, _, _)| s.to_string())
            .collect();
            
        use crate::decoders::functionalizer::FunctionalizerDecoder;
        let decoder = FunctionalizerDecoder::new(true, true, true, true);
        let decoded = decoder.decode(tokens).unwrap();
        let decoded = decoded.replace('\u{2581}', " ");
        assert_eq!(decoded, input);
    }
}

