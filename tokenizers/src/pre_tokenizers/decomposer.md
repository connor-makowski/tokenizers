# Decomposer Pre-tokenizer & Decoder

## 1. The Paradigm Shift: Relative Encoding (Opcode & Operand)

Traditional tokenizers treat language representation as an **absolute memorization** task. Every variation of case, accent, diacritic, or repetition is treated as a distinct, independent entry in the vocabulary:
* `hello`, `Hello`, `HeLlo`, `HELLO`, and `Héllo` are treated as separate, unrelated strings.
* Indentation levels (e.g., `    def` vs `        def`) are memorized as distinct, monolithic tokens.

This approach creates a fundamental tension:
1. **Vocabulary Explosion**: Redundant surface forms fragment the embedding space and gradient updates across multiple slots (e.g., updates to `Hello` do not automatically benefit `hello`).
2. **Lossy Normalization**: Aggressive normalizers (e.g., lowercasing, stripping diacritics) compress the vocabulary but permanently discard the original form, preventing downstream LLMs from generating or reproducing exact input forms.

The **Decomposer** introduces a third path: **Lossless Functional Decomposition**. Instead of memorizing surface forms or discarding variations, it factors out variation into **relative functions** (operators) and a single **canonical base**.

```mermaid
graph TD
    Input["Input: 'Héllo'"] --> Decomposer["Decomposer Pre-tokenizer"]
    Decomposer --> Op1["SERIALIZE(1, Acute)"]
    Decomposer --> Op2["CAPITALIZE(0)"]
    Decomposer --> Base["'hello' (Canonical Base)"]
    
    subgraph Token Stream
        Op1
        Op2
        Base
    end
```

### The ISA Analogy
This design philosophy is directly analogous to **Instruction Set Architecture (ISA)** design in microprocessors. If a CPU had to support a unique instruction for every calculation (e.g., `ADD_1_TO_A`, `ADD_2_TO_A`), the hardware instruction set would be impossibly large. Instead, CPU designers separate the operation (**Opcode**) from the data (**Operand**): `ADD A, #1`.

The Decomposer applies the same principle:
* **Base Token = Operand** (The raw semantic concept, e.g., `hello` or `" "`).
* **PUA Prefix = Opcode** (The transformation, e.g., `CAPITALIZE(0)` or `REPEAT(0, 8)`).

---

## 2. Vocabulary Collapse & Compositionality

By representing variations as orthogonal operations, the Decomposer collapses the vocabulary without any information loss.

### Casing and Accents

| Input String | Functional Operators (PUA Prefix) | Canonical Base Token |
| :--- | :--- | :--- |
| `hello` | *(None)* | `hello` |
| `Hello` | `CAPITALIZE(0)` | `hello` |
| `HeLlo` | `CAPITALIZE(0)` `CAPITALIZE(2)` | `hello` |
| `Héllo` | `SERIALIZE(1, Acute)` `CAPITALIZE(0)` | `hello` |
| `HÉLLO` | `SERIALIZE(1, Acute)` `CAPITALIZE(0)` `CAPITALIZE(1)` `CAPITALIZE(2)` `CAPITALIZE(3)` `CAPITALIZE(4)` | `hello` |
| `      Hello` | `REPEAT(pos=0, count=6)` `CAPITALIZE(1)` | ` hello` |

### Character Repetition (REPEAT)
Repeating sequences of identical characters (e.g., lines, visual dividers, headers, comment blocks) collapse to a single base character and a generic `REPEAT` operator:

| Input String | Functional Operators | Canonical Base Token |
| :--- | :--- | :--- |
| `###` | `REPEAT(pos=0, count=3)` | `#` |
| `######` | `REPEAT(pos=0, count=6)` | `#` |
| `---------------` | `REPEAT(pos=0, count=15)` | `-` |

### Why This Improves Model Performance
1. **Targeted Semantic Learning**: Every casing or diacritic variation of a word routes its semantic update back to the same base token embedding.
2. **Compositional Generalization**: Casing, diacritics, and repetition are learned as *reusable operators* with consistent meaning across the entire vocabulary.
3. **Out-of-Vocabulary (OOV) Robustness**: Novel casing patterns or rare accented variants decompose into familiar components rather than falling back to `<unk>`.

### Future Extensions for Advanced Vocabulary Collapse
* **Multi-Character Run Collapsing**: Targeting repeating multi-character patterns (e.g., `abcabcabc` collapsed to `abc` with a `REPEAT_SEQUENCE(count=3)` operator).
* **Regex-Based Value Folding**: Folding predictable entities (dates, IP addresses, hashes) into a generic template base (e.g., `[DATE_TEMPLATE]`) with variable digit arguments.
* **Morphological Lemma Folding & Other Decomposition**: Decomposing words into a lemma base (e.g., `hablar`) and grammatical modifiers (e.g., `PAST_TENSE`, `PLURAL`) for multilingual vocabulary compression. This can be extended using other machine learning models or heuristic mapping algorithms to dynamically break down input words across tenses, subjects, moods, and aspects. 

---

## 3. Technical Specifications & Constraints

The Decomposer implements this decomposition in-place by prepending special Unicode Private Use Area (PUA) codepoints (range `U+E000` to `U+EFFF`) to the base token. 

### PUA Instruction Layout

Instead of packing multiple nibbles into a single codepoint, instructions are encoded as a multi-character sequence consisting of an **operator** followed by **numeric parameters**:
- **Numeric Parameters (`U+E000` to `U+E0FF`)**: Encodes values from 0 to 255 (value = codepoint - `0xE000`).
- **Operators (`U+E100` to `U+EFFF`)**: Action opcodes that consume a fixed number of subsequent numeric parameters.

```text
Prefix Stream: [operator] [parameter_1] [parameter_2] ... -> [base_token]
```

### Function Operators

Opcodes in the `U+E100` to `U+E10F` space (leaving the last two reserved) consume exactly **one** numeric parameter (the character position `pos`):

| Opcode | Action Name | Parameter 1 | Description |
| :--- | :--- | :--- | :--- |
| `\u{E100}` | `CAPITALIZE` | `pos` (0–255) | Uppercases the character at the specified position. |
| `\u{E101}` | `TILDE` | `pos` (0–255) | Applies combining tilde (`\u{0303}`) to the character at `pos`. |
| `\u{E102}` | `ACUTE` | `pos` (0–255) | Applies combining acute (`\u{0301}`) to the character at `pos`. |
| `\u{E103}` | `GRAVE` | `pos` (0–255) | Applies combining grave (`\u{0300}`) to the character at `pos`. |
| `\u{E104}` | `CIRCUMFLEX` | `pos` (0–255) | Applies combining circumflex (`\u{0302}`) to the character at `pos`. |
| `\u{E105}` | `DIAERESIS` | `pos` (0–255) | Applies combining diaeresis (`\u{0308}`) to the character at `pos`. |
| `\u{E106}` | `MACRON` | `pos` (0–255) | Applies combining macron (`\u{0304}`) to the character at `pos`. |
| `\u{E107}` | `DOT_ABOVE` | `pos` (0–255) | Applies combining dot above (`\u{0307}`) to the character at `pos`. |
| `\u{E108}` | `RING_ABOVE` | `pos` (0–255) | Applies combining ring above (`\u{030A}`) to the character at `pos`. |
| `\u{E109}` | `DOUBLE_ACUTE` | `pos` (0–255) | Applies combining double acute (`\u{030B}`) to the character at `pos`. |
| `\u{E10A}` | `CARON` | `pos` (0–255) | Applies combining caron (`\u{030C}`) to the character at `pos`. |
| `\u{E10B}` | `COMMA_BELOW` | `pos` (0–255) | Applies combining comma below (`\u{0326}`) to the character at `pos`. |
| `\u{E10C}` | `CEDILLA` | `pos` (0–255) | Applies combining cedilla (`\u{0327}`) to the character at `pos`. |
| `\u{E10D}` | `OGONEK` | `pos` (0–255) | Applies combining ogonek (`\u{0328}`) to the character at `pos`. |

Opcodes starting at `U+E200` handle repetition and consume multiple numeric parameters:

| Opcode | Action Name | Parameter 1 | Parameter 2 | Parameter 3 | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `\u{E200}` | `REPEAT` | `pos` (0–255) | `count` (3–255) | *(None)* | Expands the character at `pos` to `count` total copies. |
| `\u{E201}` | `MULTIREPEAT` | `start` (0–255) | `end` (0–255) | `count` (2–255) | Expands the character subsequence from `start` to `end` to `count` total copies. |

### Design Constraints & Trade-offs
1. **Length Limit (`pos <= 255`)**: Transformations are supported on the first 256 characters of a token (indices 0 to 255). If a character requiring capitalization or a diacritic is located at index 256 or later, it will be omitted during encoding.
   * *Rationale*: Subword tokens generated by tokenizers like BPE are virtually never longer than 256 characters. This covers 100% of practical subword use cases.
2. **Repeat Limit (`3 <= count <= 255`)**: The `REPEAT` operator is only triggered for sequences of 3 to 255 identical characters. Runs of 2 identical characters are left as-is, and runs of 256 or more are not collapsed.
   * *Rationale*: Runs of 2 characters do not benefit from compression (since `[REPEAT][pos][count][char]` would be 4 tokens/codepoints). Runs of 256+ are extremely rare in natural text.

---

## 4. Execution Sequence & Reversibility

To guarantee deterministic encoding and decoding, instructions must be processed in a strict sequence.

### Encoding Sequence (Pre-tokenizer)
1. **NFD Normalization**: The input piece is decomposed into Canonical Decomposition (NFD) to separate base characters from combining diacritics.
2. **Analyze & Extract**:
   * **Serialization**: Identify combining marks and generate corresponding serialization operators.
   * **`CAPITALIZE`**: Identify uppercase character positions in the base string.
3. **Strip & Normalize**: Strip the combining diacritical marks from the string and convert uppercase characters to lowercase.
4. **Prepend PUA Prefix**: Build the PUA modifier prefix list (ordering: serialization instructions first, followed by `CAPITALIZE` instructions) and prepend it to the normalized base.

### Decoding Sequence (Decoder)
During decoding, modifiers are applied to the base token in reverse order to reconstruct the original text:

$$\text{Base Token} \xrightarrow{\text{CAPITALIZE}} \text{Cased Base} \xrightarrow{\text{SERIALIZATION}} \text{Accented Base} \xrightarrow{\text{REPEAT / MULTIREPEAT}} \text{Expanded Text}$$

1. **Step 1: CAPITALIZE**: Uppercase characters at the indices specified by the `CAPITALIZE` instructions.
2. **Step 2: SERIALIZATION**: Insert combining diacritical marks next to characters at the indices specified by the serialization instructions, then run NFC normalization to compose them back into single codepoints (e.g., `e` + `\u{0301}` $\rightarrow$ `é`).
3. **Step 3: REPEAT / MULTIREPEAT**: Replicate the character/subsequence at the specified range/position up to the requested count.
   * *Important*: `REPEAT` and `MULTIREPEAT` must be executed last. This ensures that the position indices in the other instructions refer to the compact, pre-expanded index space.

---

## 5. Pre-Splitting & Whitespace Handling Requirements

To ensure the Decomposer functions correctly and does not lose information due to length limitations, the tokenization pipeline must follow strict integration requirements:

### 1. Mandatory Pre-Splitting (Length Constraint Caveat)
Because the PUA instruction layout restricts operations to the first 256 characters (`pos <= 255`), **the Decomposer should never be run on raw, unsplit text**.
* **The Problem**: If a full paragraph or very long sentence is passed without prior splitting, any capitalizations, diacritics, or character repeats occurring at character index 256 or later will be silently ignored during encoding (and thus lost during decoding).
* **The Solution**: The pipeline must first apply pre-tokenizers that split text by word boundaries, spaces, and punctuation. This ensures that individual text pieces are short (almost always well under 256 characters), allowing the Decomposer to safely cover all character offsets.

### 2. Standalone Whitespace Collapsing
For programming languages like Python, code structure is determined by indentation depth. Standard tokenizers struggle with whitespace, causing vocabulary fragmentation or sequence inflation:

```text
Standard Tokenization:
"    def"    -> Unique vocabulary entry (4-space indent).
"        def"  -> Different vocabulary entry (8-space indent).
"            def" -> Yet another unique entry (12-space indent).
```

To support indentation collapsing via `REPEAT`, the pipeline must use a whitespace-preserving pre-tokenizer:
1. **Whitespace Splitting**: The text is split into chunks such that runs of spaces (both short and long) are isolated as standalone, single pieces rather than being prepended to following word/keyword pieces.
   * *Example*: The input string `"hi    there"` (with a 4-space gap) should ideally be pre-split into three independent pieces: `["hi", "    ", "there"]` before being passed to the Decomposer. The Decomposer then processes each piece cleanly, collapsing the spaces into `[REPEAT(pos=0, count=4)] " "` (encoded as `"\u{E100}\u{E000}\u{E004} "`), and leaving `"hi"` and `"there"` starting at character offset `0`.
2. **Decomposer Pre-tokenizer**: The Decomposer identifies the space piece, collapses it, and prepends the `REPEAT` PUA instruction prefix.

```text
Decomposer Representation:
"    "        ->  [REPEAT(pos=0, count=4)] + " "      (encoded: "\u{E100}\u{E000}\u{E004} ")
"        "    ->  [REPEAT(pos=0, count=8)] + " "      (encoded: "\u{E100}\u{E000}\u{E008} ")
"            " ->  [REPEAT(pos=0, count=12)] + " "     (encoded: "\u{E100}\u{E000}\u{E00C} ")
```

* **The Caveat (Internal Repeat Splitting vs. Short runs)**: 
  * Because the Decomposer automatically identifies and splits out repeating character runs (like a 12-space indent) into standalone pieces *before* capitalization or serialization modifiers are processed, a long repeat prefix (3+ spaces) will not shift the offset indices of the following word. For example, `"            return"` is split internally into `"            "` (repeat) and `"return"` (non-repeat), meaning the keyword `"return"` is processed relative to index 0.
  * However, **short runs of spaces (1 or 2 spaces)** are not classified as repeats, so they are not split. If a short space run is prepended to a word (e.g., `"  Return"`), it remains a single piece. The space run shifts the starting character of the word to index 2.

### 3. Operator Splitting (split_operators)
By default, the Decomposer splits prepended PUA operator prefixes into their own separate splits/tokens:
* **`split_operators = true` (Default)**: A piece like `"Hello"` is decomposed and split into `["\u{E101}", "\u{E000}", "hello"]`. A repeat piece like `"######"` is decomposed and split into `["\u{E100}", "\u{E000}", "\u{E006}", "#"]`. This keeps the PUA operators and parameters separate from the canonical base words, reducing vocabulary space.
* **`split_operators = false`**: Operators and parameters are kept inline prepended to their canonical base. For example, `"Hello"` becomes `"\u{E101}\u{E000}hello"`, and `"######"` becomes `"\u{E100}\u{E000}\u{E006}#"`.

---

## 6. Encoding Architecture & Scaling Strategy

The Decomposer uses a multi-character sequential state machine to encode instructions. Instead of forcing a single codepoint to contain both the operation and all its parameters (which would restrict character positions and repeat counts to small ranges), it splits the instruction into a prefix stream consisting of an operator opcode followed by numeric parameter codepoints.

### Multi-Character State Machine (Current Implementation)

```text
Prefix Stream: [operator_opcode] [parameter_1] [parameter_2] ... -> [base_token]
```

1. **Operator Codepoints (`U+E100` to `U+EFFF`)**: Dedicated PUA characters specifying the transformation type (e.g., `REPEAT`, `CAPITALIZE`, `SERIALIZE`). Because opcodes do not embed their arguments, the entire 16-bit plane is available to support thousands of distinct operations (e.g., custom casing, morphological rules, or transliterations).
2. **Numeric Parameter Codepoints (`U+E000` to `U+E0FF`)**: Code points encoding integer values from 0 to 255 (calculated as `codepoint - 0xE000`). Since they are decoupled from the operator, this layout easily supports:
   * **Larger token lengths**: Position offsets up to index 255.
   * **Larger repetition counts**: Repeat counts up to 255.
