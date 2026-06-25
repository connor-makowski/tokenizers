# Tokenizer Decomposer vs Baseline vs Llama 3 Comparison Report

This report compares the performance and compute usage of a GPT-2 model (6 layers, 512 embedding dim, 8 attention heads, ~25M-27M parameters) trained over 1 seed(s) with different tokenizers:
1. **Baseline**: Character-based BPE (using Metaspace + Whitespace).
2. **Decomposer (Full)**: BPE with the Decomposer pre-tokenizer and decoder (all parameters enabled).
3. **Decomposer (Repeat-Only)**: BPE with the Decomposer where only repeat=True is enabled (capitalize/serialize/operators disabled).
4. **Llama 3**: BPE with Llama 3's open-source regex pre-tokenizer pattern.
5. **Llama 3 + Decomposer (Full)**: Chained pre-tokenizers (Llama 3 split first, then Decomposer Full).
6. **Llama 3 + Decomposer (Repeat-Only)**: Chained pre-tokenizers (Llama 3 split first, then Decomposer Repeat-Only).

Predefined seed list used: [42]

## Dataset: TinyStories

| Metric | Baseline BPE | Decomposer (Full) | Decomposer (Repeat) | Llama 3 BPE | Llama 3 + Decomposer (Full) | Llama 3 + Decomposer (Repeat) |
|---|---|---|---|---|---|---|
| **Vocabulary Size** | 14,290 | 12,862 | 14,863 | 16,000 | 16,000 | 16,000 |
| **Chars per Token** | 2.356 | 2.209 | 2.359 | 4.805 | 4.195 | 4.790 |
| **Sequence Inflation** | 0.00% | +6.62% | -0.16% | -50.97% | -43.85% | -50.82% |
| **Tokens / Sec** | 56451.8 | 58453.1 | 57672.0 | 62802.0 | 61437.1 | 61972.9 |
| **Chars / Sec (Text Speed)** | 132983.3 | 129142.8 | 136069.4 | 301735.5 | 257753.3 | 296839.7 |
| **Peak GPU Memory (GB)** | 5.297 | 5.055 | 5.226 | 5.297 | 5.841 | 5.504 |
| **Final Val Loss** | 1.5264 | 1.4608 | 1.5431 | 3.8461 | 3.4569 | 3.8539 |
| **Per-Token Perplexity (PPL)** | 4.60 | 4.31 | 4.68 | 46.81 | 31.72 | 47.18 |
| **Per-Char Perplexity (PPL)** | 1.9116 | 1.9371 | 1.9232 | 2.2267 | 2.2795 | 2.2358 |

## Dataset: CSN-Python

| Metric | Baseline BPE | Decomposer (Full) | Decomposer (Repeat) | Llama 3 BPE | Llama 3 + Decomposer (Full) | Llama 3 + Decomposer (Repeat) |
|---|---|---|---|---|---|---|
| **Vocabulary Size** | 16,000 | 16,000 | 16,000 | 16,000 | 16,000 | 16,000 |
| **Chars per Token** | 2.075 | 2.896 | 3.325 | 2.529 | 3.653 | 4.305 |
| **Sequence Inflation** | 0.00% | -28.36% | -37.61% | -17.98% | -43.20% | -51.81% |
| **Tokens / Sec** | 50785.9 | 54401.5 | 54046.8 | 51327.3 | 54679.8 | 57493.7 |
| **Chars / Sec (Text Speed)** | 105361.1 | 157550.4 | 179706.0 | 129824.8 | 199721.3 | 247513.1 |
| **Peak GPU Memory (GB)** | 5.420 | 5.235 | 5.317 | 5.296 | 5.825 | 5.400 |
| **Final Val Loss** | 2.7381 | 3.4460 | 3.9134 | 3.8374 | 4.9064 | 5.6540 |
| **Per-Token Perplexity (PPL)** | 15.46 | 31.37 | 50.07 | 46.40 | 135.15 | 285.42 |
| **Per-Char Perplexity (PPL)** | 3.7427 | 3.2867 | 3.2445 | 4.5592 | 3.8316 | 3.7185 |

## Dataset: CSN-Go

| Metric | Baseline BPE | Decomposer (Full) | Decomposer (Repeat) | Llama 3 BPE | Llama 3 + Decomposer (Full) | Llama 3 + Decomposer (Repeat) |
|---|---|---|---|---|---|---|
| **Vocabulary Size** | 15,763 | 15,312 | 15,743 | 16,000 | 16,000 | 16,000 |
| **Chars per Token** | 2.790 | 2.399 | 2.822 | 3.426 | 2.790 | 3.423 |
| **Sequence Inflation** | 0.00% | +16.28% | -1.15% | -18.58% | -0.02% | -18.50% |
| **Tokens / Sec** | 60007.9 | 60364.9 | 60352.2 | 60544.6 | 59951.0 | 60536.1 |
| **Chars / Sec (Text Speed)** | 167394.5 | 144813.2 | 170313.6 | 207422.7 | 167269.3 | 207189.6 |
| **Peak GPU Memory (GB)** | 5.347 | 5.715 | 5.154 | 5.463 | 5.778 | 5.587 |
| **Final Val Loss** | 3.4180 | 3.1321 | 3.4755 | 4.2800 | 3.9727 | 4.3108 |
| **Per-Token Perplexity (PPL)** | 30.51 | 22.92 | 32.31 | 72.24 | 53.13 | 74.50 |
| **Per-Char Perplexity (PPL)** | 3.4052 | 3.6900 | 3.4267 | 3.4878 | 4.1531 | 3.5237 |

