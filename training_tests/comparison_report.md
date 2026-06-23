# Tokenizer Decomposer vs Baseline vs Llama 3 Comparison Report

This report compares the performance and compute usage of a GPT-2 model (6 layers, 512 embedding dim, 8 attention heads, ~25M-27M parameters) trained with different tokenizers:
1. **Baseline**: Character-based BPE (using Metaspace + Whitespace).
2. **Decomposer**: BPE with the Decomposer pre-tokenizer and decoder.
3. **Llama 3**: BPE with Llama 3's open-source regex pre-tokenizer pattern.
4. **Llama 3 + Decomposer**: Chained pre-tokenizers (Llama 3 split first, then Decomposer).

## Dataset: TinyStories

| Metric | Baseline BPE | Decomposer BPE | Llama 3 BPE | Llama 3 + Decomposer |
|---|---|---|---|---|
| **Vocabulary Size** | 14,290 | 12,433 | 16,000 | 16,000 |
| **Chars per Token** | 2.356 | 2.210 | 4.805 | 4.219 |
| **Sequence Inflation** | 0.00% | +6.60% | -50.97% | -44.16% |
| **Tokens / Sec** | 26676.5 | 27522.7 | 29664.2 | 28809.5 |
| **Chars / Sec (Text Speed)** | 62841.6 | 60821.3 | 142523.4 | 121533.7 |
| **Peak GPU Memory (GB)** | 5.345 | 4.975 | 5.344 | 5.446 |
| **Final Val Loss** | 1.8886 | 1.7890 | 4.5649 | 4.1192 |
| **Per-Token Perplexity (PPL)** | 6.61 | 5.98 | 96.05 | 61.51 |
| **Per-Char Perplexity (PPL)** | 2.2294 | 2.2469 | 2.5860 | 2.6550 |

## Dataset: CSN-Python

| Metric | Baseline BPE | Decomposer BPE | Llama 3 BPE | Llama 3 + Decomposer |
|---|---|---|---|---|
| **Vocabulary Size** | 16,000 | 16,000 | 16,000 | 16,000 |
| **Chars per Token** | 2.075 | 2.896 | 2.529 | 3.663 |
| **Sequence Inflation** | 0.00% | -28.36% | -17.98% | -43.37% |
| **Tokens / Sec** | 20108.2 | 24499.5 | 23861.8 | 25400.1 |
| **Chars / Sec (Text Speed)** | 41716.7 | 70944.3 | 60354.8 | 93044.1 |
| **Peak GPU Memory (GB)** | 5.468 | 5.432 | 5.345 | 5.406 |
| **Final Val Loss** | 3.1362 | 3.9467 | 4.2809 | 5.4621 |
| **Per-Token Perplexity (PPL)** | 23.02 | 51.76 | 72.31 | 235.58 |
| **Per-Char Perplexity (PPL)** | 4.5344 | 3.9076 | 5.4331 | 4.4419 |

