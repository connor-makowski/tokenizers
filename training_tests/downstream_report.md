# Downstream Tasks Evaluation Report

This report evaluates the inference-time performance (latency, token length efficiency, and generation success metrics) for the models trained under the different tokenization configurations.

## Dataset: TinyStories (Natural Language Generation)

| Tokenizer Type | Avg Tokens Generated | Avg Chars Generated | Tokens / Sec | Chars / Sec (Text Speed) | Coherence (1 - Repetition) (%) |
|---|---|---|---|---|---|
| **baseline** | 50.0 | 58.8 | 840.7 | 987.8 | 100.00% |
| **decomposer** | 50.0 | 61.1 | 859.2 | 1049.9 | 100.00% |
| **llama3** | 50.0 | 201.5 | 831.2 | 3350.1 | 69.23% |
| **llama3_decomposer** | 49.9 | 123.9 | 826.7 | 2050.7 | 81.35% |

## Dataset: CSN-Python (Code Generation)

| Tokenizer Type | Avg Tokens Generated | Avg Chars Generated | Tokens / Sec | Chars / Sec (Text Speed) | Syntax Success Rate (%) |
|---|---|---|---|---|---|
| **baseline** | 64.0 | 64.0 | 828.3 | 828.3 | 0.00% |
| **llama3** | 64.0 | 64.0 | 833.1 | 833.1 | 0.00% |
| **llama3_decomposer** | 62.9 | 82.8 | 831.4 | 1094.6 | 0.00% |

