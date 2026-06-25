# Downstream Tasks Evaluation Report

This report evaluates the inference-time performance (latency, token length efficiency, and generation success metrics) for the models trained under the different tokenization configurations across 1 seed(s).

Predefined seed list used: [42]

## Dataset: TinyStories (Natural Language Generation)

| Tokenizer Type | Avg Tokens Generated | Avg Chars Generated | Tokens / Sec | Chars / Sec (Text Speed) | Coherence (1 - Repetition) (%) |
|---|---|---|---|---|---|
| **baseline** | 50.0 | 60.9 | 307.6 | 374.8 | 100.00% |
| **decomposer** | 50.0 | 70.7 | 319.5 | 452.0 | 100.00% |
| **decomposer_repeat** | 50.0 | 59.8 | 318.8 | 381.0 | 100.00% |
| **llama3** | 49.9 | 208.0 | 317.1 | 1321.9 | 72.92% |
| **llama3_decomposer** | 50.0 | 147.6 | 316.9 | 935.6 | 75.28% |
| **llama3_decomposer_repeat** | 50.0 | 210.0 | 304.1 | 1277.0 | 70.88% |

## Dataset: CSN-Python (Code Generation)

| Tokenizer Type | Avg Tokens Generated | Avg Chars Generated | Tokens / Sec | Chars / Sec (Text Speed) | Syntax Success Rate (%) |
|---|---|---|---|---|---|
| **baseline** | 64.0 | 76.2 | 310.5 | 369.7 | 0.00% |
| **decomposer** | 64.0 | 71.3 | 316.1 | 352.2 | 54.00% |
| **decomposer_repeat** | 64.0 | 64.7 | 316.0 | 319.7 | 0.00% |
| **llama3** | 64.0 | 65.0 | 315.2 | 320.3 | 1.00% |
| **llama3_decomposer** | 63.5 | 163.5 | 317.8 | 819.1 | 1.00% |
| **llama3_decomposer_repeat** | 63.2 | 157.2 | 321.1 | 797.9 | 5.00% |

## Dataset: CSN-Go (Code Generation)

| Tokenizer Type | Avg Tokens Generated | Avg Chars Generated | Tokens / Sec | Chars / Sec (Text Speed) | Syntax Success Rate (%) |
|---|---|---|---|---|---|
| **baseline** | 54.9 | 70.6 | 316.8 | 407.0 | 48.00% |
| **decomposer** | 58.9 | 78.5 | 312.8 | 417.4 | 60.00% |
| **decomposer_repeat** | 62.1 | 72.6 | 312.0 | 364.3 | 72.00% |
| **llama3** | 61.7 | 94.3 | 317.1 | 484.3 | 55.00% |
| **llama3_decomposer** | 48.7 | 81.5 | 316.7 | 530.1 | 12.00% |
| **llama3_decomposer_repeat** | 55.9 | 131.0 | 316.7 | 741.9 | 1.00% |

