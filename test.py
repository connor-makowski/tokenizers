import os
import re
import unicodedata
from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace, Sequence, Metaspace
from tokenizers.pre_tokenizers import Decomposer as DecomposerPreTok
from tokenizers.decoders import Decomposer as DecomposerDecoder
from tokenizers.decoders import Metaspace as MetaspaceDecoder
from tokenizers.decoders import Sequence as SequenceDecoder
from tokenizers.trainers import BpeTrainer

def train_baseline(corpus_path, vocab_size):
    tokenizer = Tokenizer(BPE())
    tokenizer.pre_tokenizer = Sequence([Metaspace(prepend_scheme="never"), Whitespace()])
    tokenizer.decoder = MetaspaceDecoder(prepend_scheme="never")
    
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["[UNK]", "[PAD]", "[CLS]", "[SEP]", "[MASK]"]
    )
    tokenizer.train([corpus_path], trainer)
    return tokenizer

def train_decomposer(corpus_path, vocab_size):
    tokenizer = Tokenizer(BPE())
    tokenizer.pre_tokenizer = Sequence([
        Metaspace(prepend_scheme="never"),
        Whitespace(),
        DecomposerPreTok(capitalize=True, repeat=True, serialize=True, split_operators=True)
    ])
    tokenizer.decoder = SequenceDecoder([
        DecomposerDecoder(capitalize=True, repeat=True, serialize=True, split_operators=True),
        MetaspaceDecoder(prepend_scheme="never")
    ])
    
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["[UNK]", "[PAD]", "[CLS]", "[SEP]", "[MASK]"]
    )
    tokenizer.train([corpus_path], trainer)
    return tokenizer

def is_pua(char):
    return 0xE000 <= ord(char) <= 0xF0FF

def normalize_token(token):
    # Remove any PUA characters first to handle decomposer-specific opcodes and parameters
    token = "".join([c for c in token if not is_pua(c)])
    token = token.lower()
    # Normalize unicode to separate base characters and diacritics
    nfd_form = unicodedata.normalize('NFD', token)
    # Retain only alphanumeric characters (removes spaces, punctuation, symbols, and marks)
    cleaned = "".join([c for c in nfd_form if c.isalnum()])
    # Collapse repetitions of 3+ down to 1
    cleaned = re.sub(r'(.)\1{2,}', r'\1', cleaned)
    return cleaned

def analyze_vocab(vocab, is_decomposer=False):
    unique_concepts = set()
    total_tokens = 0
    pua_tokens_count = 0
    special_tokens = {"[UNK]", "[PAD]", "[CLS]", "[SEP]", "[MASK]"}
    
    for token, _ in vocab.items():
        total_tokens += 1
        if token in special_tokens:
            continue
            
        if is_decomposer and all(is_pua(c) for c in token):
            pua_tokens_count += 1
            continue
            
        normalized = normalize_token(token)
        if normalized:
            unique_concepts.add(normalized)
            
    return unique_concepts, total_tokens, pua_tokens_count

def prepare_corpus(dataset_name, dataset_config=None, split_train="train", split_val="validation", text_column="text", label="Wikitext"):
    print(f"\nLoading {label} dataset (streaming)...")
    if dataset_config:
        raw_dataset = load_dataset(dataset_name, dataset_config, split=split_train, streaming=True)
    else:
        raw_dataset = load_dataset(dataset_name, split=split_train, streaming=True)

    if split_val is None:
        print("Streaming dataset and separating into train (90%) and validation (10%) splits locally...")
        train_items = []
        validation_items = []
        for i, item in enumerate(raw_dataset):
            if i < 9000:
                train_items.append(item)
            elif i < 10000:
                validation_items.append(item)
            else:
                break
        test_dataset = validation_items
        train_iterable = train_items
    else:
        if dataset_config:
            test_dataset_raw = load_dataset(dataset_name, dataset_config, split=split_val, streaming=True)
        else:
            test_dataset_raw = load_dataset(dataset_name, split=split_val, streaming=True)
        
        test_dataset = []
        for i, item in enumerate(test_dataset_raw):
            if i >= 500:
                break
            test_dataset.append(item)
            
        train_iterable = raw_dataset
        
    corpus_path = f"temp_corpus_{label.lower()}.txt"
    print("Writing temporary corpus file (first 10,000 samples)...")
    with open(corpus_path, "w", encoding="utf-8") as f:
        for i, item in enumerate(train_iterable):
            if split_val is not None and i >= 10000:
                break
            text = item[text_column]
            if text and text.strip():
                f.write(text + "\n")
                
    return corpus_path, test_dataset

def evaluate_on_prepared_corpus(corpus_path, test_dataset, vocab_size, text_column="text", label="Wikitext"):
    print(f"Evaluating {label} with vocab size {vocab_size}...")
    try:
        baseline_tokenizer = train_baseline(corpus_path, vocab_size)
        decomposer_tokenizer = train_decomposer(corpus_path, vocab_size)
        
        # Analyze Vocabularies
        baseline_concepts, baseline_total, _ = analyze_vocab(baseline_tokenizer.get_vocab())
        decomposer_concepts, decomposer_total, decomposer_pua_count = analyze_vocab(decomposer_tokenizer.get_vocab(), is_decomposer=True)

        # # Print the first 5 unique concepts in Base but not Dec
        # base_only_concepts = sorted(list(baseline_concepts - decomposer_concepts))
        # base_concept_to_tokens = {}
        # special_tokens = {"[UNK]", "[PAD]", "[CLS]", "[SEP]", "[MASK]"}
        # for tok in baseline_tokenizer.get_vocab().keys():
        #     if tok in special_tokens:
        #         continue
        #     norm = normalize_token(tok)
        #     if norm:
        #         base_concept_to_tokens.setdefault(norm, []).append(tok)
        
        # print(f"\n--- {label} (vocab={vocab_size}) - 5 concepts in Base but not Dec ---")
        # for concept in base_only_concepts[:5]:
        #     origs = base_concept_to_tokens.get(concept, [])
        #     print(f"  Concept: {concept!r} | Base tokens: {origs}")
        # print("-----------------------------------------------------------\n")

        baseline_efficiency = len(baseline_concepts) / baseline_total if baseline_total > 0 else 0
        decomposer_efficiency = len(decomposer_concepts) / decomposer_total if decomposer_total > 0 else 0

        vocab_size_saving = (1.0 - baseline_efficiency / decomposer_efficiency) * 100 if decomposer_efficiency > 0 else 0

        # Measure sequence length tradeoff on a subset of the validation dataset
        total_baseline_tokens = 0
        total_decomposer_tokens = 0
        total_chars = 0
        eval_count = 0
        for item in test_dataset:
            text = item[text_column]
            if not text or not text.strip():
                continue
            total_baseline_tokens += len(baseline_tokenizer.encode(text).ids)
            total_decomposer_tokens += len(decomposer_tokenizer.encode(text).ids)
            total_chars += len(text)
            eval_count += 1
            if eval_count >= 500:
                break

        sequence_inflation = ((total_decomposer_tokens - total_baseline_tokens) / total_baseline_tokens) * 100 if total_baseline_tokens > 0 else 0
        extra_tokens_per_100_chars = ((total_decomposer_tokens - total_baseline_tokens) / total_chars) * 100 if total_chars > 0 else 0
        
        baseline_toks_per_char = total_baseline_tokens / total_chars if total_chars > 0 else 0
        decomposer_toks_per_char = total_decomposer_tokens / total_chars if total_chars > 0 else 0

        avg_char_per_token_baseline = total_chars / total_baseline_tokens if total_baseline_tokens > 0 else 0
        avg_char_per_token_decomposer = total_chars / total_decomposer_tokens if total_decomposer_tokens > 0 else 0

        # Roundtrip checks
        checked_count = 0
        success_count = 0
        for item in test_dataset:
            text = item[text_column]
            if not text or not text.strip():
                continue
            
            base_encoded = baseline_tokenizer.encode(text)
            base_decoded = baseline_tokenizer.decode(base_encoded.ids)

            dec_encoded = decomposer_tokenizer.encode(text)
            dec_decoded = decomposer_tokenizer.decode(dec_encoded.ids)
            
            if dec_decoded != base_decoded:
                # # Find the first index where they differ
                # mismatch_idx = 0
                # for idx, (c1, c2) in enumerate(zip(base_decoded, dec_decoded)):
                #     if c1 != c2:
                #         mismatch_idx = idx
                #         break
                # else:
                #     mismatch_idx = min(len(base_decoded), len(dec_decoded))
                
                # # Get the 3 characters on either side
                # start_window = max(0, mismatch_idx - 3)
                # end_window_base = min(len(base_decoded), mismatch_idx + 4)
                # end_window_dec = min(len(dec_decoded), mismatch_idx + 4)
                
                # base_context = base_decoded[start_window:end_window_base]
                # dec_context = dec_decoded[start_window:end_window_dec]
                
                # print("\n=======================================================", flush=True)
                # print(f"DECOMPOSER ROUNDTRIP MISMATCH DETECTED!", flush=True)
                # print(f"Dataset/Label: {label}", flush=True)
                # print(f"Vocab Size:    {vocab_size}", flush=True)
                # print(f"First mismatch index: {mismatch_idx}", flush=True)
                # print(f"Base context around mismatch: {base_context!r}", flush=True)
                # print(f"Dec context around mismatch:  {dec_context!r}", flush=True)
                # print(f"Base tokens:   {base_encoded.tokens}", flush=True)
                # print(f"Dec tokens:    {dec_encoded.tokens}", flush=True)
                # print("=======================================================\n", flush=True)
                # import sys; sys.stdout.flush(); sys.stderr.flush()
                raise AssertionError(f"Decomposer roundtrip was lossy or mismatched on {label} (vocab={vocab_size}) test piece!")
            
            success_count += 1
            checked_count += 1
            if checked_count >= 100:
                break
                
        print(f"Successfully verified losslessness on {success_count} {label} validation text sequences.")
        
        return {
            "label": label,
            "target_vocab_size": vocab_size,
            "actual_baseline_size": baseline_total,
            "actual_decomposer_size": decomposer_total,
            "baseline_concepts": len(baseline_concepts),
            "decomposer_concepts": len(decomposer_concepts),
            "vocab_saving": vocab_size_saving,
            "decomposer_pua_count": decomposer_pua_count,
            "concept_density_baseline": baseline_efficiency * 100,
            "concept_density_decomposer": decomposer_efficiency * 100,
            
            "seq_inflation": sequence_inflation,
            "extra_toks_per_100_chars": extra_tokens_per_100_chars,
            "baseline_toks_per_char": baseline_toks_per_char,
            "decomposer_toks_per_char": decomposer_toks_per_char,
            "avg_char_per_token_baseline": avg_char_per_token_baseline,
            "avg_char_per_token_decomposer": avg_char_per_token_decomposer,
        }
    except Exception as e:
        print(f"Error during evaluation of {label} (vocab={vocab_size}): {e}")
        return None

def print_results_table(results):
    # Setup initial minimum widths based on header words and unit labels
    col_widths = [
        7,  # Dataset (min width of "Dataset")
        6,  # Target (min width of "Target" or "Vocab" / "Target" under Target Vocab span)
        4,  # Base (Target Vocab)
        3,  # Dec (Target Vocab)
        4,  # Base (Distinct Vocab)
        3,  # Dec (Distinct Vocab)
        4,  # Diff (Distinct Vocab)
        6,  # Growth (Distinct Vocab)
        4,  # Base (Density)
        3,  # Dec (Density)
        4,  # Diff (Density)
        10, # Base (Token Usage)
        10, # Dec (Token Usage)
        6   # Diff (Token Usage)
    ]
    
    rows = []
    for r in results:
        target_str = f"{r['target_vocab_size'] // 1000}k" if r['target_vocab_size'] >= 1000 else f"{r['target_vocab_size']}"
        distinct_diff = r['decomposer_concepts'] - r['baseline_concepts']
        growth = (distinct_diff / r['baseline_concepts']) * 100 if r['baseline_concepts'] > 0 else 0
        density_increase = r['concept_density_decomposer'] - r['concept_density_baseline']
        row = [
            r["label"],
            target_str,
            str(r["actual_baseline_size"]),
            str(r["actual_decomposer_size"]),
            str(r["baseline_concepts"]),
            str(r["decomposer_concepts"]),
            f"{distinct_diff:+d}",
            f"{growth:+.2f}",
            f"{r['concept_density_baseline']:.2f}",
            f"{r['concept_density_decomposer']:.2f}",
            f"{density_increase:+.2f}",
            f"{r['baseline_toks_per_char']:.4f}",
            f"{r['decomposer_toks_per_char']:.4f}",
            f"{r['seq_inflation']:+.2f}"
        ]
        rows.append(row)
        for i, val in enumerate(row):
            col_widths[i] = max(col_widths[i], len(val))
            
    # Enforce minimum spanned header widths
    v_width = col_widths[1] + col_widths[2] + col_widths[3] + 6
    if v_width < 14:
        diff = 14 - v_width
        col_widths[1] += diff // 3
        col_widths[2] += diff // 3
        col_widths[3] += diff - 2 * (diff // 3)
        v_width = col_widths[1] + col_widths[2] + col_widths[3] + 6

    c_width = col_widths[4] + col_widths[5] + col_widths[6] + col_widths[7] + 9
    if c_width < 16:
        diff = 16 - c_width
        col_widths[4] += diff // 4
        col_widths[5] += diff // 4
        col_widths[6] += diff // 4
        col_widths[7] += diff - 3 * (diff // 4)
        c_width = col_widths[4] + col_widths[5] + col_widths[6] + col_widths[7] + 9

    d_width = col_widths[8] + col_widths[9] + col_widths[10] + 6
    if d_width < 11:
        diff = 11 - d_width
        col_widths[8] += diff // 3
        col_widths[9] += diff // 3
        col_widths[10] += diff - 2 * (diff // 3)
        d_width = col_widths[8] + col_widths[9] + col_widths[10] + 6

    s_width = col_widths[11] + col_widths[12] + col_widths[13] + 6
    if s_width < 13:
        diff = 13 - s_width
        col_widths[11] += diff // 3
        col_widths[12] += diff // 3
        col_widths[13] += diff - 2 * (diff // 3)
        s_width = col_widths[11] + col_widths[12] + col_widths[13] + 6

    sep_full = "+" + "+".join(["-" * (w + 2) for w in col_widths]) + "+"
    
    row1 = f"| {' ':<{col_widths[0]}} | {'Target Vocab':^{v_width}} | {'Distinct Vocab':^{c_width}} | {'Density':^{d_width}} | {'Token Usage':^{s_width}} |"
    
    sep_v = "-" * (col_widths[1] + 2) + "+" + "-" * (col_widths[2] + 2) + "+" + "-" * (col_widths[3] + 2)
    sep_c = "-" * (col_widths[4] + 2) + "+" + "-" * (col_widths[5] + 2) + "+" + "-" * (col_widths[6] + 2) + "+" + "-" * (col_widths[7] + 2)
    sep_d = "-" * (col_widths[8] + 2) + "+" + "-" * (col_widths[9] + 2) + "+" + "-" * (col_widths[10] + 2)
    sep_s = "-" * (col_widths[11] + 2) + "+" + "-" * (col_widths[12] + 2) + "+" + "-" * (col_widths[13] + 2)
    row2 = f"| {'Dataset':<{col_widths[0]}} |{sep_v}|{sep_c}|{sep_d}|{sep_s}|"
    
    row3 = (
        f"| {' ':<{col_widths[0]}} "
        f"| {'Target':^{col_widths[1]}} "
        f"| {'Base':^{col_widths[2]}} "
        f"| {'Dec':^{col_widths[3]}} "
        f"| {'Base':^{col_widths[4]}} "
        f"| {'Dec':^{col_widths[5]}} "
        f"| {'Diff':^{col_widths[6]}} "
        f"| {'Growth':^{col_widths[7]}} "
        f"| {'Base':^{col_widths[8]}} "
        f"| {'Dec':^{col_widths[9]}} "
        f"| {'Diff':^{col_widths[10]}} "
        f"| {'Base':^{col_widths[11]}} "
        f"| {'Dec':^{col_widths[12]}} "
        f"| {'Diff':^{col_widths[13]}} |"
    )
    
    row4 = (
        f"| {' ':<{col_widths[0]}} "
        f"| {' ':<{col_widths[1]}} "
        f"| {' ':<{col_widths[2]}} "
        f"| {' ':<{col_widths[3]}} "
        f"| {' ':<{col_widths[4]}} "
        f"| {' ':<{col_widths[5]}} "
        f"| {' ':<{col_widths[6]}} "
        f"| {'(%)':^{col_widths[7]}} "
        f"| {'(%)':^{col_widths[8]}} "
        f"| {'(%)':^{col_widths[9]}} "
        f"| {'(%)':^{col_widths[10]}} "
        f"| {'(tok/char)':^{col_widths[11]}} "
        f"| {'(tok/char)':^{col_widths[12]}} "
        f"| {'(%)':^{col_widths[13]}} |"
    )
    
    print("\n" + "=" * len(sep_full))
    print(" DECOMPOSER (Dec) VS BASELINE (Base) COMPARISON SUMMARY")
    print("=" * len(sep_full))
    print(sep_full)
    print(row1)
    print(row2)
    print(row3)
    print(row4)
    print(sep_full)
    
    for row in rows:
        row_str = (
            f"| {row[0]:<{col_widths[0]}} "
            f"| {row[1]:>{col_widths[1]}} "
            f"| {row[2]:>{col_widths[2]}} "
            f"| {row[3]:>{col_widths[3]}} "
            f"| {row[4]:>{col_widths[4]}} "
            f"| {row[5]:>{col_widths[5]}} "
            f"| {row[6]:>{col_widths[6]}} "
            f"| {row[7]:>{col_widths[7]}} "
            f"| {row[8]:>{col_widths[8]}} "
            f"| {row[9]:>{col_widths[9]}} "
            f"| {row[10]:>{col_widths[10]}} "
            f"| {row[11]:>{col_widths[11]}} "
            f"| {row[12]:>{col_widths[12]}} "
            f"| {row[13]:>{col_widths[13]}} |"
        )
        print(row_str)
        
    print(sep_full)

def main():
    datasets_to_run = [
        {
            "dataset_name": "Salesforce/wikitext",
            "dataset_config": "wikitext-2-raw-v1",
            "split_train": "train",
            "split_val": "validation",
            "text_column": "text",
            "label": "Wikitext"
        },
        {
            "dataset_name": "flytech/python-codes-25k",
            "dataset_config": None,
            "split_train": "train",
            "split_val": None,
            "text_column": "text",
            "label": "Python-Codes"
        },
        {
            "dataset_name": "roneneldan/TinyStories",
            "dataset_config": None,
            "split_train": "train",
            "split_val": "validation",
            "text_column": "text",
            "label": "TinyStories"
        },
        {
            "dataset_name": "code-search-net/code_search_net",
            "dataset_config": "python",
            "split_train": "train",
            "split_val": "validation",
            "text_column": "func_code_string",
            "label": "CSN-Python"
        },
        {
            "dataset_name": "code-search-net/code_search_net",
            "dataset_config": "java",
            "split_train": "train",
            "split_val": "validation",
            "text_column": "func_code_string",
            "label": "CSN-Java"
        },
        {
            "dataset_name": "code-search-net/code_search_net",
            "dataset_config": "go",
            "split_train": "train",
            "split_val": "validation",
            "text_column": "func_code_string",
            "label": "CSN-Go"
        },
    ]

    vocab_sizes = [4000, 32000, 128000]
    results = []

    for ds in datasets_to_run:
        try:
            corpus_path, test_dataset = prepare_corpus(
                dataset_name=ds["dataset_name"],
                dataset_config=ds["dataset_config"],
                split_train=ds["split_train"],
                split_val=ds["split_val"],
                text_column=ds["text_column"],
                label=ds["label"]
            )
            
            try:
                for vocab_size in vocab_sizes:
                    metrics = evaluate_on_prepared_corpus(
                        corpus_path=corpus_path,
                        test_dataset=test_dataset,
                        vocab_size=vocab_size,
                        text_column=ds["text_column"],
                        label=ds["label"]
                    )
                    if metrics:
                        results.append(metrics)
            finally:
                if os.path.exists(corpus_path):
                    os.remove(corpus_path)
        except Exception as e:
            print(f"Failed to prepare dataset {ds['label']}: {e}")

    if results:
        print_results_table(results)
        import json
        with open("test_outputs.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=4)

if __name__ == "__main__":
    main()
