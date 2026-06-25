import importlib.metadata
orig_version = importlib.metadata.version
def mock_version(package_name):
    if package_name == "tokenizers":
        return "0.22.2"
    return orig_version(package_name)
importlib.metadata.version = mock_version

import os
import sys
import time
import json
import ast
import torch
from datasets import load_dataset
from tokenizers import Tokenizer
from transformers import GPT2LMHeadModel

def load_validation_prompts(dataset_name, dataset_config, split, text_column, num_samples, is_code=False):
    print(f"Loading {num_samples} validation prompts from {dataset_name}...")
    ds = load_dataset(dataset_name, dataset_config, split=split, streaming=True)
    prompts = []
    targets = []
    
    for item in ds:
        text = item[text_column]
        if not text or not text.strip():
            continue
            
        if is_code:
            # Code prompt: Extract the function signature (usually the first line)
            lines = text.split("\n")
            prompt = lines[0]
            target = "\n".join(lines[1:])
            # Make sure it looks like a valid python definition or go definition
            is_python = prompt.strip().startswith("def ") and prompt.strip().endswith(":")
            is_go = prompt.strip().startswith("func ")
            if is_python or is_go:
                prompts.append(prompt)
                targets.append(target)
        else:
            # Natural language prompt: Take first 50 characters, split at last space to be clean
            if len(text) > 60:
                prompt_raw = text[:50]
                last_space = prompt_raw.rfind(" ")
                if last_space > 20:
                    prompt = prompt_raw[:last_space]
                else:
                    prompt = prompt_raw
                target = text[len(prompt):]
                prompts.append(prompt)
                targets.append(target)
                
        if len(prompts) >= num_samples:
            break
            
    return prompts, targets

def get_repetition_rate(text, n=2):
    words = text.lower().split()
    if len(words) < n:
        return 0.0
    ngrams = [tuple(words[i:i+n]) for i in range(len(words)-n+1)]
    unique_ngrams = set(ngrams)
    return 1.0 - (len(unique_ngrams) / len(ngrams))

def test_syntax_validity(prompt, completion, is_go=False):
    if is_go:
        # Check Go syntax using gofmt if available, otherwise fallback to bracket matching
        import subprocess
        import tempfile
        
        full_code = "package main\n\n" + prompt + " " + completion
        if not full_code.strip().endswith("}"):
            full_code += "\n}"
            
        try:
            # Check if gofmt is available
            subprocess.run(["gofmt", "-h"], capture_output=True)
            with tempfile.NamedTemporaryFile("w", suffix=".go", delete=False) as f:
                f.write(full_code)
                temp_name = f.name
            try:
                res_check = subprocess.run(["gofmt", "-e", temp_name], capture_output=True)
                return res_check.returncode == 0
            finally:
                os.remove(temp_name)
        except Exception:
            pass
            
        # Fallback: matching braces, brackets, parentheses, and quotes
        stack = []
        mapping = {")": "(", "}": "{", "]": "["}
        in_string = False
        string_char = None
        escaped = False
        
        for i, char in enumerate(full_code):
            if escaped:
                escaped = False
                continue
            if char == "\\":
                escaped = True
                continue
            if in_string:
                if char == string_char:
                    in_string = False
                continue
            else:
                if char in ['"', "'", '`']:
                    in_string = True
                    string_char = char
                    continue
                    
            if char in mapping.values():
                stack.append(char)
            elif char in mapping.keys():
                if not stack or stack[-1] != mapping[char]:
                    return False
                stack.pop()
                
        return not in_string and len(stack) == 0
    else:
        # Python syntax
        full_code = prompt + "\n" + completion
        try:
            ast.parse(full_code)
            return True
        except SyntaxError:
            return False

def run_evaluation(dataset, tokenizer_type, seed, prompts, is_code=False, is_go=False):
    checkpoint_dir = f"training_tests/checkpoints/{dataset}_{tokenizer_type}_seed{seed}"
    if not os.path.exists(checkpoint_dir):
        print(f"Checkpoint directory {checkpoint_dir} not found. Skipping seed {seed} for {tokenizer_type}.")
        return None
        
    print(f"\nEvaluating downstream task for {dataset} ({tokenizer_type})...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load tokenizer and model
    tokenizer = Tokenizer.from_file(os.path.join(checkpoint_dir, "tokenizer.json"))
    model = GPT2LMHeadModel.from_pretrained(checkpoint_dir).to(device)
    model.eval()
    
    sep_id = tokenizer.token_to_id("[SEP]")
    max_new_tokens = 64 if is_code else 50
    
    total_tokens_generated = 0
    total_chars_generated = 0
    total_generation_time = 0.0
    
    repetition_rates = []
    syntax_success_count = 0
    
    for prompt in prompts:
        # Encode prompt
        encoding = tokenizer.encode(prompt)
        input_ids = torch.tensor([encoding.ids], dtype=torch.long).to(device)
        
        # Greedy generation loop to measure exact tokens and characters time
        start_time = time.time()
        curr_input = input_ids
        generated_ids = []
        
        for _ in range(max_new_tokens):
            with torch.no_grad():
                outputs = model(curr_input)
                next_token_logits = outputs.logits[:, -1, :]
                next_token_id = torch.argmax(next_token_logits, dim=-1)
                
            token_val = next_token_id.item()
            generated_ids.append(token_val)
            
            if token_val == sep_id:
                break
                
            curr_input = torch.cat([curr_input, next_token_id.unsqueeze(0)], dim=-1)
            
        generation_time = time.time() - start_time
        
        # Decode completion
        try:
            completion = tokenizer.decode(generated_ids)
        except Exception as e:
            # Fallback to join raw token strings if decomposer decoder crashes on malformed generated sequences
            raw_tokens = []
            for tid in generated_ids:
                tok = tokenizer.id_to_token(tid)
                if tok is not None:
                    raw_tokens.append(tok)
            completion = " ".join(raw_tokens)
        
        total_tokens_generated += len(generated_ids)
        total_chars_generated += len(completion)
        total_generation_time += generation_time
        
        if is_code:
            if test_syntax_validity(prompt, completion, is_go=is_go):
                syntax_success_count += 1
        else:
            repetition_rates.append(get_repetition_rate(completion, n=2))
            
    avg_tokens = total_tokens_generated / len(prompts)
    avg_chars = total_chars_generated / len(prompts)
    tokens_per_sec = total_tokens_generated / total_generation_time if total_generation_time > 0 else 0
    chars_per_sec = total_chars_generated / total_generation_time if total_generation_time > 0 else 0
    
    success_rate = (syntax_success_count / len(prompts)) * 100 if is_code else (1.0 - (sum(repetition_rates)/len(repetition_rates) if repetition_rates else 0.0)) * 100
    success_metric_label = "Syntax Success Rate (%)" if is_code else "Coherence (1 - Repetition) (%)"
    
    results = {
        "dataset": dataset,
        "tokenizer_type": tokenizer_type,
        "avg_tokens_generated": avg_tokens,
        "avg_chars_generated": avg_chars,
        "tokens_per_sec": tokens_per_sec,
        "chars_per_sec": chars_per_sec,
        "success_rate": success_rate,
        "success_metric_label": success_metric_label
    }
    
    print(json.dumps(results, indent=2))
    return results

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_seeds", type=int, default=1, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--num_prompts", type=int, default=100)
    args = parser.parse_args()

    PREDEFINED_SEEDS = [42, 100, 2026, 7, 999]
    active_seeds = PREDEFINED_SEEDS[:args.num_seeds]

    datasets = [
        {"name": "tinystories", "path": "roneneldan/TinyStories", "config": None, "text_column": "text", "is_code": False, "is_go": False},
        {"name": "csn-python", "path": "code-search-net/code_search_net", "config": "python", "text_column": "func_code_string", "is_code": True, "is_go": False},
        {"name": "csn-go", "path": "code-search-net/code_search_net", "config": "go", "text_column": "func_code_string", "is_code": True, "is_go": True}
    ]
    
    tokenizer_types = ["baseline", "decomposer", "decomposer_repeat", "llama3", "llama3_decomposer", "llama3_decomposer_repeat"]
    num_prompts = args.num_prompts
    
    all_results = {}
    
    for ds in datasets:
        prompts, _ = load_validation_prompts(
            ds["path"], ds["config"], "validation", ds["text_column"], num_prompts, ds["is_code"]
        )
        
        if not prompts:
            print(f"Failed to load prompts for dataset {ds['name']}. Skipping.")
            continue
            
        ds_results = {}
        for tok_type in tokenizer_types:
            ds_results[tok_type] = []
            for seed in active_seeds:
                res = run_evaluation(ds["name"], tok_type, seed, prompts, ds["is_code"], is_go=ds["is_go"])
                if res:
                    ds_results[tok_type].append(res)
                    
        all_results[ds["name"]] = ds_results
        
    # Generate downstream markdown report
    report = "# Downstream Tasks Evaluation Report\n\n"
    report += "This report evaluates the inference-time performance (latency, token length efficiency, and generation success metrics) "
    report += f"for the models trained under the different tokenization configurations across {args.num_seeds} seed(s).\n\n"
    report += f"Predefined seed list used: {active_seeds}\n\n"
    
    for ds_name, tok_results_dict in all_results.items():
        has_any_results = any(len(lst) > 0 for lst in tok_results_dict.values())
        if not has_any_results:
            continue
            
        if ds_name == "csn-python":
            ds_label = "CSN-Python (Code Generation)"
        elif ds_name == "csn-go":
            ds_label = "CSN-Go (Code Generation)"
        else:
            ds_label = "TinyStories (Natural Language Generation)"
            
        metric_label = "Success Rate (%)"
        for tok_type, r_list in tok_results_dict.items():
            if r_list:
                metric_label = r_list[0]["success_metric_label"]
                break
                
        report += f"## Dataset: {ds_label}\n\n"
        report += f"| Tokenizer Type | Avg Tokens Generated | Avg Chars Generated | Tokens / Sec | Chars / Sec (Text Speed) | {metric_label} |\n"
        report += "|---|---|---|---|---|---|\n"
        
        def get_stat(r_list, key, fmt="{:.1f}"):
            values = [r[key] for r in r_list if r is not None and key in r]
            if not values:
                return "N/A"
            if len(values) == 1:
                return fmt.format(values[0])
            import math
            n = len(values)
            mean = sum(values) / n
            variance = sum((x - mean) ** 2 for x in values) / n
            std = math.sqrt(variance)
            return f"{fmt.format(mean)} ± {fmt.format(std)}"
            
        for tok_type in tokenizer_types:
            r_list = tok_results_dict.get(tok_type, [])
            if not r_list:
                report += f"| **{tok_type}** | N/A | N/A | N/A | N/A | N/A |\n"
                continue
                
            report += (
                f"| **{tok_type}** | "
                f"{get_stat(r_list, 'avg_tokens_generated', '{:.1f}')} | "
                f"{get_stat(r_list, 'avg_chars_generated', '{:.1f}')} | "
                f"{get_stat(r_list, 'tokens_per_sec', '{:.1f}')} | "
                f"{get_stat(r_list, 'chars_per_sec', '{:.1f}')} | "
                f"{get_stat(r_list, 'success_rate', '{:.2f}')}% |\n"
            )
        report += "\n"
        
    downstream_report_path = "training_tests/results/downstream_report.md"
    os.makedirs(os.path.dirname(downstream_report_path), exist_ok=True)
    with open(downstream_report_path, "w") as f:
        f.write(report)
        
    print(f"\nDownstream evaluation finished! Report saved to {downstream_report_path}")
    print(report)

if __name__ == "__main__":
    main()
