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
            # Code prompt: Extract up to the function definition colon ':' (usually the first line)
            lines = text.split("\n")
            prompt = lines[0]
            target = "\n".join(lines[1:])
            # Make sure it looks like a python function signature
            if prompt.strip().startswith("def ") and prompt.strip().endswith(":"):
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

def test_syntax_validity(prompt, completion):
    full_code = prompt + "\n" + completion
    try:
        ast.parse(full_code)
        return True
    except SyntaxError:
        return False

def run_evaluation(dataset, tokenizer_type, prompts, is_code=False):
    checkpoint_dir = f"training_tests/checkpoints/{dataset}_{tokenizer_type}"
    if not os.path.exists(checkpoint_dir):
        print(f"Checkpoint directory {checkpoint_dir} not found. Skipping {tokenizer_type}.")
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
            if test_syntax_validity(prompt, completion):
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
    datasets = [
        {"name": "tinystories", "path": "roneneldan/TinyStories", "config": None, "text_column": "text", "is_code": False},
        {"name": "csn-python", "path": "code-search-net/code_search_net", "config": "python", "text_column": "func_code_string", "is_code": True}
    ]
    
    tokenizer_types = ["baseline", "decomposer", "llama3", "llama3_decomposer"]
    num_prompts = 100
    
    all_results = {}
    
    for ds in datasets:
        prompts, _ = load_validation_prompts(
            ds["path"], ds["config"], "validation", ds["text_column"], num_prompts, ds["is_code"]
        )
        
        if not prompts:
            print(f"Failed to load prompts for dataset {ds['name']}. Skipping.")
            continue
            
        ds_results = []
        for tok_type in tokenizer_types:
            res = run_evaluation(ds["name"], tok_type, prompts, ds["is_code"])
            if res:
                ds_results.append(res)
                
        all_results[ds["name"]] = ds_results
        
    # Generate downstream markdown report
    report = "# Downstream Tasks Evaluation Report\n\n"
    report += "This report evaluates the inference-time performance (latency, token length efficiency, and generation success metrics) "
    report += "for the models trained under the different tokenization configurations.\n\n"
    
    for ds_name, results_list in all_results.items():
        if not results_list:
            continue
            
        is_code = ds_name == "csn-python"
        ds_label = "CSN-Python (Code Generation)" if is_code else "TinyStories (Natural Language Generation)"
        metric_label = results_list[0]["success_metric_label"]
        
        report += f"## Dataset: {ds_label}\n\n"
        report += f"| Tokenizer Type | Avg Tokens Generated | Avg Chars Generated | Tokens / Sec | Chars / Sec (Text Speed) | {metric_label} |\n"
        report += "|---|---|---|---|---|---|\n"
        
        for r in results_list:
            report += f"| **{r['tokenizer_type']}** | {r['avg_tokens_generated']:.1f} | {r['avg_chars_generated']:.1f} | {r['tokens_per_sec']:.1f} | {r['chars_per_sec']:.1f} | {r['success_rate']:.2f}% |\n"
        report += "\n"
        
    downstream_report_path = "training_tests/downstream_report.md"
    with open(downstream_report_path, "w") as f:
        f.write(report)
        
    print(f"\nDownstream evaluation finished! Report saved to {downstream_report_path}")
    print(report)

if __name__ == "__main__":
    main()
