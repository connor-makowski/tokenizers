import os
import sys
import json
import subprocess
import argparse

def run_cmd(cmd):
    print(f"Running command: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=False, text=True)
    if result.returncode != 0:
        print(f"Command failed with code {result.returncode}")
    return result.returncode

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_size", type=str, default="25M", choices=["25M", "125M"])
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--eval_steps", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--context_length", type=int, default=None)
    parser.add_argument("--python_bin", type=str, default="./venv/bin/python")
    args = parser.parse_args()

    experiments = [
        {"dataset": "tinystories", "tokenizer_type": "baseline", "file": "training_tests/results_ts_baseline.json"},
        {"dataset": "tinystories", "tokenizer_type": "decomposer", "file": "training_tests/results_ts_decomposer.json"},
        {"dataset": "tinystories", "tokenizer_type": "llama3", "file": "training_tests/results_ts_llama3.json"},
        {"dataset": "tinystories", "tokenizer_type": "llama3_decomposer", "file": "training_tests/results_ts_llama3_decomposer.json"},
        {"dataset": "csn-python", "tokenizer_type": "baseline", "file": "training_tests/results_csn_baseline.json"},
        {"dataset": "csn-python", "tokenizer_type": "decomposer", "file": "training_tests/results_csn_decomposer.json"},
        {"dataset": "csn-python", "tokenizer_type": "llama3", "file": "training_tests/results_csn_llama3.json"},
        {"dataset": "csn-python", "tokenizer_type": "llama3_decomposer", "file": "training_tests/results_csn_llama3_decomposer.json"},
    ]

    for exp in experiments:
        print(f"\n==========================================")
        print(f"STARTING EXPERIMENT: {exp['dataset']} ({exp['tokenizer_type']})")
        print(f"==========================================")
        cmd = [
            args.python_bin,
            "training_tests/train.py",
            "--dataset", exp["dataset"],
            "--tokenizer_type", exp["tokenizer_type"],
            "--model_size", args.model_size,
            "--batch_size", str(args.batch_size),
            "--lr", str(args.lr),
            "--results_file", exp["file"]
        ]
        if args.max_steps is not None:
            cmd.extend(["--max_steps", str(args.max_steps)])
        if args.eval_steps is not None:
            cmd.extend(["--eval_steps", str(args.eval_steps)])
        if args.context_length is not None:
            cmd.extend(["--context_length", str(args.context_length)])
            
        run_cmd(cmd)

    # Read results and generate comparison
    results = {}
    for exp in experiments:
        key = f"{exp['dataset']}_{exp['tokenizer_type']}"
        if os.path.exists(exp["file"]):
            with open(exp["file"], "r") as f:
                results[key] = json.load(f)
        else:
            print(f"Warning: Result file {exp['file']} not found!")

    # Check if we have results to generate comparison
    datasets = ["tinystories", "csn-python"]
    markdown_report = "# Tokenizer Decomposer vs Baseline vs Llama 3 Comparison Report\n\n"
    markdown_report += "This report compares the performance and compute usage of a GPT-2 model (6 layers, 512 embedding dim, 8 attention heads, ~25M-27M parameters) "
    markdown_report += "trained with different tokenizers:\n"
    markdown_report += "1. **Baseline**: Character-based BPE (using Metaspace + Whitespace).\n"
    markdown_report += "2. **Decomposer**: BPE with the Decomposer pre-tokenizer and decoder.\n"
    markdown_report += "3. **Llama 3**: BPE with Llama 3's open-source regex pre-tokenizer pattern.\n"
    markdown_report += "4. **Llama 3 + Decomposer**: Chained pre-tokenizers (Llama 3 split first, then Decomposer).\n\n"
    
    for ds in datasets:
        base_key = f"{ds}_baseline"
        dec_key = f"{ds}_decomposer"
        llama_key = f"{ds}_llama3"
        ldec_key = f"{ds}_llama3_decomposer"
        
        if base_key not in results:
            print(f"Missing baseline results for dataset {ds}, skipping comparison.")
            continue
            
        r_base = results[base_key]
        r_dec = results.get(dec_key)
        r_llama = results.get(llama_key)
        r_ldec = results.get(ldec_key)
        
        base_cpt = r_base["char_to_token_ratio"]
        
        def get_val(r, key, fmt="{:.2f}"):
            if r is None or key not in r: return "N/A"
            return fmt.format(r[key])
            
        def get_seq_infl(r):
            if r is None or "char_to_token_ratio" not in r: return "N/A"
            cpt = r["char_to_token_ratio"]
            if cpt == 0: return "N/A"
            return f"{(base_cpt / cpt - 1) * 100:+.2f}%"
            
        ds_name = "TinyStories" if ds == "tinystories" else "CSN-Python"
        
        markdown_report += f"## Dataset: {ds_name}\n\n"
        markdown_report += "| Metric | Baseline BPE | Decomposer BPE | Llama 3 BPE | Llama 3 + Decomposer |\n"
        markdown_report += "|---|---|---|---|---|\n"
        markdown_report += f"| **Vocabulary Size** | {get_val(r_base, 'vocab_size', '{:,}')} | {get_val(r_dec, 'vocab_size', '{:,}')} | {get_val(r_llama, 'vocab_size', '{:,}')} | {get_val(r_ldec, 'vocab_size', '{:,}')} |\n"
        markdown_report += f"| **Chars per Token** | {get_val(r_base, 'char_to_token_ratio', '{:.3f}')} | {get_val(r_dec, 'char_to_token_ratio', '{:.3f}')} | {get_val(r_llama, 'char_to_token_ratio', '{:.3f}')} | {get_val(r_ldec, 'char_to_token_ratio', '{:.3f}')} |\n"
        markdown_report += f"| **Sequence Inflation** | 0.00% | {get_seq_infl(r_dec)} | {get_seq_infl(r_llama)} | {get_seq_infl(r_ldec)} |\n"
        markdown_report += f"| **Tokens / Sec** | {get_val(r_base, 'tokens_per_sec', '{:.1f}')} | {get_val(r_dec, 'tokens_per_sec', '{:.1f}')} | {get_val(r_llama, 'tokens_per_sec', '{:.1f}')} | {get_val(r_ldec, 'tokens_per_sec', '{:.1f}')} |\n"
        markdown_report += f"| **Chars / Sec (Text Speed)** | {get_val(r_base, 'chars_per_sec', '{:.1f}')} | {get_val(r_dec, 'chars_per_sec', '{:.1f}')} | {get_val(r_llama, 'chars_per_sec', '{:.1f}')} | {get_val(r_ldec, 'chars_per_sec', '{:.1f}')} |\n"
        markdown_report += f"| **Peak GPU Memory (GB)** | {get_val(r_base, 'peak_vram_gb', '{:.3f}')} | {get_val(r_dec, 'peak_vram_gb', '{:.3f}')} | {get_val(r_llama, 'peak_vram_gb', '{:.3f}')} | {get_val(r_ldec, 'peak_vram_gb', '{:.3f}')} |\n"
        markdown_report += f"| **Final Val Loss** | {get_val(r_base, 'final_val_loss', '{:.4f}')} | {get_val(r_dec, 'final_val_loss', '{:.4f}')} | {get_val(r_llama, 'final_val_loss', '{:.4f}')} | {get_val(r_ldec, 'final_val_loss', '{:.4f}')} |\n"
        markdown_report += f"| **Per-Token Perplexity (PPL)** | {get_val(r_base, 'final_ppl_token', '{:.2f}')} | {get_val(r_dec, 'final_ppl_token', '{:.2f}')} | {get_val(r_llama, 'final_ppl_token', '{:.2f}')} | {get_val(r_ldec, 'final_ppl_token', '{:.2f}')} |\n"
        markdown_report += f"| **Per-Char Perplexity (PPL)** | {get_val(r_base, 'final_ppl_char', '{:.4f}')} | {get_val(r_dec, 'final_ppl_char', '{:.4f}')} | {get_val(r_llama, 'final_ppl_char', '{:.4f}')} | {get_val(r_ldec, 'final_ppl_char', '{:.4f}')} |\n\n"

    report_path = "training_tests/comparison_report.md"
    with open(report_path, "w") as f:
        f.write(markdown_report)
        
    print(f"\n==========================================")
    print(f"EXPERIMENTS COMPLETE!")
    print(f"Report written to {report_path}")
    print(f"==========================================")
    print(markdown_report)

if __name__ == "__main__":
    main()

