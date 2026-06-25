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
    parser.add_argument("--num_seeds", type=int, default=1, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--eval_steps", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--context_length", type=int, default=None)
    parser.add_argument("--python_bin", type=str, default="./venv/bin/python")
    args = parser.parse_args()

    experiments = [
        {"dataset": "tinystories", "tokenizer_type": "baseline", "file": "training_tests/results/results_ts_baseline.json"},
        {"dataset": "tinystories", "tokenizer_type": "decomposer", "file": "training_tests/results/results_ts_decomposer.json"},
        {"dataset": "tinystories", "tokenizer_type": "decomposer_repeat", "file": "training_tests/results/results_ts_decomposer_repeat.json"},
        {"dataset": "tinystories", "tokenizer_type": "llama3", "file": "training_tests/results/results_ts_llama3.json"},
        {"dataset": "tinystories", "tokenizer_type": "llama3_decomposer", "file": "training_tests/results/results_ts_llama3_decomposer.json"},
        {"dataset": "tinystories", "tokenizer_type": "llama3_decomposer_repeat", "file": "training_tests/results/results_ts_llama3_decomposer_repeat.json"},
        {"dataset": "csn-python", "tokenizer_type": "baseline", "file": "training_tests/results/results_csn_baseline.json"},
        {"dataset": "csn-python", "tokenizer_type": "decomposer", "file": "training_tests/results/results_csn_decomposer.json"},
        {"dataset": "csn-python", "tokenizer_type": "decomposer_repeat", "file": "training_tests/results/results_csn_decomposer_repeat.json"},
        {"dataset": "csn-python", "tokenizer_type": "llama3", "file": "training_tests/results/results_csn_llama3.json"},
        {"dataset": "csn-python", "tokenizer_type": "llama3_decomposer", "file": "training_tests/results/results_csn_llama3_decomposer.json"},
        {"dataset": "csn-python", "tokenizer_type": "llama3_decomposer_repeat", "file": "training_tests/results/results_csn_llama3_decomposer_repeat.json"},
        {"dataset": "csn-go", "tokenizer_type": "baseline", "file": "training_tests/results/results_go_baseline.json"},
        {"dataset": "csn-go", "tokenizer_type": "decomposer", "file": "training_tests/results/results_go_decomposer.json"},
        {"dataset": "csn-go", "tokenizer_type": "decomposer_repeat", "file": "training_tests/results/results_go_decomposer_repeat.json"},
        {"dataset": "csn-go", "tokenizer_type": "llama3", "file": "training_tests/results/results_go_llama3.json"},
        {"dataset": "csn-go", "tokenizer_type": "llama3_decomposer", "file": "training_tests/results/results_go_llama3_decomposer.json"},
        {"dataset": "csn-go", "tokenizer_type": "llama3_decomposer_repeat", "file": "training_tests/results/results_go_llama3_decomposer_repeat.json"},
    ]

    PREDEFINED_SEEDS = [42, 100, 2026, 7, 999]
    active_seeds = PREDEFINED_SEEDS[:args.num_seeds]

    for exp in experiments:
        for seed in active_seeds:
            # Append seed to the results filename
            base_name, ext = os.path.splitext(exp["file"])
            seed_file = f"{base_name}_seed{seed}{ext}"
            checkpoint_dir = f"training_tests/checkpoints/{exp['dataset']}_{exp['tokenizer_type']}_seed{seed}"
            
            if os.path.exists(seed_file) and os.path.exists(checkpoint_dir):
                print(f"\n==========================================")
                print(f"SKIPPING EXPERIMENT: {exp['dataset']} ({exp['tokenizer_type']}) | Seed: {seed} (results and checkpoint already exist)")
                print(f"==========================================")
                continue
                
            print(f"\n==========================================")
            print(f"STARTING EXPERIMENT: {exp['dataset']} ({exp['tokenizer_type']}) | Seed: {seed}")
            print(f"==========================================")
            
            cmd = [
                args.python_bin,
                "training_tests/train.py",
                "--dataset", exp["dataset"],
                "--tokenizer_type", exp["tokenizer_type"],
                "--model_size", args.model_size,
                "--batch_size", str(args.batch_size),
                "--lr", str(args.lr),
                "--seed", str(seed),
                "--results_file", seed_file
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
        results[key] = []
        for seed in active_seeds:
            base_name, ext = os.path.splitext(exp["file"])
            seed_file = f"{base_name}_seed{seed}{ext}"
            if os.path.exists(seed_file):
                with open(seed_file, "r") as f:
                    results[key].append(json.load(f))
            else:
                print(f"Warning: Result file {seed_file} not found!")

    # Check if we have results to generate comparison
    datasets = ["tinystories", "csn-python", "csn-go"]
    markdown_report = "# Tokenizer Decomposer vs Baseline vs Llama 3 Comparison Report\n\n"
    markdown_report += f"This report compares the performance and compute usage of a GPT-2 model (6 layers, 512 embedding dim, 8 attention heads, ~25M-27M parameters) "
    markdown_report += f"trained over {args.num_seeds} seed(s) with different tokenizers:\n"
    markdown_report += "1. **Baseline**: Character-based BPE (using Metaspace + Whitespace).\n"
    markdown_report += "2. **Decomposer (Full)**: BPE with the Decomposer pre-tokenizer and decoder (all parameters enabled).\n"
    markdown_report += "3. **Decomposer (Repeat-Only)**: BPE with the Decomposer where only repeat=True is enabled (capitalize/serialize/operators disabled).\n"
    markdown_report += "4. **Llama 3**: BPE with Llama 3's open-source regex pre-tokenizer pattern.\n"
    markdown_report += "5. **Llama 3 + Decomposer (Full)**: Chained pre-tokenizers (Llama 3 split first, then Decomposer Full).\n"
    markdown_report += "6. **Llama 3 + Decomposer (Repeat-Only)**: Chained pre-tokenizers (Llama 3 split first, then Decomposer Repeat-Only).\n\n"
    markdown_report += f"Predefined seed list used: {active_seeds}\n\n"
    
    for ds in datasets:
        base_key = f"{ds}_baseline"
        dec_key = f"{ds}_decomposer"
        dec_rep_key = f"{ds}_decomposer_repeat"
        llama_key = f"{ds}_llama3"
        ldec_key = f"{ds}_llama3_decomposer"
        ldec_rep_key = f"{ds}_llama3_decomposer_repeat"
        
        r_base_list = results.get(base_key, [])
        if not r_base_list:
            print(f"Missing baseline results for dataset {ds}, skipping comparison.")
            continue
            
        r_dec_list = results.get(dec_key, [])
        r_dec_rep_list = results.get(dec_rep_key, [])
        r_llama_list = results.get(llama_key, [])
        r_ldec_list = results.get(ldec_key, [])
        r_ldec_rep_list = results.get(ldec_rep_key, [])
        
        def get_val_stats(results_list, key, fmt="{:.2f}"):
            values = [r[key] for r in results_list if r is not None and key in r]
            if not values: return "N/A"
            if len(values) == 1:
                return fmt.format(values[0])
            import math
            n = len(values)
            mean = sum(values) / n
            variance = sum((x - mean) ** 2 for x in values) / n
            std = math.sqrt(variance)
            return f"{fmt.format(mean)} ± {fmt.format(std)}"
            
        def get_seq_infl_stats(results_list, base_list):
            inflations = []
            # Align by seed (paired comparison)
            for r, r_base in zip(results_list, base_list):
                if r is None or r_base is None: continue
                cpt = r.get("char_to_token_ratio", 0)
                base_cpt = r_base.get("char_to_token_ratio", 0)
                if cpt > 0 and base_cpt > 0:
                    inflations.append((base_cpt / cpt - 1) * 100)
            if not inflations: return "N/A"
            if len(inflations) == 1:
                return f"{inflations[0]:+.2f}%"
            import math
            n = len(inflations)
            mean = sum(inflations) / n
            variance = sum((x - mean) ** 2 for x in inflations) / n
            std = math.sqrt(variance)
            return f"{mean:+.2f}% ± {std:.2f}%"
            
        if ds == "tinystories":
            ds_name = "TinyStories"
        elif ds == "csn-python":
            ds_name = "CSN-Python"
        else:
            ds_name = "CSN-Go"
        
        markdown_report += f"## Dataset: {ds_name}\n\n"
        markdown_report += "| Metric | Baseline BPE | Decomposer (Full) | Decomposer (Repeat) | Llama 3 BPE | Llama 3 + Decomposer (Full) | Llama 3 + Decomposer (Repeat) |\n"
        markdown_report += "|---|---|---|---|---|---|---|\n"
        markdown_report += f"| **Vocabulary Size** | {get_val_stats(r_base_list, 'vocab_size', '{:,}')} | {get_val_stats(r_dec_list, 'vocab_size', '{:,}')} | {get_val_stats(r_dec_rep_list, 'vocab_size', '{:,}')} | {get_val_stats(r_llama_list, 'vocab_size', '{:,}')} | {get_val_stats(r_ldec_list, 'vocab_size', '{:,}')} | {get_val_stats(r_ldec_rep_list, 'vocab_size', '{:,}')} |\n"
        markdown_report += f"| **Chars per Token** | {get_val_stats(r_base_list, 'char_to_token_ratio', '{:.3f}')} | {get_val_stats(r_dec_list, 'char_to_token_ratio', '{:.3f}')} | {get_val_stats(r_dec_rep_list, 'char_to_token_ratio', '{:.3f}')} | {get_val_stats(r_llama_list, 'char_to_token_ratio', '{:.3f}')} | {get_val_stats(r_ldec_list, 'char_to_token_ratio', '{:.3f}')} | {get_val_stats(r_ldec_rep_list, 'char_to_token_ratio', '{:.3f}')} |\n"
        markdown_report += f"| **Sequence Inflation** | 0.00% | {get_seq_infl_stats(r_dec_list, r_base_list)} | {get_seq_infl_stats(r_dec_rep_list, r_base_list)} | {get_seq_infl_stats(r_llama_list, r_base_list)} | {get_seq_infl_stats(r_ldec_list, r_base_list)} | {get_seq_infl_stats(r_ldec_rep_list, r_base_list)} |\n"
        markdown_report += f"| **Tokens / Sec** | {get_val_stats(r_base_list, 'tokens_per_sec', '{:.1f}')} | {get_val_stats(r_dec_list, 'tokens_per_sec', '{:.1f}')} | {get_val_stats(r_dec_rep_list, 'tokens_per_sec', '{:.1f}')} | {get_val_stats(r_llama_list, 'tokens_per_sec', '{:.1f}')} | {get_val_stats(r_ldec_list, 'tokens_per_sec', '{:.1f}')} | {get_val_stats(r_ldec_rep_list, 'tokens_per_sec', '{:.1f}')} |\n"
        markdown_report += f"| **Chars / Sec (Text Speed)** | {get_val_stats(r_base_list, 'chars_per_sec', '{:.1f}')} | {get_val_stats(r_dec_list, 'chars_per_sec', '{:.1f}')} | {get_val_stats(r_dec_rep_list, 'chars_per_sec', '{:.1f}')} | {get_val_stats(r_llama_list, 'chars_per_sec', '{:.1f}')} | {get_val_stats(r_ldec_list, 'chars_per_sec', '{:.1f}')} | {get_val_stats(r_ldec_rep_list, 'chars_per_sec', '{:.1f}')} |\n"
        markdown_report += f"| **Peak GPU Memory (GB)** | {get_val_stats(r_base_list, 'peak_vram_gb', '{:.3f}')} | {get_val_stats(r_dec_list, 'peak_vram_gb', '{:.3f}')} | {get_val_stats(r_dec_rep_list, 'peak_vram_gb', '{:.3f}')} | {get_val_stats(r_llama_list, 'peak_vram_gb', '{:.3f}')} | {get_val_stats(r_ldec_list, 'peak_vram_gb', '{:.3f}')} | {get_val_stats(r_ldec_rep_list, 'peak_vram_gb', '{:.3f}')} |\n"
        markdown_report += f"| **Final Val Loss** | {get_val_stats(r_base_list, 'final_val_loss', '{:.4f}')} | {get_val_stats(r_dec_list, 'final_val_loss', '{:.4f}')} | {get_val_stats(r_dec_rep_list, 'final_val_loss', '{:.4f}')} | {get_val_stats(r_llama_list, 'final_val_loss', '{:.4f}')} | {get_val_stats(r_ldec_list, 'final_val_loss', '{:.4f}')} | {get_val_stats(r_ldec_rep_list, 'final_val_loss', '{:.4f}')} |\n"
        markdown_report += f"| **Per-Token Perplexity (PPL)** | {get_val_stats(r_base_list, 'final_ppl_token', '{:.2f}')} | {get_val_stats(r_dec_list, 'final_ppl_token', '{:.2f}')} | {get_val_stats(r_dec_rep_list, 'final_ppl_token', '{:.2f}')} | {get_val_stats(r_llama_list, 'final_ppl_token', '{:.2f}')} | {get_val_stats(r_ldec_list, 'final_ppl_token', '{:.2f}')} | {get_val_stats(r_ldec_rep_list, 'final_ppl_token', '{:.2f}')} |\n"
        markdown_report += f"| **Per-Char Perplexity (PPL)** | {get_val_stats(r_base_list, 'final_ppl_char', '{:.4f}')} | {get_val_stats(r_dec_list, 'final_ppl_char', '{:.4f}')} | {get_val_stats(r_dec_rep_list, 'final_ppl_char', '{:.4f}')} | {get_val_stats(r_llama_list, 'final_ppl_char', '{:.4f}')} | {get_val_stats(r_ldec_list, 'final_ppl_char', '{:.4f}')} | {get_val_stats(r_ldec_rep_list, 'final_ppl_char', '{:.4f}')} |\n\n"

    report_path = "training_tests/results/training_report.md"
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w") as f:
        f.write(markdown_report)
        
    print(f"\n==========================================")
    print(f"EXPERIMENTS COMPLETE!")
    print(f"Report written to {report_path}")
    print(f"==========================================")
    print(markdown_report)

if __name__ == "__main__":
    main()

