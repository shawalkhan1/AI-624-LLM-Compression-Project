#!/usr/bin/env python3
"""
Evaluation script for base, pruned, and smoothed Llama models
"""

import os
import gc
import sys
import json
import time
import argparse
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict

import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from datasets import load_dataset


@dataclass
class ModelEvaluationResults:
    """Complete evaluation results for a model"""
    model_name: str
    total_parameters: int
    non_zero_parameters: int
    sparsity_percent: float
    model_size_mb: float
    wikitext2_ppl: float
    generation_samples: List[Dict[str, str]]
    avg_inference_time_ms: float
    tokens_per_second: float
    memory_allocated_mb: float
    peak_memory_mb: float
    timestamp: str


def clear_gpu_memory():
    """Clear GPU memory and cache"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def get_model_size_mb(model: torch.nn.Module) -> float:
    """Calculate model size in MB"""
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    return (param_size + buffer_size) / (1024 ** 2)


@torch.no_grad()
def evaluate_perplexity_wikitext2(
    model: torch.nn.Module,
    tokenizer,
    seq_len: int = 512,
    max_samples: int = 100,
    device: str = "cuda"
) -> float:
    """Evaluate perplexity on WikiText-2"""
    print("\nEvaluating perplexity on WikiText-2...")
    
    model.eval()
    
    # Load WikiText-2 test set
    try:
        dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    except Exception as e:
        print(f"Error loading WikiText-2: {e}")
        return float('inf')
    
    # Concatenate all texts
    text = "\n\n".join(dataset["text"])
    
    # Tokenize
    encodings = tokenizer(text, return_tensors="pt")
    
    max_length = seq_len
    stride = max_length // 2
    
    nlls = []
    prev_end_loc = 0
    
    num_samples = min(max_samples, encodings.input_ids.size(1) // stride)
    
    for i in tqdm(range(0, min(encodings.input_ids.size(1), num_samples * stride), stride), desc="Computing PPL"):
        begin_loc = max(i + stride - max_length, 0)
        end_loc = min(i + stride, encodings.input_ids.size(1))
        trg_len = end_loc - prev_end_loc
        input_ids = encodings.input_ids[:, begin_loc:end_loc].to(device)
        target_ids = input_ids.clone()
        target_ids[:, :-trg_len] = -100
        
        with torch.no_grad():
            outputs = model(input_ids, labels=target_ids)
            neg_log_likelihood = outputs.loss * trg_len
        
        nlls.append(neg_log_likelihood)
        prev_end_loc = end_loc
        
        if end_loc == encodings.input_ids.size(1):
            break
    
    ppl = torch.exp(torch.stack(nlls).sum() / end_loc).item()
    print(f"WikiText-2 PPL: {ppl:.4f}")
    
    return ppl


@torch.no_grad()
def evaluate_generation(
    model: torch.nn.Module,
    tokenizer,
    prompts: List[str],
    max_new_tokens: int = 50,
    device: str = "cuda"
) -> Tuple[List[Dict[str, str]], float, float]:
    """Evaluate generation quality and measure inference speed"""
    print("\nEvaluating generation quality and speed...")
    
    model.eval()
    
    results = []
    total_time = 0
    total_tokens = 0
    
    for prompt in tqdm(prompts, desc="Generating"):
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        
        if device != "cpu":
            torch.cuda.synchronize()
        
        start_time = time.perf_counter()
        
        output_ids = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id
        )
        
        if device != "cpu":
            torch.cuda.synchronize()
        
        end_time = time.perf_counter()
        
        generated_tokens = output_ids.shape[1] - input_ids.shape[1]
        elapsed_time = (end_time - start_time) * 1000  # Convert to ms
        
        total_time += elapsed_time
        total_tokens += generated_tokens
        
        generated_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        
        results.append({
            "prompt": prompt,
            "generated": generated_text,
            "tokens_generated": generated_tokens,
            "time_ms": elapsed_time
        })
    
    avg_time = total_time / len(prompts)
    tokens_per_sec = (total_tokens / total_time) * 1000 if total_time > 0 else 0
    
    print(f"Average inference time: {avg_time:.2f} ms")
    print(f"Throughput: {tokens_per_sec:.2f} tokens/sec")
    
    return results, avg_time, tokens_per_sec


def evaluate_model(
    model_path: str,
    model_name: str,
    device: str = "cuda",
    max_ppl_samples: int = 100,
    is_quantized: bool = False,
    quantization_bits: Optional[int] = None
) -> ModelEvaluationResults:
    """Evaluate a single model"""
    
    print("\n" + "="*80)
    print(f"Evaluating: {model_name}")
    print(f"Path: {model_path}")
    if is_quantized:
        print(f"Quantization: INT{quantization_bits}")
    print("="*80)
    
    # Clear memory before loading
    clear_gpu_memory()
    
    # Load model and tokenizer
    print(f"\nLoading model from {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    # Load model with appropriate configuration
    if is_quantized and quantization_bits == 8:
        quantization_config = BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_threshold=6.0,
            llm_int8_has_fp16_weight=False
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=quantization_config,
            device_map="auto"
        )
    elif is_quantized and quantization_bits == 4:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=quantization_config,
            device_map="auto"
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto"
        )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.pad_token_id
    
    model.eval()
    
    # Get model statistics
    total_params = sum(p.numel() for p in model.parameters())
    non_zero_params = sum((p != 0).sum().item() for p in model.parameters())
    sparsity = ((total_params - non_zero_params) / total_params) * 100
    model_size = get_model_size_mb(model)
    
    print(f"\nModel Statistics:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Non-zero parameters: {non_zero_params:,}")
    print(f"  Sparsity: {sparsity:.2f}%")
    print(f"  Model size: {model_size:.2f} MB")
    
    # Reset memory stats
    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    
    # Evaluate perplexity
    ppl = evaluate_perplexity_wikitext2(model, tokenizer, max_samples=max_ppl_samples, device=device)
    
    # Evaluate generation
    test_prompts = [
        "The capital of France is",
        "Machine learning is a field of",
        "The quick brown fox",
        "In the year 2025,",
        "The theory of relativity"
    ]
    
    generation_samples, avg_time, tokens_per_sec = evaluate_generation(
        model, tokenizer, test_prompts, max_new_tokens=50, device=device
    )
    
    # Get memory usage
    if device != "cpu" and torch.cuda.is_available():
        memory_allocated = torch.cuda.memory_allocated() / (1024 ** 2)
        peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 2)
    else:
        memory_allocated = 0
        peak_memory = 0
    
    print(f"\nMemory Usage:")
    print(f"  Allocated: {memory_allocated:.2f} MB")
    print(f"  Peak: {peak_memory:.2f} MB")
    
    # Create results object
    results = ModelEvaluationResults(
        model_name=model_name,
        total_parameters=total_params,
        non_zero_parameters=non_zero_params,
        sparsity_percent=sparsity,
        model_size_mb=model_size,
        wikitext2_ppl=ppl,
        generation_samples=generation_samples,
        avg_inference_time_ms=avg_time,
        tokens_per_second=tokens_per_sec,
        memory_allocated_mb=memory_allocated,
        peak_memory_mb=peak_memory,
        timestamp=datetime.now().isoformat()
    )
    
    # Clean up
    del model
    clear_gpu_memory()
    
    return results


def save_results(results: Dict[str, ModelEvaluationResults], output_dir: str):
    """Save evaluation results to files"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Save individual results as JSON
    for model_name, result in results.items():
        filename = f"{model_name.replace(' ', '_').replace('/', '_')}_results.json"
        filepath = os.path.join(output_dir, filename)
        
        with open(filepath, 'w') as f:
            json.dump(asdict(result), f, indent=2)
        
        print(f"\nSaved {model_name} results to {filepath}")
    
    # Create comparison summary
    summary_path = os.path.join(output_dir, "comparison_summary.json")
    summary = {
        model_name: {
            "total_parameters": result.total_parameters,
            "non_zero_parameters": result.non_zero_parameters,
            "sparsity_percent": result.sparsity_percent,
            "model_size_mb": result.model_size_mb,
            "wikitext2_ppl": result.wikitext2_ppl,
            "avg_inference_time_ms": result.avg_inference_time_ms,
            "tokens_per_second": result.tokens_per_second,
            "memory_allocated_mb": result.memory_allocated_mb,
            "peak_memory_mb": result.peak_memory_mb,
        }
        for model_name, result in results.items()
    }
    
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nSaved comparison summary to {summary_path}")
    
    # Print comparison table
    print("\n" + "="*80)
    print("EVALUATION SUMMARY")
    print("="*80)
    print(f"\n{'Model':<30} {'PPL':<10} {'Sparsity':<12} {'Speed (tok/s)':<15} {'Memory (MB)':<12}")
    print("-"*80)
    
    for model_name, result in results.items():
        print(f"{model_name:<30} {result.wikitext2_ppl:<10.2f} {result.sparsity_percent:<12.2f} "
              f"{result.tokens_per_second:<15.2f} {result.peak_memory_mb:<12.2f}")


def main():
    parser = argparse.ArgumentParser(description='Evaluate base, pruned, and smoothed models')
    
    parser.add_argument('--base-model', type=str, default="meta-llama/Llama-2-7b-hf",
                        help='Path or name of the base model')
    parser.add_argument('--pruned-model', type=str, default="./llama2_7b_pruned_15percent",
                        help='Path to the pruned model')
    parser.add_argument('--smoothed-model', type=str, default="./llama2_7b_pruned_smoothed",
                        help='Path to the smoothed model')
    parser.add_argument('--int8-model', type=str, default="./llama2_7b_pruned_smoothed_int8",
                        help='Path to the INT8 quantized model')
    parser.add_argument('--int4-model', type=str, default="./llama2_7b_pruned_smoothed_int4",
                        help='Path to the INT4 quantized model')
    parser.add_argument('--output-dir', type=str, default="./evaluation_results",
                        help='Directory to save results')
    parser.add_argument('--device', type=str, default="cuda",
                        help='Device to run evaluation on')
    parser.add_argument('--max-ppl-samples', type=int, default=100,
                        help='Maximum samples for perplexity evaluation')
    parser.add_argument('--skip-base', action='store_true',
                        help='Skip base model evaluation')
    parser.add_argument('--skip-pruned', action='store_true',
                        help='Skip pruned model evaluation')
    parser.add_argument('--skip-smoothed', action='store_true',
                        help='Skip smoothed model evaluation')
    parser.add_argument('--skip-int8', action='store_true',
                        help='Skip INT8 quantized model evaluation')
    parser.add_argument('--skip-int4', action='store_true',
                        help='Skip INT4 quantized model evaluation')
    
    args = parser.parse_args()
    
    print("\n" + "="*80)
    print("MODEL EVALUATION SUITE")
    print("="*80)
    print(f"\nBase Model: {args.base_model}")
    print(f"Pruned Model: {args.pruned_model}")
    print(f"Smoothed Model: {args.smoothed_model}")
    print(f"INT8 Model: {args.int8_model}")
    print(f"INT4 Model: {args.int4_model}")
    print(f"Device: {args.device}")
    print(f"Output Directory: {args.output_dir}")
    
    results = {}
    
    # Evaluate base model
    if not args.skip_base:
        try:
            results["base_model"] = evaluate_model(
                args.base_model,
                "Base Model (Llama-2-7B)",
                device=args.device,
                max_ppl_samples=args.max_ppl_samples,
                is_quantized=False
            )
        except Exception as e:
            print(f"\nError evaluating base model: {e}")
            import traceback
            traceback.print_exc()
    
    # Evaluate pruned model
    if not args.skip_pruned:
        try:
            results["pruned_model"] = evaluate_model(
                args.pruned_model,
                "Pruned Model (15% sparse)",
                device=args.device,
                max_ppl_samples=args.max_ppl_samples,
                is_quantized=False
            )
        except Exception as e:
            print(f"\nError evaluating pruned model: {e}")
            import traceback
            traceback.print_exc()
    
    # Evaluate smoothed model
    if not args.skip_smoothed:
        try:
            results["smoothed_model"] = evaluate_model(
                args.smoothed_model,
                "Smoothed Model (15% sparse + SmoothQuant)",
                device=args.device,
                max_ppl_samples=args.max_ppl_samples,
                is_quantized=False
            )
        except Exception as e:
            print(f"\nError evaluating smoothed model: {e}")
            import traceback
            traceback.print_exc()
    
    # Evaluate INT8 quantized model
    if not args.skip_int8:
        try:
            results["int8_model"] = evaluate_model(
                args.int8_model,
                "INT8 Quantized (15% sparse + SmoothQuant + INT8)",
                device=args.device,
                max_ppl_samples=args.max_ppl_samples,
                is_quantized=True,
                quantization_bits=8
            )
        except Exception as e:
            print(f"\nError evaluating INT8 model: {e}")
            import traceback
            traceback.print_exc()
    
    # Evaluate INT4 quantized model
    if not args.skip_int4:
        try:
            results["int4_model"] = evaluate_model(
                args.int4_model,
                "INT4 Quantized (15% sparse + SmoothQuant + INT4)",
                device=args.device,
                max_ppl_samples=args.max_ppl_samples,
                is_quantized=True,
                quantization_bits=4
            )
        except Exception as e:
            print(f"\nError evaluating INT4 model: {e}")
            import traceback
            traceback.print_exc()
    
    # Save all results
    if results:
        save_results(results, args.output_dir)
        print("\n" + "="*80)
        print("EVALUATION COMPLETE!")
        print("="*80)
    else:
        print("\nNo models were evaluated.")


if __name__ == "__main__":
    main()
