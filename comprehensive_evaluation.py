#!/usr/bin/env python3
"""
Comprehensive LLM Evaluation Script
=====================================
This script performs complete evaluation of base and pruned LLM models including:
1. Perplexity (PPL) on WikiText-2 and PTB datasets
2. Throughput (tokens per second)
3. Time to First Token (TTFT)
4. Prefill vs Decode stage latencies
5. Memory usage profiling
6. Zero-shot task evaluations (optional: BoolQ, PIQA, HellaSwag, WinoGrande, ARC)
7. Generation quality assessment
8. Model size and parameter count comparison

Usage:
    python comprehensive_evaluation.py \
        --base_model meta-llama/Llama-2-7b-hf \
        --pruned_model_path prune_log/llama2_7b_pruned/pytorch_model.bin \
        --output_dir evaluation_results \
        --device cuda
"""

import os
import gc
import sys
import json
import time
import argparse
import warnings
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, asdict
from contextlib import contextmanager

# Suppress specific warnings
warnings.filterwarnings("ignore", message=".*torch_dtype.*is deprecated.*")
warnings.filterwarnings("ignore", message=".*GenerationMixin.*")
warnings.filterwarnings("ignore", message=".*weights_only.*")

import torch
import numpy as np
from tqdm import tqdm
from transformers import LlamaTokenizer, GenerationConfig

# Add project paths
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from LLMPruner.models.hf_llama.modeling_llama import LlamaForCausalLM
from LLMPruner.datasets.ppl_dataset import get_loaders


@dataclass
class LatencyMetrics:
    """Latency metrics for model inference"""
    ttft_ms: float  # Time to first token in milliseconds
    prefill_time_ms: float  # Prefill stage latency
    decode_time_per_token_ms: float  # Average decode time per token
    total_generation_time_ms: float  # Total generation time
    tokens_generated: int


@dataclass
class ThroughputMetrics:
    """Throughput metrics for model inference"""
    tokens_per_second: float
    prefill_tokens_per_second: float
    decode_tokens_per_second: float


@dataclass 
class MemoryMetrics:
    """Memory usage metrics"""
    model_size_mb: float
    peak_memory_mb: float
    allocated_memory_mb: float
    reserved_memory_mb: float


@dataclass
class PerplexityMetrics:
    """Perplexity metrics on evaluation datasets"""
    wikitext2_ppl: float
    ptb_ppl: float


@dataclass
class ModelInfo:
    """Basic model information"""
    name: str
    total_parameters: int
    trainable_parameters: int
    model_size_mb: float
    dtype: str


@dataclass
class GenerationQuality:
    """Generation quality metrics"""
    sample_outputs: List[Dict[str, str]]
    avg_output_length: float


@dataclass
class EvaluationResults:
    """Complete evaluation results for a model"""
    model_info: ModelInfo
    perplexity: PerplexityMetrics
    latency: LatencyMetrics
    throughput: ThroughputMetrics
    memory: MemoryMetrics
    generation_quality: GenerationQuality
    zero_shot_tasks: Optional[Dict[str, float]] = None
    timestamp: str = ""
    
    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now().isoformat()


class GPUMemoryTracker:
    """Context manager to track GPU memory usage"""
    def __init__(self, device: str = "cuda"):
        self.device = device
        self.peak_memory = 0
        self.allocated_before = 0
        self.allocated_after = 0
        
    def __enter__(self):
        if self.device != "cpu" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            self.allocated_before = torch.cuda.memory_allocated() / (1024 ** 2)
        return self
    
    def __exit__(self, *args):
        if self.device != "cpu" and torch.cuda.is_available():
            torch.cuda.synchronize()
            self.peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 2)
            self.allocated_after = torch.cuda.memory_allocated() / (1024 ** 2)


def clear_gpu_memory():
    """Clear GPU memory and cache"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()


def get_model_size_mb(model: torch.nn.Module) -> float:
    """Calculate model size in MB"""
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    return (param_size + buffer_size) / (1024 ** 2)


def get_model_info(model: torch.nn.Module, name: str) -> ModelInfo:
    """Get basic model information"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model_size = get_model_size_mb(model)
    
    # Get dtype from first parameter
    dtype = str(next(model.parameters()).dtype)
    
    return ModelInfo(
        name=name,
        total_parameters=total_params,
        trainable_parameters=trainable_params,
        model_size_mb=model_size,
        dtype=dtype
    )


@torch.no_grad()
def evaluate_perplexity(
    model: torch.nn.Module,
    tokenizer,
    datasets: List[str] = ['wikitext2'],  # Default to only wikitext2 since PTB has issues
    seq_len: int = 128,
    batch_size: int = 4,
    device: str = "cuda"
) -> PerplexityMetrics:
    """Evaluate perplexity on datasets"""
    print("\n" + "="*60)
    print("Evaluating Perplexity...")
    print("="*60)
    
    model.eval()
    results = {}
    
    for dataset in datasets:
        print(f"\nEvaluating on {dataset}...")
        try:
            _, test_loader = get_loaders(dataset, tokenizer, seq_len=seq_len, batch_size=batch_size)
            
            nlls = []
            n_samples = 0
            
            for batch in tqdm(test_loader, desc=f"PPL on {dataset}"):
                batch = batch.to(device)
                output = model(batch)
                lm_logits = output.logits
                
                shift_logits = lm_logits[:, :-1, :].contiguous()
                shift_labels = batch[:, 1:].contiguous()
                
                loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
                loss = loss_fct(
                    shift_logits.reshape(-1, shift_logits.size(-1)), 
                    shift_labels.view(-1)
                )
                nlls.append(loss)
                n_samples += batch.size(0)
            
            ppl = np.exp(torch.cat(nlls, dim=-1).mean().item())
            results[dataset] = ppl
            print(f"{dataset} PPL: {ppl:.4f}")
            
        except Exception as e:
            print(f"Warning: Could not evaluate {dataset}: {e}")
            print(f"Skipping {dataset} dataset...")
            results[dataset] = None  # Use None instead of inf to indicate skipped
    
    return PerplexityMetrics(
        wikitext2_ppl=results.get('wikitext2') if results.get('wikitext2') is not None else float('inf'),
        ptb_ppl=results.get('ptb') if results.get('ptb') is not None else float('inf')
    )


@torch.no_grad()
def measure_latency(
    model: torch.nn.Module,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 50,
    device: str = "cuda",
    num_runs: int = 3
) -> Tuple[LatencyMetrics, str]:
    """Measure latency metrics including TTFT, prefill, and decode times"""
    model.eval()
    
    input_ids = tokenizer(prompt, return_tensors="pt")['input_ids'].to(device)
    input_length = input_ids.shape[1]
    
    ttft_times = []
    prefill_times = []
    decode_times = []
    total_times = []
    tokens_generated_list = []
    generated_text = ""
    
    for run in range(num_runs):
        if device != "cpu":
            torch.cuda.synchronize()
        
        # Measure prefill (first forward pass)
        start_prefill = time.perf_counter()
        
        with torch.no_grad():
            outputs = model(input_ids, use_cache=True)
            past_key_values = outputs.past_key_values
            next_token_logits = outputs.logits[:, -1, :]
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
        
        if device != "cpu":
            torch.cuda.synchronize()
        
        end_prefill = time.perf_counter()
        prefill_time = (end_prefill - start_prefill) * 1000
        prefill_times.append(prefill_time)
        ttft_times.append(prefill_time)  # TTFT = prefill time for first token
        
        # Measure decode (subsequent tokens)
        generated_tokens = [next_token]
        current_input = next_token
        
        decode_start = time.perf_counter()
        
        for _ in range(max_new_tokens - 1):
            with torch.no_grad():
                outputs = model(
                    current_input, 
                    past_key_values=past_key_values,
                    use_cache=True
                )
                past_key_values = outputs.past_key_values
                next_token_logits = outputs.logits[:, -1, :]
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
                generated_tokens.append(next_token)
                current_input = next_token
                
                # Check for EOS
                if next_token.item() == tokenizer.eos_token_id:
                    break
        
        if device != "cpu":
            torch.cuda.synchronize()
        
        decode_end = time.perf_counter()
        decode_time = (decode_end - decode_start) * 1000
        decode_times.append(decode_time)
        
        total_time = prefill_time + decode_time
        total_times.append(total_time)
        
        tokens_generated = len(generated_tokens)
        tokens_generated_list.append(tokens_generated)
        
        # Decode generated text (last run)
        if run == num_runs - 1:
            all_tokens = torch.cat([input_ids] + generated_tokens, dim=1)
            generated_text = tokenizer.decode(all_tokens[0], skip_special_tokens=True)
    
    avg_tokens = np.mean(tokens_generated_list)
    avg_decode_time = np.mean(decode_times)
    decode_time_per_token = avg_decode_time / max(avg_tokens - 1, 1)  # -1 because first token is in prefill
    
    return LatencyMetrics(
        ttft_ms=np.mean(ttft_times),
        prefill_time_ms=np.mean(prefill_times),
        decode_time_per_token_ms=decode_time_per_token,
        total_generation_time_ms=np.mean(total_times),
        tokens_generated=int(avg_tokens)
    ), generated_text


def calculate_throughput(
    latency: LatencyMetrics,
    input_length: int
) -> ThroughputMetrics:
    """Calculate throughput metrics from latency measurements"""
    
    # Prefill throughput (input tokens / prefill time)
    prefill_tps = (input_length / latency.prefill_time_ms) * 1000
    
    # Decode throughput (generated tokens / decode time)
    decode_time_total = latency.decode_time_per_token_ms * (latency.tokens_generated - 1)
    decode_tps = ((latency.tokens_generated - 1) / max(decode_time_total, 0.001)) * 1000
    
    # Overall throughput
    total_tokens = input_length + latency.tokens_generated
    total_tps = (total_tokens / latency.total_generation_time_ms) * 1000
    
    return ThroughputMetrics(
        tokens_per_second=total_tps,
        prefill_tokens_per_second=prefill_tps,
        decode_tokens_per_second=decode_tps
    )


def measure_memory(device: str = "cuda") -> MemoryMetrics:
    """Measure current GPU memory usage"""
    if device == "cpu" or not torch.cuda.is_available():
        return MemoryMetrics(
            model_size_mb=0,
            peak_memory_mb=0,
            allocated_memory_mb=0,
            reserved_memory_mb=0
        )
    
    return MemoryMetrics(
        model_size_mb=0,  # Will be set separately
        peak_memory_mb=torch.cuda.max_memory_allocated() / (1024 ** 2),
        allocated_memory_mb=torch.cuda.memory_allocated() / (1024 ** 2),
        reserved_memory_mb=torch.cuda.memory_reserved() / (1024 ** 2)
    )


@torch.no_grad()
def manual_generate(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    max_new_tokens: int = 100,
    temperature: float = 0.7,
    top_p: float = 0.95,
    eos_token_id: int = 2
) -> torch.Tensor:
    """Manual text generation without using .generate() method"""
    generated_tokens = []
    current_input = input_ids
    past_key_values = None
    
    for _ in range(max_new_tokens):
        with torch.no_grad():
            if past_key_values is None:
                outputs = model(current_input, use_cache=True)
            else:
                outputs = model(current_input[:, -1:], past_key_values=past_key_values, use_cache=True)
            
            past_key_values = outputs.past_key_values
            next_token_logits = outputs.logits[:, -1, :] / temperature
            
            # Apply top-p (nucleus) sampling
            sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
            cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
            
            # Remove tokens with cumulative probability above threshold
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0
            
            indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
            next_token_logits[indices_to_remove] = float('-inf')
            
            # Sample from the filtered distribution
            probs = torch.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            generated_tokens.append(next_token)
            current_input = torch.cat([current_input, next_token], dim=1)
            
            # Check for EOS
            if next_token.item() == eos_token_id:
                break
    
    return current_input


@torch.no_grad()
def evaluate_generation_quality(
    model: torch.nn.Module,
    tokenizer,
    device: str = "cuda",
    max_new_tokens: int = 100,
    temperature: float = 0.7,
    top_p: float = 0.95
) -> GenerationQuality:
    """Evaluate generation quality with sample prompts"""
    print("\n" + "="*60)
    print("Evaluating Generation Quality...")
    print("="*60)
    
    model.eval()
    
    test_prompts = [
        "The meaning of life is",
        "In a groundbreaking scientific discovery,",
        "Once upon a time in a faraway land,",
        "The key principles of machine learning include",
        "Climate change is affecting our planet by",
        "To write efficient code, one should",
        "The history of artificial intelligence began",
        "A healthy lifestyle consists of"
    ]
    
    sample_outputs = []
    output_lengths = []
    
    eos_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id else 2
    
    for prompt in tqdm(test_prompts, desc="Generating samples"):
        try:
            input_ids = tokenizer(prompt, return_tensors="pt")['input_ids'].to(device)
            
            # Use manual generation instead of .generate()
            outputs = manual_generate(
                model,
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                eos_token_id=eos_token_id
            )
            
            generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
            output_length = len(tokenizer.encode(generated_text))
            
            sample_outputs.append({
                "prompt": prompt,
                "output": generated_text,
                "output_length": output_length
            })
            output_lengths.append(output_length)
            
            print(f"\nPrompt: {prompt}")
            print(f"Output: {generated_text[:200]}..." if len(generated_text) > 200 else f"Output: {generated_text}")
            
        except Exception as e:
            print(f"Error generating for prompt '{prompt[:30]}...': {e}")
            sample_outputs.append({
                "prompt": prompt,
                "output": f"Error: {str(e)}",
                "output_length": 0
            })
    
    return GenerationQuality(
        sample_outputs=sample_outputs,
        avg_output_length=np.mean(output_lengths) if output_lengths else 0
    )


def run_zero_shot_evaluation(
    model_path: str,
    tasks: List[str] = ["boolq", "piqa", "hellaswag", "winogrande", "arc_easy", "arc_challenge"],
    device: str = "cuda",
    num_fewshot: int = 0,
    limit: Optional[int] = 100  # Limit samples for faster evaluation
) -> Dict[str, float]:
    """Run zero-shot evaluation using lm-evaluation-harness"""
    print("\n" + "="*60)
    print("Running Zero-Shot Task Evaluations...")
    print("="*60)
    
    results = {}
    
    try:
        # Try to import lm_eval
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'lm-evaluation-harness'))
        from lm_eval import evaluator, tasks as lm_tasks
        
        task_names = [t for t in tasks if t in lm_tasks.ALL_TASKS]
        
        if not task_names:
            print("No valid tasks found. Skipping zero-shot evaluation.")
            return {}
        
        print(f"Evaluating on tasks: {task_names}")
        
        eval_results = evaluator.simple_evaluate(
            model="hf-causal",
            model_args=f"pretrained={model_path}",
            tasks=task_names,
            num_fewshot=num_fewshot,
            batch_size=1,
            device=device,
            limit=limit,
        )
        
        for task_name in task_names:
            if task_name in eval_results['results']:
                task_result = eval_results['results'][task_name]
                # Get accuracy or main metric
                if 'acc' in task_result:
                    results[task_name] = task_result['acc']
                elif 'acc_norm' in task_result:
                    results[task_name] = task_result['acc_norm']
                    
        print(f"Zero-shot results: {results}")
        
    except ImportError as e:
        print(f"Could not import lm_eval: {e}")
        print("Skipping zero-shot evaluation. Install lm-evaluation-harness for this feature.")
    except Exception as e:
        print(f"Error in zero-shot evaluation: {e}")
    
    return results


def load_base_model(
    model_path: str,
    device: str = "cuda",
    torch_dtype: torch.dtype = torch.float16
) -> Tuple[torch.nn.Module, any]:
    """Load the base HuggingFace model"""
    print(f"\nLoading base model from {model_path}...")
    
    tokenizer = LlamaTokenizer.from_pretrained(model_path)
    
    model = LlamaForCausalLM.from_pretrained(
        model_path,
        low_cpu_mem_usage=True,
        torch_dtype=torch_dtype,
        device_map="auto" if device != "cpu" else None,
    )
    
    if device == "cpu":
        model = model.to(device)
    
    # Set padding token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.pad_token_id
    
    model.eval()
    return model, tokenizer


def load_pruned_model(
    model_path: str,
    device: str = "cuda",
    torch_dtype: torch.dtype = torch.float16
) -> Tuple[torch.nn.Module, any]:
    """Load the pruned model from checkpoint"""
    print(f"\nLoading pruned model from {model_path}...")
    
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    
    # Check if checkpoint has the expected structure
    if isinstance(checkpoint, dict) and 'model' in checkpoint and 'tokenizer' in checkpoint:
        # Old format with model and tokenizer
        model = checkpoint['model']
        tokenizer = checkpoint['tokenizer']
    else:
        # New format: just state_dict, need to reconstruct model
        print("Loading as state_dict format...")
        from transformers import LlamaTokenizer
        
        # Get base model name from parent directory if available
        base_model = "meta-llama/Llama-2-7b-hf"  # Default
        
        # Load base model architecture
        model = LlamaForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch_dtype,
            device_map='cpu'
        )
        
        # Load state dict
        if isinstance(checkpoint, dict) and not ('model' in checkpoint or 'tokenizer' in checkpoint):
            # It's a state_dict
            model.load_state_dict(checkpoint, strict=False)
        else:
            # Might be the full checkpoint already
            pass
        
        # Load tokenizer
        tokenizer = LlamaTokenizer.from_pretrained(base_model)
    
    # Move to device
    if device != "cpu":
        model = model.half()
    model = model.to(device)
    
    # Set padding token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        if hasattr(model, 'config'):
            model.config.pad_token_id = tokenizer.pad_token_id
    
    model.eval()
    return model, tokenizer


def load_finetuned_model(
    pruned_model_path: str,
    lora_weights_path: str,
    device: str = "cuda",
    torch_dtype: torch.dtype = torch.float16
) -> Tuple[torch.nn.Module, any]:
    """Load the finetuned pruned model (base pruned model + LoRA weights merged)"""
    print(f"\nLoading finetuned model...")
    print(f"  Base pruned model: {pruned_model_path}")
    print(f"  LoRA weights: {lora_weights_path}")
    
    # First load the pruned model
    checkpoint = torch.load(pruned_model_path, map_location='cpu', weights_only=False)
    model = checkpoint['model']
    tokenizer = checkpoint['tokenizer']
    
    # Load LoRA config to get scaling factor
    lora_config_path = os.path.join(lora_weights_path, "adapter_config.json")
    lora_alpha = 16  # default
    lora_r = 8  # default
    if os.path.exists(lora_config_path):
        with open(lora_config_path, 'r') as f:
            lora_config = json.load(f)
            lora_alpha = lora_config.get('lora_alpha', 16)
            lora_r = lora_config.get('r', 8)
        print(f"  LoRA config: r={lora_r}, alpha={lora_alpha}")
    
    scaling = lora_alpha / lora_r
    print(f"  LoRA scaling factor: {scaling}")
    
    # Try to load and merge LoRA weights
    lora_adapter_path = os.path.join(lora_weights_path, "adapter_model.bin")
    if os.path.exists(lora_adapter_path):
        print(f"  Loading LoRA adapter from {lora_adapter_path}")
        lora_state_dict = torch.load(lora_adapter_path, map_location='cpu', weights_only=False)
        
        # Group LoRA A and B weights by their base layer
        lora_pairs = {}
        for key in lora_state_dict.keys():
            if '.lora_A.weight' in key:
                base_key = key.replace('.lora_A.weight', '')
                if base_key not in lora_pairs:
                    lora_pairs[base_key] = {}
                lora_pairs[base_key]['A'] = lora_state_dict[key]
            elif '.lora_B.weight' in key:
                base_key = key.replace('.lora_B.weight', '')
                if base_key not in lora_pairs:
                    lora_pairs[base_key] = {}
                lora_pairs[base_key]['B'] = lora_state_dict[key]
        
        # Merge LoRA weights into model
        # LoRA key format: base_model.model.model.layers.X.self_attn.{q,v}_proj
        # Model key format: model.layers.X.self_attn.{q,v}_proj.weight
        model_state = model.state_dict()
        merged_count = 0
        
        for lora_key, lora_weights in lora_pairs.items():
            if 'A' not in lora_weights or 'B' not in lora_weights:
                print(f"  Warning: Incomplete LoRA pair for {lora_key}")
                continue
            
            # Convert LoRA key to model key
            # base_model.model.model.layers.X.self_attn.q_proj -> model.layers.X.self_attn.q_proj.weight
            model_key = lora_key.replace('base_model.model.', '') + '.weight'
            
            if model_key in model_state:
                lora_A = lora_weights['A']  # shape: [r, in_features]
                lora_B = lora_weights['B']  # shape: [out_features, r]
                
                # Compute delta: delta_W = lora_B @ lora_A * scaling
                # lora_B: [out_features, r], lora_A: [r, in_features]
                # delta: [out_features, in_features]
                delta = (lora_B @ lora_A) * scaling
                
                # Merge: W_new = W_original + delta
                original_weight = model_state[model_key]
                original_dtype = original_weight.dtype
                
                # Ensure delta is in the same dtype
                delta = delta.to(original_dtype)
                
                model_state[model_key] = original_weight + delta
                merged_count += 1
                print(f"  ✓ Merged LoRA into {model_key}")
            else:
                print(f"  ✗ Could not find model key for {lora_key} (tried {model_key})")
        
        # Load merged state dict back into model
        model.load_state_dict(model_state)
        print(f"  Successfully merged {merged_count} LoRA weight pairs into model")
    else:
        print(f"  Warning: No LoRA adapter found at {lora_adapter_path}")
    
    # Move to device
    if device != "cpu":
        model = model.half()
    model = model.to(device)
    
    # Set padding token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        if hasattr(model, 'config'):
            model.config.pad_token_id = tokenizer.pad_token_id
    
    model.eval()
    return model, tokenizer


def evaluate_model(
    model: torch.nn.Module,
    tokenizer,
    model_name: str,
    device: str = "cuda",
    seq_len: int = 128,
    batch_size: int = 4,
    run_zero_shot: bool = False,
    model_path: Optional[str] = None
) -> EvaluationResults:
    """Run complete evaluation on a model"""
    print("\n" + "="*80)
    print(f"EVALUATING: {model_name}")
    print("="*80)
    
    # Reset memory stats
    if device != "cpu":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    
    # 1. Get model info
    print("\n[1/6] Getting model information...")
    model_info = get_model_info(model, model_name)
    print(f"  Total parameters: {model_info.total_parameters:,}")
    print(f"  Model size: {model_info.model_size_mb:.2f} MB")
    print(f"  Dtype: {model_info.dtype}")
    
    # 2. Evaluate perplexity
    print("\n[2/6] Evaluating perplexity...")
    perplexity = evaluate_perplexity(
        model, tokenizer, 
        datasets=['wikitext2', 'ptb'],
        seq_len=seq_len,
        batch_size=batch_size,
        device=device
    )
    
    # 3. Measure latency
    print("\n[3/6] Measuring latency metrics...")
    test_prompt = "The future of artificial intelligence is"
    latency, _ = measure_latency(
        model, tokenizer,
        prompt=test_prompt,
        max_new_tokens=50,
        device=device,
        num_runs=3
    )
    print(f"  TTFT: {latency.ttft_ms:.2f} ms")
    print(f"  Prefill time: {latency.prefill_time_ms:.2f} ms")
    print(f"  Decode time/token: {latency.decode_time_per_token_ms:.2f} ms")
    print(f"  Total generation time: {latency.total_generation_time_ms:.2f} ms")
    
    # 4. Calculate throughput
    print("\n[4/6] Calculating throughput...")
    input_length = len(tokenizer.encode(test_prompt))
    throughput = calculate_throughput(latency, input_length)
    print(f"  Overall: {throughput.tokens_per_second:.2f} tokens/sec")
    print(f"  Prefill: {throughput.prefill_tokens_per_second:.2f} tokens/sec")
    print(f"  Decode: {throughput.decode_tokens_per_second:.2f} tokens/sec")
    
    # 5. Measure memory
    print("\n[5/6] Measuring memory usage...")
    memory = measure_memory(device)
    memory.model_size_mb = model_info.model_size_mb
    print(f"  Peak memory: {memory.peak_memory_mb:.2f} MB")
    print(f"  Allocated memory: {memory.allocated_memory_mb:.2f} MB")
    
    # 6. Evaluate generation quality
    print("\n[6/6] Evaluating generation quality...")
    generation_quality = evaluate_generation_quality(
        model, tokenizer, device,
        max_new_tokens=100
    )
    
    # 7. Zero-shot evaluation (optional)
    zero_shot_results = None
    if run_zero_shot and model_path:
        zero_shot_results = run_zero_shot_evaluation(model_path, device=device)
    
    return EvaluationResults(
        model_info=model_info,
        perplexity=perplexity,
        latency=latency,
        throughput=throughput,
        memory=memory,
        generation_quality=generation_quality,
        zero_shot_tasks=zero_shot_results
    )


def generate_comparison_report(
    base_results: EvaluationResults,
    pruned_results: EvaluationResults,
    output_dir: str
) -> Dict[str, Any]:
    """Generate comparison report between base and pruned models"""
    
    comparison = {
        "evaluation_timestamp": datetime.now().isoformat(),
        "base_model": {
            "name": base_results.model_info.name,
            "parameters": base_results.model_info.total_parameters,
            "size_mb": base_results.model_info.model_size_mb,
        },
        "pruned_model": {
            "name": pruned_results.model_info.name,
            "parameters": pruned_results.model_info.total_parameters,
            "size_mb": pruned_results.model_info.model_size_mb,
        },
        "compression_metrics": {
            "parameter_reduction_ratio": 1 - (pruned_results.model_info.total_parameters / base_results.model_info.total_parameters),
            "size_reduction_ratio": 1 - (pruned_results.model_info.model_size_mb / base_results.model_info.model_size_mb),
            "parameters_removed": base_results.model_info.total_parameters - pruned_results.model_info.total_parameters,
            "size_saved_mb": base_results.model_info.model_size_mb - pruned_results.model_info.model_size_mb,
        },
        "perplexity_comparison": {
            "wikitext2": {
                "base": base_results.perplexity.wikitext2_ppl,
                "pruned": pruned_results.perplexity.wikitext2_ppl,
                "change": pruned_results.perplexity.wikitext2_ppl - base_results.perplexity.wikitext2_ppl,
                "change_percent": ((pruned_results.perplexity.wikitext2_ppl - base_results.perplexity.wikitext2_ppl) / base_results.perplexity.wikitext2_ppl) * 100
            },
            "ptb": {
                "base": base_results.perplexity.ptb_ppl,
                "pruned": pruned_results.perplexity.ptb_ppl,
                "change": pruned_results.perplexity.ptb_ppl - base_results.perplexity.ptb_ppl,
                "change_percent": ((pruned_results.perplexity.ptb_ppl - base_results.perplexity.ptb_ppl) / base_results.perplexity.ptb_ppl) * 100
            }
        },
        "latency_comparison": {
            "ttft_ms": {
                "base": base_results.latency.ttft_ms,
                "pruned": pruned_results.latency.ttft_ms,
                "speedup": base_results.latency.ttft_ms / pruned_results.latency.ttft_ms if pruned_results.latency.ttft_ms > 0 else 0
            },
            "prefill_time_ms": {
                "base": base_results.latency.prefill_time_ms,
                "pruned": pruned_results.latency.prefill_time_ms,
                "speedup": base_results.latency.prefill_time_ms / pruned_results.latency.prefill_time_ms if pruned_results.latency.prefill_time_ms > 0 else 0
            },
            "decode_time_per_token_ms": {
                "base": base_results.latency.decode_time_per_token_ms,
                "pruned": pruned_results.latency.decode_time_per_token_ms,
                "speedup": base_results.latency.decode_time_per_token_ms / pruned_results.latency.decode_time_per_token_ms if pruned_results.latency.decode_time_per_token_ms > 0 else 0
            },
            "total_generation_time_ms": {
                "base": base_results.latency.total_generation_time_ms,
                "pruned": pruned_results.latency.total_generation_time_ms,
                "speedup": base_results.latency.total_generation_time_ms / pruned_results.latency.total_generation_time_ms if pruned_results.latency.total_generation_time_ms > 0 else 0
            }
        },
        "throughput_comparison": {
            "tokens_per_second": {
                "base": base_results.throughput.tokens_per_second,
                "pruned": pruned_results.throughput.tokens_per_second,
                "improvement": pruned_results.throughput.tokens_per_second / base_results.throughput.tokens_per_second if base_results.throughput.tokens_per_second > 0 else 0
            },
            "prefill_tokens_per_second": {
                "base": base_results.throughput.prefill_tokens_per_second,
                "pruned": pruned_results.throughput.prefill_tokens_per_second,
                "improvement": pruned_results.throughput.prefill_tokens_per_second / base_results.throughput.prefill_tokens_per_second if base_results.throughput.prefill_tokens_per_second > 0 else 0
            },
            "decode_tokens_per_second": {
                "base": base_results.throughput.decode_tokens_per_second,
                "pruned": pruned_results.throughput.decode_tokens_per_second,
                "improvement": pruned_results.throughput.decode_tokens_per_second / base_results.throughput.decode_tokens_per_second if base_results.throughput.decode_tokens_per_second > 0 else 0
            }
        },
        "memory_comparison": {
            "model_size_mb": {
                "base": base_results.memory.model_size_mb,
                "pruned": pruned_results.memory.model_size_mb,
                "reduction": base_results.memory.model_size_mb - pruned_results.memory.model_size_mb
            },
            "peak_memory_mb": {
                "base": base_results.memory.peak_memory_mb,
                "pruned": pruned_results.memory.peak_memory_mb,
                "reduction": base_results.memory.peak_memory_mb - pruned_results.memory.peak_memory_mb
            }
        },
        "generation_quality": {
            "base_avg_output_length": base_results.generation_quality.avg_output_length,
            "pruned_avg_output_length": pruned_results.generation_quality.avg_output_length
        }
    }
    
    # Add zero-shot comparison if available
    if base_results.zero_shot_tasks and pruned_results.zero_shot_tasks:
        comparison["zero_shot_comparison"] = {}
        all_tasks = set(base_results.zero_shot_tasks.keys()) | set(pruned_results.zero_shot_tasks.keys())
        for task in all_tasks:
            base_acc = base_results.zero_shot_tasks.get(task, 0)
            pruned_acc = pruned_results.zero_shot_tasks.get(task, 0)
            comparison["zero_shot_comparison"][task] = {
                "base": base_acc,
                "pruned": pruned_acc,
                "change": pruned_acc - base_acc
            }
    
    return comparison


def print_comparison_summary(comparison: Dict[str, Any]):
    """Print a formatted summary of the comparison"""
    print("\n" + "="*80)
    print("EVALUATION COMPARISON SUMMARY")
    print("="*80)
    
    print("\n📊 MODEL SIZE COMPARISON:")
    print("-"*40)
    comp = comparison["compression_metrics"]
    print(f"  Parameter Reduction: {comp['parameter_reduction_ratio']*100:.2f}%")
    print(f"  Size Reduction: {comp['size_reduction_ratio']*100:.2f}%")
    print(f"  Parameters Removed: {comp['parameters_removed']:,}")
    print(f"  Size Saved: {comp['size_saved_mb']:.2f} MB")
    
    print("\n📈 PERPLEXITY COMPARISON (lower is better):")
    print("-"*40)
    ppl = comparison["perplexity_comparison"]
    print(f"  WikiText-2:")
    print(f"    Base: {ppl['wikitext2']['base']:.4f}")
    print(f"    Pruned: {ppl['wikitext2']['pruned']:.4f}")
    print(f"    Change: {ppl['wikitext2']['change_percent']:+.2f}%")
    print(f"  PTB:")
    print(f"    Base: {ppl['ptb']['base']:.4f}")
    print(f"    Pruned: {ppl['ptb']['pruned']:.4f}")
    print(f"    Change: {ppl['ptb']['change_percent']:+.2f}%")
    
    print("\n⚡ LATENCY COMPARISON:")
    print("-"*40)
    lat = comparison["latency_comparison"]
    print(f"  Time to First Token (TTFT):")
    print(f"    Base: {lat['ttft_ms']['base']:.2f} ms | Pruned: {lat['ttft_ms']['pruned']:.2f} ms | Speedup: {lat['ttft_ms']['speedup']:.2f}x")
    print(f"  Prefill Time:")
    print(f"    Base: {lat['prefill_time_ms']['base']:.2f} ms | Pruned: {lat['prefill_time_ms']['pruned']:.2f} ms | Speedup: {lat['prefill_time_ms']['speedup']:.2f}x")
    print(f"  Decode Time/Token:")
    print(f"    Base: {lat['decode_time_per_token_ms']['base']:.2f} ms | Pruned: {lat['decode_time_per_token_ms']['pruned']:.2f} ms | Speedup: {lat['decode_time_per_token_ms']['speedup']:.2f}x")
    
    print("\n🚀 THROUGHPUT COMPARISON:")
    print("-"*40)
    thr = comparison["throughput_comparison"]
    print(f"  Overall Tokens/sec:")
    print(f"    Base: {thr['tokens_per_second']['base']:.2f} | Pruned: {thr['tokens_per_second']['pruned']:.2f} | Improvement: {thr['tokens_per_second']['improvement']:.2f}x")
    print(f"  Decode Tokens/sec:")
    print(f"    Base: {thr['decode_tokens_per_second']['base']:.2f} | Pruned: {thr['decode_tokens_per_second']['pruned']:.2f} | Improvement: {thr['decode_tokens_per_second']['improvement']:.2f}x")
    
    print("\n💾 MEMORY COMPARISON:")
    print("-"*40)
    mem = comparison["memory_comparison"]
    print(f"  Peak Memory:")
    print(f"    Base: {mem['peak_memory_mb']['base']:.2f} MB | Pruned: {mem['peak_memory_mb']['pruned']:.2f} MB | Saved: {mem['peak_memory_mb']['reduction']:.2f} MB")
    
    if "zero_shot_comparison" in comparison:
        print("\n🎯 ZERO-SHOT TASK COMPARISON:")
        print("-"*40)
        for task, results in comparison["zero_shot_comparison"].items():
            print(f"  {task}:")
            print(f"    Base: {results['base']*100:.2f}% | Pruned: {results['pruned']*100:.2f}% | Change: {results['change']*100:+.2f}%")
    
    print("\n" + "="*80)


def save_results(
    base_results: EvaluationResults,
    pruned_results: EvaluationResults,
    comparison: Dict[str, Any],
    output_dir: str
):
    """Save all evaluation results to files"""
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Helper function to convert dataclass to dict
    def to_dict(obj):
        if hasattr(obj, '__dataclass_fields__'):
            return {k: to_dict(v) for k, v in asdict(obj).items()}
        elif isinstance(obj, dict):
            return {k: to_dict(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [to_dict(i) for i in obj]
        else:
            return obj
    
    # Save base model results
    base_path = os.path.join(output_dir, f"base_model_results_{timestamp}.json")
    with open(base_path, 'w') as f:
        json.dump(to_dict(base_results), f, indent=2, default=str)
    print(f"\nSaved base model results to: {base_path}")
    
    # Save pruned model results
    pruned_path = os.path.join(output_dir, f"pruned_model_results_{timestamp}.json")
    with open(pruned_path, 'w') as f:
        json.dump(to_dict(pruned_results), f, indent=2, default=str)
    print(f"Saved pruned model results to: {pruned_path}")
    
    # Save comparison
    comparison_path = os.path.join(output_dir, f"comparison_report_{timestamp}.json")
    with open(comparison_path, 'w') as f:
        json.dump(comparison, f, indent=2, default=str)
    print(f"Saved comparison report to: {comparison_path}")
    
    # Save human-readable summary
    summary_path = os.path.join(output_dir, f"summary_{timestamp}.txt")
    with open(summary_path, 'w') as f:
        f.write("="*80 + "\n")
        f.write("LLM PRUNING EVALUATION SUMMARY\n")
        f.write("="*80 + "\n\n")
        f.write(f"Evaluation Date: {datetime.now().isoformat()}\n\n")
        
        f.write("BASE MODEL:\n")
        f.write(f"  Name: {base_results.model_info.name}\n")
        f.write(f"  Parameters: {base_results.model_info.total_parameters:,}\n")
        f.write(f"  Size: {base_results.model_info.model_size_mb:.2f} MB\n\n")
        
        f.write("PRUNED MODEL:\n")
        f.write(f"  Name: {pruned_results.model_info.name}\n")
        f.write(f"  Parameters: {pruned_results.model_info.total_parameters:,}\n")
        f.write(f"  Size: {pruned_results.model_info.model_size_mb:.2f} MB\n\n")
        
        f.write("COMPRESSION RESULTS:\n")
        f.write(f"  Parameter Reduction: {comparison['compression_metrics']['parameter_reduction_ratio']*100:.2f}%\n")
        f.write(f"  Size Reduction: {comparison['compression_metrics']['size_reduction_ratio']*100:.2f}%\n\n")
        
        f.write("PERPLEXITY:\n")
        f.write(f"  WikiText-2: {base_results.perplexity.wikitext2_ppl:.4f} -> {pruned_results.perplexity.wikitext2_ppl:.4f} ({comparison['perplexity_comparison']['wikitext2']['change_percent']:+.2f}%)\n")
        f.write(f"  PTB: {base_results.perplexity.ptb_ppl:.4f} -> {pruned_results.perplexity.ptb_ppl:.4f} ({comparison['perplexity_comparison']['ptb']['change_percent']:+.2f}%)\n\n")
        
        f.write("LATENCY SPEEDUPS:\n")
        f.write(f"  TTFT: {comparison['latency_comparison']['ttft_ms']['speedup']:.2f}x\n")
        f.write(f"  Decode/token: {comparison['latency_comparison']['decode_time_per_token_ms']['speedup']:.2f}x\n\n")
        
        f.write("THROUGHPUT:\n")
        f.write(f"  Base: {base_results.throughput.tokens_per_second:.2f} tokens/sec\n")
        f.write(f"  Pruned: {pruned_results.throughput.tokens_per_second:.2f} tokens/sec\n")
        f.write(f"  Improvement: {comparison['throughput_comparison']['tokens_per_second']['improvement']:.2f}x\n")
    
    print(f"Saved summary to: {summary_path}")


def main():
    parser = argparse.ArgumentParser(description='Comprehensive LLM Evaluation Script')
    
    # Model paths
    parser.add_argument('--base_model', type=str, default="meta-llama/Llama-2-7b-hf",
                        help='Path or name of the base model')
    parser.add_argument('--pruned_model_path', type=str, 
                        default="prune_log/llama2_7b_pruned/pytorch_model.bin",
                        help='Path to the pruned model checkpoint')
    parser.add_argument('--finetuned_model_path', type=str,
                        default="prune_log/llama2_7b_pruned_finetuned",
                        help='Path to the finetuned pruned model directory')
    
    # Output settings
    parser.add_argument('--output_dir', type=str, default="evaluation_results",
                        help='Directory to save evaluation results')
    
    # Evaluation settings
    parser.add_argument('--device', type=str, default="cuda",
                        help='Device to run evaluation on')
    parser.add_argument('--seq_len', type=int, default=128,
                        help='Sequence length for perplexity evaluation')
    parser.add_argument('--batch_size', type=int, default=4,
                        help='Batch size for perplexity evaluation')
    parser.add_argument('--run_zero_shot', action='store_true',
                        help='Run zero-shot task evaluations (requires lm-evaluation-harness)')
    parser.add_argument('--skip_base', action='store_true',
                        help='Skip base model evaluation (use cached results)')
    parser.add_argument('--skip_pruned', action='store_true',
                        help='Skip pruned model evaluation (use cached results)')
    parser.add_argument('--skip_finetuned', action='store_true',
                        help='Skip finetuned model evaluation')
    
    args = parser.parse_args()
    
    print("\n" + "="*80)
    print("COMPREHENSIVE LLM EVALUATION")
    print("="*80)
    print(f"\nBase Model: {args.base_model}")
    print(f"Pruned Model: {args.pruned_model_path}")
    print(f"Finetuned Model: {args.finetuned_model_path}")
    print(f"Device: {args.device}")
    print(f"Output Directory: {args.output_dir}")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    base_results = None
    pruned_results = None
    finetuned_results = None
    
    # ========================================
    # EVALUATE BASE MODEL
    # ========================================
    print("\n" + "#"*80)
    print("# PHASE 1: BASE MODEL EVALUATION")
    print("#"*80)
    
    if not args.skip_base:
        # Load base model
        base_model, base_tokenizer = load_base_model(
            args.base_model,
            device=args.device
        )
        
        # Evaluate base model
        base_results = evaluate_model(
            base_model,
            base_tokenizer,
            model_name=f"Base ({args.base_model})",
            device=args.device,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            run_zero_shot=args.run_zero_shot,
            model_path=args.base_model
        )
        
        # Clear GPU memory
        print("\nClearing GPU memory...")
        del base_model
        del base_tokenizer
        clear_gpu_memory()
        print("GPU memory cleared.")
    else:
        print("Skipping base model evaluation (--skip_base flag set)")
    
    # ========================================
    # EVALUATE PRUNED MODEL
    # ========================================
    print("\n" + "#"*80)
    print("# PHASE 2: PRUNED MODEL EVALUATION")
    print("#"*80)
    
    if not args.skip_pruned:
        # Check if pruned model exists
        if not os.path.exists(args.pruned_model_path):
            print(f"Error: Pruned model not found at {args.pruned_model_path}")
            print("Please run the pruning script first or provide correct path.")
        else:
            # Load pruned model
            pruned_model, pruned_tokenizer = load_pruned_model(
                args.pruned_model_path,
                device=args.device
            )
            
            # Evaluate pruned model
            pruned_results = evaluate_model(
                pruned_model,
                pruned_tokenizer,
                model_name=f"Pruned ({args.pruned_model_path})",
                device=args.device,
                seq_len=args.seq_len,
                batch_size=args.batch_size,
                run_zero_shot=args.run_zero_shot,
                model_path=args.pruned_model_path
            )
            
            # Clear GPU memory
            print("\nClearing GPU memory...")
            del pruned_model
            del pruned_tokenizer
            clear_gpu_memory()
            print("GPU memory cleared.")
    else:
        print("Skipping pruned model evaluation (--skip_pruned flag set)")
    
    # ========================================
    # EVALUATE FINETUNED MODEL
    # ========================================
    print("\n" + "#"*80)
    print("# PHASE 3: FINETUNED MODEL EVALUATION")
    print("#"*80)
    
    if not args.skip_finetuned:
        # Check if finetuned model exists
        if not os.path.exists(args.finetuned_model_path):
            print(f"Warning: Finetuned model not found at {args.finetuned_model_path}")
            print("Skipping finetuned model evaluation.")
        else:
            # Load finetuned model
            finetuned_model, finetuned_tokenizer = load_finetuned_model(
                args.pruned_model_path,
                args.finetuned_model_path,
                device=args.device
            )
            
            # Evaluate finetuned model
            finetuned_results = evaluate_model(
                finetuned_model,
                finetuned_tokenizer,
                model_name=f"Finetuned ({args.finetuned_model_path})",
                device=args.device,
                seq_len=args.seq_len,
                batch_size=args.batch_size,
                run_zero_shot=args.run_zero_shot,
                model_path=args.finetuned_model_path
            )
            
            # Clear GPU memory
            print("\nClearing GPU memory...")
            del finetuned_model
            del finetuned_tokenizer
            clear_gpu_memory()
            print("GPU memory cleared.")
    else:
        print("Skipping finetuned model evaluation (--skip_finetuned flag set)")
    
    # ========================================
    # GENERATE COMPARISON REPORT
    # ========================================
    print("\n" + "#"*80)
    print("# PHASE 4: GENERATING COMPARISON REPORT")
    print("#"*80)
    
    if base_results and pruned_results:
        comparison = generate_comparison_report(
            base_results,
            pruned_results,
            args.output_dir
        )
        
        # Print summary
        print_comparison_summary(comparison)
        
        # Save all results
        save_results(base_results, pruned_results, comparison, args.output_dir)
        
        # If finetuned results available, also compare with that
        if finetuned_results:
            print("\n" + "="*80)
            print("FINETUNED MODEL COMPARISON")
            print("="*80)
            
            finetuned_comparison = generate_comparison_report(
                base_results,
                finetuned_results,
                args.output_dir
            )
            
            print("\n📊 FINETUNED vs BASE COMPARISON:")
            print("-"*40)
            ppl = finetuned_comparison["perplexity_comparison"]
            print(f"  WikiText-2 PPL: Base={ppl['wikitext2']['base']:.4f}, Finetuned={ppl['wikitext2']['pruned']:.4f}, Change={ppl['wikitext2']['change_percent']:+.2f}%")
            
            # Save finetuned results
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            finetuned_path = os.path.join(args.output_dir, f"finetuned_model_results_{timestamp}.json")
            
            def to_dict(obj):
                if hasattr(obj, '__dataclass_fields__'):
                    return {k: to_dict(v) for k, v in asdict(obj).items()}
                elif isinstance(obj, dict):
                    return {k: to_dict(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [to_dict(i) for i in obj]
                else:
                    return obj
            
            with open(finetuned_path, 'w') as f:
                json.dump(to_dict(finetuned_results), f, indent=2, default=str)
            print(f"\nSaved finetuned model results to: {finetuned_path}")
            
            # Save finetuned comparison
            finetuned_comp_path = os.path.join(args.output_dir, f"finetuned_comparison_{timestamp}.json")
            with open(finetuned_comp_path, 'w') as f:
                json.dump(finetuned_comparison, f, indent=2, default=str)
            print(f"Saved finetuned comparison to: {finetuned_comp_path}")
            
            # Print comparison of all three models
            print("\n" + "="*80)
            print("THREE-WAY COMPARISON SUMMARY")
            print("="*80)
            print("\n📈 PERPLEXITY (WikiText-2):")
            print(f"  Base:      {base_results.perplexity.wikitext2_ppl:.4f}")
            print(f"  Pruned:    {pruned_results.perplexity.wikitext2_ppl:.4f} ({((pruned_results.perplexity.wikitext2_ppl - base_results.perplexity.wikitext2_ppl) / base_results.perplexity.wikitext2_ppl * 100):+.2f}% vs base)")
            print(f"  Finetuned: {finetuned_results.perplexity.wikitext2_ppl:.4f} ({((finetuned_results.perplexity.wikitext2_ppl - base_results.perplexity.wikitext2_ppl) / base_results.perplexity.wikitext2_ppl * 100):+.2f}% vs base)")
            
            print("\n🚀 THROUGHPUT (tokens/sec):")
            print(f"  Base:      {base_results.throughput.tokens_per_second:.2f}")
            print(f"  Pruned:    {pruned_results.throughput.tokens_per_second:.2f} ({pruned_results.throughput.tokens_per_second / base_results.throughput.tokens_per_second:.2f}x)")
            print(f"  Finetuned: {finetuned_results.throughput.tokens_per_second:.2f} ({finetuned_results.throughput.tokens_per_second / base_results.throughput.tokens_per_second:.2f}x)")
            
            print("\n💾 MODEL SIZE (MB):")
            print(f"  Base:      {base_results.model_info.model_size_mb:.2f}")
            print(f"  Pruned:    {pruned_results.model_info.model_size_mb:.2f} ({(1 - pruned_results.model_info.model_size_mb / base_results.model_info.model_size_mb) * 100:.1f}% reduction)")
            print(f"  Finetuned: {finetuned_results.model_info.model_size_mb:.2f} ({(1 - finetuned_results.model_info.model_size_mb / base_results.model_info.model_size_mb) * 100:.1f}% reduction)")
    else:
        print("\nCannot generate comparison - missing base or pruned results.")
        
        # Helper function to convert dataclass to dict
        def to_dict(obj):
            if hasattr(obj, '__dataclass_fields__'):
                return {k: to_dict(v) for k, v in asdict(obj).items()}
            elif isinstance(obj, dict):
                return {k: to_dict(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [to_dict(i) for i in obj]
            else:
                return obj
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        if base_results:
            print("Only base model results available.")
            base_path = os.path.join(args.output_dir, f"base_model_results_{timestamp}.json")
            with open(base_path, 'w') as f:
                json.dump(to_dict(base_results), f, indent=2, default=str)
            print(f"Saved base model results to: {base_path}")
            
        if pruned_results:
            print("Only pruned model results available.")
            # Save pruned results even without base
            pruned_path = os.path.join(args.output_dir, f"pruned_model_results_{timestamp}.json")
            with open(pruned_path, 'w') as f:
                json.dump(to_dict(pruned_results), f, indent=2, default=str)
            print(f"Saved pruned model results to: {pruned_path}")
            
        if finetuned_results:
            print("Only finetuned model results available.")
            # Save finetuned results even without base
            finetuned_path = os.path.join(args.output_dir, f"finetuned_model_results_{timestamp}.json")
            with open(finetuned_path, 'w') as f:
                json.dump(to_dict(finetuned_results), f, indent=2, default=str)
            print(f"Saved finetuned model results to: {finetuned_path}")
    
    print("\n" + "="*80)
    print("EVALUATION COMPLETE")
    print("="*80)


if __name__ == "__main__":
    main()
