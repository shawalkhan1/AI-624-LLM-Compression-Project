import os
import gc
import sys
import time
import json
import copy
import random
import argparse
from typing import Tuple

import torch
import numpy as np
from transformers import LlamaTokenizer, GenerationConfig, LlamaConfig
from LLMPruner.models.hf_llama.modeling_llama import LlamaForCausalLM, LlamaRMSNorm, LlamaAttention, LlamaMLP

import LLMPruner.torch_pruning as tp 
from LLMPruner.pruner import hf_llama_pruner as llama_pruner
from LLMPruner.utils.logger import LoggerWithDepth
from LLMPruner.evaluator.ppl import PPLMetric
from LLMPruner.datasets.example_samples import get_examples
from LLMPruner.templates.prompts import prompts

def unstructured_magnitude_prune(model, pruning_ratio, p=2):
    """
    Perform unstructured magnitude-based pruning by zeroing out weights.
    This keeps the architecture intact - no neurons are removed, just set to zero.
    Memory-optimized version for 24GB VRAM.
    
    Args:
        model: The model to prune
        pruning_ratio: Fraction of weights to zero out (e.g., 0.15 for 15%)
        p: Norm to use (2 for L2, 1 for L1)
    
    Returns:
        Number of parameters zeroed out
    """
    print(f"\nPerforming unstructured L{p} magnitude pruning with {pruning_ratio*100}% sparsity...")
    print("Architecture will remain unchanged - weights will be zeroed, not removed.\n")
    
    # Collect all weights
    all_weights = []
    
    for name, param in model.named_parameters():
        # Only prune weight matrices, skip biases and embeddings
        if 'weight' in name and param.dim() >= 2:
            # Skip embedding layers to maintain compatibility
            if 'embed' not in name and 'lm_head' not in name:
                all_weights.append((name, param))
                print(f"Including layer: {name}, shape: {param.shape}, elements: {param.numel()}")
    
    # Calculate total number of parameters
    total_params = sum(param.numel() for _, param in all_weights)
    k = int(total_params * pruning_ratio)
    
    print(f"\nTotal parameters to prune: {total_params}")
    print(f"Parameters to zero out: {k} ({pruning_ratio*100:.2f}%)")
    
    # Memory-efficient threshold calculation using random sampling
    print("Calculating threshold value via sampling...")
    sample_size = min(10000000, total_params // 10)  # Sample 10M weights or 10% of total
    print(f"Sampling {sample_size} weights to estimate threshold...")
    
    sampled_magnitudes = []
    samples_per_layer = max(1, sample_size // len(all_weights))
    
    for name, param in all_weights:
        # Sample random indices from this layer
        n_samples = min(samples_per_layer, param.numel())
        if n_samples < param.numel():
            # Random sampling
            flat_param = param.data.flatten()
            indices = torch.randperm(flat_param.numel(), device=param.device)[:n_samples]
            samples = flat_param[indices].abs().pow(p).float().cpu()
        else:
            # Take all if layer is small
            samples = param.data.abs().flatten().pow(p).float().cpu()
        
        sampled_magnitudes.append(samples)
    
    # Concatenate samples and find threshold
    all_samples = torch.cat(sampled_magnitudes)
    estimated_threshold = torch.quantile(all_samples, pruning_ratio).item()
    
    print(f"Estimated threshold value: {estimated_threshold:.6f}")
    print(f"Sampled {len(all_samples)} values")
    
    del sampled_magnitudes, all_samples
    torch.cuda.empty_cache()
    
    print("Applying pruning layer by layer...\n")
    
    # Apply pruning layer by layer to save memory
    total_zeroed = 0
    for name, param in all_weights:
        # Process in chunks if layer is too large
        chunk_size = 50_000_000  # Process 50M parameters at a time
        param_flat = param.data.view(-1)
        
        if param_flat.numel() > chunk_size:
            # Process large layers in chunks
            zeroed = 0
            for i in range(0, param_flat.numel(), chunk_size):
                end_idx = min(i + chunk_size, param_flat.numel())
                chunk = param_flat[i:end_idx]
                magnitude = chunk.abs().pow(p)
                mask = magnitude >= estimated_threshold
                chunk.mul_(mask.float())
                zeroed += (~mask).sum().item()
                del magnitude, mask
        else:
            # Process smaller layers normally
            magnitude = param.data.abs().pow(p)
            mask = magnitude >= estimated_threshold
            param.data.mul_(mask.float())
            zeroed = (~mask).sum().item()
            del magnitude, mask
        
        total_zeroed += zeroed
        sparsity = (zeroed / param.numel()) * 100
        print(f"Pruned {name}: {zeroed}/{param.numel()} weights zeroed ({sparsity:.2f}% sparse)")
        
        torch.cuda.empty_cache()
    
    actual_sparsity = (total_zeroed / total_params) * 100
    print(f"\nTotal weights zeroed: {total_zeroed}/{total_params} ({actual_sparsity:.2f}%)")
    return total_zeroed

def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
def main(args):
    set_random_seed(args.seed)

    logger = LoggerWithDepth(
        env_name="{}".format(args.save_ckpt_log_name), 
        config=args.__dict__,
        root_dir='prune_log',
        setup_sublogger=True
    )

    tokenizer = LlamaTokenizer.from_pretrained(args.base_model)
    model = LlamaForCausalLM.from_pretrained(
        args.base_model,
        low_cpu_mem_usage=True if args.torch_version >=1.9 else False
    )
    if args.device != "cpu":
        model.half()
    model.to(args.device)

    if args.test_before_train:
        logger.log("\n==================Generation Results before Pruning================\n")
        model.eval()
        with torch.no_grad():
            for prompt in prompts:
                input_ids = tokenizer(prompt, return_tensors="pt")['input_ids'].to(args.device)

                generation_output = model.generate(
                    input_ids=input_ids,
                    do_sample=True,
                    top_k=50,
                    max_length=args.max_seq_len,
                    top_p=args.top_p,
                    temperature=args.temperature,
                )
                
                result = tokenizer.decode(generation_output[0])
                logger.log(result)
    
        # Skip PPL evaluation due to dataset compatibility issues
        # ppl = PPLMetric(model, tokenizer, ['wikitext2', 'ptb'], args.max_seq_len, device=args.device)
        # logger.log("PPL before pruning: {}".format(ppl))

    # Store original parameter count
    before_pruning_parameters = sum(p.numel() for p in model.parameters())
    logger.log("Total parameters before pruning: {}".format(before_pruning_parameters))
    
    # Calculate non-zero parameters before pruning
    nonzero_before = sum((p != 0).sum().item() for p in model.parameters())
    logger.log("Non-zero parameters before pruning: {}".format(nonzero_before))

    # Perform unstructured magnitude-based pruning (zeros out weights, doesn't remove them)
    pruner_type = args.pruner_type.lower()
    if pruner_type == 'l2':
        p_norm = 2
    elif pruner_type == 'l1':
        p_norm = 1
    else:
        raise ValueError(f"Only 'l1' and 'l2' pruning methods are supported for unstructured pruning. Got: {pruner_type}")
    
    logger.log(f"Using {pruner_type.upper()} magnitude-based unstructured pruning...")
    logger.log(f"Pruning ratio: {args.pruning_ratio * 100}%")
    logger.log("Note: Architecture remains unchanged - weights are zeroed, not removed.")
    
    # Apply pruning
    zeroed_params = unstructured_magnitude_prune(model, args.pruning_ratio, p=p_norm)
    
    # Calculate statistics after pruning
    after_pruning_parameters = sum(p.numel() for p in model.parameters())
    nonzero_after = sum((p != 0).sum().item() for p in model.parameters())
    actual_sparsity = (nonzero_before - nonzero_after) / nonzero_before * 100
    
    logger.log("\n" + "="*70)
    logger.log("Pruning Statistics:")
    logger.log("="*70)
    logger.log(f"Total parameters before: {before_pruning_parameters}")
    logger.log(f"Total parameters after:  {after_pruning_parameters}")
    logger.log(f"Architecture preserved:   {before_pruning_parameters == after_pruning_parameters}")
    logger.log(f"Non-zero params before:  {nonzero_before}")
    logger.log(f"Non-zero params after:   {nonzero_after}")
    logger.log(f"Actual sparsity:         {actual_sparsity:.2f}%")
    logger.log("="*70 + "\n")
    
    gc.collect()
    torch.cuda.empty_cache()

    # Save the pruned model
    if args.save_model:
        logger.log("Saving pruned model...")
        model.half()
        
        # Save model in standard format (compatible with llama.cpp)
        model.save_pretrained(args.save_model_path)
        tokenizer.save_pretrained(args.save_model_path)
        
        logger.log(f"Model saved to: {args.save_model_path}")
        logger.log("Model is in standard HuggingFace format, compatible with llama.cpp conversion tools.")
    
    if args.eval_device != "cpu":
        model.half()
    model.to(args.eval_device)

    model.config.pad_token_id = tokenizer.pad_token_id = 0 
    model.config.bos_token_id = 1
    model.config.eos_token_id = 2

    if args.test_after_train:
        logger.log("\n==================Generation Results After Pruning================\n")
        
        model.eval()
        with torch.no_grad():
            for prompt in prompts:
                input_ids = tokenizer(prompt, return_tensors="pt")['input_ids'].to(args.eval_device)

                generation_output = model.generate(
                    input_ids=input_ids,
                    do_sample=True,
                    top_k=50,
                    max_length=args.max_seq_len,
                    top_p=args.top_p,
                    temperature=args.temperature,
                )
                
                result = tokenizer.decode(generation_output[0])
                logger.log(result)
        
        logger.log("\n==================Finish================\n")
    
    # Skip PPL evaluation due to dataset compatibility issues
    # ppl = PPLMetric(model, tokenizer, ['wikitext2', 'ptb'], args.max_seq_len, device=args.eval_device)
    # logger.log("PPL after pruning: {}".format(ppl))
    logger.log("Pruning completed successfully!")
    logger.log("Memory Requirement: {} MiB\n".format(torch.cuda.memory_allocated()/1024/1024))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Unstructured Magnitude Pruning for LLaMA (huggingface version)')

    # argument for parsing
    parser.add_argument('--base_model', type=str, default="meta-llama/Llama-2-7b-hf", help='base model name')
    parser.add_argument('--save_ckpt_log_name', type=str, default="llama2_7b_unstructured_prune", help='the name for the log directory')
    parser.add_argument('--pruning_ratio', type=float, default=0.15, help='pruning ratio (fraction of weights to zero out, e.g., 0.15 for 15%%)')
    parser.add_argument('--pruner_type', type=str, default='l2', help='pruner type: l1 or l2')

    # argument for generation
    parser.add_argument('--temperature', type=float, default=1.0, help='temperature')
    parser.add_argument('--top_p', type=float, default=0.95, help='top p')
    parser.add_argument('--max_seq_len', type=int, default=128, help='max sequence length')

    # general argument
    parser.add_argument('--device', type=str, default="cuda", help='device')
    parser.add_argument('--test_before_train', action='store_true', help='whether test before train')
    parser.add_argument('--eval_device', type=str, default="cuda", help='eval device')
    parser.add_argument('--test_after_train', action='store_true', help='whether test after train')

    parser.add_argument('--seed', type=int, default=42, help='seed')
    parser.add_argument('--save_model', action='store_true', help='if save model')
    parser.add_argument('--save_model_path', type=str, default="./pruned_model", help='path to save the pruned model')
    args = parser.parse_args()

    torch_version = float('.'.join(torch.__version__.split('.')[:2]))
    args.torch_version = torch_version
    main(args)
