#!/usr/bin/env python3
"""
INT4 and INT8 quantization for the corrected layerwise smoothed model
"""

import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import BitsAndBytesConfig

def quantize_model(model_path, output_path, quantization_bits, compute_dtype=torch.float16):
    """
    Quantize model to INT4 or INT8
    """
    print(f"\n{'='*80}")
    print(f"QUANTIZING TO {quantization_bits}-BIT")
    print('='*80)
    print(f"Input: {model_path}")
    print(f"Output: {output_path}")
    
    # Configure quantization
    if quantization_bits == 4:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )
    elif quantization_bits == 8:
        quantization_config = BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_threshold=6.0,
        )
    else:
        raise ValueError(f"Unsupported quantization: {quantization_bits}-bit")
    
    print(f"\nLoading model with {quantization_bits}-bit quantization...")
    
    # Load and quantize
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=quantization_config,
        device_map="auto",
        torch_dtype=compute_dtype
    )
    
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    print(f"Model loaded and quantized to {quantization_bits}-bit")
    
    # Get model size estimate
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    # Test generation
    print(f"\nTesting {quantization_bits}-bit model generation...")
    test_prompts = [
        "Once upon a time,",
        "The capital of France is",
        "Machine learning is"
    ]
    
    for prompt in test_prompts:
        print(f"\nPrompt: {prompt}")
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=50,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        
        text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"Output: {text[:150]}...")
        print("-"*80)
    
    # Save quantized model
    print(f"\nSaving {quantization_bits}-bit quantized model to {output_path}...")
    os.makedirs(output_path, exist_ok=True)
    
    model.save_pretrained(
        output_path,
        safe_serialization=True,
        max_shard_size="5GB"
    )
    tokenizer.save_pretrained(output_path)
    
    print(f"✓ {quantization_bits}-bit model saved successfully!")
    
    # Get actual file size
    total_size = 0
    for root, dirs, files in os.walk(output_path):
        for file in files:
            filepath = os.path.join(root, file)
            total_size += os.path.getsize(filepath)
    
    size_gb = total_size / (1024**3)
    print(f"Model size on disk: {size_gb:.2f} GB")
    
    del model
    torch.cuda.empty_cache()
    
    return size_gb


def main():
    print("\n" + "="*80)
    print("INT4 AND INT8 QUANTIZATION - CORRECTED LAYERWISE SMOOTHED MODEL")
    print("="*80)
    
    # Paths
    smoothed_model_path = "./llama2_7b_pruned_layerwise_smoothed"
    int8_output = "./llama2_7b_pruned_layerwise_smoothed_int8"
    int4_output = "./llama2_7b_pruned_layerwise_smoothed_int4"
    
    # Check if source model exists
    if not os.path.exists(smoothed_model_path):
        print(f"Error: Source model not found at {smoothed_model_path}")
        return
    
    print(f"\nSource model: {smoothed_model_path}")
    print(f"INT8 output: {int8_output}")
    print(f"INT4 output: {int4_output}")
    
    # Quantize to INT8
    print("\n" + "="*80)
    print("STAGE 1: INT8 QUANTIZATION")
    print("="*80)
    
    try:
        int8_size = quantize_model(
            smoothed_model_path,
            int8_output,
            quantization_bits=8,
            compute_dtype=torch.float16
        )
        print(f"\n✓ INT8 quantization complete! Size: {int8_size:.2f} GB")
    except Exception as e:
        print(f"\n✗ INT8 quantization failed: {e}")
        import traceback
        traceback.print_exc()
    
    # Quantize to INT4
    print("\n" + "="*80)
    print("STAGE 2: INT4 QUANTIZATION")
    print("="*80)
    
    try:
        int4_size = quantize_model(
            smoothed_model_path,
            int4_output,
            quantization_bits=4,
            compute_dtype=torch.float16
        )
        print(f"\n✓ INT4 quantization complete! Size: {int4_size:.2f} GB")
    except Exception as e:
        print(f"\n✗ INT4 quantization failed: {e}")
        import traceback
        traceback.print_exc()
    
    # Summary
    print("\n" + "="*80)
    print("QUANTIZATION SUMMARY")
    print("="*80)
    
    # Get original size
    original_size = 0
    for root, dirs, files in os.walk(smoothed_model_path):
        for file in files:
            filepath = os.path.join(root, file)
            original_size += os.path.getsize(filepath)
    original_size_gb = original_size / (1024**3)
    
    print(f"\nOriginal (FP16):  {original_size_gb:.2f} GB")
    
    if os.path.exists(int8_output):
        int8_size_actual = sum(os.path.getsize(os.path.join(root, f)) 
                               for root, dirs, files in os.walk(int8_output) 
                               for f in files) / (1024**3)
        compression_8 = original_size_gb / int8_size_actual if int8_size_actual > 0 else 0
        print(f"INT8:             {int8_size_actual:.2f} GB (compression: {compression_8:.2f}x)")
    
    if os.path.exists(int4_output):
        int4_size_actual = sum(os.path.getsize(os.path.join(root, f)) 
                               for root, dirs, files in os.walk(int4_output) 
                               for f in files) / (1024**3)
        compression_4 = original_size_gb / int4_size_actual if int4_size_actual > 0 else 0
        print(f"INT4:             {int4_size_actual:.2f} GB (compression: {compression_4:.2f}x)")
    
    print("\n" + "="*80)
    print("ALL QUANTIZATIONS COMPLETE!")
    print("="*80)
    
    print("\nModels created:")
    print(f"  1. {int8_output}/")
    print(f"  2. {int4_output}/")


if __name__ == "__main__":
    main()
