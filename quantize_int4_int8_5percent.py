#!/usr/bin/env python3
"""
Quantize 5% pruned smoothed model to INT4 and INT8 using BitsAndBytes
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import os

def quantize_model(model_path, output_path, quantization_bits, description):
    """Quantize model to specified bit precision"""
    print(f"\n{'='*80}")
    print(f"{description}")
    print(f"{'='*80}\n")
    
    print(f"Loading model from: {model_path}")
    
    if quantization_bits == 4:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )
    elif quantization_bits == 8:
        quantization_config = BitsAndBytesConfig(
            load_in_8bit=True
        )
    else:
        raise ValueError(f"Unsupported quantization: {quantization_bits} bits")
    
    # Load model with quantization
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=quantization_config,
        device_map="auto",
        low_cpu_mem_usage=True
    )
    
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    print(f"\nModel loaded and quantized to INT{quantization_bits}!")
    
    # Check sparsity (approximation - quantized models may not show exact zeros)
    print("\nChecking approximate sparsity...")
    total_zeros = 0
    total_params = 0
    
    for name, param in model.named_parameters():
        if '.weight' in name and param.dtype in [torch.float16, torch.float32]:
            zeros = (param.data == 0).sum().item()
            total = param.numel()
            total_zeros += zeros
            total_params += total
    
    if total_params > 0:
        sparsity = 100.0 * total_zeros / total_params
        print(f"Approximate sparsity: {sparsity:.2f}%")
    else:
        print("Note: Quantized weights may not show sparsity directly")
    
    # Save quantized model
    print(f"\nSaving INT{quantization_bits} quantized model to: {output_path}")
    os.makedirs(output_path, exist_ok=True)
    
    model.save_pretrained(output_path, safe_serialization=True)
    tokenizer.save_pretrained(output_path)
    
    print(f"✅ INT{quantization_bits} quantization complete!")
    
    # Get model size
    model_size = sum(os.path.getsize(os.path.join(output_path, f)) 
                     for f in os.listdir(output_path) 
                     if os.path.isfile(os.path.join(output_path, f))) / (1024**3)
    print(f"Model size: {model_size:.2f} GB")
    
    return model, tokenizer

def test_generation(model, tokenizer, model_name):
    """Test generation with the quantized model"""
    print(f"\n{'='*80}")
    print(f"Testing {model_name} Generation")
    print(f"{'='*80}\n")
    
    prompt = "Once upon a time,"
    print(f'Prompt: "{prompt}"\n')
    
    inputs = tokenizer(prompt, return_tensors='pt', add_special_tokens=False).to('cuda')
    
    with torch.no_grad():
        outputs = model.generate(
            inputs.input_ids,
            max_new_tokens=100,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.1
        )
    
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    print('Generated text:')
    print('-'*80)
    print(generated_text)
    print('-'*80)

def main():
    print("\n" + "="*80)
    print("INT4 and INT8 Quantization of 5% Pruned Smoothed Model")
    print("="*80 + "\n")
    
    base_model_path = "./llama2_7b_pruned_5percent_smoothed"
    
    # Quantize to INT8
    int8_model, int8_tokenizer = quantize_model(
        model_path=base_model_path,
        output_path="./llama2_7b_pruned_5percent_smoothed_int8",
        quantization_bits=8,
        description="Quantizing to INT8"
    )
    
    # Test INT8 model
    test_generation(int8_model, int8_tokenizer, "INT8")
    
    # Clean up
    del int8_model
    torch.cuda.empty_cache()
    
    # Quantize to INT4
    int4_model, int4_tokenizer = quantize_model(
        model_path=base_model_path,
        output_path="./llama2_7b_pruned_5percent_smoothed_int4",
        quantization_bits=4,
        description="Quantizing to INT4"
    )
    
    # Test INT4 model
    test_generation(int4_model, int4_tokenizer, "INT4")
    
    # Summary
    print("\n" + "="*80)
    print("✅ ALL QUANTIZATIONS COMPLETE!")
    print("="*80)
    print("\n📦 Models created:")
    print("  1. INT8: ./llama2_7b_pruned_5percent_smoothed_int8/")
    print("  2. INT4: ./llama2_7b_pruned_5percent_smoothed_int4/")
    print("\n📊 Summary:")
    print("  • Base model: 5% sparsity, FP16")
    print("  • INT8: ~50% size reduction + 5% sparsity")
    print("  • INT4: ~75% size reduction + 5% sparsity")
    print("\n🚀 Next steps:")
    print("  • Convert to GGUF for llama.cpp deployment")
    print("  • Run comprehensive evaluation")
    print("  • Deploy in production")

if __name__ == "__main__":
    main()
