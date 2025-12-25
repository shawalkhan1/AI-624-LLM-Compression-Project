#!/bin/bash
# Simple Raspberry Pi Deployment Script
# Deploy 5% Pruned Llama-2-7B Model

echo "=========================================="
echo "Raspberry Pi Deployment - 5% Pruned Model"
echo "=========================================="
echo ""

# ============================================
# On Raspberry Pi: Clone and Build llama.cpp
# ============================================
echo "# 1. Install dependencies"
echo "sudo apt update"
echo "sudo apt install -y git build-essential cmake"
echo ""

echo "# 2. Clone llama.cpp"
echo "cd ~"
echo "git clone https://github.com/ggerganov/llama.cpp.git"
echo "cd llama.cpp"
echo ""

echo "# 3. Build llama.cpp"
echo "mkdir build"
echo "cd build"
echo "cmake .."
echo "cmake --build . --config Release -j 4"
echo ""

echo "# 4. Verify binaries were built"
echo "ls bin/"
echo "# Should see: llama-cli, llama-bench, llama-perplexity, etc."
echo ""

echo "# 5. Create models directory"
echo "mkdir -p ~/models"
echo ""

# ============================================
# On Your PC: Transfer Model to Raspberry Pi
# ============================================
echo ""
echo "=========================================="
echo "On Your PC: Transfer Model"
echo "=========================================="
echo ""
echo "# Replace <raspberry-pi-ip> with actual IP address (e.g., 192.168.1.100)"
echo "# Replace pi with your Raspberry Pi username if different"
echo ""

echo "# Transfer Q4_K_M model (recommended - balanced speed/quality)"
echo "scp \"/path/to/model_q4_k_m.gguf\" pi@<raspberry-pi-ip>:~/models/"
echo ""

echo "# Or transfer Q2_K model (faster, lower quality)"
echo "scp \"/path/to/model_q2_k.gguf\" pi@<raspberry-pi-ip>:~/models/"
echo ""

echo "# Or transfer both"
echo "scp \"/path/to/model_q4_k_m.gguf\" \"/path/to/model_q2_k.gguf\" pi@<raspberry-pi-ip>:~/models/"
echo ""

echo "Note: Replace /path/to/ with your actual model path."
echo ""

# ============================================
# On Raspberry Pi: Run Inference
# ============================================
echo ""
echo "=========================================="
echo "On Raspberry Pi: Run Inference"
echo "=========================================="
echo ""

echo "# Q&A format (for base models)"
echo "~/llama.cpp/build/bin/llama-cli \\"
echo "  -m ~/models/model_q4_k_m.gguf \\"
echo "  -p \"What is the capital of Pakistan?\\nA: \" \\"
echo "  -n 30 \\"
echo "  -c 512 \\"
echo "  -t 4 \\"
echo "  --temp 0.7"
echo ""

echo "# Story/text completion (natural use for base models)"
echo "~/llama.cpp/build/bin/llama-cli \\"
echo "  -m ~/models/model_q4_k_m.gguf \\"
echo "  -p \"Once upon a time, there was a young scientist who discovered\" \\"
echo "  -n 100 \\"
echo "  -c 512 \\"
echo "  -t 4"
echo ""

echo ""
echo "=========================================="
echo "Actual Commands for Your Models"
echo "=========================================="
echo ""
echo "Replace paths with your actual model locations:"
echo ""
echo "# For Q4_K_M (from gguf_models_5percent_fixed/)"
echo "scp ./gguf_models_5percent_fixed/model_q4km.gguf pi@<raspberry-pi-ip>:~/models/"
echo ""
echo "# For Q5_K_M"
echo "scp ./gguf_models_5percent_fixed/model_q5km.gguf pi@<raspberry-pi-ip>:~/models/"
echo ""
echo "# For Q2_K (if available)"
echo "scp ./gguf_models_5percent_fixed/model_q2k.gguf pi@<raspberry-pi-ip>:~/models/"
echo ""
