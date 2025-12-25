#!/bin/bash
# Quick Deployment Commands for Raspberry Pi
# 5% Pruned Llama-2-7B Model
# Generated: December 21, 2025

cat << 'EOF'
╔═══════════════════════════════════════════════════════════════════╗
║     RASPBERRY PI DEPLOYMENT - QUICK REFERENCE                     ║
║     5% Pruned Llama-2-7B Model                                   ║
╚═══════════════════════════════════════════════════════════════════╝

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STEP 1: On Raspberry Pi - Build llama.cpp
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

SSH into your Raspberry Pi, then run:

    sudo apt update && sudo apt install -y git build-essential cmake
    cd ~
    git clone https://github.com/ggerganov/llama.cpp.git
    cd llama.cpp
    mkdir build && cd build
    cmake ..
    cmake --build . --config Release -j 4
    mkdir -p ~/models

⏱️  Build time: 10-20 minutes

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STEP 2: On Your PC - Transfer Model
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

⚠️  IMPORTANT: Replace <raspberry-pi-ip> with your actual IP address!
   (Find it by running: hostname -I on your Raspberry Pi)

Available Models:
├─ model_q4km.gguf  (3.9G) ⭐⭐⭐   [RECOMMENDED for Pi 4]
├─ model_q5km.gguf  (4.5G) ⭐⭐⭐⭐  [RECOMMENDED for Pi 5]
└─ model_q6k.gguf   (5.2G) ⭐⭐⭐⭐  [Best quality, Pi 5 only]

Transfer Q4_K_M (Balanced - RECOMMENDED):
    scp ./gguf_models_5percent_fixed/model_q4km.gguf pi@<raspberry-pi-ip>:~/models/

Transfer Q5_K_M (Better Quality):
    scp ./gguf_models_5percent_fixed/model_q5km.gguf pi@<raspberry-pi-ip>:~/models/

Transfer Q6_K (Best Quality):
    scp ./gguf_models_5percent_fixed/model_q6k.gguf pi@<raspberry-pi-ip>:~/models/

Transfer All (Recommended):
    scp ./gguf_models_5percent_fixed/model_q4km.gguf \
        ./gguf_models_5percent_fixed/model_q5km.gguf \
        pi@<raspberry-pi-ip>:~/models/

⏱️  Transfer time: 5-15 minutes (depends on network speed)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STEP 3: On Raspberry Pi - Run Inference
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

SSH back into your Raspberry Pi, then test:

⚠️  IMPORTANT: Use llama-completion (NOT llama-cli) for non-interactive use!

Test 1 - Simple Q&A:
    ~/llama.cpp/build/bin/llama-completion \
      -m ~/models/model_q4km.gguf \
      -p "What is the capital of Pakistan? " \
      -n 30 --temp 0.7 --threads 4

Test 2 - Story Generation:
    ~/llama.cpp/build/bin/llama-completion \
      -m ~/models/model_q4km.gguf \
      -p "Once upon a time, there was a young scientist who discovered" \
      -n 100 --temp 0.7 --threads 4

Test 3 - Code Generation:
    ~/llama.cpp/build/bin/llama-completion \
      -m ~/models/model_q4km.gguf \
      -p "def fibonacci(n):" \
      -n 80 --temp 0.3 --threads 4

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
MODEL COMPARISON
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Model      Size    RAM      Speed       Quality  Raspberry Pi
─────────  ──────  ───────  ──────────  ───────  ──────────────────
Q4_K_M     3.9 GB  ~4.5 GB  1-3 tok/s   ⭐⭐⭐    Pi 4 (4GB+) ✅
Q5_K_M     4.5 GB  ~5.5 GB  2-4 tok/s   ⭐⭐⭐⭐   Pi 4/5 (8GB) ✅
Q6_K       5.2 GB  ~6.5 GB  1.5-3 tok/s ⭐⭐⭐⭐   Pi 5 (8GB) ✅

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
COMMAND PARAMETERS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

-m <model>     Model file path (~/models/model_q4km.gguf)
-p <prompt>    Your input prompt text
-n <number>    Tokens to generate (50-200 typical)
-c <context>   Context window (512=fast, 2048=more memory)
-t <threads>   CPU threads (4 for Raspberry Pi)
--temp <value> Temperature: 0.3=focused, 0.7=balanced, 0.9=creative

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TROUBLESHOOTING
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Find Raspberry Pi IP:
    On Pi: hostname -I
    On PC: nmap -sn 192.168.1.0/24 | grep -B 2 "Raspberry"

Enable SSH on Pi:
    sudo systemctl enable ssh
    sudo systemctl start ssh

Check Memory:
    free -h

Check Temperature:
    vcgencmd measure_temp

Increase Swap (if out of memory):
    sudo dphys-swapfile swapoff
    sudo nano /etc/dphys-swapfile  # Set CONF_SWAPSIZE=4096
    sudo dphys-swapfile setup
    sudo dphys-swapfile swapon

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
EXAMPLE USE CASES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Geography:
    ~/llama.cpp/build/bin/llama-completion -m ~/models/model_q4km.gguf \
      -p "The capital of France is" -n 30 --temp 0.7 --threads 4

Science:
    ~/llama.cpp/build/bin/llama-completion -m ~/models/model_q4km.gguf \
      -p "Explain photosynthesis: " -n 150 --temp 0.7 --threads 4

Creative Writing:
    ~/llama.cpp/build/bin/llama-completion -m ~/models/model_q4km.gguf \
      -p "Write a haiku about the ocean:" -n 50 --temp 0.9 --threads 4

Code:
    ~/llama.cpp/build/bin/llama-completion -m ~/models/model_q4km.gguf \
      -p "def hello_world():" -n 80 --temp 0.3 --threads 4

Q&A:
    ~/llama.cpp/build/bin/llama-completion -m ~/models/model_q4km.gguf \
      -p "What is machine learning? " -n 100 --temp 0.5 --threads 4

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

✅ DEPLOYMENT CHECKLIST:
   [ ] Built llama.cpp on Raspberry Pi
   [ ] Transferred model file(s)
   [ ] Tested with simple prompt
   [ ] Verified clean English output (no multilingual contamination)
   [ ] Benchmarked speed (should be 1-4 tokens/second)

📚 DOCUMENTATION:
   - Full guide: RPI_DEPLOYMENT_STEPBYSTEP.md
   - Detailed manual: RASPBERRY_PI_DEPLOYMENT_GUIDE.md
   - Project report: PROJECT_COMPREHENSIVE_REPORT.md

🚀 READY TO DEPLOY!

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
EOF
