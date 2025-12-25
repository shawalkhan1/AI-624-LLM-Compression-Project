#!/bin/bash
# Deployment Script for 5% Pruned Llama-2-7B to Raspberry Pi
# Date: December 21, 2025

set -e

echo "=========================================="
echo "Raspberry Pi Deployment Script"
echo "Model: Llama-2-7B (5% Conservative Pruning)"
echo "=========================================="
echo ""

# Configuration
read -p "Enter your Raspberry Pi IP address: " RPI_IP
read -p "Enter your Raspberry Pi username (default: pi): " RPI_USER
RPI_USER=${RPI_USER:-pi}

echo ""
echo "Select GGUF model to deploy:"
echo "1) Q4_K_M (3.89 GB) - Fastest, good for Pi 4 with 4GB RAM"
echo "2) Q5_K_M (4.56 GB) - Recommended, best balance"
echo "3) Q6_K (5.27 GB) - Best quality, needs Pi 5 with 8GB RAM"
read -p "Enter choice (1-3): " MODEL_CHOICE

case $MODEL_CHOICE in
    1)
        MODEL_FILE="model_q4km.gguf"
        MODEL_NAME="Q4_K_M"
        ;;
    2)
        MODEL_FILE="model_q5km.gguf"
        MODEL_NAME="Q5_K_M"
        ;;
    3)
        MODEL_FILE="model_q6k.gguf"
        MODEL_NAME="Q6_K"
        ;;
    *)
        echo "Invalid choice. Exiting."
        exit 1
        ;;
esac

echo ""
echo "=========================================="
echo "Deployment Plan:"
echo "  Target: $RPI_USER@$RPI_IP"
echo "  Model: $MODEL_NAME ($MODEL_FILE)"
echo "=========================================="
read -p "Proceed? (y/n): " CONFIRM
if [[ ! "$CONFIRM" =~ ^[Yy]$ ]]; then
    echo "Deployment cancelled."
    exit 0
fi

# Step 1: Check SSH connection
echo ""
echo "[1/6] Testing SSH connection..."
if ! ssh -o ConnectTimeout=5 "$RPI_USER@$RPI_IP" "echo 'SSH connection successful'"; then
    echo "ERROR: Cannot connect to Raspberry Pi. Please check:"
    echo "  - IP address is correct"
    echo "  - SSH is enabled on Raspberry Pi"
    echo "  - You can ping the device"
    exit 1
fi

# Step 2: Check Raspberry Pi specs
echo ""
echo "[2/6] Checking Raspberry Pi specifications..."
ssh "$RPI_USER@$RPI_IP" "bash -s" << 'ENDSSH'
    echo "Hardware Info:"
    cat /proc/cpuinfo | grep "Model" | head -1
    echo "RAM: $(free -h | grep Mem | awk '{print $2}')"
    echo "Architecture: $(uname -m)"
    echo "Free Storage: $(df -h ~ | tail -1 | awk '{print $4}')"
ENDSSH

# Step 3: Install dependencies on Raspberry Pi
echo ""
echo "[3/6] Installing dependencies on Raspberry Pi..."
ssh "$RPI_USER@$RPI_IP" "bash -s" << 'ENDSSH'
    sudo apt update
    sudo apt install -y build-essential cmake git wget
    echo "Dependencies installed successfully."
ENDSSH

# Step 4: Build llama.cpp on Raspberry Pi
echo ""
echo "[4/6] Building llama.cpp on Raspberry Pi..."
ssh "$RPI_USER@$RPI_IP" "bash -s" << 'ENDSSH'
    if [ -d "$HOME/llama.cpp" ]; then
        echo "llama.cpp directory exists, updating..."
        cd "$HOME/llama.cpp"
        git pull
    else
        echo "Cloning llama.cpp..."
        cd "$HOME"
        git clone https://github.com/ggerganov/llama.cpp
        cd llama.cpp
    fi
    
    echo "Building llama.cpp for ARM..."
    mkdir -p build
    cd build
    cmake .. -DCMAKE_BUILD_TYPE=Release
    cmake --build . --config Release -j$(nproc)
    
    echo "Build completed successfully."
    echo "llama-cli location: $HOME/llama.cpp/build/bin/llama-cli"
ENDSSH

# Step 5: Transfer model file
echo ""
echo "[5/6] Transferring model file to Raspberry Pi..."
echo "This may take several minutes depending on network speed..."
MODEL_PATH="./gguf_models_5percent_fixed/$MODEL_FILE"

if [ ! -f "$MODEL_PATH" ]; then
    echo "ERROR: Model file not found: $MODEL_PATH"
    exit 1
fi

ssh "$RPI_USER@$RPI_IP" "mkdir -p ~/llama_models"
rsync -avh --progress "$MODEL_PATH" "$RPI_USER@$RPI_IP:~/llama_models/"

echo "Model transferred successfully."

# Step 6: Create helper scripts on Raspberry Pi
echo ""
echo "[6/6] Creating helper scripts on Raspberry Pi..."
ssh "$RPI_USER@$RPI_IP" "bash -s" << ENDSSH
    cat > ~/run_llama.sh << 'EOF'
#!/bin/bash
# Quick start script for Llama model

MODEL_PATH="$HOME/llama_models/$MODEL_FILE"
LLAMA_CLI="$HOME/llama.cpp/build/bin/llama-cli"

if [ ! -f "\$MODEL_PATH" ]; then
    echo "ERROR: Model not found at \$MODEL_PATH"
    exit 1
fi

if [ ! -f "\$LLAMA_CLI" ]; then
    echo "ERROR: llama-cli not found at \$LLAMA_CLI"
    exit 1
fi

# Default prompt
PROMPT="\${1:-Write a short poem about AI}"

echo "Running Llama-2-7B (5% pruned, $MODEL_NAME quantization)..."
echo "Prompt: \$PROMPT"
echo "========================================"

\$LLAMA_CLI -m "\$MODEL_PATH" \\
    -p "\$PROMPT" \\
    -n 256 \\
    --temp 0.7 \\
    --top-p 0.9 \\
    --threads $(nproc) \\
    2>&1 | grep -A 1000 "\$PROMPT"
EOF

    chmod +x ~/run_llama.sh
    
    # Create benchmark script
    cat > ~/benchmark_llama.sh << 'EOF'
#!/bin/bash
# Benchmark script for Llama model

MODEL_PATH="$HOME/llama_models/$MODEL_FILE"
LLAMA_CLI="$HOME/llama.cpp/build/bin/llama-cli"

echo "Benchmarking Llama-2-7B ($MODEL_NAME)..."
echo "========================================"

\$LLAMA_CLI -m "\$MODEL_PATH" \\
    -p "The future of artificial intelligence is" \\
    -n 100 \\
    --temp 0.7 \\
    --threads $(nproc)
EOF

    chmod +x ~/benchmark_llama.sh
    
    echo "Helper scripts created:"
    echo "  ~/run_llama.sh - Quick test script"
    echo "  ~/benchmark_llama.sh - Benchmark script"
ENDSSH

# Completion
echo ""
echo "=========================================="
echo "✅ Deployment Completed Successfully!"
echo "=========================================="
echo ""
echo "Model deployed: $MODEL_NAME ($MODEL_FILE)"
echo "Location on Pi: ~/llama_models/$MODEL_FILE"
echo ""
echo "To test the model, SSH into your Raspberry Pi and run:"
echo "  ssh $RPI_USER@$RPI_IP"
echo "  ~/run_llama.sh"
echo ""
echo "Or test with custom prompt:"
echo "  ~/run_llama.sh \"Your custom prompt here\""
echo ""
echo "To benchmark:"
echo "  ~/benchmark_llama.sh"
echo ""
echo "Direct usage:"
echo "  ~/llama.cpp/build/bin/llama-cli -m ~/llama_models/$MODEL_FILE -p \"prompt\" -n 100"
echo ""
echo "=========================================="
